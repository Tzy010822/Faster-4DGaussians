#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cmath>
#include <cstdint>

namespace {

constexpr int BLOCK_X = 16;
constexpr int BLOCK_Y = 16;
constexpr int BLOCK_SIZE = BLOCK_X * BLOCK_Y; // 256

__device__ constexpr float SH_C0 = 0.28209479177387814f;
__device__ constexpr float SH_C1 = 0.4886025119029199f;
__device__ constexpr float SH_C2[] = {
    1.0925484305920792f,
    -1.0925484305920792f,
    0.31539156525252005f,
    -1.0925484305920792f,
    0.5462742152960396f
};
__device__ constexpr float SH_C3[] = {
    -0.5900435899266435f,
    2.890611442640554f,
    -0.4570457994644658f,
    0.3731763325901154f,
    -0.4570457994644658f,
    1.445305721320277f,
    -0.5900435899266435f
};

__device__ __forceinline__ float ndc2Pix(float v, int S) {
    return ((v + 1.0f) * S - 1.0f) * 0.5f;
}

__device__ __forceinline__ float3 transformPoint4x3(const float3& p, const float* m) {
    return make_float3(
        m[0] * p.x + m[4] * p.y + m[8]  * p.z + m[12],
        m[1] * p.x + m[5] * p.y + m[9]  * p.z + m[13],
        m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14]
    );
}

__device__ __forceinline__ float4 transformPoint4x4(const float3& p, const float* m) {
    return make_float4(
        m[0] * p.x + m[4] * p.y + m[8]  * p.z + m[12],
        m[1] * p.x + m[5] * p.y + m[9]  * p.z + m[13],
        m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14],
        m[3] * p.x + m[7] * p.y + m[11] * p.z + m[15]
    );
}

__device__ __forceinline__ float3 transformVec4x3Transpose(const float3& p, const float* m) {
    return make_float3(
        m[0] * p.x + m[1] * p.y + m[2]  * p.z,
        m[4] * p.x + m[5] * p.y + m[6]  * p.z,
        m[8] * p.x + m[9] * p.y + m[10] * p.z
    );
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ uint32_t warp_reduce_max(uint32_t val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = max(val, __shfl_down_sync(0xffffffff, val, offset));
    }
    return val;
}

// Exact minimum of Q(dx, dy) = a*dx^2 + 2*b*dx*dy + c*dy^2 over [dx0, dx1] x [dy0, dy1]
__device__ __forceinline__ bool tile_intersects_ellipse(
    float px, float py, int tx, int ty,
    float a, float b, float c, float t_thresh
) {
    float dx0 = (float)(tx * BLOCK_X) - px;
    float dx1 = (float)(tx * BLOCK_X + BLOCK_X - 1) - px;
    float dy0 = (float)(ty * BLOCK_Y) - py;
    float dy1 = (float)(ty * BLOCK_Y + BLOCK_Y - 1) - py;

    // If center (0,0) is inside tile box, min Q = 0 <= t_thresh
    if (dx0 <= 0.0f && dx1 >= 0.0f && dy0 <= 0.0f && dy1 >= 0.0f) return true;

    // Check 4 edges of the box
    auto evalQ = [&](float x, float y) -> float {
        return a * x * x + 2.0f * b * x * y + c * y * y;
    };

    float inv_a = 1.0f / a;
    float inv_c = 1.0f / c;

    // Edge y = dy0
    float x_star0 = fminf(fmaxf(-b * dy0 * inv_a, dx0), dx1);
    float min_q = evalQ(x_star0, dy0);
    if (min_q <= t_thresh) return true;

    // Edge y = dy1
    float x_star1 = fminf(fmaxf(-b * dy1 * inv_a, dx0), dx1);
    min_q = evalQ(x_star1, dy1);
    if (min_q <= t_thresh) return true;

    // Edge x = dx0
    float y_star0 = fminf(fmaxf(-b * dx0 * inv_c, dy0), dy1);
    min_q = evalQ(dx0, y_star0);
    if (min_q <= t_thresh) return true;

    // Edge x = dx1
    float y_star1 = fminf(fmaxf(-b * dx1 * inv_c, dy0), dy1);
    min_q = evalQ(dx1, y_star1);
    return min_q <= t_thresh;
}

__device__ __forceinline__ void computeCov3D_device(
    const float3& scale, float mod, const float4& rot, float* cov3D
) {
    float r = rot.x, x = rot.y, y = rot.z, z = rot.w;
    float sx = mod * scale.x, sy = mod * scale.y, sz = mod * scale.z;

    // M = R_math * diag(s) (row-major)
    float m00 = (1.0f - 2.0f * (y * y + z * z)) * sx;
    float m01 = (2.0f * (x * y - r * z)) * sy;
    float m02 = (2.0f * (x * z + r * y)) * sz;

    float m10 = (2.0f * (x * y + r * z)) * sx;
    float m11 = (1.0f - 2.0f * (x * x + z * z)) * sy;
    float m12 = (2.0f * (y * z - r * x)) * sz;

    float m20 = (2.0f * (x * z - r * y)) * sx;
    float m21 = (2.0f * (y * z + r * x)) * sy;
    float m22 = (1.0f - 2.0f * (x * x + y * y)) * sz;

    // Sigma = M * M^T
    cov3D[0] = m00 * m00 + m01 * m01 + m02 * m02;
    cov3D[1] = m00 * m10 + m01 * m11 + m02 * m12;
    cov3D[2] = m00 * m20 + m01 * m21 + m02 * m22;
    cov3D[3] = m10 * m10 + m11 * m11 + m12 * m12;
    cov3D[4] = m10 * m20 + m11 * m21 + m12 * m22;
    cov3D[5] = m20 * m20 + m21 * m21 + m22 * m22;
}

__device__ __forceinline__ float3 computeCov2D_device(
    const float3& mean, float focal_x, float focal_y,
    float tan_fovx, float tan_fovy, const float* cov3D, const float* viewmatrix
) {
    float3 t = transformPoint4x3(mean, viewmatrix);
    float limx = 1.3f * tan_fovx;
    float limy = 1.3f * tan_fovy;
    float txtz = t.x / t.z;
    float tytz = t.y / t.z;
    t.x = fminf(limx, fmaxf(-limx, txtz)) * t.z;
    t.y = fminf(limy, fmaxf(-limy, tytz)) * t.z;

    float inv_tz = 1.0f / t.z;
    float inv_tz2 = inv_tz * inv_tz;
    float J00 = focal_x * inv_tz;
    float J02 = -(focal_x * t.x) * inv_tz2;
    float J11 = focal_y * inv_tz;
    float J12 = -(focal_y * t.y) * inv_tz2;

    // W_view (row r, col c) = viewmatrix[c*4 + r]
    // T = J * W_view (2x3)
    float T00 = J00 * viewmatrix[0] + J02 * viewmatrix[2];
    float T01 = J00 * viewmatrix[4] + J02 * viewmatrix[6];
    float T02 = J00 * viewmatrix[8] + J02 * viewmatrix[10];

    float T10 = J11 * viewmatrix[1] + J12 * viewmatrix[2];
    float T11 = J11 * viewmatrix[5] + J12 * viewmatrix[6];
    float T12 = J11 * viewmatrix[9] + J12 * viewmatrix[10];

    float c0 = cov3D[0], c1 = cov3D[1], c2 = cov3D[2], c3 = cov3D[3], c4 = cov3D[4], c5 = cov3D[5];

    // TV = T * Vrk (2x3)
    float TV00 = T00 * c0 + T01 * c1 + T02 * c2;
    float TV01 = T00 * c1 + T01 * c3 + T02 * c4;
    float TV02 = T00 * c2 + T01 * c4 + T02 * c5;

    float TV10 = T10 * c0 + T11 * c1 + T12 * c2;
    float TV11 = T10 * c1 + T11 * c3 + T12 * c4;
    float TV12 = T10 * c2 + T11 * c4 + T12 * c5;

    float cov_xx = TV00 * T00 + TV01 * T01 + TV02 * T02 + 0.3f;
    float cov_xy = TV00 * T10 + TV01 * T11 + TV02 * T12;
    float cov_yy = TV10 * T10 + TV11 * T11 + TV12 * T12 + 0.3f;
    return make_float3(cov_xx, cov_xy, cov_yy);
}

__device__ __forceinline__ float3 computeColorFromSH_device(
    int idx, int deg, int max_coeffs, const float3& pos,
    const float3& campos, const float* shs, const float* sh_rest, int M_rest, uint8_t* clamped
) {
    float3 dir = make_float3(pos.x - campos.x, pos.y - campos.y, pos.z - campos.z);
    float inv_len = rsqrtf(dir.x * dir.x + dir.y * dir.y + dir.z * dir.z);
    dir.x *= inv_len; dir.y *= inv_len; dir.z *= inv_len;

    const float* sh_dc = (sh_rest != nullptr) ? (shs + (size_t)idx * 3) : (shs + (size_t)idx * max_coeffs * 3);
    const float* sh_r  = (sh_rest != nullptr) ? (sh_rest + (size_t)idx * M_rest * 3) : (sh_dc + 3);
    float r = SH_C0 * sh_dc[0];
    float g = SH_C0 * sh_dc[1];
    float b = SH_C0 * sh_dc[2];

    if (deg > 0) {
        float x = dir.x, y = dir.y, z = dir.z;
        r = r - SH_C1 * y * sh_r[0] + SH_C1 * z * sh_r[3] - SH_C1 * x * sh_r[6];
        g = g - SH_C1 * y * sh_r[1] + SH_C1 * z * sh_r[4] - SH_C1 * x * sh_r[7];
        b = b - SH_C1 * y * sh_r[2] + SH_C1 * z * sh_r[5] - SH_C1 * x * sh_r[8];

        if (deg > 1) {
            float xx = x * x, yy = y * y, zz = z * z;
            float xy = x * y, yz = y * z, xz = x * z;
            float c0 = SH_C2[0] * xy;
            float c1 = SH_C2[1] * yz;
            float c2 = SH_C2[2] * (2.0f * zz - xx - yy);
            float c3 = SH_C2[3] * xz;
            float c4 = SH_C2[4] * (xx - yy);
            r += c0 * sh_r[9]  + c1 * sh_r[12] + c2 * sh_r[15] + c3 * sh_r[18] + c4 * sh_r[21];
            g += c0 * sh_r[10] + c1 * sh_r[13] + c2 * sh_r[16] + c3 * sh_r[19] + c4 * sh_r[22];
            b += c0 * sh_r[11] + c1 * sh_r[14] + c2 * sh_r[17] + c3 * sh_r[20] + c4 * sh_r[23];

            if (deg > 2) {
                float d0 = SH_C3[0] * y * (3.0f * xx - yy);
                float d1 = SH_C3[1] * xy * z;
                float d2 = SH_C3[2] * y * (4.0f * zz - xx - yy);
                float d3 = SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy);
                float d4 = SH_C3[4] * x * (4.0f * zz - xx - yy);
                float d5 = SH_C3[5] * z * (xx - yy);
                float d6 = SH_C3[6] * x * (xx - 3.0f * yy);
                r += d0*sh_r[24] + d1*sh_r[27] + d2*sh_r[30] + d3*sh_r[33] + d4*sh_r[36] + d5*sh_r[39] + d6*sh_r[42];
                g += d0*sh_r[25] + d1*sh_r[28] + d2*sh_r[31] + d3*sh_r[34] + d4*sh_r[37] + d5*sh_r[40] + d6*sh_r[43];
                b += d0*sh_r[26] + d1*sh_r[29] + d2*sh_r[32] + d3*sh_r[35] + d4*sh_r[38] + d5*sh_r[41] + d6*sh_r[44];
            }
        }
    }
    r += 0.5f; g += 0.5f; b += 0.5f;
    clamped[3 * idx + 0] = (r < 0.0f) ? 1 : 0;
    clamped[3 * idx + 1] = (g < 0.0f) ? 1 : 0;
    clamped[3 * idx + 2] = (b < 0.0f) ? 1 : 0;
    return make_float3(fmaxf(r, 0.0f), fmaxf(g, 0.0f), fmaxf(b, 0.0f));
}

// ============================================================================
// Forward Kernels
// ============================================================================

__global__ void fast_preprocess_fwd_kernel(
    int P, int D, int M,
    const float* __restrict__ orig_points,
    const float* __restrict__ scales,
    float scale_modifier,
    const float* __restrict__ rotations,
    const float* __restrict__ opacities,
    const float* __restrict__ shs,
    const float* __restrict__ sh_rest,
    int M_rest,
    const float* __restrict__ colors_precomp,
    const float* __restrict__ cov3D_precomp,
    const float* __restrict__ viewmatrix,
    const float* __restrict__ projmatrix,
    const float* __restrict__ cam_pos_ptr,
    int W, int H,
    float tan_fovx, float tan_fovy,
    float focal_x, float focal_y,
    int grid_x, int grid_y,
    int* __restrict__ radii,
    float2* __restrict__ points_xy_image,
    float* __restrict__ depths,
    float* __restrict__ cov3Ds,
    float* __restrict__ rgb,
    uint8_t* __restrict__ clamped,
    float4* __restrict__ conic_opacity,
    uint32_t* __restrict__ tiles_touched,
    int4* __restrict__ tight_rects
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P) return;

    radii[idx] = 0;
    tiles_touched[idx] = 0;

    float3 p_orig = make_float3(orig_points[3 * idx], orig_points[3 * idx + 1], orig_points[3 * idx + 2]);
    float3 p_view = transformPoint4x3(p_orig, viewmatrix);
    if (p_view.z <= 0.2f) return;

    float4 p_hom = transformPoint4x4(p_orig, projmatrix);
    float p_w = 1.0f / (p_hom.w + 0.0000001f);
    float3 p_proj = make_float3(p_hom.x * p_w, p_hom.y * p_w, p_hom.z * p_w);

    float* cov3D;
    if (cov3D_precomp != nullptr) {
        cov3D = const_cast<float*>(cov3D_precomp + 6 * idx);
    } else {
        float3 sc = make_float3(scales[3 * idx], scales[3 * idx + 1], scales[3 * idx + 2]);
        float4 rot = make_float4(rotations[4 * idx], rotations[4 * idx + 1], rotations[4 * idx + 2], rotations[4 * idx + 3]);
        computeCov3D_device(sc, scale_modifier, rot, cov3Ds + 6 * idx);
        cov3D = cov3Ds + 6 * idx;
    }

    float3 cov = computeCov2D_device(p_orig, focal_x, focal_y, tan_fovx, tan_fovy, cov3D, viewmatrix);
    float det = cov.x * cov.z - cov.y * cov.y;
    if (det == 0.0f) return;
    float det_inv = 1.0f / det;
    float3 conic = make_float3(cov.z * det_inv, -cov.y * det_inv, cov.x * det_inv);

    float mid = 0.5f * (cov.x + cov.z);
    float disc = sqrtf(fmaxf(0.1f, mid * mid - det));
    float lambda1 = mid + disc;
    float lambda2 = mid - disc;
    int my_radius = (int)ceilf(3.0f * sqrtf(fmaxf(lambda1, lambda2)));
    float2 point_image = make_float2(ndc2Pix(p_proj.x, W), ndc2Pix(p_proj.y, H));

    // Original square rect check (matches reference radii/visibility_filter exactly)
    int rmin_x = min(grid_x, max(0, (int)((point_image.x - my_radius) / BLOCK_X)));
    int rmin_y = min(grid_y, max(0, (int)((point_image.y - my_radius) / BLOCK_Y)));
    int rmax_x = min(grid_x, max(0, (int)((point_image.x + my_radius + BLOCK_X - 1) / BLOCK_X)));
    int rmax_y = min(grid_y, max(0, (int)((point_image.y + my_radius + BLOCK_Y - 1) / BLOCK_Y)));
    if ((rmax_x - rmin_x) * (rmax_y - rmin_y) == 0) return;

    // Color from SH
    if (colors_precomp == nullptr) {
        float3 campos = make_float3(cam_pos_ptr[0], cam_pos_ptr[1], cam_pos_ptr[2]);
        float3 col = computeColorFromSH_device(idx, D, M, p_orig, campos, shs, sh_rest, M_rest, clamped);
        rgb[3 * idx + 0] = col.x;
        rgb[3 * idx + 1] = col.y;
        rgb[3 * idx + 2] = col.z;
    }

    float opa = opacities[idx];
    depths[idx] = p_view.z;
    radii[idx] = my_radius;
    points_xy_image[idx] = point_image;
    conic_opacity[idx] = make_float4(conic.x, conic.y, conic.z, opa);

    // Exact conservative tight culling: opacity < 1/255 never contributes!
    if (opa < (1.0f / 255.0f)) {
        tiles_touched[idx] = 0;
        tight_rects[idx] = make_int4(0, 0, 0, 0);
        return;
    }

    float t_thresh = 2.0f * logf(255.0f * opa) + 1e-4f;
    float ext_x = fminf((float)my_radius, ceilf(sqrtf(fmaxf(0.0f, t_thresh * cov.x))));
    float ext_y = fminf((float)my_radius, ceilf(sqrtf(fmaxf(0.0f, t_thresh * cov.z))));

    int tmin_x = min(grid_x, max(0, (int)floorf((point_image.x - ext_x) / (float)BLOCK_X)));
    int tmin_y = min(grid_y, max(0, (int)floorf((point_image.y - ext_y) / (float)BLOCK_Y)));
    int tmax_x = min(grid_x, max(0, (int)floorf((point_image.x + ext_x) / (float)BLOCK_X) + 1));
    int tmax_y = min(grid_y, max(0, (int)floorf((point_image.y + ext_y) / (float)BLOCK_Y) + 1));
    // Intersect with original rect to stay strictly inside reference bounds
    tmin_x = max(tmin_x, rmin_x);
    tmin_y = max(tmin_y, rmin_y);
    tmax_x = min(tmax_x, rmax_x);
    tmax_y = min(tmax_y, rmax_y);

    if (tmin_x >= tmax_x || tmin_y >= tmax_y) {
        tiles_touched[idx] = 0;
        tight_rects[idx] = make_int4(0, 0, 0, 0);
        return;
    }

    int rect_tiles = (tmax_x - tmin_x) * (tmax_y - tmin_y);
    uint32_t count = 0;
    if (rect_tiles <= 2) {
        count = (uint32_t)rect_tiles;
    } else {
        for (int ty = tmin_y; ty < tmax_y; ++ty) {
            for (int tx = tmin_x; tx < tmax_x; ++tx) {
                if (tile_intersects_ellipse(point_image.x, point_image.y, tx, ty, conic.x, conic.y, conic.z, t_thresh)) {
                    ++count;
                }
            }
        }
    }
    tiles_touched[idx] = count;
    tight_rects[idx] = make_int4(tmin_x, tmin_y, tmax_x, tmax_y);
}

__global__ void fast_duplicate_with_keys_kernel(
    int P,
    const float2* __restrict__ points_xy,
    const float* __restrict__ depths,
    const float4* __restrict__ conic_opacity,
    const int4* __restrict__ tight_rects,
    const uint32_t* __restrict__ offsets,
    int grid_x,
    uint64_t* __restrict__ keys_unsorted,
    uint32_t* __restrict__ values_unsorted
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P) return;

    uint32_t off = (idx == 0) ? 0 : offsets[idx - 1];
    uint32_t end_off = offsets[idx];
    if (off == end_off) return;

    int4 rect = tight_rects[idx];
    int tmin_x = rect.x, tmin_y = rect.y, tmax_x = rect.z, tmax_y = rect.w;
    int rect_tiles = (tmax_x - tmin_x) * (tmax_y - tmin_y);
    uint32_t depth_bits = __float_as_uint(depths[idx]);

    if (rect_tiles <= 2) {
        for (int ty = tmin_y; ty < tmax_y; ++ty) {
            for (int tx = tmin_x; tx < tmax_x; ++tx) {
                uint64_t key = ((uint64_t)(ty * grid_x + tx) << 32) | (uint64_t)depth_bits;
                keys_unsorted[off] = key;
                values_unsorted[off] = (uint32_t)idx;
                ++off;
            }
        }
    } else {
        float2 pt = points_xy[idx];
        float4 co = conic_opacity[idx];
        float t_thresh = 2.0f * logf(255.0f * co.w) + 1e-4f;
        for (int ty = tmin_y; ty < tmax_y; ++ty) {
            for (int tx = tmin_x; tx < tmax_x; ++tx) {
                if (tile_intersects_ellipse(pt.x, pt.y, tx, ty, co.x, co.y, co.z, t_thresh)) {
                    uint64_t key = ((uint64_t)(ty * grid_x + tx) << 32) | (uint64_t)depth_bits;
                    keys_unsorted[off] = key;
                    values_unsorted[off] = (uint32_t)idx;
                    ++off;
                }
            }
        }
    }
}

__global__ void fast_identify_tile_ranges_kernel(
    int L, const uint64_t* __restrict__ point_list_keys, uint2* __restrict__ ranges
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= L) return;

    uint32_t currtile = (uint32_t)(point_list_keys[idx] >> 32);
    if (idx == 0) {
        ranges[currtile].x = 0;
    } else {
        uint32_t prevtile = (uint32_t)(point_list_keys[idx - 1] >> 32);
        if (currtile != prevtile) {
            ranges[prevtile].y = idx;
            ranges[currtile].x = idx;
        }
    }
    if (idx == L - 1) {
        ranges[currtile].y = L;
    }
}

__global__ void __launch_bounds__(BLOCK_SIZE, 4)
fast_render_fwd_kernel(
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ point_list,
    int W, int H, int grid_x,
    const float2* __restrict__ points_xy_image,
    const float* __restrict__ features,
    const float4* __restrict__ conic_opacity,
    const float* __restrict__ depths,
    const float* __restrict__ bg_color,
    float* __restrict__ final_T,
    uint32_t* __restrict__ n_contrib,
    float* __restrict__ out_color,
    float* __restrict__ out_depth
) {
    uint32_t tx = blockIdx.x, ty = blockIdx.y;
    uint32_t lx = threadIdx.x, ly = threadIdx.y;
    uint32_t pix_x = tx * BLOCK_X + lx;
    uint32_t pix_y = ty * BLOCK_Y + ly;
    uint32_t pix_id = W * pix_y + pix_x;
    float2 pixf = make_float2((float)pix_x, (float)pix_y);

    bool inside = (pix_x < (uint32_t)W) && (pix_y < (uint32_t)H);
    bool done = !inside;

    uint2 range = ranges[ty * grid_x + tx];
    int toDo = (int)(range.y - range.x);
    const int rounds = (toDo + BLOCK_SIZE - 1) / BLOCK_SIZE;

    __shared__ float2 collected_xy[BLOCK_SIZE];
    __shared__ float4 collected_conic_opacity[BLOCK_SIZE];
    __shared__ float4 collected_rgb_d[BLOCK_SIZE];

    uint32_t tid = ly * BLOCK_X + lx;
    float T = 1.0f;
    uint32_t contributor = 0;
    uint32_t last_contributor = 0;
    float C0 = 0.0f, C1 = 0.0f, C2 = 0.0f;
    float D_acc = 0.0f;

    for (int i = 0; i < rounds; ++i, toDo -= BLOCK_SIZE) {
        if (__syncthreads_count(done) == BLOCK_SIZE) break;

        int progress = i * BLOCK_SIZE + (int)tid;
        if ((int)range.x + progress < (int)range.y) {
            int coll_id = (int)point_list[range.x + progress];
            collected_xy[tid] = __ldg(&points_xy_image[coll_id]);
            collected_conic_opacity[tid] = __ldg(&conic_opacity[coll_id]);
            collected_rgb_d[tid] = make_float4(
                __ldg(&features[coll_id * 3 + 0]),
                __ldg(&features[coll_id * 3 + 1]),
                __ldg(&features[coll_id * 3 + 2]),
                __ldg(&depths[coll_id])
            );
        }
        __syncthreads();

        int batch = min(BLOCK_SIZE, toDo);
        if (!__all_sync(0xffffffff, done)) {
            for (int j = 0; !done && j < batch; ++j) {
                ++contributor;
                float2 xy = collected_xy[j];
                float2 d = make_float2(xy.x - pixf.x, xy.y - pixf.y);
                float4 con_o = collected_conic_opacity[j];
                float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
                if (power > 0.0f) continue;

                float alpha = fminf(0.99f, con_o.w * expf(power));
                if (alpha < 1.0f / 255.0f) continue;
                float test_T = T * (1.0f - alpha);
                if (test_T < 0.0001f) {
                    done = true;
                    continue;
                }

                float4 rgbd = collected_rgb_d[j];
                float w = alpha * T;
                C0 += rgbd.x * w;
                C1 += rgbd.y * w;
                C2 += rgbd.z * w;
                D_acc += rgbd.w * w;

                T = test_T;
                last_contributor = contributor;
            }
        }
    }

    if (inside) {
        final_T[pix_id] = T;
        n_contrib[pix_id] = last_contributor;
        out_color[0 * H * W + pix_id] = C0 + T * bg_color[0];
        out_color[1 * H * W + pix_id] = C1 + T * bg_color[1];
        out_color[2 * H * W + pix_id] = C2 + T * bg_color[2];
        out_depth[pix_id] = D_acc;
    }
}

// ============================================================================
// Backward Kernels (Warp-Reduced + Max-Contributor Early Start!)
// ============================================================================

template <bool HAS_DEPTH_GRAD>
__global__ void __launch_bounds__(BLOCK_SIZE, 3)
fast_render_bwd_kernel(
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ point_list,
    int W, int H, int grid_x,
    const float* __restrict__ bg_color,
    const float2* __restrict__ points_xy_image,
    const float4* __restrict__ conic_opacity,
    const float* __restrict__ colors,
    const float* __restrict__ depths,
    const float* __restrict__ final_Ts,
    const uint32_t* __restrict__ n_contrib,
    const float* __restrict__ dL_dpixels,
    const float* __restrict__ dL_ddepth_img, // nullptr if !HAS_DEPTH_GRAD
    float* __restrict__ dL_dmean2D,          // [P, 3]
    float* __restrict__ dL_dconic2D,         // [P, 4]
    float* __restrict__ dL_dopacity,         // [P]
    float* __restrict__ dL_dcolors,          // [P, 3]
    float* __restrict__ dL_ddepths           // [P] (nullptr if !HAS_DEPTH_GRAD)
) {
    uint32_t tx = blockIdx.x, ty = blockIdx.y;
    uint32_t lx = threadIdx.x, ly = threadIdx.y;
    uint32_t tid = ly * BLOCK_X + lx;
    uint32_t lane = tid & 31;
    uint32_t warp_id = tid >> 5;

    uint32_t pix_x = tx * BLOCK_X + lx;
    uint32_t pix_y = ty * BLOCK_Y + ly;
    uint32_t pix_id = W * pix_y + pix_x;
    float2 pixf = make_float2((float)pix_x, (float)pix_y);

    bool inside = (pix_x < (uint32_t)W) && (pix_y < (uint32_t)H);
    uint2 range = ranges[ty * grid_x + tx];

    uint32_t last_contributor = inside ? n_contrib[pix_id] : 0;

    // Warp-wide and block-wide max of last_contributor
    __shared__ uint32_t sm_max_c[8];
    uint32_t wmax = warp_reduce_max(last_contributor);
    uint32_t warp_max_contrib = __shfl_sync(0xffffffff, wmax, 0);
    if (lane == 0) sm_max_c[warp_id] = wmax;
    __syncthreads();
    if (warp_id == 0) {
        uint32_t bmax = (lane < 8) ? sm_max_c[lane] : 0;
        bmax = warp_reduce_max(bmax);
        if (lane == 0) sm_max_c[0] = bmax;
    }
    __syncthreads();

    uint32_t max_contrib = sm_max_c[0];
    if (max_contrib == 0 || range.x >= range.y) return;

    uint32_t eff_end = min(range.y, range.x + max_contrib);
    int toDo = (int)(eff_end - range.x);
    const int rounds = (toDo + BLOCK_SIZE - 1) / BLOCK_SIZE;

    __shared__ int collected_id[BLOCK_SIZE];
    __shared__ float2 collected_xy[BLOCK_SIZE];
    __shared__ float4 collected_conic_opacity[BLOCK_SIZE];
    __shared__ float collected_colors[3 * BLOCK_SIZE];
    __shared__ float collected_depths[HAS_DEPTH_GRAD ? BLOCK_SIZE : 1];

    const float T_final = inside ? final_Ts[pix_id] : 0.0f;
    float T = T_final;
    uint32_t contributor = (uint32_t)toDo;

    float dL_dpix0 = 0.0f, dL_dpix1 = 0.0f, dL_dpix2 = 0.0f;
    float dL_dd = 0.0f;
    if (inside) {
        dL_dpix0 = dL_dpixels[0 * H * W + pix_id];
        dL_dpix1 = dL_dpixels[1 * H * W + pix_id];
        dL_dpix2 = dL_dpixels[2 * H * W + pix_id];
        if constexpr (HAS_DEPTH_GRAD) {
            dL_dd = dL_ddepth_img[pix_id];
        }
    }

    float last_alpha = 0.0f;
    float last_c0 = 0.0f, last_c1 = 0.0f, last_c2 = 0.0f;
    float accum_r0 = 0.0f, accum_r1 = 0.0f, accum_r2 = 0.0f;
    float last_depth = 0.0f, accum_depth = 0.0f;

    const float ddelx_dx = 0.5f * W;
    const float ddely_dy = 0.5f * H;
    const float bg_dot = inside ? (bg_color[0] * dL_dpix0 + bg_color[1] * dL_dpix1 + bg_color[2] * dL_dpix2) : 0.0f;

    for (int i = 0; i < rounds; ++i, toDo -= BLOCK_SIZE) {
        __syncthreads();
        int progress = i * BLOCK_SIZE + (int)tid;
        if ((int)range.x + progress < (int)eff_end) {
            int coll_id = (int)point_list[eff_end - 1 - progress];
            collected_id[tid] = coll_id;
            collected_xy[tid] = __ldg(&points_xy_image[coll_id]);
            collected_conic_opacity[tid] = __ldg(&conic_opacity[coll_id]);
            collected_colors[tid * 3 + 0] = __ldg(&colors[coll_id * 3 + 0]);
            collected_colors[tid * 3 + 1] = __ldg(&colors[coll_id * 3 + 1]);
            collected_colors[tid * 3 + 2] = __ldg(&colors[coll_id * 3 + 2]);
            if constexpr (HAS_DEPTH_GRAD) {
                collected_depths[tid] = __ldg(&depths[coll_id]);
            }
        }
        __syncthreads();

        int batch = min(BLOCK_SIZE, toDo);
        // If entire warp has no contributors in this entire batch, skip batch completely!
        if (contributor - (uint32_t)batch >= warp_max_contrib) {
            contributor -= (uint32_t)batch;
            continue;
        }
        for (int j = 0; j < batch; ++j) {
            --contributor;
            if (contributor >= warp_max_contrib) continue;

            bool contributes = false;
            float g_m2x = 0.0f, g_m2y = 0.0f;
            float g_cx = 0.0f, g_cy = 0.0f, g_cz = 0.0f;
            float g_op = 0.0f;
            float g_c0 = 0.0f, g_c1 = 0.0f, g_c2 = 0.0f;
            float g_dep = 0.0f;

            if (inside && contributor < last_contributor) {
                float2 xy = collected_xy[j];
                float2 d = make_float2(xy.x - pixf.x, xy.y - pixf.y);
                float4 con_o = collected_conic_opacity[j];
                float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
                if (power <= 0.0f) {
                    float G = expf(power);
                    float alpha = fminf(0.99f, con_o.w * G);
                    if (alpha >= 1.0f / 255.0f) {
                        contributes = true;
                        float inv_1ma = 1.0f / (1.0f - alpha);
                        T = T * inv_1ma;
                        float dchannel_dcolor = alpha * T;

                        float c0 = collected_colors[j * 3 + 0];
                        float c1 = collected_colors[j * 3 + 1];
                        float c2 = collected_colors[j * 3 + 2];

                        accum_r0 = last_alpha * last_c0 + (1.0f - last_alpha) * accum_r0;
                        accum_r1 = last_alpha * last_c1 + (1.0f - last_alpha) * accum_r1;
                        accum_r2 = last_alpha * last_c2 + (1.0f - last_alpha) * accum_r2;
                        last_c0 = c0; last_c1 = c1; last_c2 = c2;

                        float dL_dalpha = (c0 - accum_r0) * dL_dpix0
                                        + (c1 - accum_r1) * dL_dpix1
                                        + (c2 - accum_r2) * dL_dpix2;

                        g_c0 = dchannel_dcolor * dL_dpix0;
                        g_c1 = dchannel_dcolor * dL_dpix1;
                        g_c2 = dchannel_dcolor * dL_dpix2;

                        if constexpr (HAS_DEPTH_GRAD) {
                            float dep = collected_depths[j];
                            accum_depth = last_alpha * last_depth + (1.0f - last_alpha) * accum_depth;
                            last_depth = dep;
                            dL_dalpha += (dep - accum_depth) * dL_dd;
                            g_dep = dchannel_dcolor * dL_dd;
                        }

                        dL_dalpha *= T;
                        last_alpha = alpha;

                        dL_dalpha += (-T_final * inv_1ma) * bg_dot;

                        float dL_dG = con_o.w * dL_dalpha;
                        float gdx = G * d.x;
                        float gdy = G * d.y;
                        float dG_ddelx = -gdx * con_o.x - gdy * con_o.y;
                        float dG_ddely = -gdy * con_o.z - gdx * con_o.y;

                        g_m2x = dL_dG * dG_ddelx * ddelx_dx;
                        g_m2y = dL_dG * dG_ddely * ddely_dy;
                        g_cx = -0.5f * gdx * d.x * dL_dG;
                        g_cy = -0.5f * gdx * d.y * dL_dG;
                        g_cz = -0.5f * gdy * d.y * dL_dG;
                        g_op = G * dL_dalpha;
                    }
                }
            }

            unsigned int mask = __ballot_sync(0xffffffff, contributes);
            if (mask == 0) continue;

            g_m2x = warp_reduce_sum(g_m2x);
            g_m2y = warp_reduce_sum(g_m2y);
            g_cx  = warp_reduce_sum(g_cx);
            g_cy  = warp_reduce_sum(g_cy);
            g_cz  = warp_reduce_sum(g_cz);
            g_op  = warp_reduce_sum(g_op);
            g_c0  = warp_reduce_sum(g_c0);
            g_c1  = warp_reduce_sum(g_c1);
            g_c2  = warp_reduce_sum(g_c2);
            if constexpr (HAS_DEPTH_GRAD) g_dep = warp_reduce_sum(g_dep);

            if (lane == 0) {
                int gid = collected_id[j];
                atomicAdd(&dL_dmean2D[gid * 3 + 0], g_m2x);
                atomicAdd(&dL_dmean2D[gid * 3 + 1], g_m2y);
                atomicAdd(&dL_dconic2D[gid * 4 + 0], g_cx);
                atomicAdd(&dL_dconic2D[gid * 4 + 1], g_cy);
                atomicAdd(&dL_dconic2D[gid * 4 + 3], g_cz);
                atomicAdd(&dL_dopacity[gid], g_op);
                atomicAdd(&dL_dcolors[gid * 3 + 0], g_c0);
                atomicAdd(&dL_dcolors[gid * 3 + 1], g_c1);
                atomicAdd(&dL_dcolors[gid * 3 + 2], g_c2);
                if constexpr (HAS_DEPTH_GRAD) atomicAdd(&dL_ddepths[gid], g_dep);
            }
        }
    }
}

__global__ void fast_compute_cov2d_bwd_kernel(
    int P,
    const float* __restrict__ means,
    const int* __restrict__ radii,
    const float* __restrict__ cov3Ds,
    float focal_x, float focal_y,
    float tan_fovx, float tan_fovy,
    const float* __restrict__ viewmatrix,
    const float* __restrict__ projmatrix,
    const float* __restrict__ dL_dconics, // [P, 4]
    const float* __restrict__ dL_dmean2D, // [P, 3]
    const float* __restrict__ dL_ddepths, // [P] or nullptr
    float* __restrict__ dL_dmeans,        // [P, 3]
    float* __restrict__ dL_dcov3D         // [P, 6]
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P || radii[idx] <= 0) return;

    float3 m = make_float3(means[3 * idx], means[3 * idx + 1], means[3 * idx + 2]);
    const float* cov3D = cov3Ds + 6 * idx;

    float3 t = transformPoint4x3(m, viewmatrix);
    float limx = 1.3f * tan_fovx;
    float limy = 1.3f * tan_fovy;
    float txtz = t.x / t.z;
    float tytz = t.y / t.z;
    t.x = fminf(limx, fmaxf(-limx, txtz)) * t.z;
    t.y = fminf(limy, fmaxf(-limy, tytz)) * t.z;

    float x_grad_mul = (txtz < -limx || txtz > limx) ? 0.0f : 1.0f;
    float y_grad_mul = (tytz < -limy || tytz > limy) ? 0.0f : 1.0f;

    float inv_tz = 1.0f / t.z;
    float inv_tz2 = inv_tz * inv_tz;
    float J00 = focal_x * inv_tz;
    float J02 = -(focal_x * t.x) * inv_tz2;
    float J11 = focal_y * inv_tz;
    float J12 = -(focal_y * t.y) * inv_tz2;

    float W00 = viewmatrix[0], W01 = viewmatrix[4], W02 = viewmatrix[8];
    float W10 = viewmatrix[1], W11 = viewmatrix[5], W12 = viewmatrix[9];
    float W20 = viewmatrix[2], W21 = viewmatrix[6], W22 = viewmatrix[10];

    float T00 = J00 * W00 + J02 * W20;
    float T01 = J00 * W01 + J02 * W21;
    float T02 = J00 * W02 + J02 * W22;

    float T10 = J11 * W10 + J12 * W20;
    float T11 = J11 * W11 + J12 * W21;
    float T12 = J11 * W12 + J12 * W22;

    float c0 = cov3D[0], c1 = cov3D[1], c2 = cov3D[2], c3 = cov3D[3], c4 = cov3D[4], c5 = cov3D[5];

    float TV00 = T00 * c0 + T01 * c1 + T02 * c2;
    float TV01 = T00 * c1 + T01 * c3 + T02 * c4;
    float TV02 = T00 * c2 + T01 * c4 + T02 * c5;

    float TV10 = T10 * c0 + T11 * c1 + T12 * c2;
    float TV11 = T10 * c1 + T11 * c3 + T12 * c4;
    float TV12 = T10 * c2 + T11 * c4 + T12 * c5;

    float a = TV00 * T00 + TV01 * T01 + TV02 * T02 + 0.3f;
    float b = TV00 * T10 + TV01 * T11 + TV02 * T12;
    float c = TV10 * T10 + TV11 * T11 + TV12 * T12 + 0.3f;

    float denom = a * c - b * b;
    float dL_da = 0.0f, dL_db = 0.0f, dL_dc = 0.0f;
    float denom2inv = 1.0f / (denom * denom + 0.0000001f);

    if (denom2inv != 0.0f) {
        float g_cx = dL_dconics[4 * idx + 0];
        float g_cy = dL_dconics[4 * idx + 1];
        float g_cz = dL_dconics[4 * idx + 3];

        dL_da = denom2inv * (-c * c * g_cx + 2.0f * b * c * g_cy + (denom - a * c) * g_cz);
        dL_dc = denom2inv * (-a * a * g_cz + 2.0f * a * b * g_cy + (denom - a * c) * g_cx);
        dL_db = denom2inv * 2.0f * (b * c * g_cx - (denom + 2.0f * b * b) * g_cy + a * b * g_cz);

        dL_dcov3D[6 * idx + 0] = T00 * T00 * dL_da + T00 * T10 * dL_db + T10 * T10 * dL_dc;
        dL_dcov3D[6 * idx + 3] = T01 * T01 * dL_da + T01 * T11 * dL_db + T11 * T11 * dL_dc;
        dL_dcov3D[6 * idx + 5] = T02 * T02 * dL_da + T02 * T12 * dL_db + T12 * T12 * dL_dc;
        dL_dcov3D[6 * idx + 1] = 2.0f * T00 * T01 * dL_da + (T00 * T11 + T01 * T10) * dL_db + 2.0f * T10 * T11 * dL_dc;
        dL_dcov3D[6 * idx + 2] = 2.0f * T00 * T02 * dL_da + (T00 * T12 + T02 * T10) * dL_db + 2.0f * T10 * T12 * dL_dc;
        dL_dcov3D[6 * idx + 4] = 2.0f * T01 * T02 * dL_da + (T01 * T12 + T02 * T11) * dL_db + 2.0f * T11 * T12 * dL_dc;
    }

    // dL/dT
    float dL_dT00 = 2.0f * TV00 * dL_da + TV10 * dL_db;
    float dL_dT01 = 2.0f * TV01 * dL_da + TV11 * dL_db;
    float dL_dT02 = 2.0f * TV02 * dL_da + TV12 * dL_db;
    float dL_dT10 = 2.0f * TV10 * dL_dc + TV00 * dL_db;
    float dL_dT11 = 2.0f * TV11 * dL_dc + TV01 * dL_db;
    float dL_dT12 = 2.0f * TV12 * dL_dc + TV02 * dL_db;

    // dL/dJ = dL/dT * W_view^T
    float dL_dJ00 = dL_dT00 * W00 + dL_dT01 * W01 + dL_dT02 * W02;
    float dL_dJ02 = dL_dT00 * W20 + dL_dT01 * W21 + dL_dT02 * W22;
    float dL_dJ11 = dL_dT10 * W10 + dL_dT11 * W11 + dL_dT12 * W12;
    float dL_dJ12 = dL_dT10 * W20 + dL_dT11 * W21 + dL_dT12 * W22;

    float tz = inv_tz;
    float tz2 = tz * tz;
    float tz3 = tz2 * tz;
    float dL_dtx = x_grad_mul * (-focal_x * tz2 * dL_dJ02);
    float dL_dty = y_grad_mul * (-focal_y * tz2 * dL_dJ12);
    float dL_dtz = -focal_x * tz2 * dL_dJ00 - focal_y * tz2 * dL_dJ11
                 + (2.0f * focal_x * t.x) * tz3 * dL_dJ02
                 + (2.0f * focal_y * t.y) * tz3 * dL_dJ12;

    if (dL_ddepths != nullptr) {
        dL_dtz += dL_ddepths[idx];
    }

    float3 dL_dm = transformVec4x3Transpose(make_float3(dL_dtx, dL_dty, dL_dtz), viewmatrix);

    // Add dL/dmean2D -> dL/dmean3D via projmatrix
    float4 p_hom = transformPoint4x4(m, projmatrix);
    float mul1 = p_hom.x, mul2 = p_hom.y;
    float m_w = 1.0f / (p_hom.w + 0.0000001f);
    float gm2x = dL_dmean2D[3 * idx + 0];
    float gm2y = dL_dmean2D[3 * idx + 1];

    dL_dm.x += (projmatrix[0] * m_w - projmatrix[3] * mul1 * m_w * m_w) * gm2x
             + (projmatrix[1] * m_w - projmatrix[3] * mul2 * m_w * m_w) * gm2y;
    dL_dm.y += (projmatrix[4] * m_w - projmatrix[7] * mul1 * m_w * m_w) * gm2x
             + (projmatrix[5] * m_w - projmatrix[7] * mul2 * m_w * m_w) * gm2y;
    dL_dm.z += (projmatrix[8] * m_w - projmatrix[11] * mul1 * m_w * m_w) * gm2x
             + (projmatrix[9] * m_w - projmatrix[11] * mul2 * m_w * m_w) * gm2y;

    dL_dmeans[3 * idx + 0] = dL_dm.x;
    dL_dmeans[3 * idx + 1] = dL_dm.y;
    dL_dmeans[3 * idx + 2] = dL_dm.z;
}

__global__ void fast_preprocess_bwd_kernel(
    int P, int D, int M,
    const float* __restrict__ means,
    const int* __restrict__ radii,
    const float* __restrict__ shs,
    const float* __restrict__ sh_rest,
    int M_rest,
    const uint8_t* __restrict__ clamped,
    const float* __restrict__ scales,
    const float* __restrict__ rotations,
    float scale_modifier,
    const float* __restrict__ cam_pos_ptr,
    const float* __restrict__ dL_dcov3D,
    const float* __restrict__ dL_dcolor,
    float* __restrict__ dL_dmeans,
    float* __restrict__ dL_dsh,
    float* __restrict__ dL_dsh_rest,
    float* __restrict__ dL_dscale,
    float* __restrict__ dL_drot
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P || radii[idx] <= 0) return;

    // 1. SH backward
    if (shs != nullptr && dL_dsh != nullptr) {
        float3 pos = make_float3(means[3 * idx], means[3 * idx + 1], means[3 * idx + 2]);
        float3 campos = make_float3(cam_pos_ptr[0], cam_pos_ptr[1], cam_pos_ptr[2]);
        float3 dir_orig = make_float3(pos.x - campos.x, pos.y - campos.y, pos.z - campos.z);
        float len2 = dir_orig.x * dir_orig.x + dir_orig.y * dir_orig.y + dir_orig.z * dir_orig.z;
        float inv_len = rsqrtf(len2);
        float x = dir_orig.x * inv_len, y = dir_orig.y * inv_len, z = dir_orig.z * inv_len;

        float gr = clamped[3 * idx + 0] ? 0.0f : dL_dcolor[3 * idx + 0];
        float gg = clamped[3 * idx + 1] ? 0.0f : dL_dcolor[3 * idx + 1];
        float gb = clamped[3 * idx + 2] ? 0.0f : dL_dcolor[3 * idx + 2];

        const bool split_sh = (sh_rest != nullptr);
        const float* sh_r = split_sh ? (sh_rest + (size_t)idx * M_rest * 3) : (shs + (size_t)idx * M * 3 + 3);
        float* gsh_dc = split_sh ? (dL_dsh + (size_t)idx * 3) : (dL_dsh + (size_t)idx * M * 3);
        float* gsh_r  = split_sh ? (dL_dsh_rest + (size_t)idx * M_rest * 3) : (gsh_dc + 3);

        gsh_dc[0] = SH_C0 * gr; gsh_dc[1] = SH_C0 * gg; gsh_dc[2] = SH_C0 * gb;

        float dx_r = 0.0f, dx_g = 0.0f, dx_b = 0.0f;
        float dy_r = 0.0f, dy_g = 0.0f, dy_b = 0.0f;
        float dz_r = 0.0f, dz_g = 0.0f, dz_b = 0.0f;

        if (D > 0) {
            float c1y = -SH_C1 * y, c1z = SH_C1 * z, c1x = -SH_C1 * x;
            gsh_r[0] = c1y * gr; gsh_r[1] = c1y * gg; gsh_r[2] = c1y * gb;
            gsh_r[3] = c1z * gr; gsh_r[4] = c1z * gg; gsh_r[5] = c1z * gb;
            gsh_r[6] = c1x * gr; gsh_r[7] = c1x * gg; gsh_r[8] = c1x * gb;

            dx_r = -SH_C1 * sh_r[6]; dx_g = -SH_C1 * sh_r[7]; dx_b = -SH_C1 * sh_r[8];
            dy_r = -SH_C1 * sh_r[0]; dy_g = -SH_C1 * sh_r[1]; dy_b = -SH_C1 * sh_r[2];
            dz_r =  SH_C1 * sh_r[3]; dz_g =  SH_C1 * sh_r[4]; dz_b =  SH_C1 * sh_r[5];

            if (D > 1) {
                float xx = x * x, yy = y * y, zz = z * z;
                float xy = x * y, yz = y * z, xz = x * z;
                float k0 = SH_C2[0] * xy;
                float k1 = SH_C2[1] * yz;
                float k2 = SH_C2[2] * (2.0f * zz - xx - yy);
                float k3 = SH_C2[3] * xz;
                float k4 = SH_C2[4] * (xx - yy);

                gsh_r[9]  = k0*gr; gsh_r[10] = k0*gg; gsh_r[11] = k0*gb;
                gsh_r[12] = k1*gr; gsh_r[13] = k1*gg; gsh_r[14] = k1*gb;
                gsh_r[15] = k2*gr; gsh_r[16] = k2*gg; gsh_r[17] = k2*gb;
                gsh_r[18] = k3*gr; gsh_r[19] = k3*gg; gsh_r[20] = k3*gb;
                gsh_r[21] = k4*gr; gsh_r[22] = k4*gg; gsh_r[23] = k4*gb;

                dx_r += SH_C2[0]*y*sh_r[9]  - 2.0f*SH_C2[2]*x*sh_r[15] + SH_C2[3]*z*sh_r[18] + 2.0f*SH_C2[4]*x*sh_r[21];
                dx_g += SH_C2[0]*y*sh_r[10] - 2.0f*SH_C2[2]*x*sh_r[16] + SH_C2[3]*z*sh_r[19] + 2.0f*SH_C2[4]*x*sh_r[22];
                dx_b += SH_C2[0]*y*sh_r[11] - 2.0f*SH_C2[2]*x*sh_r[17] + SH_C2[3]*z*sh_r[20] + 2.0f*SH_C2[4]*x*sh_r[23];

                dy_r += SH_C2[0]*x*sh_r[9]  + SH_C2[1]*z*sh_r[12] - 2.0f*SH_C2[2]*y*sh_r[15] - 2.0f*SH_C2[4]*y*sh_r[21];
                dy_g += SH_C2[0]*x*sh_r[10] + SH_C2[1]*z*sh_r[13] - 2.0f*SH_C2[2]*y*sh_r[16] - 2.0f*SH_C2[4]*y*sh_r[22];
                dy_b += SH_C2[0]*x*sh_r[11] + SH_C2[1]*z*sh_r[14] - 2.0f*SH_C2[2]*y*sh_r[17] - 2.0f*SH_C2[4]*y*sh_r[23];

                dz_r += SH_C2[1]*y*sh_r[12] + 4.0f*SH_C2[2]*z*sh_r[15] + SH_C2[3]*x*sh_r[18];
                dz_g += SH_C2[1]*y*sh_r[13] + 4.0f*SH_C2[2]*z*sh_r[16] + SH_C2[3]*x*sh_r[19];
                dz_b += SH_C2[1]*y*sh_r[14] + 4.0f*SH_C2[2]*z*sh_r[17] + SH_C2[3]*x*sh_r[20];

                if (D > 2) {
                    float m0 = SH_C3[0] * y * (3.0f * xx - yy);
                    float m1 = SH_C3[1] * xy * z;
                    float m2 = SH_C3[2] * y * (4.0f * zz - xx - yy);
                    float m3 = SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy);
                    float m4 = SH_C3[4] * x * (4.0f * zz - xx - yy);
                    float m5 = SH_C3[5] * z * (xx - yy);
                    float m6 = SH_C3[6] * x * (xx - 3.0f * yy);

                    gsh_r[24] = m0*gr; gsh_r[25] = m0*gg; gsh_r[26] = m0*gb;
                    gsh_r[27] = m1*gr; gsh_r[28] = m1*gg; gsh_r[29] = m1*gb;
                    gsh_r[30] = m2*gr; gsh_r[31] = m2*gg; gsh_r[32] = m2*gb;
                    gsh_r[33] = m3*gr; gsh_r[34] = m3*gg; gsh_r[35] = m3*gb;
                    gsh_r[36] = m4*gr; gsh_r[37] = m4*gg; gsh_r[38] = m4*gb;
                    gsh_r[39] = m5*gr; gsh_r[40] = m5*gg; gsh_r[41] = m5*gb;
                    gsh_r[42] = m6*gr; gsh_r[43] = m6*gg; gsh_r[44] = m6*gb;

                    float d0x = SH_C3[0] * 6.0f * xy;
                    float d1x = SH_C3[1] * yz;
                    float d2x = -SH_C3[2] * 2.0f * xy;
                    float d3x = -SH_C3[3] * 6.0f * xz;
                    float d4x = SH_C3[4] * (4.0f * zz - 3.0f * xx - yy);
                    float d5x = SH_C3[5] * 2.0f * xz;
                    float d6x = SH_C3[6] * (3.0f * xx - 3.0f * yy);

                    dx_r += d0x*sh_r[24] + d1x*sh_r[27] + d2x*sh_r[30] + d3x*sh_r[33] + d4x*sh_r[36] + d5x*sh_r[39] + d6x*sh_r[42];
                    dx_g += d0x*sh_r[25] + d1x*sh_r[28] + d2x*sh_r[31] + d3x*sh_r[34] + d4x*sh_r[37] + d5x*sh_r[40] + d6x*sh_r[43];
                    dx_b += d0x*sh_r[26] + d1x*sh_r[29] + d2x*sh_r[32] + d3x*sh_r[35] + d4x*sh_r[38] + d5x*sh_r[41] + d6x*sh_r[44];

                    float d0y = SH_C3[0] * (3.0f * xx - 3.0f * yy);
                    float d1y = SH_C3[1] * xz;
                    float d2y = SH_C3[2] * (4.0f * zz - xx - 3.0f * yy);
                    float d3y = -SH_C3[3] * 6.0f * yz;
                    float d4y = -SH_C3[4] * 2.0f * xy;
                    float d5y = -SH_C3[5] * 2.0f * yz;
                    float d6y = -SH_C3[6] * 6.0f * xy;

                    dy_r += d0y*sh_r[24] + d1y*sh_r[27] + d2y*sh_r[30] + d3y*sh_r[33] + d4y*sh_r[36] + d5y*sh_r[39] + d6y*sh_r[42];
                    dy_g += d0y*sh_r[25] + d1y*sh_r[28] + d2y*sh_r[31] + d3y*sh_r[34] + d4y*sh_r[37] + d5y*sh_r[40] + d6y*sh_r[43];
                    dy_b += d0y*sh_r[26] + d1y*sh_r[29] + d2y*sh_r[32] + d3y*sh_r[35] + d4y*sh_r[38] + d5y*sh_r[41] + d6y*sh_r[44];

                    float d1z = SH_C3[1] * xy;
                    float d2z = SH_C3[2] * 8.0f * yz;
                    float d3z = SH_C3[3] * (6.0f * zz - 3.0f * xx - 3.0f * yy);
                    float d4z = SH_C3[4] * 8.0f * xz;
                    float d5z = SH_C3[5] * (xx - yy);

                    dz_r += d1z*sh_r[27] + d2z*sh_r[30] + d3z*sh_r[33] + d4z*sh_r[36] + d5z*sh_r[39];
                    dz_g += d1z*sh_r[28] + d2z*sh_r[31] + d3z*sh_r[34] + d4z*sh_r[37] + d5z*sh_r[40];
                    dz_b += d1z*sh_r[29] + d2z*sh_r[32] + d3z*sh_r[35] + d4z*sh_r[38] + d5z*sh_r[41];
                }
            }
            float dL_ddir_x = dx_r * gr + dx_g * gg + dx_b * gb;
            float dL_ddir_y = dy_r * gr + dy_g * gg + dy_b * gb;
            float dL_ddir_z = dz_r * gr + dz_g * gg + dz_b * gb;

            // d(dir)/d(dir_orig) = (I - dir * dir^T) / len
            float dot = dL_ddir_x * x + dL_ddir_y * y + dL_ddir_z * z;
            dL_dmeans[3 * idx + 0] += (dL_ddir_x - dot * x) * inv_len;
            dL_dmeans[3 * idx + 1] += (dL_ddir_y - dot * y) * inv_len;
            dL_dmeans[3 * idx + 2] += (dL_ddir_z - dot * z) * inv_len;
        }
    }

    // 2. Cov3D -> scale & rotation backward
    if (scales != nullptr && rotations != nullptr) {
        float r = rotations[4 * idx + 0], x = rotations[4 * idx + 1], y = rotations[4 * idx + 2], z = rotations[4 * idx + 3];
        float sx = scale_modifier * scales[3 * idx + 0];
        float sy = scale_modifier * scales[3 * idx + 1];
        float sz = scale_modifier * scales[3 * idx + 2];

        float R00 = 1.0f - 2.0f * (y * y + z * z), R01 = 2.0f * (x * y - r * z),         R02 = 2.0f * (x * z + r * y);
        float R10 = 2.0f * (x * y + r * z),         R11 = 1.0f - 2.0f * (x * x + z * z), R12 = 2.0f * (y * z - r * x);
        float R20 = 2.0f * (x * z - r * y),         R21 = 2.0f * (y * z + r * x),         R22 = 1.0f - 2.0f * (x * x + y * y);

        float M00 = R00 * sx, M01 = R01 * sy, M02 = R02 * sz;
        float M10 = R10 * sx, M11 = R11 * sy, M12 = R12 * sz;
        float M20 = R20 * sx, M21 = R21 * sy, M22 = R22 * sz;

        // dL/dSigma (symmetric 3x3; off-diagonals halved because dL_dcov3D holds dL/d(cov[k]) where cov is upper tri)
        float g00 = dL_dcov3D[6 * idx + 0];
        float g01 = 0.5f * dL_dcov3D[6 * idx + 1];
        float g02 = 0.5f * dL_dcov3D[6 * idx + 2];
        float g11 = dL_dcov3D[6 * idx + 3];
        float g12 = 0.5f * dL_dcov3D[6 * idx + 4];
        float g22 = dL_dcov3D[6 * idx + 5];

        // Sigma = M * M^T => dL/dM = 2 * G_sym * M
        float dM00 = 2.0f * (g00 * M00 + g01 * M10 + g02 * M20);
        float dM01 = 2.0f * (g00 * M01 + g01 * M11 + g02 * M21);
        float dM02 = 2.0f * (g00 * M02 + g01 * M12 + g02 * M22);

        float dM10 = 2.0f * (g01 * M00 + g11 * M10 + g12 * M20);
        float dM11 = 2.0f * (g01 * M01 + g11 * M11 + g12 * M21);
        float dM12 = 2.0f * (g01 * M02 + g11 * M12 + g12 * M22);

        float dM20 = 2.0f * (g02 * M00 + g12 * M10 + g22 * M20);
        float dM21 = 2.0f * (g02 * M01 + g12 * M11 + g22 * M21);
        float dM22 = 2.0f * (g02 * M02 + g12 * M12 + g22 * M22);

        // dL/dscale_j = scale_modifier * sum_i dM[i, j] * R[i, j]
        dL_dscale[3 * idx + 0] = scale_modifier * (dM00 * R00 + dM10 * R10 + dM20 * R20);
        dL_dscale[3 * idx + 1] = scale_modifier * (dM01 * R01 + dM11 * R11 + dM21 * R21);
        dL_dscale[3 * idx + 2] = scale_modifier * (dM02 * R02 + dM12 * R12 + dM22 * R22);

        // dL/dR[i, j] = dM[i, j] * s_j
        float dR00 = dM00 * sx, dR01 = dM01 * sy, dR02 = dM02 * sz;
        float dR10 = dM10 * sx, dR11 = dM11 * sy, dR12 = dM12 * sz;
        float dR20 = dM20 * sx, dR21 = dM21 * sy, dR22 = dM22 * sz;

        dL_drot[4 * idx + 0] = 2.0f * z * (dR10 - dR01) + 2.0f * y * (dR02 - dR20) + 2.0f * x * (dR21 - dR12);
        dL_drot[4 * idx + 1] = 2.0f * y * (dR10 + dR01) + 2.0f * z * (dR20 + dR02) + 2.0f * r * (dR21 - dR12) - 4.0f * x * (dR11 + dR22);
        dL_drot[4 * idx + 2] = 2.0f * x * (dR10 + dR01) + 2.0f * r * (dR02 - dR20) + 2.0f * z * (dR21 + dR12) - 4.0f * y * (dR00 + dR22);
        dL_drot[4 * idx + 3] = 2.0f * r * (dR10 - dR01) + 2.0f * x * (dR20 + dR02) + 2.0f * y * (dR21 + dR12) - 4.0f * z * (dR00 + dR11);
    }
}

static uint32_t get_higher_msb(uint32_t n) {
    uint32_t msb = 0;
    while (n > 0) { n >>= 1; ++msb; }
    return msb;
}

// ============================================================================
// C++ Entry Points
// ============================================================================

std::vector<torch::Tensor> fast_rasterize_forward(
    const torch::Tensor& bg,
    const torch::Tensor& means3D,
    const torch::Tensor& colors_precomp,
    const torch::Tensor& opacities,
    const torch::Tensor& scales,
    const torch::Tensor& rotations,
    float scale_modifier,
    const torch::Tensor& cov3D_precomp,
    const torch::Tensor& viewmatrix,
    const torch::Tensor& projmatrix,
    float tan_fovx,
    float tan_fovy,
    int image_height,
    int image_width,
    const torch::Tensor& sh,
    int degree,
    const torch::Tensor& campos
) {
    const int P = (int)means3D.size(0);
    const int H = image_height;
    const int W = image_width;
    const int M = (sh.numel() > 0) ? (int)sh.size(1) : 0;
    const int grid_x = (W + BLOCK_X - 1) / BLOCK_X;
    const int grid_y = (H + BLOCK_Y - 1) / BLOCK_Y;
    const float focal_y = H / (2.0f * tan_fovy);
    const float focal_x = W / (2.0f * tan_fovx);

    auto fopts = means3D.options();
    auto iopts = means3D.options().dtype(torch::kInt32);
    auto u32opts = means3D.options().dtype(torch::kUInt32);
    auto u8opts = means3D.options().dtype(torch::kUInt8);

    auto out_color = torch::empty({3, H, W}, fopts);
    auto out_depth = torch::empty({1, H, W}, fopts);
    auto radii = torch::zeros({P}, iopts);
    auto points_xy_image = torch::empty({P, 2}, fopts);
    auto depths = torch::empty({P}, fopts);
    auto cov3Ds = (cov3D_precomp.numel() > 0) ? cov3D_precomp : torch::empty({P, 6}, fopts);
    auto rgb = (colors_precomp.numel() > 0) ? colors_precomp : torch::empty({P, 3}, fopts);
    auto clamped = torch::empty({P * 3}, u8opts);
    auto conic_opacity = torch::empty({P, 4}, fopts);
    auto tiles_touched = torch::empty({P}, u32opts);
    auto tight_rects = torch::empty({P, 4}, iopts);

    auto final_T = torch::empty({H, W}, fopts);
    auto n_contrib = torch::empty({H, W}, u32opts);
    auto ranges = torch::zeros({grid_y * grid_x, 2}, u32opts);

    if (P == 0) {
        out_color.copy_(bg.view({3, 1, 1}).expand({3, H, W}));
        out_depth.zero_();
        auto empty_u32 = torch::empty({0}, u32opts);
        return {out_color, radii, out_depth, points_xy_image, depths, cov3Ds, rgb, clamped, conic_opacity, final_T, n_contrib, ranges, empty_u32};
    }

    int pre_blocks = (P + 255) / 256;
    fast_preprocess_fwd_kernel<<<pre_blocks, 256>>>(
        P, degree, M,
        means3D.data_ptr<float>(),
        (scales.numel() > 0) ? scales.data_ptr<float>() : nullptr,
        scale_modifier,
        (rotations.numel() > 0) ? rotations.data_ptr<float>() : nullptr,
        opacities.data_ptr<float>(),
        (sh.numel() > 0) ? sh.data_ptr<float>() : nullptr,
        nullptr, 0,
        (colors_precomp.numel() > 0) ? colors_precomp.data_ptr<float>() : nullptr,
        (cov3D_precomp.numel() > 0) ? cov3D_precomp.data_ptr<float>() : nullptr,
        viewmatrix.data_ptr<float>(),
        projmatrix.data_ptr<float>(),
        campos.data_ptr<float>(),
        W, H, tan_fovx, tan_fovy, focal_x, focal_y,
        grid_x, grid_y,
        radii.data_ptr<int>(),
        reinterpret_cast<float2*>(points_xy_image.data_ptr<float>()),
        depths.data_ptr<float>(),
        cov3Ds.data_ptr<float>(),
        rgb.data_ptr<float>(),
        clamped.data_ptr<uint8_t>(),
        reinterpret_cast<float4*>(conic_opacity.data_ptr<float>()),
        tiles_touched.data_ptr<uint32_t>(),
        reinterpret_cast<int4*>(tight_rects.data_ptr<int>())
    );

    // Inclusive sum on tiles_touched
    auto offsets = torch::empty({P}, u32opts);
    size_t scan_temp_bytes = 0;
    cub::DeviceScan::InclusiveSum(nullptr, scan_temp_bytes, tiles_touched.data_ptr<uint32_t>(), offsets.data_ptr<uint32_t>(), P);
    auto scan_temp = torch::empty({(int64_t)scan_temp_bytes}, u8opts);
    cub::DeviceScan::InclusiveSum(scan_temp.data_ptr(), scan_temp_bytes, tiles_touched.data_ptr<uint32_t>(), offsets.data_ptr<uint32_t>(), P);

    uint32_t num_rendered = 0;
    cudaMemcpy(&num_rendered, offsets.data_ptr<uint32_t>() + (P - 1), sizeof(uint32_t), cudaMemcpyDeviceToHost);

    if (num_rendered == 0) {
        out_color.copy_(bg.view({3, 1, 1}).expand({3, H, W}));
        out_depth.zero_();
        final_T.fill_(1.0f);
        n_contrib.zero_();
        auto empty_u32 = torch::empty({0}, u32opts);
        return {out_color, radii, out_depth, points_xy_image, depths, cov3Ds, rgb, clamped, conic_opacity, final_T, n_contrib, ranges, empty_u32};
    }

    auto u64opts = means3D.options().dtype(torch::kUInt64);
    auto keys_unsorted = torch::empty({(int64_t)num_rendered}, u64opts);
    auto keys_sorted   = torch::empty({(int64_t)num_rendered}, u64opts);
    auto vals_unsorted = torch::empty({(int64_t)num_rendered}, u32opts);
    auto vals_sorted   = torch::empty({(int64_t)num_rendered}, u32opts);

    fast_duplicate_with_keys_kernel<<<pre_blocks, 256>>>(
        P,
        reinterpret_cast<const float2*>(points_xy_image.data_ptr<float>()),
        depths.data_ptr<float>(),
        reinterpret_cast<const float4*>(conic_opacity.data_ptr<float>()),
        reinterpret_cast<const int4*>(tight_rects.data_ptr<int>()),
        offsets.data_ptr<uint32_t>(),
        grid_x,
        keys_unsorted.data_ptr<uint64_t>(),
        vals_unsorted.data_ptr<uint32_t>()
    );

    int bit = (int)get_higher_msb((uint32_t)(grid_x * grid_y));
    size_t sort_temp_bytes = 0;
    cub::DeviceRadixSort::SortPairs(
        nullptr, sort_temp_bytes,
        keys_unsorted.data_ptr<uint64_t>(), keys_sorted.data_ptr<uint64_t>(),
        vals_unsorted.data_ptr<uint32_t>(), vals_sorted.data_ptr<uint32_t>(),
        (int)num_rendered, 0, 32 + bit
    );
    auto sort_temp = torch::empty({(int64_t)sort_temp_bytes}, u8opts);
    cub::DeviceRadixSort::SortPairs(
        sort_temp.data_ptr(), sort_temp_bytes,
        keys_unsorted.data_ptr<uint64_t>(), keys_sorted.data_ptr<uint64_t>(),
        vals_unsorted.data_ptr<uint32_t>(), vals_sorted.data_ptr<uint32_t>(),
        (int)num_rendered, 0, 32 + bit
    );

    fast_identify_tile_ranges_kernel<<<(num_rendered + 255) / 256, 256>>>(
        (int)num_rendered,
        keys_sorted.data_ptr<uint64_t>(),
        reinterpret_cast<uint2*>(ranges.data_ptr<uint32_t>())
    );

    dim3 tile_grid(grid_x, grid_y, 1);
    dim3 block(BLOCK_X, BLOCK_Y, 1);
    fast_render_fwd_kernel<<<tile_grid, block>>>(
        reinterpret_cast<const uint2*>(ranges.data_ptr<uint32_t>()),
        vals_sorted.data_ptr<uint32_t>(),
        W, H, grid_x,
        reinterpret_cast<const float2*>(points_xy_image.data_ptr<float>()),
        rgb.data_ptr<float>(),
        reinterpret_cast<const float4*>(conic_opacity.data_ptr<float>()),
        depths.data_ptr<float>(),
        bg.data_ptr<float>(),
        final_T.data_ptr<float>(),
        n_contrib.data_ptr<uint32_t>(),
        out_color.data_ptr<float>(),
        out_depth.data_ptr<float>()
    );

    return {out_color, radii, out_depth, points_xy_image, depths, cov3Ds, rgb, clamped, conic_opacity, final_T, n_contrib, ranges, vals_sorted};
}

std::vector<torch::Tensor> fast_rasterize_backward(
    const torch::Tensor& bg,
    const torch::Tensor& means3D,
    const torch::Tensor& radii,
    const torch::Tensor& colors_precomp,
    const torch::Tensor& scales,
    const torch::Tensor& rotations,
    float scale_modifier,
    const torch::Tensor& cov3D_precomp,
    const torch::Tensor& viewmatrix,
    const torch::Tensor& projmatrix,
    float tan_fovx,
    float tan_fovy,
    const torch::Tensor& dL_dout_color,
    const torch::Tensor& dL_dout_depth, // empty tensor if unused!
    const torch::Tensor& sh,
    int degree,
    const torch::Tensor& campos,
    const torch::Tensor& points_xy_image,
    const torch::Tensor& depths,
    const torch::Tensor& cov3Ds,
    const torch::Tensor& rgb,
    const torch::Tensor& clamped,
    const torch::Tensor& conic_opacity,
    const torch::Tensor& final_T,
    const torch::Tensor& n_contrib,
    const torch::Tensor& ranges,
    const torch::Tensor& point_list
) {
    const int P = (int)means3D.size(0);
    const int H = (int)dL_dout_color.size(1);
    const int W = (int)dL_dout_color.size(2);
    const int M = (sh.numel() > 0) ? (int)sh.size(1) : 0;
    const int grid_x = (W + BLOCK_X - 1) / BLOCK_X;
    const int grid_y = (H + BLOCK_Y - 1) / BLOCK_Y;
    const float focal_y = H / (2.0f * tan_fovy);
    const float focal_x = W / (2.0f * tan_fovx);

    auto fopts = means3D.options();
    auto dL_dmean2D = torch::zeros({P, 3}, fopts);
    auto dL_dconic = torch::zeros({P, 4}, fopts);
    auto dL_dopacity = torch::zeros({P, 1}, fopts);
    auto dL_dcolors = torch::zeros({P, 3}, fopts);
    auto dL_dmeans3D = torch::zeros({P, 3}, fopts);
    auto dL_dcov3D = torch::zeros({P, 6}, fopts);
    auto dL_dsh = (sh.numel() > 0) ? torch::zeros({P, M, 3}, fopts) : torch::empty({0}, fopts);
    auto dL_dscales = (scales.numel() > 0) ? torch::zeros({P, 3}, fopts) : torch::empty({0}, fopts);
    auto dL_drotations = (rotations.numel() > 0) ? torch::zeros({P, 4}, fopts) : torch::empty({0}, fopts);

    if (P == 0 || point_list.numel() == 0) {
        return {dL_dmean2D, dL_dcolors, dL_dopacity, dL_dmeans3D, dL_dcov3D, dL_dsh, dL_dscales, dL_drotations};
    }

    bool has_depth_grad = (dL_dout_depth.numel() > 0);
    auto dL_ddepths = has_depth_grad ? torch::zeros({P}, fopts) : torch::empty({0}, fopts);
    auto dL_col_c = dL_dout_color.is_contiguous() ? dL_dout_color : dL_dout_color.contiguous();
    auto dL_dep_c = has_depth_grad ? (dL_dout_depth.is_contiguous() ? dL_dout_depth : dL_dout_depth.contiguous()) : dL_dout_depth;

    dim3 tile_grid(grid_x, grid_y, 1);
    dim3 block(BLOCK_X, BLOCK_Y, 1);
    if (has_depth_grad) {
        fast_render_bwd_kernel<true><<<tile_grid, block>>>(
            reinterpret_cast<const uint2*>(ranges.data_ptr<uint32_t>()),
            point_list.data_ptr<uint32_t>(),
            W, H, grid_x,
            bg.data_ptr<float>(),
            reinterpret_cast<const float2*>(points_xy_image.data_ptr<float>()),
            reinterpret_cast<const float4*>(conic_opacity.data_ptr<float>()),
            rgb.data_ptr<float>(),
            depths.data_ptr<float>(),
            final_T.data_ptr<float>(),
            n_contrib.data_ptr<uint32_t>(),
            dL_col_c.data_ptr<float>(),
            dL_dep_c.data_ptr<float>(),
            dL_dmean2D.data_ptr<float>(),
            dL_dconic.data_ptr<float>(),
            dL_dopacity.data_ptr<float>(),
            dL_dcolors.data_ptr<float>(),
            dL_ddepths.data_ptr<float>()
        );
    } else {
        fast_render_bwd_kernel<false><<<tile_grid, block>>>(
            reinterpret_cast<const uint2*>(ranges.data_ptr<uint32_t>()),
            point_list.data_ptr<uint32_t>(),
            W, H, grid_x,
            bg.data_ptr<float>(),
            reinterpret_cast<const float2*>(points_xy_image.data_ptr<float>()),
            reinterpret_cast<const float4*>(conic_opacity.data_ptr<float>()),
            rgb.data_ptr<float>(),
            depths.data_ptr<float>(),
            final_T.data_ptr<float>(),
            n_contrib.data_ptr<uint32_t>(),
            dL_col_c.data_ptr<float>(),
            nullptr,
            dL_dmean2D.data_ptr<float>(),
            dL_dconic.data_ptr<float>(),
            dL_dopacity.data_ptr<float>(),
            dL_dcolors.data_ptr<float>(),
            nullptr
        );
    }

    int pre_blocks = (P + 255) / 256;
    fast_compute_cov2d_bwd_kernel<<<pre_blocks, 256>>>(
        P,
        means3D.data_ptr<float>(),
        radii.data_ptr<int>(),
        cov3Ds.data_ptr<float>(),
        focal_x, focal_y, tan_fovx, tan_fovy,
        viewmatrix.data_ptr<float>(),
        projmatrix.data_ptr<float>(),
        dL_dconic.data_ptr<float>(),
        dL_dmean2D.data_ptr<float>(),
        has_depth_grad ? dL_ddepths.data_ptr<float>() : nullptr,
        dL_dmeans3D.data_ptr<float>(),
        dL_dcov3D.data_ptr<float>()
    );

    fast_preprocess_bwd_kernel<<<pre_blocks, 256>>>(
        P, degree, M,
        means3D.data_ptr<float>(),
        radii.data_ptr<int>(),
        (sh.numel() > 0) ? sh.data_ptr<float>() : nullptr,
        nullptr, 0,
        clamped.data_ptr<uint8_t>(),
        (scales.numel() > 0) ? scales.data_ptr<float>() : nullptr,
        (rotations.numel() > 0) ? rotations.data_ptr<float>() : nullptr,
        scale_modifier,
        campos.data_ptr<float>(),
        dL_dcov3D.data_ptr<float>(),
        dL_dcolors.data_ptr<float>(),
        dL_dmeans3D.data_ptr<float>(),
        (sh.numel() > 0) ? dL_dsh.data_ptr<float>() : nullptr,
        nullptr,
        (scales.numel() > 0) ? dL_dscales.data_ptr<float>() : nullptr,
        (rotations.numel() > 0) ? dL_drotations.data_ptr<float>() : nullptr
    );

    return {dL_dmean2D, dL_dcolors, dL_dopacity, dL_dmeans3D, dL_dcov3D, dL_dsh, dL_dscales, dL_drotations};
}

// Zero-Copy Split-SH + cudaMemsetAsync entry points (Round 6)
std::vector<torch::Tensor> fast_rasterize_forward_split_sh(
    const torch::Tensor& bg,
    const torch::Tensor& means3D,
    const torch::Tensor& colors_precomp,
    const torch::Tensor& opacities,
    const torch::Tensor& scales,
    const torch::Tensor& rotations,
    float scale_modifier,
    const torch::Tensor& cov3D_precomp,
    const torch::Tensor& viewmatrix,
    const torch::Tensor& projmatrix,
    float tan_fovx,
    float tan_fovy,
    int image_height,
    int image_width,
    const torch::Tensor& sh_dc,   // [P, 1, 3] (or combined sh if sh_rest empty)
    const torch::Tensor& sh_rest, // [P, M_rest, 3] (or empty)
    int degree,
    const torch::Tensor& campos
) {
    const int P = (int)means3D.size(0);
    const int H = image_height;
    const int W = image_width;
    const bool split_sh = (sh_rest.numel() > 0);
    const int M_rest = split_sh ? (int)sh_rest.size(1) : 0;
    const int M = split_sh ? (1 + M_rest) : ((sh_dc.numel() > 0) ? (int)sh_dc.size(1) : 0);
    const int grid_x = (W + BLOCK_X - 1) / BLOCK_X;
    const int grid_y = (H + BLOCK_Y - 1) / BLOCK_Y;
    const float focal_y = H / (2.0f * tan_fovy);
    const float focal_x = W / (2.0f * tan_fovx);
    auto stream = at::cuda::getCurrentCUDAStream();

    auto fopts = means3D.options();
    auto iopts = means3D.options().dtype(torch::kInt32);
    auto u32opts = means3D.options().dtype(torch::kUInt32);
    auto u8opts = means3D.options().dtype(torch::kUInt8);

    auto out_color = torch::empty({3, H, W}, fopts);
    auto out_depth = torch::empty({1, H, W}, fopts);
    auto radii = torch::empty({P}, iopts);
    auto points_xy_image = torch::empty({P, 2}, fopts);
    auto depths = torch::empty({P}, fopts);
    auto cov3Ds = (cov3D_precomp.numel() > 0) ? cov3D_precomp : torch::empty({P, 6}, fopts);
    auto rgb = (colors_precomp.numel() > 0) ? colors_precomp : torch::empty({P, 3}, fopts);
    auto clamped = torch::empty({P * 3}, u8opts);
    auto conic_opacity = torch::empty({P, 4}, fopts);
    auto tiles_touched = torch::empty({P}, u32opts);
    auto tight_rects = torch::empty({P, 4}, iopts);

    auto final_T = torch::empty({H, W}, fopts);
    auto n_contrib = torch::empty({H, W}, u32opts);
    auto ranges = torch::empty({grid_y * grid_x, 2}, u32opts);
    cudaMemsetAsync(ranges.data_ptr<uint32_t>(), 0, (size_t)grid_y * grid_x * 2 * sizeof(uint32_t), stream);

    if (P == 0) {
        out_color.copy_(bg.view({3, 1, 1}).expand({3, H, W}));
        cudaMemsetAsync(out_depth.data_ptr<float>(), 0, (size_t)H * W * sizeof(float), stream);
        auto empty_u32 = torch::empty({0}, u32opts);
        return {out_color, radii, out_depth, points_xy_image, depths, cov3Ds, rgb, clamped, conic_opacity, final_T, n_contrib, ranges, empty_u32};
    }

    int pre_blocks = (P + 255) / 256;
    fast_preprocess_fwd_kernel<<<pre_blocks, 256, 0, stream>>>(
        P, degree, M,
        means3D.data_ptr<float>(),
        (scales.numel() > 0) ? scales.data_ptr<float>() : nullptr,
        scale_modifier,
        (rotations.numel() > 0) ? rotations.data_ptr<float>() : nullptr,
        opacities.data_ptr<float>(),
        (sh_dc.numel() > 0) ? sh_dc.data_ptr<float>() : nullptr,
        split_sh ? sh_rest.data_ptr<float>() : nullptr,
        M_rest,
        (colors_precomp.numel() > 0) ? colors_precomp.data_ptr<float>() : nullptr,
        (cov3D_precomp.numel() > 0) ? cov3D_precomp.data_ptr<float>() : nullptr,
        viewmatrix.data_ptr<float>(),
        projmatrix.data_ptr<float>(),
        campos.data_ptr<float>(),
        W, H, tan_fovx, tan_fovy, focal_x, focal_y,
        grid_x, grid_y,
        radii.data_ptr<int>(),
        reinterpret_cast<float2*>(points_xy_image.data_ptr<float>()),
        depths.data_ptr<float>(),
        cov3Ds.data_ptr<float>(),
        rgb.data_ptr<float>(),
        clamped.data_ptr<uint8_t>(),
        reinterpret_cast<float4*>(conic_opacity.data_ptr<float>()),
        tiles_touched.data_ptr<uint32_t>(),
        reinterpret_cast<int4*>(tight_rects.data_ptr<int>())
    );

    auto offsets = torch::empty({P}, u32opts);
    size_t scan_temp_bytes = 0;
    cub::DeviceScan::InclusiveSum(nullptr, scan_temp_bytes, tiles_touched.data_ptr<uint32_t>(), offsets.data_ptr<uint32_t>(), P, stream);
    auto scan_temp = torch::empty({(int64_t)scan_temp_bytes}, u8opts);
    cub::DeviceScan::InclusiveSum(scan_temp.data_ptr(), scan_temp_bytes, tiles_touched.data_ptr<uint32_t>(), offsets.data_ptr<uint32_t>(), P, stream);

    uint32_t num_rendered = 0;
    cudaMemcpyAsync(&num_rendered, offsets.data_ptr<uint32_t>() + (P - 1), sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    if (num_rendered == 0) {
        out_color.copy_(bg.view({3, 1, 1}).expand({3, H, W}));
        cudaMemsetAsync(out_depth.data_ptr<float>(), 0, (size_t)H * W * sizeof(float), stream);
        final_T.fill_(1.0f);
        cudaMemsetAsync(n_contrib.data_ptr<uint32_t>(), 0, (size_t)H * W * sizeof(uint32_t), stream);
        auto empty_u32 = torch::empty({0}, u32opts);
        return {out_color, radii, out_depth, points_xy_image, depths, cov3Ds, rgb, clamped, conic_opacity, final_T, n_contrib, ranges, empty_u32};
    }

    auto u64opts = means3D.options().dtype(torch::kUInt64);
    auto keys_unsorted = torch::empty({(int64_t)num_rendered}, u64opts);
    auto keys_sorted   = torch::empty({(int64_t)num_rendered}, u64opts);
    auto vals_unsorted = torch::empty({(int64_t)num_rendered}, u32opts);
    auto vals_sorted   = torch::empty({(int64_t)num_rendered}, u32opts);

    fast_duplicate_with_keys_kernel<<<pre_blocks, 256, 0, stream>>>(
        P,
        reinterpret_cast<const float2*>(points_xy_image.data_ptr<float>()),
        depths.data_ptr<float>(),
        reinterpret_cast<const float4*>(conic_opacity.data_ptr<float>()),
        reinterpret_cast<const int4*>(tight_rects.data_ptr<int>()),
        offsets.data_ptr<uint32_t>(),
        grid_x,
        keys_unsorted.data_ptr<uint64_t>(),
        vals_unsorted.data_ptr<uint32_t>()
    );

    int bit = (int)get_higher_msb((uint32_t)(grid_x * grid_y));
    size_t sort_temp_bytes = 0;
    cub::DeviceRadixSort::SortPairs(
        nullptr, sort_temp_bytes,
        keys_unsorted.data_ptr<uint64_t>(), keys_sorted.data_ptr<uint64_t>(),
        vals_unsorted.data_ptr<uint32_t>(), vals_sorted.data_ptr<uint32_t>(),
        (int)num_rendered, 0, 32 + bit, stream
    );
    auto sort_temp = torch::empty({(int64_t)sort_temp_bytes}, u8opts);
    cub::DeviceRadixSort::SortPairs(
        sort_temp.data_ptr(), sort_temp_bytes,
        keys_unsorted.data_ptr<uint64_t>(), keys_sorted.data_ptr<uint64_t>(),
        vals_unsorted.data_ptr<uint32_t>(), vals_sorted.data_ptr<uint32_t>(),
        (int)num_rendered, 0, 32 + bit, stream
    );

    fast_identify_tile_ranges_kernel<<<(num_rendered + 255) / 256, 256, 0, stream>>>(
        (int)num_rendered,
        keys_sorted.data_ptr<uint64_t>(),
        reinterpret_cast<uint2*>(ranges.data_ptr<uint32_t>())
    );

    dim3 tile_grid(grid_x, grid_y, 1);
    dim3 block(BLOCK_X, BLOCK_Y, 1);
    fast_render_fwd_kernel<<<tile_grid, block, 0, stream>>>(
        reinterpret_cast<const uint2*>(ranges.data_ptr<uint32_t>()),
        vals_sorted.data_ptr<uint32_t>(),
        W, H, grid_x,
        reinterpret_cast<const float2*>(points_xy_image.data_ptr<float>()),
        rgb.data_ptr<float>(),
        reinterpret_cast<const float4*>(conic_opacity.data_ptr<float>()),
        depths.data_ptr<float>(),
        bg.data_ptr<float>(),
        final_T.data_ptr<float>(),
        n_contrib.data_ptr<uint32_t>(),
        out_color.data_ptr<float>(),
        out_depth.data_ptr<float>()
    );

    return {out_color, radii, out_depth, points_xy_image, depths, cov3Ds, rgb, clamped, conic_opacity, final_T, n_contrib, ranges, vals_sorted};
}

std::vector<torch::Tensor> fast_rasterize_backward_split_sh(
    const torch::Tensor& bg,
    const torch::Tensor& means3D,
    const torch::Tensor& radii,
    const torch::Tensor& colors_precomp,
    const torch::Tensor& scales,
    const torch::Tensor& rotations,
    float scale_modifier,
    const torch::Tensor& cov3D_precomp,
    const torch::Tensor& viewmatrix,
    const torch::Tensor& projmatrix,
    float tan_fovx,
    float tan_fovy,
    const torch::Tensor& dL_dout_color,
    const torch::Tensor& dL_dout_depth,
    const torch::Tensor& sh_dc,
    const torch::Tensor& sh_rest,
    int degree,
    const torch::Tensor& campos,
    const torch::Tensor& points_xy_image,
    const torch::Tensor& depths,
    const torch::Tensor& cov3Ds,
    const torch::Tensor& rgb,
    const torch::Tensor& clamped,
    const torch::Tensor& conic_opacity,
    const torch::Tensor& final_T,
    const torch::Tensor& n_contrib,
    const torch::Tensor& ranges,
    const torch::Tensor& point_list
) {
    const int P = (int)means3D.size(0);
    const int H = (int)dL_dout_color.size(1);
    const int W = (int)dL_dout_color.size(2);
    const bool split_sh = (sh_rest.numel() > 0);
    const int M_rest = split_sh ? (int)sh_rest.size(1) : 0;
    const int M = split_sh ? (1 + M_rest) : ((sh_dc.numel() > 0) ? (int)sh_dc.size(1) : 0);
    const int grid_x = (W + BLOCK_X - 1) / BLOCK_X;
    const int grid_y = (H + BLOCK_Y - 1) / BLOCK_Y;
    const float focal_y = H / (2.0f * tan_fovy);
    const float focal_x = W / (2.0f * tan_fovx);
    auto stream = at::cuda::getCurrentCUDAStream();

    auto fopts = means3D.options();
    auto empty_zero_f = [&](at::IntArrayRef shape) {
        auto t = torch::empty(shape, fopts);
        if (t.numel() > 0) cudaMemsetAsync(t.data_ptr<float>(), 0, (size_t)t.numel() * sizeof(float), stream);
        return t;
    };

    // Pack internal scratch: dL_dconic [P*4] + dL_dcolors [P*3] + dL_dcov3D [P*6] -> 1 alloc + 1 memset
    auto internal_buf = torch::empty({(int64_t)P * 13}, fopts);
    if (P > 0) cudaMemsetAsync(internal_buf.data_ptr<float>(), 0, (size_t)P * 13 * sizeof(float), stream);
    auto dL_dconic = internal_buf.narrow(0, 0, (int64_t)P * 4).view({P, 4});
    auto dL_dcolors = internal_buf.narrow(0, (int64_t)P * 4, (int64_t)P * 3).view({P, 3});
    auto dL_dcov3D = internal_buf.narrow(0, (int64_t)P * 7, (int64_t)P * 6).view({P, 6});

    auto dL_dmean2D = empty_zero_f({P, 3});
    auto dL_dopacity = empty_zero_f({P, 1});
    auto dL_dmeans3D = empty_zero_f({P, 3});
    auto dL_dsh_dc = (sh_dc.numel() > 0) ? empty_zero_f(sh_dc.sizes()) : torch::empty({0}, fopts);
    auto dL_dsh_rest = split_sh ? empty_zero_f(sh_rest.sizes()) : torch::empty({0}, fopts);
    auto dL_dscales = (scales.numel() > 0) ? empty_zero_f({P, 3}) : torch::empty({0}, fopts);
    auto dL_drotations = (rotations.numel() > 0) ? empty_zero_f({P, 4}) : torch::empty({0}, fopts);

    if (P == 0 || point_list.numel() == 0) {
        return {dL_dmean2D, dL_dcolors, dL_dopacity, dL_dmeans3D, dL_dcov3D, dL_dsh_dc, dL_dsh_rest, dL_dscales, dL_drotations};
    }

    bool has_depth_grad = (dL_dout_depth.numel() > 0);
    auto dL_ddepths = has_depth_grad ? empty_zero_f({P}) : torch::empty({0}, fopts);
    auto dL_col_c = dL_dout_color.is_contiguous() ? dL_dout_color : dL_dout_color.contiguous();
    auto dL_dep_c = has_depth_grad ? (dL_dout_depth.is_contiguous() ? dL_dout_depth : dL_dout_depth.contiguous()) : dL_dout_depth;

    dim3 tile_grid(grid_x, grid_y, 1);
    dim3 block(BLOCK_X, BLOCK_Y, 1);
    if (has_depth_grad) {
        fast_render_bwd_kernel<true><<<tile_grid, block, 0, stream>>>(
            reinterpret_cast<const uint2*>(ranges.data_ptr<uint32_t>()),
            point_list.data_ptr<uint32_t>(),
            W, H, grid_x,
            bg.data_ptr<float>(),
            reinterpret_cast<const float2*>(points_xy_image.data_ptr<float>()),
            reinterpret_cast<const float4*>(conic_opacity.data_ptr<float>()),
            rgb.data_ptr<float>(),
            depths.data_ptr<float>(),
            final_T.data_ptr<float>(),
            n_contrib.data_ptr<uint32_t>(),
            dL_col_c.data_ptr<float>(),
            dL_dep_c.data_ptr<float>(),
            dL_dmean2D.data_ptr<float>(),
            dL_dconic.data_ptr<float>(),
            dL_dopacity.data_ptr<float>(),
            dL_dcolors.data_ptr<float>(),
            dL_ddepths.data_ptr<float>()
        );
    } else {
        fast_render_bwd_kernel<false><<<tile_grid, block, 0, stream>>>(
            reinterpret_cast<const uint2*>(ranges.data_ptr<uint32_t>()),
            point_list.data_ptr<uint32_t>(),
            W, H, grid_x,
            bg.data_ptr<float>(),
            reinterpret_cast<const float2*>(points_xy_image.data_ptr<float>()),
            reinterpret_cast<const float4*>(conic_opacity.data_ptr<float>()),
            rgb.data_ptr<float>(),
            depths.data_ptr<float>(),
            final_T.data_ptr<float>(),
            n_contrib.data_ptr<uint32_t>(),
            dL_col_c.data_ptr<float>(),
            nullptr,
            dL_dmean2D.data_ptr<float>(),
            dL_dconic.data_ptr<float>(),
            dL_dopacity.data_ptr<float>(),
            dL_dcolors.data_ptr<float>(),
            nullptr
        );
    }

    int pre_blocks = (P + 255) / 256;
    fast_compute_cov2d_bwd_kernel<<<pre_blocks, 256, 0, stream>>>(
        P,
        means3D.data_ptr<float>(),
        radii.data_ptr<int>(),
        cov3Ds.data_ptr<float>(),
        focal_x, focal_y, tan_fovx, tan_fovy,
        viewmatrix.data_ptr<float>(),
        projmatrix.data_ptr<float>(),
        dL_dconic.data_ptr<float>(),
        dL_dmean2D.data_ptr<float>(),
        has_depth_grad ? dL_ddepths.data_ptr<float>() : nullptr,
        dL_dmeans3D.data_ptr<float>(),
        dL_dcov3D.data_ptr<float>()
    );

    fast_preprocess_bwd_kernel<<<pre_blocks, 256, 0, stream>>>(
        P, degree, M,
        means3D.data_ptr<float>(),
        radii.data_ptr<int>(),
        (sh_dc.numel() > 0) ? sh_dc.data_ptr<float>() : nullptr,
        split_sh ? sh_rest.data_ptr<float>() : nullptr,
        M_rest,
        clamped.data_ptr<uint8_t>(),
        (scales.numel() > 0) ? scales.data_ptr<float>() : nullptr,
        (rotations.numel() > 0) ? rotations.data_ptr<float>() : nullptr,
        scale_modifier,
        campos.data_ptr<float>(),
        dL_dcov3D.data_ptr<float>(),
        dL_dcolors.data_ptr<float>(),
        dL_dmeans3D.data_ptr<float>(),
        (sh_dc.numel() > 0) ? dL_dsh_dc.data_ptr<float>() : nullptr,
        split_sh ? dL_dsh_rest.data_ptr<float>() : nullptr,
        (scales.numel() > 0) ? dL_dscales.data_ptr<float>() : nullptr,
        (rotations.numel() > 0) ? dL_drotations.data_ptr<float>() : nullptr
    );

    return {dL_dmean2D, dL_dcolors, dL_dopacity, dL_dmeans3D, dL_dcov3D, dL_dsh_dc, dL_dsh_rest, dL_dscales, dL_drotations};
}

// ============================================================================
// Round 7: Fast Rasterizer v2
//   - 64-bit tile intersection bitmask (eliminates duplicate_with_keys ellipse math)
//   - Precomputed per-Gaussian neg_log_thresh (skips ~85% of expf in fwd & bwd!)
//   - 64-bucket heavy-first tile load balancing (eliminates 108-SM tail stragglers)
//   - 8x4 spatial warp layout + 1-thread fast path + factored lane-0 scaling in bwd
//   - Fused half-warp coalesced SH + Cov2D + Scale/Rot backward (zero-grad skip!)
//   - Optional SFU __expf / __fdividef (behind OPT_RASTER_FAST_EXP)
// ============================================================================

__global__ void fast_preprocess_fwd_v2_kernel(
    int P, int D, int M,
    const float* __restrict__ orig_points,
    const float* __restrict__ scales,
    float scale_modifier,
    const float* __restrict__ rotations,
    const float* __restrict__ opacities,
    const float* __restrict__ shs,
    const float* __restrict__ sh_rest,
    int M_rest,
    const float* __restrict__ colors_precomp,
    const float* __restrict__ cov3D_precomp,
    const float* __restrict__ viewmatrix,
    const float* __restrict__ projmatrix,
    const float* __restrict__ cam_pos_ptr,
    int W, int H,
    float tan_fovx, float tan_fovy,
    float focal_x, float focal_y,
    int grid_x, int grid_y,
    int* __restrict__ radii,
    float2* __restrict__ points_xy_image,
    float* __restrict__ depths,
    float* __restrict__ cov3Ds,
    float* __restrict__ rgb,
    uint8_t* __restrict__ clamped,
    float4* __restrict__ conic_opacity,
    float* __restrict__ neg_log_thresh,
    uint32_t* __restrict__ tiles_touched,
    int4* __restrict__ tight_rects,
    uint64_t* __restrict__ tile_masks
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P) return;

    radii[idx] = 0;
    tiles_touched[idx] = 0;
    tile_masks[idx] = 0ULL;

    float3 p_orig = make_float3(orig_points[3 * idx], orig_points[3 * idx + 1], orig_points[3 * idx + 2]);
    float3 p_view = transformPoint4x3(p_orig, viewmatrix);
    if (p_view.z <= 0.2f) return;

    float4 p_hom = transformPoint4x4(p_orig, projmatrix);
    float p_w = 1.0f / (p_hom.w + 0.0000001f);
    float3 p_proj = make_float3(p_hom.x * p_w, p_hom.y * p_w, p_hom.z * p_w);

    float* cov3D;
    if (cov3D_precomp != nullptr) {
        cov3D = const_cast<float*>(cov3D_precomp + 6 * idx);
    } else {
        float3 sc = make_float3(scales[3 * idx], scales[3 * idx + 1], scales[3 * idx + 2]);
        float4 rot = make_float4(rotations[4 * idx], rotations[4 * idx + 1], rotations[4 * idx + 2], rotations[4 * idx + 3]);
        computeCov3D_device(sc, scale_modifier, rot, cov3Ds + 6 * idx);
        cov3D = cov3Ds + 6 * idx;
    }

    float3 cov = computeCov2D_device(p_orig, focal_x, focal_y, tan_fovx, tan_fovy, cov3D, viewmatrix);
    float det = cov.x * cov.z - cov.y * cov.y;
    if (det == 0.0f) return;
    float det_inv = 1.0f / det;
    float3 conic = make_float3(cov.z * det_inv, -cov.y * det_inv, cov.x * det_inv);

    float mid = 0.5f * (cov.x + cov.z);
    float disc = sqrtf(fmaxf(0.1f, mid * mid - det));
    float lambda1 = mid + disc;
    float lambda2 = mid - disc;
    int my_radius = (int)ceilf(3.0f * sqrtf(fmaxf(lambda1, lambda2)));
    float2 point_image = make_float2(ndc2Pix(p_proj.x, W), ndc2Pix(p_proj.y, H));

    int rmin_x = min(grid_x, max(0, (int)((point_image.x - my_radius) / BLOCK_X)));
    int rmin_y = min(grid_y, max(0, (int)((point_image.y - my_radius) / BLOCK_Y)));
    int rmax_x = min(grid_x, max(0, (int)((point_image.x + my_radius + BLOCK_X - 1) / BLOCK_X)));
    int rmax_y = min(grid_y, max(0, (int)((point_image.y + my_radius + BLOCK_Y - 1) / BLOCK_Y)));
    if ((rmax_x - rmin_x) * (rmax_y - rmin_y) == 0) return;

    if (colors_precomp == nullptr) {
        float3 campos = make_float3(cam_pos_ptr[0], cam_pos_ptr[1], cam_pos_ptr[2]);
        float3 col = computeColorFromSH_device(idx, D, M, p_orig, campos, shs, sh_rest, M_rest, clamped);
        rgb[3 * idx + 0] = col.x;
        rgb[3 * idx + 1] = col.y;
        rgb[3 * idx + 2] = col.z;
    }

    float opa = opacities[idx];
    depths[idx] = p_view.z;
    radii[idx] = my_radius;
    points_xy_image[idx] = point_image;
    conic_opacity[idx] = make_float4(conic.x, conic.y, conic.z, opa);

    if (opa < (1.0f / 255.0f)) {
        neg_log_thresh[idx] = 1.0f;
        tight_rects[idx] = make_int4(0, 0, 0, 0);
        return;
    }

    float t_thresh = 2.0f * logf(255.0f * opa) + 1e-4f;
    neg_log_thresh[idx] = -0.5f * t_thresh;

    float ext_x = fminf((float)my_radius, ceilf(sqrtf(fmaxf(0.0f, t_thresh * cov.x))));
    float ext_y = fminf((float)my_radius, ceilf(sqrtf(fmaxf(0.0f, t_thresh * cov.z))));

    int tmin_x = min(grid_x, max(0, (int)floorf((point_image.x - ext_x) / (float)BLOCK_X)));
    int tmin_y = min(grid_y, max(0, (int)floorf((point_image.y - ext_y) / (float)BLOCK_Y)));
    int tmax_x = min(grid_x, max(0, (int)floorf((point_image.x + ext_x) / (float)BLOCK_X) + 1));
    int tmax_y = min(grid_y, max(0, (int)floorf((point_image.y + ext_y) / (float)BLOCK_Y) + 1));
    tmin_x = max(tmin_x, rmin_x);
    tmin_y = max(tmin_y, rmin_y);
    tmax_x = min(tmax_x, rmax_x);
    tmax_y = min(tmax_y, rmax_y);

    if (tmin_x >= tmax_x || tmin_y >= tmax_y) {
        tight_rects[idx] = make_int4(0, 0, 0, 0);
        return;
    }

    int rw = tmax_x - tmin_x;
    int rh = tmax_y - tmin_y;
    int rect_tiles = rw * rh;
    uint32_t count = 0;
    uint64_t mask = 0ULL;

    if (rect_tiles <= 2) {
        count = (uint32_t)rect_tiles;
        mask = (1ULL << rect_tiles) - 1ULL;
    } else if (rect_tiles <= 64) {
        int bit = 0;
        for (int ty = tmin_y; ty < tmax_y; ++ty) {
            for (int tx = tmin_x; tx < tmax_x; ++tx, ++bit) {
                if (tile_intersects_ellipse(point_image.x, point_image.y, tx, ty, conic.x, conic.y, conic.z, t_thresh)) {
                    mask |= (1ULL << bit);
                    ++count;
                }
            }
        }
    } else {
        for (int ty = tmin_y; ty < tmax_y; ++ty) {
            for (int tx = tmin_x; tx < tmax_x; ++tx) {
                if (tile_intersects_ellipse(point_image.x, point_image.y, tx, ty, conic.x, conic.y, conic.z, t_thresh)) {
                    ++count;
                }
            }
        }
    }
    tiles_touched[idx] = count;
    tight_rects[idx] = make_int4(tmin_x, tmin_y, tmax_x, tmax_y);
    tile_masks[idx] = mask;
}

__global__ void fast_duplicate_with_keys_v2_kernel(
    int P,
    const float2* __restrict__ points_xy,
    const float* __restrict__ depths,
    const float4* __restrict__ conic_opacity,
    const int4* __restrict__ tight_rects,
    const uint64_t* __restrict__ tile_masks,
    const uint32_t* __restrict__ offsets,
    int grid_x,
    uint64_t* __restrict__ keys_unsorted,
    uint32_t* __restrict__ values_unsorted
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P) return;

    uint32_t off = (idx == 0) ? 0 : offsets[idx - 1];
    uint32_t end_off = offsets[idx];
    if (off == end_off) return;

    int4 rect = tight_rects[idx];
    int tmin_x = rect.x, tmin_y = rect.y, tmax_x = rect.z, tmax_y = rect.w;
    int rw = tmax_x - tmin_x;
    int rect_tiles = rw * (tmax_y - tmin_y);
    uint32_t depth_bits = __float_as_uint(depths[idx]);

    if (rect_tiles <= 64) {
        uint64_t mask = tile_masks[idx];
        while (mask) {
            int bit = __ffsll((long long)mask) - 1;
            mask &= (mask - 1ULL);
            int dy = bit / rw;
            int dx = bit - dy * rw;
            uint64_t key = ((uint64_t)((tmin_y + dy) * grid_x + (tmin_x + dx)) << 32) | (uint64_t)depth_bits;
            keys_unsorted[off] = key;
            values_unsorted[off] = (uint32_t)idx;
            ++off;
        }
    } else {
        float2 pt = points_xy[idx];
        float4 co = conic_opacity[idx];
        float t_thresh = 2.0f * logf(255.0f * co.w) + 1e-4f;
        for (int ty = tmin_y; ty < tmax_y; ++ty) {
            for (int tx = tmin_x; tx < tmax_x; ++tx) {
                if (tile_intersects_ellipse(pt.x, pt.y, tx, ty, co.x, co.y, co.z, t_thresh)) {
                    uint64_t key = ((uint64_t)(ty * grid_x + tx) << 32) | (uint64_t)depth_bits;
                    keys_unsorted[off] = key;
                    values_unsorted[off] = (uint32_t)idx;
                    ++off;
                }
            }
        }
    }
}

__global__ void sort_tiles_by_work_kernel(
    const uint2* __restrict__ ranges,
    int num_tiles,
    uint32_t* __restrict__ sorted_tile_ids
) {
    __shared__ uint32_t sm_cnt[64];
    __shared__ uint32_t sm_off[64];
    int tid = threadIdx.x;
    if (tid < 64) sm_cnt[tid] = 0;
    __syncthreads();

    auto get_bucket = [](uint32_t len) -> int {
        if (len == 0) return 63;
        int b = (int)(len >> 5);
        if (b > 62) b = 62;
        return 62 - b;
    };

    for (int t = tid; t < num_tiles; t += blockDim.x) {
        uint2 r = ranges[t];
        int b = get_bucket(r.y - r.x);
        atomicAdd(&sm_cnt[b], 1U);
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t sum = 0;
        for (int b = 0; b < 64; ++b) {
            sm_off[b] = sum;
            sum += sm_cnt[b];
        }
    }
    __syncthreads();

    for (int t = tid; t < num_tiles; t += blockDim.x) {
        uint2 r = ranges[t];
        int b = get_bucket(r.y - r.x);
        uint32_t pos = atomicAdd(&sm_off[b], 1U);
        sorted_tile_ids[pos] = (uint32_t)t;
    }
}

template <bool FAST_EXP>
__global__ void __launch_bounds__(BLOCK_SIZE, 4)
fast_render_fwd_v2_kernel(
    const uint32_t* __restrict__ sorted_tile_ids,
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ point_list,
    int W, int H, int grid_x,
    const float2* __restrict__ points_xy_image,
    const float* __restrict__ features,
    const float4* __restrict__ conic_opacity,
    const float* __restrict__ neg_log_thresh,
    const float* __restrict__ depths,
    const float* __restrict__ bg_color,
    float* __restrict__ final_T,
    uint32_t* __restrict__ n_contrib,
    float* __restrict__ out_color,
    float* __restrict__ out_depth
) {
    uint32_t tile_id = sorted_tile_ids[blockIdx.x];
    uint32_t ty = tile_id / (uint32_t)grid_x;
    uint32_t tx = tile_id - ty * (uint32_t)grid_x;

    // 8x4 spatial warp layout inside 16x16 tile
    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31;
    uint32_t lx = ((warp_id & 1U) << 3) | (lane & 7U);
    uint32_t ly = ((warp_id >> 1) << 2) | (lane >> 3);

    uint32_t pix_x = tx * BLOCK_X + lx;
    uint32_t pix_y = ty * BLOCK_Y + ly;
    uint32_t pix_id = W * pix_y + pix_x;
    bool inside = (pix_x < (uint32_t)W) && (pix_y < (uint32_t)H);

    uint2 range = ranges[tile_id];
    int toDo = (int)(range.y - range.x);
    if (toDo <= 0) {
        if (inside) {
            final_T[pix_id] = 1.0f;
            n_contrib[pix_id] = 0;
            out_color[0 * H * W + pix_id] = bg_color[0];
            out_color[1 * H * W + pix_id] = bg_color[1];
            out_color[2 * H * W + pix_id] = bg_color[2];
            out_depth[pix_id] = 0.0f;
        }
        return;
    }

    float2 pixf = make_float2((float)pix_x, (float)pix_y);
    bool done = !inside;
    const int rounds = (toDo + BLOCK_SIZE - 1) / BLOCK_SIZE;

    __shared__ float2 collected_xy[BLOCK_SIZE];
    __shared__ float4 collected_conic_opacity[BLOCK_SIZE];
    __shared__ float4 collected_rgb_d[BLOCK_SIZE];
    __shared__ float collected_thresh[BLOCK_SIZE];

    float T = 1.0f;
    uint32_t contributor = 0;
    uint32_t last_contributor = 0;
    float C0 = 0.0f, C1 = 0.0f, C2 = 0.0f;
    float D_acc = 0.0f;

    for (int i = 0; i < rounds; ++i, toDo -= BLOCK_SIZE) {
        if (__syncthreads_count(done) == BLOCK_SIZE) break;

        int progress = i * BLOCK_SIZE + (int)tid;
        if ((int)range.x + progress < (int)range.y) {
            int coll_id = (int)point_list[range.x + progress];
            collected_xy[tid] = __ldg(&points_xy_image[coll_id]);
            collected_conic_opacity[tid] = __ldg(&conic_opacity[coll_id]);
            collected_thresh[tid] = __ldg(&neg_log_thresh[coll_id]);
            collected_rgb_d[tid] = make_float4(
                __ldg(&features[coll_id * 3 + 0]),
                __ldg(&features[coll_id * 3 + 1]),
                __ldg(&features[coll_id * 3 + 2]),
                __ldg(&depths[coll_id])
            );
        }
        __syncthreads();

        int batch = min(BLOCK_SIZE, toDo);
        if (!__all_sync(0xffffffff, done)) {
            for (int j = 0; !done && j < batch; ++j) {
                ++contributor;
                float2 xy = collected_xy[j];
                float2 d = make_float2(xy.x - pixf.x, xy.y - pixf.y);
                float4 con_o = collected_conic_opacity[j];
                float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
                if (power > 0.0f || power < collected_thresh[j]) continue;

                float G = FAST_EXP ? __expf(power) : expf(power);
                float alpha = fminf(0.99f, con_o.w * G);
                if (alpha < 1.0f / 255.0f) continue;
                float test_T = T * (1.0f - alpha);
                if (test_T < 0.0001f) {
                    done = true;
                    continue;
                }

                float4 rgbd = collected_rgb_d[j];
                float w = alpha * T;
                C0 += rgbd.x * w;
                C1 += rgbd.y * w;
                C2 += rgbd.z * w;
                D_acc += rgbd.w * w;

                T = test_T;
                last_contributor = contributor;
            }
        }
    }

    if (inside) {
        final_T[pix_id] = T;
        n_contrib[pix_id] = last_contributor;
        out_color[0 * H * W + pix_id] = C0 + T * bg_color[0];
        out_color[1 * H * W + pix_id] = C1 + T * bg_color[1];
        out_color[2 * H * W + pix_id] = C2 + T * bg_color[2];
        out_depth[pix_id] = D_acc;
    }
}

template <bool HAS_DEPTH_GRAD, bool FAST_EXP>
__global__ void __launch_bounds__(BLOCK_SIZE, 3)
fast_render_bwd_v2_kernel(
    const uint32_t* __restrict__ sorted_tile_ids,
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ point_list,
    int W, int H, int grid_x,
    const float* __restrict__ bg_color,
    const float2* __restrict__ points_xy_image,
    const float4* __restrict__ conic_opacity,
    const float* __restrict__ neg_log_thresh,
    const float* __restrict__ colors,
    const float* __restrict__ depths,
    const float* __restrict__ final_Ts,
    const uint32_t* __restrict__ n_contrib,
    const float* __restrict__ dL_dpixels,
    const float* __restrict__ dL_ddepth_img,
    float* __restrict__ dL_dmean2D,
    float* __restrict__ dL_dconic2D,
    float* __restrict__ dL_dopacity,
    float* __restrict__ dL_dcolors,
    float* __restrict__ dL_ddepths
) {
    uint32_t tile_id = sorted_tile_ids[blockIdx.x];
    uint2 range = ranges[tile_id];
    if (range.x >= range.y) return;

    uint32_t ty = tile_id / (uint32_t)grid_x;
    uint32_t tx = tile_id - ty * (uint32_t)grid_x;

    // 8x4 spatial warp layout inside 16x16 tile
    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31;
    uint32_t lx = ((warp_id & 1U) << 3) | (lane & 7U);
    uint32_t ly = ((warp_id >> 1) << 2) | (lane >> 3);

    uint32_t pix_x = tx * BLOCK_X + lx;
    uint32_t pix_y = ty * BLOCK_Y + ly;
    uint32_t pix_id = W * pix_y + pix_x;
    float2 pixf = make_float2((float)pix_x, (float)pix_y);

    bool inside = (pix_x < (uint32_t)W) && (pix_y < (uint32_t)H);
    uint32_t last_contributor = inside ? n_contrib[pix_id] : 0;

    __shared__ uint32_t sm_max_c[8];
    uint32_t wmax = warp_reduce_max(last_contributor);
    uint32_t warp_max_contrib = __shfl_sync(0xffffffff, wmax, 0);
    if (lane == 0) sm_max_c[warp_id] = wmax;
    __syncthreads();
    if (warp_id == 0) {
        uint32_t bmax = (lane < 8) ? sm_max_c[lane] : 0;
        bmax = warp_reduce_max(bmax);
        if (lane == 0) sm_max_c[0] = bmax;
    }
    __syncthreads();

    uint32_t max_contrib = sm_max_c[0];
    if (max_contrib == 0) return;

    uint32_t eff_end = min(range.y, range.x + max_contrib);
    int toDo = (int)(eff_end - range.x);
    const int rounds = (toDo + BLOCK_SIZE - 1) / BLOCK_SIZE;

    __shared__ int collected_id[BLOCK_SIZE];
    __shared__ float2 collected_xy[BLOCK_SIZE];
    __shared__ float4 collected_conic_opacity[BLOCK_SIZE];
    __shared__ float4 collected_rgb_t[BLOCK_SIZE]; // (r, g, b, neg_log_thresh)
    __shared__ float collected_depths[HAS_DEPTH_GRAD ? BLOCK_SIZE : 1];

    const float T_final = inside ? final_Ts[pix_id] : 0.0f;
    float T = T_final;
    uint32_t contributor = (uint32_t)toDo;

    float dL_dpix0 = 0.0f, dL_dpix1 = 0.0f, dL_dpix2 = 0.0f;
    float dL_dd = 0.0f;
    if (inside) {
        dL_dpix0 = dL_dpixels[0 * H * W + pix_id];
        dL_dpix1 = dL_dpixels[1 * H * W + pix_id];
        dL_dpix2 = dL_dpixels[2 * H * W + pix_id];
        if constexpr (HAS_DEPTH_GRAD) {
            dL_dd = dL_ddepth_img[pix_id];
        }
    }

    float last_alpha = 0.0f;
    float last_c0 = 0.0f, last_c1 = 0.0f, last_c2 = 0.0f;
    float accum_r0 = 0.0f, accum_r1 = 0.0f, accum_r2 = 0.0f;
    float last_depth = 0.0f, accum_depth = 0.0f;

    const float ddelx_dx = 0.5f * W;
    const float ddely_dy = 0.5f * H;
    const float bg_dot = inside ? (bg_color[0] * dL_dpix0 + bg_color[1] * dL_dpix1 + bg_color[2] * dL_dpix2) : 0.0f;

    for (int i = 0; i < rounds; ++i, toDo -= BLOCK_SIZE) {
        __syncthreads();
        int progress = i * BLOCK_SIZE + (int)tid;
        if ((int)range.x + progress < (int)eff_end) {
            int coll_id = (int)point_list[eff_end - 1 - progress];
            collected_id[tid] = coll_id;
            collected_xy[tid] = __ldg(&points_xy_image[coll_id]);
            collected_conic_opacity[tid] = __ldg(&conic_opacity[coll_id]);
            collected_rgb_t[tid] = make_float4(
                __ldg(&colors[coll_id * 3 + 0]),
                __ldg(&colors[coll_id * 3 + 1]),
                __ldg(&colors[coll_id * 3 + 2]),
                __ldg(&neg_log_thresh[coll_id])
            );
            if constexpr (HAS_DEPTH_GRAD) {
                collected_depths[tid] = __ldg(&depths[coll_id]);
            }
        }
        __syncthreads();

        int batch = min(BLOCK_SIZE, toDo);
        if (contributor - (uint32_t)batch >= warp_max_contrib) {
            contributor -= (uint32_t)batch;
            continue;
        }
        for (int j = 0; j < batch; ++j) {
            --contributor;
            if (contributor >= warp_max_contrib) continue;

            float2 xy = collected_xy[j];
            float4 con_o = collected_conic_opacity[j];
            float4 rgbt = collected_rgb_t[j];

            bool contributes = false;
            float s = 0.0f, sx = 0.0f, sy = 0.0f;
            float sxx = 0.0f, sxy = 0.0f, syy = 0.0f;
            float g_c0 = 0.0f, g_c1 = 0.0f, g_c2 = 0.0f;
            float g_dep = 0.0f;

            if (inside && contributor < last_contributor) {
                float2 d = make_float2(xy.x - pixf.x, xy.y - pixf.y);
                float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
                if (power <= 0.0f && power >= rgbt.w) {
                    float G = FAST_EXP ? __expf(power) : expf(power);
                    float alpha = fminf(0.99f, con_o.w * G);
                    if (alpha >= 1.0f / 255.0f) {
                        contributes = true;
                        float inv_1ma = FAST_EXP ? __fdividef(1.0f, 1.0f - alpha) : (1.0f / (1.0f - alpha));
                        T = T * inv_1ma;
                        float dchannel_dcolor = alpha * T;

                        accum_r0 = last_alpha * last_c0 + (1.0f - last_alpha) * accum_r0;
                        accum_r1 = last_alpha * last_c1 + (1.0f - last_alpha) * accum_r1;
                        accum_r2 = last_alpha * last_c2 + (1.0f - last_alpha) * accum_r2;
                        last_c0 = rgbt.x; last_c1 = rgbt.y; last_c2 = rgbt.z;

                        float dL_dalpha = (rgbt.x - accum_r0) * dL_dpix0
                                        + (rgbt.y - accum_r1) * dL_dpix1
                                        + (rgbt.z - accum_r2) * dL_dpix2;

                        g_c0 = dchannel_dcolor * dL_dpix0;
                        g_c1 = dchannel_dcolor * dL_dpix1;
                        g_c2 = dchannel_dcolor * dL_dpix2;

                        if constexpr (HAS_DEPTH_GRAD) {
                            float dep = collected_depths[j];
                            accum_depth = last_alpha * last_depth + (1.0f - last_alpha) * accum_depth;
                            last_depth = dep;
                            dL_dalpha += (dep - accum_depth) * dL_dd;
                            g_dep = dchannel_dcolor * dL_dd;
                        }

                        dL_dalpha *= T;
                        last_alpha = alpha;
                        dL_dalpha += (-T_final * inv_1ma) * bg_dot;

                        s = G * dL_dalpha;
                        sx = s * d.x;
                        sy = s * d.y;
                        sxx = sx * d.x;
                        sxy = sx * d.y;
                        syy = sy * d.y;
                    }
                }
            }

            unsigned int mask = __ballot_sync(0xffffffff, contributes);
            if (mask == 0) continue;

            if ((mask & (mask - 1U)) == 0U) {
                if (contributes) {
                    float w = con_o.w;
                    float wx = w * sx, wy = w * sy;
                    int gid = collected_id[j];
                    atomicAdd(&dL_dmean2D[gid * 3 + 0], (-con_o.x * wx - con_o.y * wy) * ddelx_dx);
                    atomicAdd(&dL_dmean2D[gid * 3 + 1], (-con_o.z * wy - con_o.y * wx) * ddely_dy);
                    atomicAdd(&dL_dconic2D[gid * 4 + 0], -0.5f * w * sxx);
                    atomicAdd(&dL_dconic2D[gid * 4 + 1], -0.5f * w * sxy);
                    atomicAdd(&dL_dconic2D[gid * 4 + 3], -0.5f * w * syy);
                    atomicAdd(&dL_dopacity[gid], s);
                    atomicAdd(&dL_dcolors[gid * 3 + 0], g_c0);
                    atomicAdd(&dL_dcolors[gid * 3 + 1], g_c1);
                    atomicAdd(&dL_dcolors[gid * 3 + 2], g_c2);
                    if constexpr (HAS_DEPTH_GRAD) atomicAdd(&dL_ddepths[gid], g_dep);
                }
            } else {
                s   = warp_reduce_sum(s);
                sx  = warp_reduce_sum(sx);
                sy  = warp_reduce_sum(sy);
                sxx = warp_reduce_sum(sxx);
                sxy = warp_reduce_sum(sxy);
                syy = warp_reduce_sum(syy);
                g_c0 = warp_reduce_sum(g_c0);
                g_c1 = warp_reduce_sum(g_c1);
                g_c2 = warp_reduce_sum(g_c2);
                if constexpr (HAS_DEPTH_GRAD) g_dep = warp_reduce_sum(g_dep);

                if (lane == 0) {
                    float w = con_o.w;
                    float wx = w * sx, wy = w * sy;
                    int gid = collected_id[j];
                    atomicAdd(&dL_dmean2D[gid * 3 + 0], (-con_o.x * wx - con_o.y * wy) * ddelx_dx);
                    atomicAdd(&dL_dmean2D[gid * 3 + 1], (-con_o.z * wy - con_o.y * wx) * ddely_dy);
                    atomicAdd(&dL_dconic2D[gid * 4 + 0], -0.5f * w * sxx);
                    atomicAdd(&dL_dconic2D[gid * 4 + 1], -0.5f * w * sxy);
                    atomicAdd(&dL_dconic2D[gid * 4 + 3], -0.5f * w * syy);
                    atomicAdd(&dL_dopacity[gid], s);
                    atomicAdd(&dL_dcolors[gid * 3 + 0], g_c0);
                    atomicAdd(&dL_dcolors[gid * 3 + 1], g_c1);
                    atomicAdd(&dL_dcolors[gid * 3 + 2], g_c2);
                    if constexpr (HAS_DEPTH_GRAD) atomicAdd(&dL_ddepths[gid], g_dep);
                }
            }
        }
    }
}

__device__ __forceinline__ float half_warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset, 16);
    }
    return val;
}

// Fused Half-Warp (16 threads/Gaussian) Coalesced SH + Cov2D + Scale/Rot Backward
__global__ void fast_preprocess_cov2d_bwd_v2_kernel(
    int P, int D, int M, int M_rest,
    const float* __restrict__ means,
    const int* __restrict__ radii,
    const float* __restrict__ cov3Ds,
    const float* __restrict__ sh_dc,
    const float* __restrict__ sh_rest,
    const uint8_t* __restrict__ clamped,
    const float* __restrict__ scales,
    const float* __restrict__ rotations,
    float scale_modifier,
    float focal_x, float focal_y,
    float tan_fovx, float tan_fovy,
    const float* __restrict__ viewmatrix,
    const float* __restrict__ projmatrix,
    const float* __restrict__ cam_pos_ptr,
    const float* __restrict__ dL_dconics,
    const float* __restrict__ dL_dmean2D,
    const float* __restrict__ dL_ddepths,
    const float* __restrict__ dL_dcolor,
    float* __restrict__ dL_dmeans,
    float* __restrict__ dL_dcov3D_out, // nullptr if cov3D not precomputed!
    float* __restrict__ dL_dsh_dc,
    float* __restrict__ dL_dsh_rest,
    float* __restrict__ dL_dscale,
    float* __restrict__ dL_drot
) {
    int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = global_tid >> 4;
    int k = global_tid & 15; // 0..15: 1 lane per SH coefficient!
    if (idx >= P || radii[idx] <= 0) return;

    float dL_dm_sh_x = 0.0f, dL_dm_sh_y = 0.0f, dL_dm_sh_z = 0.0f;

    // 1. Coalesced SH Backward (all 16 lanes participate; skips completely if color grad == 0!)
    if (sh_dc != nullptr && dL_dsh_dc != nullptr) {
        float gr = clamped[3 * idx + 0] ? 0.0f : dL_dcolor[3 * idx + 0];
        float gg = clamped[3 * idx + 1] ? 0.0f : dL_dcolor[3 * idx + 1];
        float gb = clamped[3 * idx + 2] ? 0.0f : dL_dcolor[3 * idx + 2];

        if (gr != 0.0f || gg != 0.0f || gb != 0.0f) {
            float3 pos = make_float3(means[3 * idx], means[3 * idx + 1], means[3 * idx + 2]);
            float3 campos = make_float3(cam_pos_ptr[0], cam_pos_ptr[1], cam_pos_ptr[2]);
            float3 dir_orig = make_float3(pos.x - campos.x, pos.y - campos.y, pos.z - campos.z);
            float len2 = dir_orig.x * dir_orig.x + dir_orig.y * dir_orig.y + dir_orig.z * dir_orig.z;
            float inv_len = rsqrtf(len2);
            float x = dir_orig.x * inv_len, y = dir_orig.y * inv_len, z = dir_orig.z * inv_len;

            float basis = 0.0f, dbx = 0.0f, dby = 0.0f, dbz = 0.0f;
            int max_k = (D == 0) ? 1 : ((D == 1) ? 4 : ((D == 2) ? 9 : 16));

            if (k < max_k) {
                if (k == 0) {
                    basis = SH_C0;
                } else if (k == 1) {
                    basis = -SH_C1 * y; dby = -SH_C1;
                } else if (k == 2) {
                    basis = SH_C1 * z; dbz = SH_C1;
                } else if (k == 3) {
                    basis = -SH_C1 * x; dbx = -SH_C1;
                } else {
                    float xx = x * x, yy = y * y, zz = z * z;
                    float xy = x * y, yz = y * z, xz = x * z;
                    switch (k) {
                        case 4:  basis = SH_C2[0] * xy; dbx = SH_C2[0] * y; dby = SH_C2[0] * x; break;
                        case 5:  basis = SH_C2[1] * yz; dby = SH_C2[1] * z; dbz = SH_C2[1] * y; break;
                        case 6:  basis = SH_C2[2] * (2.0f * zz - xx - yy); dbx = -2.0f * SH_C2[2] * x; dby = -2.0f * SH_C2[2] * y; dbz = 4.0f * SH_C2[2] * z; break;
                        case 7:  basis = SH_C2[3] * xz; dbx = SH_C2[3] * z; dbz = SH_C2[3] * x; break;
                        case 8:  basis = SH_C2[4] * (xx - yy); dbx = 2.0f * SH_C2[4] * x; dby = -2.0f * SH_C2[4] * y; break;
                        case 9:  basis = SH_C3[0] * y * (3.0f * xx - yy); dbx = SH_C3[0] * 6.0f * xy; dby = SH_C3[0] * (3.0f * xx - 3.0f * yy); break;
                        case 10: basis = SH_C3[1] * xy * z; dbx = SH_C3[1] * yz; dby = SH_C3[1] * xz; dbz = SH_C3[1] * xy; break;
                        case 11: basis = SH_C3[2] * y * (4.0f * zz - xx - yy); dbx = -SH_C3[2] * 2.0f * xy; dby = SH_C3[2] * (4.0f * zz - xx - 3.0f * yy); dbz = SH_C3[2] * 8.0f * yz; break;
                        case 12: basis = SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy); dbx = -SH_C3[3] * 6.0f * xz; dby = -SH_C3[3] * 6.0f * yz; dbz = SH_C3[3] * (6.0f * zz - 3.0f * xx - 3.0f * yy); break;
                        case 13: basis = SH_C3[4] * x * (4.0f * zz - xx - yy); dbx = SH_C3[4] * (4.0f * zz - 3.0f * xx - yy); dby = -SH_C3[4] * 2.0f * xy; dbz = SH_C3[4] * 8.0f * xz; break;
                        case 14: basis = SH_C3[5] * z * (xx - yy); dbx = SH_C3[5] * 2.0f * xz; dby = -SH_C3[5] * 2.0f * yz; dbz = SH_C3[5] * (xx - yy); break;
                        case 15: basis = SH_C3[6] * x * (xx - 3.0f * yy); dbx = SH_C3[6] * (3.0f * xx - 3.0f * yy); dby = -SH_C3[6] * 6.0f * xy; break;
                    }
                }
            }

            const bool split_sh = (sh_rest != nullptr);
            float dot_sh_g = 0.0f;
            if (k == 0) {
                float* gdc = split_sh ? (dL_dsh_dc + (size_t)idx * 3) : (dL_dsh_dc + (size_t)idx * M * 3);
                gdc[0] = basis * gr;
                gdc[1] = basis * gg;
                gdc[2] = basis * gb;
            } else if (k < max_k) {
                const float* sr = split_sh ? (sh_rest + ((size_t)idx * M_rest + (k - 1)) * 3)
                                           : (sh_dc + ((size_t)idx * M + k) * 3);
                float* gsr = split_sh ? (dL_dsh_rest + ((size_t)idx * M_rest + (k - 1)) * 3)
                                      : (dL_dsh_dc + ((size_t)idx * M + k) * 3);
                gsr[0] = basis * gr;
                gsr[1] = basis * gg;
                gsr[2] = basis * gb;
                dot_sh_g = sr[0] * gr + sr[1] * gg + sr[2] * gb;
            }

            float px = half_warp_reduce_sum(dbx * dot_sh_g);
            float py = half_warp_reduce_sum(dby * dot_sh_g);
            float pz = half_warp_reduce_sum(dbz * dot_sh_g);
            if (k == 0 && D > 0) {
                float dot = px * x + py * y + pz * z;
                dL_dm_sh_x = (px - dot * x) * inv_len;
                dL_dm_sh_y = (py - dot * y) * inv_len;
                dL_dm_sh_z = (pz - dot * z) * inv_len;
            }
        }
    }

    // 2. Lane 0 handles Cov2D backward + Means3D + Scale/Rotation backward (registers only!)
    if (k != 0) return;

    float g_cx = dL_dconics[4 * idx + 0];
    float g_cy = dL_dconics[4 * idx + 1];
    float g_cz = dL_dconics[4 * idx + 3];
    float gm2x = dL_dmean2D[3 * idx + 0];
    float gm2y = dL_dmean2D[3 * idx + 1];
    float g_dep = (dL_ddepths != nullptr) ? dL_ddepths[idx] : 0.0f;

    if (g_cx == 0.0f && g_cy == 0.0f && g_cz == 0.0f && gm2x == 0.0f && gm2y == 0.0f && g_dep == 0.0f) {
        if (dL_dm_sh_x != 0.0f || dL_dm_sh_y != 0.0f || dL_dm_sh_z != 0.0f) {
            dL_dmeans[3 * idx + 0] = dL_dm_sh_x;
            dL_dmeans[3 * idx + 1] = dL_dm_sh_y;
            dL_dmeans[3 * idx + 2] = dL_dm_sh_z;
        }
        return;
    }

    float3 m = make_float3(means[3 * idx], means[3 * idx + 1], means[3 * idx + 2]);
    const float* cov3D = cov3Ds + 6 * idx;

    float3 t = transformPoint4x3(m, viewmatrix);
    float limx = 1.3f * tan_fovx;
    float limy = 1.3f * tan_fovy;
    float txtz = t.x / t.z;
    float tytz = t.y / t.z;
    t.x = fminf(limx, fmaxf(-limx, txtz)) * t.z;
    t.y = fminf(limy, fmaxf(-limy, tytz)) * t.z;

    float x_grad_mul = (txtz < -limx || txtz > limx) ? 0.0f : 1.0f;
    float y_grad_mul = (tytz < -limy || tytz > limy) ? 0.0f : 1.0f;

    float inv_tz = 1.0f / t.z;
    float inv_tz2 = inv_tz * inv_tz;
    float J00 = focal_x * inv_tz;
    float J02 = -(focal_x * t.x) * inv_tz2;
    float J11 = focal_y * inv_tz;
    float J12 = -(focal_y * t.y) * inv_tz2;

    float W00 = viewmatrix[0], W01 = viewmatrix[4], W02 = viewmatrix[8];
    float W10 = viewmatrix[1], W11 = viewmatrix[5], W12 = viewmatrix[9];
    float W20 = viewmatrix[2], W21 = viewmatrix[6], W22 = viewmatrix[10];

    float T00 = J00 * W00 + J02 * W20;
    float T01 = J00 * W01 + J02 * W21;
    float T02 = J00 * W02 + J02 * W22;

    float T10 = J11 * W10 + J12 * W20;
    float T11 = J11 * W11 + J12 * W21;
    float T12 = J11 * W12 + J12 * W22;

    float c0 = cov3D[0], c1 = cov3D[1], c2 = cov3D[2], c3 = cov3D[3], c4 = cov3D[4], c5 = cov3D[5];

    float TV00 = T00 * c0 + T01 * c1 + T02 * c2;
    float TV01 = T00 * c1 + T01 * c3 + T02 * c4;
    float TV02 = T00 * c2 + T01 * c4 + T02 * c5;

    float TV10 = T10 * c0 + T11 * c1 + T12 * c2;
    float TV11 = T10 * c1 + T11 * c3 + T12 * c4;
    float TV12 = T10 * c2 + T11 * c4 + T12 * c5;

    float a = TV00 * T00 + TV01 * T01 + TV02 * T02 + 0.3f;
    float b = TV00 * T10 + TV01 * T11 + TV02 * T12;
    float c = TV10 * T10 + TV11 * T11 + TV12 * T12 + 0.3f;

    float denom = a * c - b * b;
    float dL_da = 0.0f, dL_db = 0.0f, dL_dc = 0.0f;
    float denom2inv = 1.0f / (denom * denom + 0.0000001f);

    float g00 = 0.0f, g01 = 0.0f, g02 = 0.0f, g11 = 0.0f, g12 = 0.0f, g22 = 0.0f;
    if (denom2inv != 0.0f) {
        dL_da = denom2inv * (-c * c * g_cx + 2.0f * b * c * g_cy + (denom - a * c) * g_cz);
        dL_dc = denom2inv * (-a * a * g_cz + 2.0f * a * b * g_cy + (denom - a * c) * g_cx);
        dL_db = denom2inv * 2.0f * (b * c * g_cx - (denom + 2.0f * b * b) * g_cy + a * b * g_cz);

        g00 = T00 * T00 * dL_da + T00 * T10 * dL_db + T10 * T10 * dL_dc;
        g11 = T01 * T01 * dL_da + T01 * T11 * dL_db + T11 * T11 * dL_dc;
        g22 = T02 * T02 * dL_da + T02 * T12 * dL_db + T12 * T12 * dL_dc;
        float dc1 = 2.0f * T00 * T01 * dL_da + (T00 * T11 + T01 * T10) * dL_db + 2.0f * T10 * T11 * dL_dc;
        float dc2 = 2.0f * T00 * T02 * dL_da + (T00 * T12 + T02 * T10) * dL_db + 2.0f * T10 * T12 * dL_dc;
        float dc4 = 2.0f * T01 * T02 * dL_da + (T01 * T12 + T02 * T11) * dL_db + 2.0f * T11 * T12 * dL_dc;
        if (dL_dcov3D_out != nullptr) {
            dL_dcov3D_out[6 * idx + 0] = g00;
            dL_dcov3D_out[6 * idx + 1] = dc1;
            dL_dcov3D_out[6 * idx + 2] = dc2;
            dL_dcov3D_out[6 * idx + 3] = g11;
            dL_dcov3D_out[6 * idx + 4] = dc4;
            dL_dcov3D_out[6 * idx + 5] = g22;
        }
        g01 = 0.5f * dc1;
        g02 = 0.5f * dc2;
        g12 = 0.5f * dc4;
    }

    float dL_dT00 = 2.0f * TV00 * dL_da + TV10 * dL_db;
    float dL_dT01 = 2.0f * TV01 * dL_da + TV11 * dL_db;
    float dL_dT02 = 2.0f * TV02 * dL_da + TV12 * dL_db;
    float dL_dT10 = 2.0f * TV10 * dL_dc + TV00 * dL_db;
    float dL_dT11 = 2.0f * TV11 * dL_dc + TV01 * dL_db;
    float dL_dT12 = 2.0f * TV12 * dL_dc + TV02 * dL_db;

    float dL_dJ00 = dL_dT00 * W00 + dL_dT01 * W01 + dL_dT02 * W02;
    float dL_dJ02 = dL_dT00 * W20 + dL_dT01 * W21 + dL_dT02 * W22;
    float dL_dJ11 = dL_dT10 * W10 + dL_dT11 * W11 + dL_dT12 * W12;
    float dL_dJ12 = dL_dT10 * W20 + dL_dT11 * W21 + dL_dT12 * W22;

    float tz = inv_tz;
    float tz2 = tz * tz;
    float tz3 = tz2 * tz;
    float dL_dtx = x_grad_mul * (-focal_x * tz2 * dL_dJ02);
    float dL_dty = y_grad_mul * (-focal_y * tz2 * dL_dJ12);
    float dL_dtz = -focal_x * tz2 * dL_dJ00 - focal_y * tz2 * dL_dJ11
                 + (2.0f * focal_x * t.x) * tz3 * dL_dJ02
                 + (2.0f * focal_y * t.y) * tz3 * dL_dJ12 + g_dep;

    float3 dL_dm = transformVec4x3Transpose(make_float3(dL_dtx, dL_dty, dL_dtz), viewmatrix);
    float4 p_hom = transformPoint4x4(m, projmatrix);
    float mul1 = p_hom.x, mul2 = p_hom.y;
    float m_w = 1.0f / (p_hom.w + 0.0000001f);

    dL_dm.x += (projmatrix[0] * m_w - projmatrix[3] * mul1 * m_w * m_w) * gm2x
             + (projmatrix[1] * m_w - projmatrix[3] * mul2 * m_w * m_w) * gm2y + dL_dm_sh_x;
    dL_dm.y += (projmatrix[4] * m_w - projmatrix[7] * mul1 * m_w * m_w) * gm2x
             + (projmatrix[5] * m_w - projmatrix[7] * mul2 * m_w * m_w) * gm2y + dL_dm_sh_y;
    dL_dm.z += (projmatrix[8] * m_w - projmatrix[11] * mul1 * m_w * m_w) * gm2x
             + (projmatrix[9] * m_w - projmatrix[11] * mul2 * m_w * m_w) * gm2y + dL_dm_sh_z;

    dL_dmeans[3 * idx + 0] = dL_dm.x;
    dL_dmeans[3 * idx + 1] = dL_dm.y;
    dL_dmeans[3 * idx + 2] = dL_dm.z;

    if (scales != nullptr && rotations != nullptr) {
        float r = rotations[4 * idx + 0], x = rotations[4 * idx + 1], y = rotations[4 * idx + 2], z = rotations[4 * idx + 3];
        float sx = scale_modifier * scales[3 * idx + 0];
        float sy = scale_modifier * scales[3 * idx + 1];
        float sz = scale_modifier * scales[3 * idx + 2];

        float R00 = 1.0f - 2.0f * (y * y + z * z), R01 = 2.0f * (x * y - r * z),         R02 = 2.0f * (x * z + r * y);
        float R10 = 2.0f * (x * y + r * z),         R11 = 1.0f - 2.0f * (x * x + z * z), R12 = 2.0f * (y * z - r * x);
        float R20 = 2.0f * (x * z - r * y),         R21 = 2.0f * (y * z + r * x),         R22 = 1.0f - 2.0f * (x * x + y * y);

        float M00 = R00 * sx, M01 = R01 * sy, M02 = R02 * sz;
        float M10 = R10 * sx, M11 = R11 * sy, M12 = R12 * sz;
        float M20 = R20 * sx, M21 = R21 * sy, M22 = R22 * sz;

        float dM00 = 2.0f * (g00 * M00 + g01 * M10 + g02 * M20);
        float dM01 = 2.0f * (g00 * M01 + g01 * M11 + g02 * M21);
        float dM02 = 2.0f * (g00 * M02 + g01 * M12 + g02 * M22);

        float dM10 = 2.0f * (g01 * M00 + g11 * M10 + g12 * M20);
        float dM11 = 2.0f * (g01 * M01 + g11 * M11 + g12 * M21);
        float dM12 = 2.0f * (g01 * M02 + g11 * M12 + g12 * M22);

        float dM20 = 2.0f * (g02 * M00 + g12 * M10 + g22 * M20);
        float dM21 = 2.0f * (g02 * M01 + g12 * M11 + g22 * M21);
        float dM22 = 2.0f * (g02 * M02 + g12 * M12 + g22 * M22);

        dL_dscale[3 * idx + 0] = scale_modifier * (dM00 * R00 + dM10 * R10 + dM20 * R20);
        dL_dscale[3 * idx + 1] = scale_modifier * (dM01 * R01 + dM11 * R11 + dM21 * R21);
        dL_dscale[3 * idx + 2] = scale_modifier * (dM02 * R02 + dM12 * R12 + dM22 * R22);

        float dR00 = dM00 * sx, dR01 = dM01 * sy, dR02 = dM02 * sz;
        float dR10 = dM10 * sx, dR11 = dM11 * sy, dR12 = dM12 * sz;
        float dR20 = dM20 * sx, dR21 = dM21 * sy, dR22 = dM22 * sz;

        dL_drot[4 * idx + 0] = 2.0f * z * (dR10 - dR01) + 2.0f * y * (dR02 - dR20) + 2.0f * x * (dR21 - dR12);
        dL_drot[4 * idx + 1] = 2.0f * y * (dR10 + dR01) + 2.0f * z * (dR20 + dR02) + 2.0f * r * (dR21 - dR12) - 4.0f * x * (dR11 + dR22);
        dL_drot[4 * idx + 2] = 2.0f * x * (dR10 + dR01) + 2.0f * r * (dR02 - dR20) + 2.0f * z * (dR21 + dR12) - 4.0f * y * (dR00 + dR22);
        dL_drot[4 * idx + 3] = 2.0f * r * (dR10 - dR01) + 2.0f * x * (dR20 + dR02) + 2.0f * y * (dR21 + dR12) - 4.0f * z * (dR00 + dR11);
    }
}

std::vector<torch::Tensor> fast_rasterize_forward_v2(
    const torch::Tensor& bg,
    const torch::Tensor& means3D,
    const torch::Tensor& colors_precomp,
    const torch::Tensor& opacities,
    const torch::Tensor& scales,
    const torch::Tensor& rotations,
    float scale_modifier,
    const torch::Tensor& cov3D_precomp,
    const torch::Tensor& viewmatrix,
    const torch::Tensor& projmatrix,
    float tan_fovx,
    float tan_fovy,
    int image_height,
    int image_width,
    const torch::Tensor& sh_dc,
    const torch::Tensor& sh_rest,
    int degree,
    const torch::Tensor& campos,
    bool fast_exp
) {
    const int P = (int)means3D.size(0);
    const int H = image_height;
    const int W = image_width;
    const bool split_sh = (sh_rest.numel() > 0);
    const int M_rest = split_sh ? (int)sh_rest.size(1) : 0;
    const int M = split_sh ? (1 + M_rest) : ((sh_dc.numel() > 0) ? (int)sh_dc.size(1) : 0);
    const int grid_x = (W + BLOCK_X - 1) / BLOCK_X;
    const int grid_y = (H + BLOCK_Y - 1) / BLOCK_Y;
    const int num_tiles = grid_x * grid_y;
    const float focal_y = H / (2.0f * tan_fovy);
    const float focal_x = W / (2.0f * tan_fovx);
    auto stream = at::cuda::getCurrentCUDAStream();

    auto fopts = means3D.options();
    auto iopts = means3D.options().dtype(torch::kInt32);
    auto u32opts = means3D.options().dtype(torch::kUInt32);
    auto u64opts = means3D.options().dtype(torch::kUInt64);
    auto u8opts = means3D.options().dtype(torch::kUInt8);

    auto out_color = torch::empty({3, H, W}, fopts);
    auto out_depth = torch::empty({1, H, W}, fopts);
    auto radii = torch::empty({P}, iopts);
    auto points_xy_image = torch::empty({P, 2}, fopts);
    auto depths = torch::empty({P}, fopts);
    auto cov3Ds = (cov3D_precomp.numel() > 0) ? cov3D_precomp : torch::empty({P, 6}, fopts);
    auto rgb = (colors_precomp.numel() > 0) ? colors_precomp : torch::empty({P, 3}, fopts);
    auto clamped = torch::empty({P * 3}, u8opts);
    auto conic_opacity = torch::empty({P, 4}, fopts);
    auto neg_log_thresh = torch::empty({P}, fopts);
    auto tiles_touched = torch::empty({P}, u32opts);
    auto tight_rects = torch::empty({P, 4}, iopts);
    auto tile_masks = torch::empty({P}, u64opts);

    auto final_T = torch::empty({H, W}, fopts);
    auto n_contrib = torch::empty({H, W}, u32opts);
    auto ranges = torch::empty({num_tiles, 2}, u32opts);
    auto sorted_tiles = torch::empty({num_tiles}, u32opts);
    cudaMemsetAsync(ranges.data_ptr<uint32_t>(), 0, (size_t)num_tiles * 2 * sizeof(uint32_t), stream);

    if (P == 0) {
        out_color.copy_(bg.view({3, 1, 1}).expand({3, H, W}));
        cudaMemsetAsync(out_depth.data_ptr<float>(), 0, (size_t)H * W * sizeof(float), stream);
        auto empty_u32 = torch::empty({0}, u32opts);
        return {out_color, radii, out_depth, points_xy_image, depths, cov3Ds, rgb, clamped, conic_opacity, neg_log_thresh, final_T, n_contrib, ranges, sorted_tiles, empty_u32};
    }

    int pre_blocks = (P + 255) / 256;
    fast_preprocess_fwd_v2_kernel<<<pre_blocks, 256, 0, stream>>>(
        P, degree, M,
        means3D.data_ptr<float>(),
        (scales.numel() > 0) ? scales.data_ptr<float>() : nullptr,
        scale_modifier,
        (rotations.numel() > 0) ? rotations.data_ptr<float>() : nullptr,
        opacities.data_ptr<float>(),
        (sh_dc.numel() > 0) ? sh_dc.data_ptr<float>() : nullptr,
        split_sh ? sh_rest.data_ptr<float>() : nullptr,
        M_rest,
        (colors_precomp.numel() > 0) ? colors_precomp.data_ptr<float>() : nullptr,
        (cov3D_precomp.numel() > 0) ? cov3D_precomp.data_ptr<float>() : nullptr,
        viewmatrix.data_ptr<float>(),
        projmatrix.data_ptr<float>(),
        campos.data_ptr<float>(),
        W, H, tan_fovx, tan_fovy, focal_x, focal_y,
        grid_x, grid_y,
        radii.data_ptr<int>(),
        reinterpret_cast<float2*>(points_xy_image.data_ptr<float>()),
        depths.data_ptr<float>(),
        cov3Ds.data_ptr<float>(),
        rgb.data_ptr<float>(),
        clamped.data_ptr<uint8_t>(),
        reinterpret_cast<float4*>(conic_opacity.data_ptr<float>()),
        neg_log_thresh.data_ptr<float>(),
        tiles_touched.data_ptr<uint32_t>(),
        reinterpret_cast<int4*>(tight_rects.data_ptr<int>()),
        tile_masks.data_ptr<uint64_t>()
    );

    auto offsets = torch::empty({P}, u32opts);
    size_t scan_temp_bytes = 0;
    cub::DeviceScan::InclusiveSum(nullptr, scan_temp_bytes, tiles_touched.data_ptr<uint32_t>(), offsets.data_ptr<uint32_t>(), P, stream);
    auto scan_temp = torch::empty({(int64_t)scan_temp_bytes}, u8opts);
    cub::DeviceScan::InclusiveSum(scan_temp.data_ptr(), scan_temp_bytes, tiles_touched.data_ptr<uint32_t>(), offsets.data_ptr<uint32_t>(), P, stream);

    uint32_t num_rendered = 0;
    cudaMemcpyAsync(&num_rendered, offsets.data_ptr<uint32_t>() + (P - 1), sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    if (num_rendered == 0) {
        out_color.copy_(bg.view({3, 1, 1}).expand({3, H, W}));
        cudaMemsetAsync(out_depth.data_ptr<float>(), 0, (size_t)H * W * sizeof(float), stream);
        final_T.fill_(1.0f);
        cudaMemsetAsync(n_contrib.data_ptr<uint32_t>(), 0, (size_t)H * W * sizeof(uint32_t), stream);
        auto empty_u32 = torch::empty({0}, u32opts);
        return {out_color, radii, out_depth, points_xy_image, depths, cov3Ds, rgb, clamped, conic_opacity, neg_log_thresh, final_T, n_contrib, ranges, sorted_tiles, empty_u32};
    }

    auto keys_unsorted = torch::empty({(int64_t)num_rendered}, u64opts);
    auto keys_sorted   = torch::empty({(int64_t)num_rendered}, u64opts);
    auto vals_unsorted = torch::empty({(int64_t)num_rendered}, u32opts);
    auto vals_sorted   = torch::empty({(int64_t)num_rendered}, u32opts);

    fast_duplicate_with_keys_v2_kernel<<<pre_blocks, 256, 0, stream>>>(
        P,
        reinterpret_cast<const float2*>(points_xy_image.data_ptr<float>()),
        depths.data_ptr<float>(),
        reinterpret_cast<const float4*>(conic_opacity.data_ptr<float>()),
        reinterpret_cast<const int4*>(tight_rects.data_ptr<int>()),
        tile_masks.data_ptr<uint64_t>(),
        offsets.data_ptr<uint32_t>(),
        grid_x,
        keys_unsorted.data_ptr<uint64_t>(),
        vals_unsorted.data_ptr<uint32_t>()
    );

    int bit = (int)get_higher_msb((uint32_t)num_tiles);
    size_t sort_temp_bytes = 0;
    cub::DeviceRadixSort::SortPairs(
        nullptr, sort_temp_bytes,
        keys_unsorted.data_ptr<uint64_t>(), keys_sorted.data_ptr<uint64_t>(),
        vals_unsorted.data_ptr<uint32_t>(), vals_sorted.data_ptr<uint32_t>(),
        (int)num_rendered, 0, 32 + bit, stream
    );
    auto sort_temp = torch::empty({(int64_t)sort_temp_bytes}, u8opts);
    cub::DeviceRadixSort::SortPairs(
        sort_temp.data_ptr(), sort_temp_bytes,
        keys_unsorted.data_ptr<uint64_t>(), keys_sorted.data_ptr<uint64_t>(),
        vals_unsorted.data_ptr<uint32_t>(), vals_sorted.data_ptr<uint32_t>(),
        (int)num_rendered, 0, 32 + bit, stream
    );

    fast_identify_tile_ranges_kernel<<<(num_rendered + 255) / 256, 256, 0, stream>>>(
        (int)num_rendered,
        keys_sorted.data_ptr<uint64_t>(),
        reinterpret_cast<uint2*>(ranges.data_ptr<uint32_t>())
    );

    sort_tiles_by_work_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<const uint2*>(ranges.data_ptr<uint32_t>()),
        num_tiles,
        sorted_tiles.data_ptr<uint32_t>()
    );

    if (fast_exp) {
        fast_render_fwd_v2_kernel<true><<<num_tiles, BLOCK_SIZE, 0, stream>>>(
            sorted_tiles.data_ptr<uint32_t>(),
            reinterpret_cast<const uint2*>(ranges.data_ptr<uint32_t>()),
            vals_sorted.data_ptr<uint32_t>(),
            W, H, grid_x,
            reinterpret_cast<const float2*>(points_xy_image.data_ptr<float>()),
            rgb.data_ptr<float>(),
            reinterpret_cast<const float4*>(conic_opacity.data_ptr<float>()),
            neg_log_thresh.data_ptr<float>(),
            depths.data_ptr<float>(),
            bg.data_ptr<float>(),
            final_T.data_ptr<float>(),
            n_contrib.data_ptr<uint32_t>(),
            out_color.data_ptr<float>(),
            out_depth.data_ptr<float>()
        );
    } else {
        fast_render_fwd_v2_kernel<false><<<num_tiles, BLOCK_SIZE, 0, stream>>>(
            sorted_tiles.data_ptr<uint32_t>(),
            reinterpret_cast<const uint2*>(ranges.data_ptr<uint32_t>()),
            vals_sorted.data_ptr<uint32_t>(),
            W, H, grid_x,
            reinterpret_cast<const float2*>(points_xy_image.data_ptr<float>()),
            rgb.data_ptr<float>(),
            reinterpret_cast<const float4*>(conic_opacity.data_ptr<float>()),
            neg_log_thresh.data_ptr<float>(),
            depths.data_ptr<float>(),
            bg.data_ptr<float>(),
            final_T.data_ptr<float>(),
            n_contrib.data_ptr<uint32_t>(),
            out_color.data_ptr<float>(),
            out_depth.data_ptr<float>()
        );
    }

    return {out_color, radii, out_depth, points_xy_image, depths, cov3Ds, rgb, clamped, conic_opacity, neg_log_thresh, final_T, n_contrib, ranges, sorted_tiles, vals_sorted};
}

std::vector<torch::Tensor> fast_rasterize_backward_v2(
    const torch::Tensor& bg,
    const torch::Tensor& means3D,
    const torch::Tensor& radii,
    const torch::Tensor& colors_precomp,
    const torch::Tensor& scales,
    const torch::Tensor& rotations,
    float scale_modifier,
    const torch::Tensor& cov3D_precomp,
    const torch::Tensor& viewmatrix,
    const torch::Tensor& projmatrix,
    float tan_fovx,
    float tan_fovy,
    const torch::Tensor& dL_dout_color,
    const torch::Tensor& dL_dout_depth,
    const torch::Tensor& sh_dc,
    const torch::Tensor& sh_rest,
    int degree,
    const torch::Tensor& campos,
    bool fast_exp,
    const torch::Tensor& points_xy_image,
    const torch::Tensor& depths,
    const torch::Tensor& cov3Ds,
    const torch::Tensor& rgb,
    const torch::Tensor& clamped,
    const torch::Tensor& conic_opacity,
    const torch::Tensor& neg_log_thresh,
    const torch::Tensor& final_T,
    const torch::Tensor& n_contrib,
    const torch::Tensor& ranges,
    const torch::Tensor& sorted_tiles,
    const torch::Tensor& point_list
) {
    const int P = (int)means3D.size(0);
    const int H = (int)dL_dout_color.size(1);
    const int W = (int)dL_dout_color.size(2);
    const bool split_sh = (sh_rest.numel() > 0);
    const int M_rest = split_sh ? (int)sh_rest.size(1) : 0;
    const int M = split_sh ? (1 + M_rest) : ((sh_dc.numel() > 0) ? (int)sh_dc.size(1) : 0);
    const int grid_x = (W + BLOCK_X - 1) / BLOCK_X;
    const int grid_y = (H + BLOCK_Y - 1) / BLOCK_Y;
    const int num_tiles = grid_x * grid_y;
    const float focal_y = H / (2.0f * tan_fovy);
    const float focal_x = W / (2.0f * tan_fovx);
    auto stream = at::cuda::getCurrentCUDAStream();

    auto fopts = means3D.options();
    auto empty_zero_f = [&](at::IntArrayRef shape) {
        auto t = torch::empty(shape, fopts);
        if (t.numel() > 0) cudaMemsetAsync(t.data_ptr<float>(), 0, (size_t)t.numel() * sizeof(float), stream);
        return t;
    };

    const bool need_cov3d_grad = (cov3D_precomp.numel() > 0);
    // Internal scratch: dL_dconic [P*4] + dL_dcolors [P*3] -> 1 alloc + 1 memset (no dL_dcov3D needed!)
    auto internal_buf = torch::empty({(int64_t)P * 7}, fopts);
    if (P > 0) cudaMemsetAsync(internal_buf.data_ptr<float>(), 0, (size_t)P * 7 * sizeof(float), stream);
    auto dL_dconic = internal_buf.narrow(0, 0, (int64_t)P * 4).view({P, 4});
    auto dL_dcolors = internal_buf.narrow(0, (int64_t)P * 4, (int64_t)P * 3).view({P, 3});
    auto dL_dcov3D = need_cov3d_grad ? empty_zero_f({P, 6}) : torch::empty({0}, fopts);

    auto dL_dmean2D = empty_zero_f({P, 3});
    auto dL_dopacity = empty_zero_f({P, 1});
    auto dL_dmeans3D = empty_zero_f({P, 3});
    auto dL_dsh_dc = (sh_dc.numel() > 0) ? empty_zero_f(sh_dc.sizes()) : torch::empty({0}, fopts);
    auto dL_dsh_rest = split_sh ? empty_zero_f(sh_rest.sizes()) : torch::empty({0}, fopts);
    auto dL_dscales = (scales.numel() > 0) ? empty_zero_f({P, 3}) : torch::empty({0}, fopts);
    auto dL_drotations = (rotations.numel() > 0) ? empty_zero_f({P, 4}) : torch::empty({0}, fopts);

    if (P == 0 || point_list.numel() == 0) {
        return {dL_dmean2D, dL_dcolors, dL_dopacity, dL_dmeans3D, dL_dcov3D, dL_dsh_dc, dL_dsh_rest, dL_dscales, dL_drotations};
    }

    bool has_depth_grad = (dL_dout_depth.numel() > 0);
    auto dL_ddepths = has_depth_grad ? empty_zero_f({P}) : torch::empty({0}, fopts);
    auto dL_col_c = dL_dout_color.is_contiguous() ? dL_dout_color : dL_dout_color.contiguous();
    auto dL_dep_c = has_depth_grad ? (dL_dout_depth.is_contiguous() ? dL_dout_depth : dL_dout_depth.contiguous()) : dL_dout_depth;

    auto launch_bwd = [&](auto has_dep_tag, auto fast_exp_tag) {
        fast_render_bwd_v2_kernel<decltype(has_dep_tag)::value, decltype(fast_exp_tag)::value><<<num_tiles, BLOCK_SIZE, 0, stream>>>(
            sorted_tiles.data_ptr<uint32_t>(),
            reinterpret_cast<const uint2*>(ranges.data_ptr<uint32_t>()),
            point_list.data_ptr<uint32_t>(),
            W, H, grid_x,
            bg.data_ptr<float>(),
            reinterpret_cast<const float2*>(points_xy_image.data_ptr<float>()),
            reinterpret_cast<const float4*>(conic_opacity.data_ptr<float>()),
            neg_log_thresh.data_ptr<float>(),
            rgb.data_ptr<float>(),
            depths.data_ptr<float>(),
            final_T.data_ptr<float>(),
            n_contrib.data_ptr<uint32_t>(),
            dL_col_c.data_ptr<float>(),
            has_depth_grad ? dL_dep_c.data_ptr<float>() : nullptr,
            dL_dmean2D.data_ptr<float>(),
            dL_dconic.data_ptr<float>(),
            dL_dopacity.data_ptr<float>(),
            dL_dcolors.data_ptr<float>(),
            has_depth_grad ? dL_ddepths.data_ptr<float>() : nullptr
        );
    };
    if (has_depth_grad) {
        if (fast_exp) launch_bwd(std::true_type{}, std::true_type{});
        else          launch_bwd(std::true_type{}, std::false_type{});
    } else {
        if (fast_exp) launch_bwd(std::false_type{}, std::true_type{});
        else          launch_bwd(std::false_type{}, std::false_type{});
    }

    // Half-warp (16 threads per Gaussian) fused coalesced SH + Cov2D + Scale/Rot backward
    int bwd_threads = 256; // 16 Gaussians per block
    int bwd_blocks = (P * 16 + bwd_threads - 1) / bwd_threads;
    fast_preprocess_cov2d_bwd_v2_kernel<<<bwd_blocks, bwd_threads, 0, stream>>>(
        P, degree, M, M_rest,
        means3D.data_ptr<float>(),
        radii.data_ptr<int>(),
        cov3Ds.data_ptr<float>(),
        (sh_dc.numel() > 0) ? sh_dc.data_ptr<float>() : nullptr,
        split_sh ? sh_rest.data_ptr<float>() : nullptr,
        clamped.data_ptr<uint8_t>(),
        (scales.numel() > 0) ? scales.data_ptr<float>() : nullptr,
        (rotations.numel() > 0) ? rotations.data_ptr<float>() : nullptr,
        scale_modifier,
        focal_x, focal_y, tan_fovx, tan_fovy,
        viewmatrix.data_ptr<float>(),
        projmatrix.data_ptr<float>(),
        campos.data_ptr<float>(),
        dL_dconic.data_ptr<float>(),
        dL_dmean2D.data_ptr<float>(),
        has_depth_grad ? dL_ddepths.data_ptr<float>() : nullptr,
        dL_dcolors.data_ptr<float>(),
        dL_dmeans3D.data_ptr<float>(),
        need_cov3d_grad ? dL_dcov3D.data_ptr<float>() : nullptr,
        (sh_dc.numel() > 0) ? dL_dsh_dc.data_ptr<float>() : nullptr,
        split_sh ? dL_dsh_rest.data_ptr<float>() : nullptr,
        (scales.numel() > 0) ? dL_dscales.data_ptr<float>() : nullptr,
        (rotations.numel() > 0) ? dL_drotations.data_ptr<float>() : nullptr
    );

    return {dL_dmean2D, dL_dcolors, dL_dopacity, dL_dmeans3D, dL_dcov3D, dL_dsh_dc, dL_dsh_rest, dL_dscales, dL_drotations};
}

// ============================================================================
// Round 8: Fast Rasterizer v3
//   - 8-bit 8x4 warp AABB mask + 1-cycle __ballot_sync 32-Gaussian batch skip
//   - __launch_bounds__(256, 4) in bwd (32 warps/SM = +33% occupancy)
//   - Split coalesced 16t/Gaussian SH bwd + 1t/Gaussian fused Cov2D/Scale/Rot bwd
//   - Exact O(H) analytic ellipse row-interval for large Gaussians (rect_tiles > 64)
//   - Persistent temporary workspace cache + pinned host num_rendered + packed ctx buffers
// ============================================================================

struct RasterWorkspaceV3 {
    int cap_P = 0;
    size_t cap_scan = 0;
    uint32_t cap_rendered = 0;
    size_t cap_sort = 0;
    int cap_bwd_P = 0;
    uint32_t* h_num_rendered = nullptr;

    torch::Tensor tiles_touched;
    torch::Tensor tight_rects;
    torch::Tensor tile_masks;
    torch::Tensor offsets;
    torch::Tensor scan_temp;
    torch::Tensor keys_unsorted;
    torch::Tensor keys_sorted;
    torch::Tensor vals_unsorted;
    torch::Tensor sort_temp;
    torch::Tensor bwd_internal; // [P * 7]

    void ensure_P(int P, const torch::TensorOptions& fopts) {
        if (P <= cap_P) return;
        int ncap = std::max(P, cap_P + cap_P / 2);
        auto iopts = fopts.dtype(torch::kInt32);
        auto u32opts = fopts.dtype(torch::kUInt32);
        auto u64opts = fopts.dtype(torch::kUInt64);
        tiles_touched = torch::empty({ncap}, u32opts);
        tight_rects = torch::empty({ncap, 4}, iopts);
        tile_masks = torch::empty({ncap}, u64opts);
        offsets = torch::empty({ncap}, u32opts);
        cap_P = ncap;
    }
    void ensure_scan(size_t bytes, const torch::TensorOptions& fopts) {
        if (bytes <= cap_scan) return;
        size_t ncap = std::max(bytes, cap_scan + cap_scan / 2);
        scan_temp = torch::empty({(int64_t)ncap}, fopts.dtype(torch::kUInt8));
        cap_scan = ncap;
    }
    void ensure_rendered(uint32_t nr, const torch::TensorOptions& fopts) {
        if (nr <= cap_rendered) return;
        uint32_t ncap = std::max(nr, cap_rendered + cap_rendered / 2);
        auto u64opts = fopts.dtype(torch::kUInt64);
        auto u32opts = fopts.dtype(torch::kUInt32);
        keys_unsorted = torch::empty({(int64_t)ncap}, u64opts);
        keys_sorted = torch::empty({(int64_t)ncap}, u64opts);
        vals_unsorted = torch::empty({(int64_t)ncap}, u32opts);
        cap_rendered = ncap;
    }
    void ensure_sort(size_t bytes, const torch::TensorOptions& fopts) {
        if (bytes <= cap_sort) return;
        size_t ncap = std::max(bytes, cap_sort + cap_sort / 2);
        sort_temp = torch::empty({(int64_t)ncap}, fopts.dtype(torch::kUInt8));
        cap_sort = ncap;
    }
    void ensure_bwd_P(int P, const torch::TensorOptions& fopts) {
        if (P <= cap_bwd_P) return;
        int ncap = std::max(P, cap_bwd_P + cap_bwd_P / 2);
        bwd_internal = torch::empty({(int64_t)ncap * 7}, fopts);
        cap_bwd_P = ncap;
    }
    uint32_t* get_pinned_counter() {
        if (!h_num_rendered) {
            cudaHostAlloc(&h_num_rendered, sizeof(uint32_t), cudaHostAllocDefault);
        }
        return h_num_rendered;
    }
};

static RasterWorkspaceV3& get_ws_v3() {
    static RasterWorkspaceV3 ws;
    return ws;
}

// Exact O(1) X-tile interval [tx_lo, tx_hi] of ellipse a*dx^2 + 2*b*dx*dy + c*dy^2 <= t_thresh on tile row ty
__device__ __forceinline__ bool ellipse_row_tile_span(
    float px, float py, int ty,
    float a, float b, float c, float det, float inv_a, float y_xmin, float t_thresh,
    int tmin_x, int tmax_x, int& tx_lo, int& tx_hi
) {
    float dy0 = (float)(ty * BLOCK_Y) - py;
    float dy1 = (float)(ty * BLOCK_Y + BLOCK_Y - 1) - py;
    float y1 = fminf(fmaxf(y_xmin, dy0), dy1);
    float y2 = fminf(fmaxf(-y_xmin, dy0), dy1);
    float d1 = a * t_thresh - det * y1 * y1;
    float d2 = a * t_thresh - det * y2 * y2;
    if (d1 < 0.0f && d2 < 0.0f) return false;
    float dx_min = (-b * y1 - sqrtf(fmaxf(0.0f, d1))) * inv_a;
    float dx_max = (-b * y2 + sqrtf(fmaxf(0.0f, d2))) * inv_a;
    tx_lo = max(tmin_x, (int)floorf((px + dx_min) / (float)BLOCK_X));
    tx_hi = min(tmax_x - 1, (int)floorf((px + dx_max) / (float)BLOCK_X));
    return (tx_lo <= tx_hi);
}

__global__ void fast_preprocess_fwd_v3_kernel(
    int P, int D, int M,
    const float* __restrict__ orig_points,
    const float* __restrict__ scales,
    float scale_modifier,
    const float* __restrict__ rotations,
    const float* __restrict__ opacities,
    const float* __restrict__ shs,
    const float* __restrict__ sh_rest,
    int M_rest,
    const float* __restrict__ colors_precomp,
    const float* __restrict__ cov3D_precomp,
    const float* __restrict__ viewmatrix,
    const float* __restrict__ projmatrix,
    const float* __restrict__ cam_pos_ptr,
    int W, int H,
    float tan_fovx, float tan_fovy,
    float focal_x, float focal_y,
    int grid_x, int grid_y,
    int* __restrict__ radii,
    float2* __restrict__ points_xy_image,
    float* __restrict__ depths,
    float* __restrict__ cov3Ds,
    float* __restrict__ rgb,
    uint8_t* __restrict__ clamped,
    float4* __restrict__ conic_opacity,
    float* __restrict__ neg_log_thresh,
    uint32_t* __restrict__ tiles_touched,
    int4* __restrict__ tight_rects,
    uint64_t* __restrict__ tile_masks,
    bool* __restrict__ vis_filter
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P) return;

    radii[idx] = 0;
    if (vis_filter != nullptr) vis_filter[idx] = false;
    tiles_touched[idx] = 0;
    tile_masks[idx] = 0ULL;

    float3 p_orig = make_float3(orig_points[3 * idx], orig_points[3 * idx + 1], orig_points[3 * idx + 2]);
    float3 p_view = transformPoint4x3(p_orig, viewmatrix);
    if (p_view.z <= 0.2f) return;

    float4 p_hom = transformPoint4x4(p_orig, projmatrix);
    float p_w = 1.0f / (p_hom.w + 0.0000001f);
    float3 p_proj = make_float3(p_hom.x * p_w, p_hom.y * p_w, p_hom.z * p_w);

    float* cov3D;
    if (cov3D_precomp != nullptr) {
        cov3D = const_cast<float*>(cov3D_precomp + 6 * idx);
    } else {
        float3 sc = make_float3(scales[3 * idx], scales[3 * idx + 1], scales[3 * idx + 2]);
        float4 rot = make_float4(rotations[4 * idx], rotations[4 * idx + 1], rotations[4 * idx + 2], rotations[4 * idx + 3]);
        computeCov3D_device(sc, scale_modifier, rot, cov3Ds + 6 * idx);
        cov3D = cov3Ds + 6 * idx;
    }

    float3 cov = computeCov2D_device(p_orig, focal_x, focal_y, tan_fovx, tan_fovy, cov3D, viewmatrix);
    float det = cov.x * cov.z - cov.y * cov.y;
    if (det == 0.0f) return;
    float det_inv = 1.0f / det;
    float3 conic = make_float3(cov.z * det_inv, -cov.y * det_inv, cov.x * det_inv);

    float mid = 0.5f * (cov.x + cov.z);
    float disc = sqrtf(fmaxf(0.1f, mid * mid - det));
    float lambda1 = mid + disc;
    float lambda2 = mid - disc;
    int my_radius = (int)ceilf(3.0f * sqrtf(fmaxf(lambda1, lambda2)));
    float2 point_image = make_float2(ndc2Pix(p_proj.x, W), ndc2Pix(p_proj.y, H));

    int rmin_x = min(grid_x, max(0, (int)((point_image.x - my_radius) / BLOCK_X)));
    int rmin_y = min(grid_y, max(0, (int)((point_image.y - my_radius) / BLOCK_Y)));
    int rmax_x = min(grid_x, max(0, (int)((point_image.x + my_radius + BLOCK_X - 1) / BLOCK_X)));
    int rmax_y = min(grid_y, max(0, (int)((point_image.y + my_radius + BLOCK_Y - 1) / BLOCK_Y)));
    if ((rmax_x - rmin_x) * (rmax_y - rmin_y) == 0) return;

    if (colors_precomp == nullptr) {
        float3 campos = make_float3(cam_pos_ptr[0], cam_pos_ptr[1], cam_pos_ptr[2]);
        float3 col = computeColorFromSH_device(idx, D, M, p_orig, campos, shs, sh_rest, M_rest, clamped);
        rgb[3 * idx + 0] = col.x;
        rgb[3 * idx + 1] = col.y;
        rgb[3 * idx + 2] = col.z;
    }

    float opa = opacities[idx];
    depths[idx] = p_view.z;
    radii[idx] = my_radius;
    if (vis_filter != nullptr) vis_filter[idx] = (my_radius > 0);
    points_xy_image[idx] = point_image;
    conic_opacity[idx] = make_float4(conic.x, conic.y, conic.z, opa);

    if (opa < (1.0f / 255.0f)) {
        neg_log_thresh[idx] = 1.0f;
        tight_rects[idx] = make_int4(0, 0, 0, 0);
        return;
    }

    float t_thresh = 2.0f * logf(255.0f * opa) + 1e-4f;
    neg_log_thresh[idx] = -0.5f * t_thresh;

    float raw_ext_x = sqrtf(fmaxf(0.0f, t_thresh * cov.x));
    float ext_x = fminf((float)my_radius, ceilf(raw_ext_x));
    float ext_y = fminf((float)my_radius, ceilf(sqrtf(fmaxf(0.0f, t_thresh * cov.z))));

    int tmin_x = min(grid_x, max(0, (int)floorf((point_image.x - ext_x) / (float)BLOCK_X)));
    int tmin_y = min(grid_y, max(0, (int)floorf((point_image.y - ext_y) / (float)BLOCK_Y)));
    int tmax_x = min(grid_x, max(0, (int)floorf((point_image.x + ext_x) / (float)BLOCK_X) + 1));
    int tmax_y = min(grid_y, max(0, (int)floorf((point_image.y + ext_y) / (float)BLOCK_Y) + 1));
    tmin_x = max(tmin_x, rmin_x);
    tmin_y = max(tmin_y, rmin_y);
    tmax_x = min(tmax_x, rmax_x);
    tmax_y = min(tmax_y, rmax_y);

    if (tmin_x >= tmax_x || tmin_y >= tmax_y) {
        tight_rects[idx] = make_int4(0, 0, 0, 0);
        return;
    }

    int rw = tmax_x - tmin_x;
    int rh = tmax_y - tmin_y;
    int rect_tiles = rw * rh;
    uint32_t count = 0;
    uint64_t mask = 0ULL;

    if (rect_tiles <= 2) {
        count = (uint32_t)rect_tiles;
        mask = (1ULL << rect_tiles) - 1ULL;
    } else if (rect_tiles <= 64) {
        int bit = 0;
        for (int ty = tmin_y; ty < tmax_y; ++ty) {
            for (int tx = tmin_x; tx < tmax_x; ++tx, ++bit) {
                if (tile_intersects_ellipse(point_image.x, point_image.y, tx, ty, conic.x, conic.y, conic.z, t_thresh)) {
                    mask |= (1ULL << bit);
                    ++count;
                }
            }
        }
    } else {
        // Exact O(H) analytic ellipse row-interval (eliminates 2D inner loop on large Gaussians!)
        float det_c = conic.x * conic.z - conic.y * conic.y;
        float inv_a = 1.0f / conic.x;
        float y_xmin = (conic.y / conic.z) * raw_ext_x;
        for (int ty = tmin_y; ty < tmax_y; ++ty) {
            int tx_lo, tx_hi;
            if (ellipse_row_tile_span(point_image.x, point_image.y, ty, conic.x, conic.y, conic.z, det_c, inv_a, y_xmin, t_thresh, tmin_x, tmax_x, tx_lo, tx_hi)) {
                count += (uint32_t)(tx_hi - tx_lo + 1);
            }
        }
    }
    tiles_touched[idx] = count;
    tight_rects[idx] = make_int4(tmin_x, tmin_y, tmax_x, tmax_y);
    tile_masks[idx] = mask;
}

__global__ void fast_duplicate_with_keys_v3_kernel(
    int P,
    const float2* __restrict__ points_xy,
    const float* __restrict__ depths,
    const float4* __restrict__ conic_opacity,
    const float* __restrict__ neg_log_thresh,
    const int4* __restrict__ tight_rects,
    const uint64_t* __restrict__ tile_masks,
    const uint32_t* __restrict__ offsets,
    int grid_x,
    uint64_t* __restrict__ keys_unsorted,
    uint32_t* __restrict__ values_unsorted
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P) return;

    uint32_t off = (idx == 0) ? 0 : offsets[idx - 1];
    uint32_t end_off = offsets[idx];
    if (off == end_off) return;

    int4 rect = tight_rects[idx];
    int tmin_x = rect.x, tmin_y = rect.y, tmax_x = rect.z, tmax_y = rect.w;
    int rw = tmax_x - tmin_x;
    int rect_tiles = rw * (tmax_y - tmin_y);
    uint32_t depth_bits = __float_as_uint(depths[idx]);

    if (rect_tiles <= 64) {
        uint64_t mask = tile_masks[idx];
        while (mask) {
            int bit = __ffsll((long long)mask) - 1;
            mask &= (mask - 1ULL);
            int dy = bit / rw;
            int dx = bit - dy * rw;
            uint64_t key = ((uint64_t)((tmin_y + dy) * grid_x + (tmin_x + dx)) << 32) | (uint64_t)depth_bits;
            keys_unsorted[off] = key;
            values_unsorted[off] = (uint32_t)idx;
            ++off;
        }
    } else {
        float2 pt = points_xy[idx];
        float4 co = conic_opacity[idx];
        float t_thresh = -2.0f * neg_log_thresh[idx];
        float det_c = co.x * co.z - co.y * co.y;
        float inv_a = 1.0f / co.x;
        float raw_ext_x = sqrtf(fmaxf(0.0f, t_thresh * (co.z / det_c)));
        float y_xmin = (co.y / co.z) * raw_ext_x;
        for (int ty = tmin_y; ty < tmax_y; ++ty) {
            int tx_lo, tx_hi;
            if (ellipse_row_tile_span(pt.x, pt.y, ty, co.x, co.y, co.z, det_c, inv_a, y_xmin, t_thresh, tmin_x, tmax_x, tx_lo, tx_hi)) {
                uint64_t row_base = (uint64_t)(ty * grid_x);
                for (int tx = tx_lo; tx <= tx_hi; ++tx) {
                    keys_unsorted[off] = ((row_base + (uint64_t)tx) << 32) | (uint64_t)depth_bits;
                    values_unsorted[off] = (uint32_t)idx;
                    ++off;
                }
            }
        }
    }
}

__device__ __forceinline__ uint8_t compute_warp_aabb_mask(
    float2 xy, float4 con_o, float neg_thresh, uint32_t tx, uint32_t ty
) {
    float det_c = con_o.x * con_o.z - con_o.y * con_o.y;
    if (det_c <= 1e-20f) return 0xFF;
    float t_pos = fmaxf(0.0f, -2.0f * neg_thresh);
    float inv_det = 1.0f / det_c;
    float ext_x = sqrtf(t_pos * con_o.z * inv_det) + 1e-2f;
    float ext_y = sqrtf(t_pos * con_o.x * inv_det) + 1e-2f;
    float rx = xy.x - (float)(tx * BLOCK_X);
    float ry = xy.y - (float)(ty * BLOCK_Y);
    float xlo = rx - ext_x, xhi = rx + ext_x;
    float ylo = ry - ext_y, yhi = ry + ext_y;
    uint8_t xb = ((xlo <= 7.0f && xhi >= 0.0f) ? 0x55 : 0)
               | ((xlo <= 15.0f && xhi >= 8.0f) ? 0xAA : 0);
    uint8_t yb = ((ylo <= 3.0f && yhi >= 0.0f) ? 0x03 : 0)
               | ((ylo <= 7.0f && yhi >= 4.0f) ? 0x0C : 0)
               | ((ylo <= 11.0f && yhi >= 8.0f) ? 0x30 : 0)
               | ((ylo <= 15.0f && yhi >= 12.0f) ? 0xC0 : 0);
    return (uint8_t)(xb & yb);
}

template <bool FAST_EXP>
__global__ void __launch_bounds__(BLOCK_SIZE, 4)
fast_render_fwd_v3_kernel(
    const uint32_t* __restrict__ sorted_tile_ids,
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ point_list,
    int W, int H, int grid_x,
    const float2* __restrict__ points_xy_image,
    const float* __restrict__ features,
    const float4* __restrict__ conic_opacity,
    const float* __restrict__ neg_log_thresh,
    const float* __restrict__ depths,
    const float* __restrict__ bg_color,
    float* __restrict__ final_T,
    uint32_t* __restrict__ n_contrib,
    float* __restrict__ out_color,
    float* __restrict__ out_depth
) {
    uint32_t tile_id = sorted_tile_ids[blockIdx.x];
    uint32_t ty = tile_id / (uint32_t)grid_x;
    uint32_t tx = tile_id - ty * (uint32_t)grid_x;

    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31;
    uint32_t lx = ((warp_id & 1U) << 3) | (lane & 7U);
    uint32_t ly = ((warp_id >> 1) << 2) | (lane >> 3);

    uint32_t pix_x = tx * BLOCK_X + lx;
    uint32_t pix_y = ty * BLOCK_Y + ly;
    uint32_t pix_id = W * pix_y + pix_x;
    bool inside = (pix_x < (uint32_t)W) && (pix_y < (uint32_t)H);

    uint2 range = ranges[tile_id];
    int toDo = (int)(range.y - range.x);
    if (toDo <= 0) {
        if (inside) {
            final_T[pix_id] = 1.0f;
            n_contrib[pix_id] = 0;
            out_color[0 * H * W + pix_id] = bg_color[0];
            out_color[1 * H * W + pix_id] = bg_color[1];
            out_color[2 * H * W + pix_id] = bg_color[2];
            out_depth[pix_id] = 0.0f;
        }
        return;
    }

    float2 pixf = make_float2((float)pix_x, (float)pix_y);
    bool done = !inside;
    const int rounds = (toDo + BLOCK_SIZE - 1) / BLOCK_SIZE;
    const uint8_t warp_bit = (uint8_t)(1U << warp_id);

    __shared__ float2 collected_xy[BLOCK_SIZE];
    __shared__ float4 collected_conic_opacity[BLOCK_SIZE];
    __shared__ float4 collected_rgb_d[BLOCK_SIZE];
    __shared__ float collected_thresh[BLOCK_SIZE];
    __shared__ uint8_t collected_wmask[BLOCK_SIZE];

    float T = 1.0f;
    uint32_t last_contributor = 0;
    float C0 = 0.0f, C1 = 0.0f, C2 = 0.0f;
    float D_acc = 0.0f;

    for (int i = 0; i < rounds; ++i, toDo -= BLOCK_SIZE) {
        if (__syncthreads_count(done) == BLOCK_SIZE) break;

        int progress = i * BLOCK_SIZE + (int)tid;
        if ((int)range.x + progress < (int)range.y) {
            int coll_id = (int)point_list[range.x + progress];
            float2 xy = __ldg(&points_xy_image[coll_id]);
            float4 con_o = __ldg(&conic_opacity[coll_id]);
            float thr = __ldg(&neg_log_thresh[coll_id]);
            collected_xy[tid] = xy;
            collected_conic_opacity[tid] = con_o;
            collected_thresh[tid] = thr;
            collected_wmask[tid] = compute_warp_aabb_mask(xy, con_o, thr, tx, ty);
            collected_rgb_d[tid] = make_float4(
                __ldg(&features[coll_id * 3 + 0]),
                __ldg(&features[coll_id * 3 + 1]),
                __ldg(&features[coll_id * 3 + 2]),
                __ldg(&depths[coll_id])
            );
        }
        __syncthreads();

        int batch = min(BLOCK_SIZE, toDo);
        uint32_t batch_base = (uint32_t)(i * BLOCK_SIZE);
        if (!__all_sync(0xffffffff, done)) {
            for (int base = 0; base < batch; base += 32) {
                if (__all_sync(0xffffffff, done)) break;
                int j_lane = base + (int)lane;
                bool keep = (j_lane < batch) && ((collected_wmask[j_lane] & warp_bit) != 0);
                uint32_t active = __ballot_sync(0xffffffff, keep);
                while (active) {
                    int bit = __ffs((int)active) - 1;
                    active &= (active - 1U);
                    int j = base + bit;
                    if (!done) {
                        float2 xy = collected_xy[j];
                        float2 d = make_float2(xy.x - pixf.x, xy.y - pixf.y);
                        float4 con_o = collected_conic_opacity[j];
                        float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
                        if (power <= 0.0f && power >= collected_thresh[j]) {
                            float G = FAST_EXP ? __expf(power) : expf(power);
                            float alpha = fminf(0.99f, con_o.w * G);
                            if (alpha >= 1.0f / 255.0f) {
                                float test_T = T * (1.0f - alpha);
                                if (test_T < 0.0001f) {
                                    done = true;
                                } else {
                                    float4 rgbd = collected_rgb_d[j];
                                    float w = alpha * T;
                                    C0 += rgbd.x * w;
                                    C1 += rgbd.y * w;
                                    C2 += rgbd.z * w;
                                    D_acc += rgbd.w * w;
                                    T = test_T;
                                    last_contributor = batch_base + (uint32_t)j + 1U;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if (inside) {
        final_T[pix_id] = T;
        n_contrib[pix_id] = last_contributor;
        out_color[0 * H * W + pix_id] = C0 + T * bg_color[0];
        out_color[1 * H * W + pix_id] = C1 + T * bg_color[1];
        out_color[2 * H * W + pix_id] = C2 + T * bg_color[2];
        out_depth[pix_id] = D_acc;
    }
}

template <bool HAS_DEPTH_GRAD, bool FAST_EXP>
__global__ void __launch_bounds__(BLOCK_SIZE, 4)
fast_render_bwd_v3_kernel(
    const uint32_t* __restrict__ sorted_tile_ids,
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ point_list,
    int W, int H, int grid_x,
    const float* __restrict__ bg_color,
    const float2* __restrict__ points_xy_image,
    const float4* __restrict__ conic_opacity,
    const float* __restrict__ neg_log_thresh,
    const float* __restrict__ colors,
    const float* __restrict__ depths,
    const float* __restrict__ final_Ts,
    const uint32_t* __restrict__ n_contrib,
    const float* __restrict__ dL_dpixels,
    const float* __restrict__ dL_ddepth_img,
    float* __restrict__ dL_dmean2D,
    float* __restrict__ dL_dconic2D,
    float* __restrict__ dL_dopacity,
    float* __restrict__ dL_dcolors,
    float* __restrict__ dL_ddepths
) {
    uint32_t tile_id = sorted_tile_ids[blockIdx.x];
    uint2 range = ranges[tile_id];
    if (range.x >= range.y) return;

    uint32_t ty = tile_id / (uint32_t)grid_x;
    uint32_t tx = tile_id - ty * (uint32_t)grid_x;

    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31;
    uint32_t lx = ((warp_id & 1U) << 3) | (lane & 7U);
    uint32_t ly = ((warp_id >> 1) << 2) | (lane >> 3);

    uint32_t pix_x = tx * BLOCK_X + lx;
    uint32_t pix_y = ty * BLOCK_Y + ly;
    uint32_t pix_id = W * pix_y + pix_x;
    float2 pixf = make_float2((float)pix_x, (float)pix_y);

    bool inside = (pix_x < (uint32_t)W) && (pix_y < (uint32_t)H);
    uint32_t last_contributor = inside ? n_contrib[pix_id] : 0;

    __shared__ uint32_t sm_max_c[8];
    uint32_t wmax = warp_reduce_max(last_contributor);
    uint32_t warp_max_contrib = __shfl_sync(0xffffffff, wmax, 0);
    if (lane == 0) sm_max_c[warp_id] = wmax;
    __syncthreads();
    if (warp_id == 0) {
        uint32_t bmax = (lane < 8) ? sm_max_c[lane] : 0;
        bmax = warp_reduce_max(bmax);
        if (lane == 0) sm_max_c[0] = bmax;
    }
    __syncthreads();

    uint32_t max_contrib = sm_max_c[0];
    if (max_contrib == 0) return;

    uint32_t eff_end = min(range.y, range.x + max_contrib);
    int toDo = (int)(eff_end - range.x);
    const int rounds = (toDo + BLOCK_SIZE - 1) / BLOCK_SIZE;
    const uint8_t warp_bit = (uint8_t)(1U << warp_id);

    __shared__ int collected_id[BLOCK_SIZE];
    __shared__ float2 collected_xy[BLOCK_SIZE];
    __shared__ float4 collected_conic_opacity[BLOCK_SIZE];
    __shared__ float4 collected_rgb_t[BLOCK_SIZE];
    __shared__ uint8_t collected_wmask[BLOCK_SIZE];
    __shared__ float collected_depths[HAS_DEPTH_GRAD ? BLOCK_SIZE : 1];

    const float T_final = inside ? final_Ts[pix_id] : 0.0f;
    float T = T_final;
    uint32_t contributor = (uint32_t)toDo;

    float dL_dpix0 = 0.0f, dL_dpix1 = 0.0f, dL_dpix2 = 0.0f;
    float dL_dd = 0.0f;
    if (inside) {
        dL_dpix0 = dL_dpixels[0 * H * W + pix_id];
        dL_dpix1 = dL_dpixels[1 * H * W + pix_id];
        dL_dpix2 = dL_dpixels[2 * H * W + pix_id];
        if constexpr (HAS_DEPTH_GRAD) {
            dL_dd = dL_ddepth_img[pix_id];
        }
    }

    float last_alpha = 0.0f;
    float last_c0 = 0.0f, last_c1 = 0.0f, last_c2 = 0.0f;
    float accum_r0 = 0.0f, accum_r1 = 0.0f, accum_r2 = 0.0f;
    float last_depth = 0.0f, accum_depth = 0.0f;

    const float ddelx_dx = 0.5f * W;
    const float ddely_dy = 0.5f * H;
    const float bg_dot = inside ? (bg_color[0] * dL_dpix0 + bg_color[1] * dL_dpix1 + bg_color[2] * dL_dpix2) : 0.0f;

    for (int i = 0; i < rounds; ++i, toDo -= BLOCK_SIZE) {
        __syncthreads();
        int progress = i * BLOCK_SIZE + (int)tid;
        if ((int)range.x + progress < (int)eff_end) {
            int coll_id = (int)point_list[eff_end - 1 - progress];
            float2 xy = __ldg(&points_xy_image[coll_id]);
            float4 con_o = __ldg(&conic_opacity[coll_id]);
            float thr = __ldg(&neg_log_thresh[coll_id]);
            collected_id[tid] = coll_id;
            collected_xy[tid] = xy;
            collected_conic_opacity[tid] = con_o;
            collected_wmask[tid] = compute_warp_aabb_mask(xy, con_o, thr, tx, ty);
            collected_rgb_t[tid] = make_float4(
                __ldg(&colors[coll_id * 3 + 0]),
                __ldg(&colors[coll_id * 3 + 1]),
                __ldg(&colors[coll_id * 3 + 2]),
                thr
            );
            if constexpr (HAS_DEPTH_GRAD) {
                collected_depths[tid] = __ldg(&depths[coll_id]);
            }
        }
        __syncthreads();

        int batch = min(BLOCK_SIZE, toDo);
        uint32_t batch_start_contrib = contributor;
        contributor -= (uint32_t)batch;
        if (contributor >= warp_max_contrib) continue;

        for (int base = 0; base < batch; base += 32) {
            int j_lane = base + (int)lane;
            bool keep = false;
            if (j_lane < batch) {
                uint32_t c_lane = batch_start_contrib - 1U - (uint32_t)j_lane;
                keep = (c_lane < warp_max_contrib) && ((collected_wmask[j_lane] & warp_bit) != 0);
            }
            uint32_t active = __ballot_sync(0xffffffff, keep);
            while (active) {
                int bit = __ffs((int)active) - 1;
                active &= (active - 1U);
                int j = base + bit;
                uint32_t c_idx = batch_start_contrib - 1U - (uint32_t)j;

                float2 xy = collected_xy[j];
                float4 con_o = collected_conic_opacity[j];
                float4 rgbt = collected_rgb_t[j];

                bool contributes = false;
                float s = 0.0f, sx = 0.0f, sy = 0.0f;
                float sxx = 0.0f, sxy = 0.0f, syy = 0.0f;
                float g_c0 = 0.0f, g_c1 = 0.0f, g_c2 = 0.0f;
                float g_dep = 0.0f;

                if (inside && c_idx < last_contributor) {
                    float2 d = make_float2(xy.x - pixf.x, xy.y - pixf.y);
                    float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
                    if (power <= 0.0f && power >= rgbt.w) {
                        float G = FAST_EXP ? __expf(power) : expf(power);
                        float alpha = fminf(0.99f, con_o.w * G);
                        if (alpha >= 1.0f / 255.0f) {
                            contributes = true;
                            float inv_1ma = FAST_EXP ? __fdividef(1.0f, 1.0f - alpha) : (1.0f / (1.0f - alpha));
                            T = T * inv_1ma;
                            float dchannel_dcolor = alpha * T;

                            accum_r0 = last_alpha * last_c0 + (1.0f - last_alpha) * accum_r0;
                            accum_r1 = last_alpha * last_c1 + (1.0f - last_alpha) * accum_r1;
                            accum_r2 = last_alpha * last_c2 + (1.0f - last_alpha) * accum_r2;
                            last_c0 = rgbt.x; last_c1 = rgbt.y; last_c2 = rgbt.z;

                            float dL_dalpha = (rgbt.x - accum_r0) * dL_dpix0
                                            + (rgbt.y - accum_r1) * dL_dpix1
                                            + (rgbt.z - accum_r2) * dL_dpix2;

                            g_c0 = dchannel_dcolor * dL_dpix0;
                            g_c1 = dchannel_dcolor * dL_dpix1;
                            g_c2 = dchannel_dcolor * dL_dpix2;

                            if constexpr (HAS_DEPTH_GRAD) {
                                float dep = collected_depths[j];
                                accum_depth = last_alpha * last_depth + (1.0f - last_alpha) * accum_depth;
                                last_depth = dep;
                                dL_dalpha += (dep - accum_depth) * dL_dd;
                                g_dep = dchannel_dcolor * dL_dd;
                            }

                            dL_dalpha *= T;
                            last_alpha = alpha;
                            dL_dalpha += (-T_final * inv_1ma) * bg_dot;

                            s = G * dL_dalpha;
                            sx = s * d.x;
                            sy = s * d.y;
                            sxx = sx * d.x;
                            sxy = sx * d.y;
                            syy = sy * d.y;
                        }
                    }
                }

                unsigned int mask = __ballot_sync(0xffffffff, contributes);
                if (mask == 0) continue;

                if ((mask & (mask - 1U)) == 0U) {
                    if (contributes) {
                        float w = con_o.w;
                        float wx = w * sx, wy = w * sy;
                        int gid = collected_id[j];
                        atomicAdd(&dL_dmean2D[gid * 3 + 0], (-con_o.x * wx - con_o.y * wy) * ddelx_dx);
                        atomicAdd(&dL_dmean2D[gid * 3 + 1], (-con_o.z * wy - con_o.y * wx) * ddely_dy);
                        atomicAdd(&dL_dconic2D[gid * 4 + 0], -0.5f * w * sxx);
                        atomicAdd(&dL_dconic2D[gid * 4 + 1], -0.5f * w * sxy);
                        atomicAdd(&dL_dconic2D[gid * 4 + 3], -0.5f * w * syy);
                        atomicAdd(&dL_dopacity[gid], s);
                        atomicAdd(&dL_dcolors[gid * 3 + 0], g_c0);
                        atomicAdd(&dL_dcolors[gid * 3 + 1], g_c1);
                        atomicAdd(&dL_dcolors[gid * 3 + 2], g_c2);
                        if constexpr (HAS_DEPTH_GRAD) atomicAdd(&dL_ddepths[gid], g_dep);
                    }
                } else {
                    s   = warp_reduce_sum(s);
                    sx  = warp_reduce_sum(sx);
                    sy  = warp_reduce_sum(sy);
                    sxx = warp_reduce_sum(sxx);
                    sxy = warp_reduce_sum(sxy);
                    syy = warp_reduce_sum(syy);
                    g_c0 = warp_reduce_sum(g_c0);
                    g_c1 = warp_reduce_sum(g_c1);
                    g_c2 = warp_reduce_sum(g_c2);
                    if constexpr (HAS_DEPTH_GRAD) g_dep = warp_reduce_sum(g_dep);

                    if (lane == 0) {
                        float w = con_o.w;
                        float wx = w * sx, wy = w * sy;
                        int gid = collected_id[j];
                        atomicAdd(&dL_dmean2D[gid * 3 + 0], (-con_o.x * wx - con_o.y * wy) * ddelx_dx);
                        atomicAdd(&dL_dmean2D[gid * 3 + 1], (-con_o.z * wy - con_o.y * wx) * ddely_dy);
                        atomicAdd(&dL_dconic2D[gid * 4 + 0], -0.5f * w * sxx);
                        atomicAdd(&dL_dconic2D[gid * 4 + 1], -0.5f * w * sxy);
                        atomicAdd(&dL_dconic2D[gid * 4 + 3], -0.5f * w * syy);
                        atomicAdd(&dL_dopacity[gid], s);
                        atomicAdd(&dL_dcolors[gid * 3 + 0], g_c0);
                        atomicAdd(&dL_dcolors[gid * 3 + 1], g_c1);
                        atomicAdd(&dL_dcolors[gid * 3 + 2], g_c2);
                        if constexpr (HAS_DEPTH_GRAD) atomicAdd(&dL_ddepths[gid], g_dep);
                    }
                }
            }
        }
    }
}

// Kernel A (1 thread/Gaussian, 100% active): Fused Cov2D + Means3D + Scale/Rotation Backward
__global__ void fast_cov2d_scale_rot_bwd_v3_kernel(
    int P,
    const float* __restrict__ means,
    const int* __restrict__ radii,
    const float* __restrict__ cov3Ds,
    const float* __restrict__ scales,
    const float* __restrict__ rotations,
    float scale_modifier,
    float focal_x, float focal_y,
    float tan_fovx, float tan_fovy,
    const float* __restrict__ viewmatrix,
    const float* __restrict__ projmatrix,
    const float* __restrict__ dL_dconics,
    const float* __restrict__ dL_dmean2D,
    const float* __restrict__ dL_ddepths,
    float* __restrict__ dL_dmeans,
    float* __restrict__ dL_dcov3D_out,
    float* __restrict__ dL_dscale,
    float* __restrict__ dL_drot
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P || radii[idx] <= 0) return;

    float g_cx = dL_dconics[4 * idx + 0];
    float g_cy = dL_dconics[4 * idx + 1];
    float g_cz = dL_dconics[4 * idx + 3];
    float gm2x = dL_dmean2D[3 * idx + 0];
    float gm2y = dL_dmean2D[3 * idx + 1];
    float g_dep = (dL_ddepths != nullptr) ? dL_ddepths[idx] : 0.0f;

    if (g_cx == 0.0f && g_cy == 0.0f && g_cz == 0.0f && gm2x == 0.0f && gm2y == 0.0f && g_dep == 0.0f) {
        return;
    }

    float3 m = make_float3(means[3 * idx], means[3 * idx + 1], means[3 * idx + 2]);
    const float* cov3D = cov3Ds + 6 * idx;

    float3 t = transformPoint4x3(m, viewmatrix);
    float limx = 1.3f * tan_fovx;
    float limy = 1.3f * tan_fovy;
    float txtz = t.x / t.z;
    float tytz = t.y / t.z;
    t.x = fminf(limx, fmaxf(-limx, txtz)) * t.z;
    t.y = fminf(limy, fmaxf(-limy, tytz)) * t.z;

    float x_grad_mul = (txtz < -limx || txtz > limx) ? 0.0f : 1.0f;
    float y_grad_mul = (tytz < -limy || tytz > limy) ? 0.0f : 1.0f;

    float inv_tz = 1.0f / t.z;
    float inv_tz2 = inv_tz * inv_tz;
    float J00 = focal_x * inv_tz;
    float J02 = -(focal_x * t.x) * inv_tz2;
    float J11 = focal_y * inv_tz;
    float J12 = -(focal_y * t.y) * inv_tz2;

    float W00 = viewmatrix[0], W01 = viewmatrix[4], W02 = viewmatrix[8];
    float W10 = viewmatrix[1], W11 = viewmatrix[5], W12 = viewmatrix[9];
    float W20 = viewmatrix[2], W21 = viewmatrix[6], W22 = viewmatrix[10];

    float T00 = J00 * W00 + J02 * W20;
    float T01 = J00 * W01 + J02 * W21;
    float T02 = J00 * W02 + J02 * W22;

    float T10 = J11 * W10 + J12 * W20;
    float T11 = J11 * W11 + J12 * W21;
    float T12 = J11 * W12 + J12 * W22;

    float c0 = cov3D[0], c1 = cov3D[1], c2 = cov3D[2], c3 = cov3D[3], c4 = cov3D[4], c5 = cov3D[5];

    float TV00 = T00 * c0 + T01 * c1 + T02 * c2;
    float TV01 = T00 * c1 + T01 * c3 + T02 * c4;
    float TV02 = T00 * c2 + T01 * c4 + T02 * c5;

    float TV10 = T10 * c0 + T11 * c1 + T12 * c2;
    float TV11 = T10 * c1 + T11 * c3 + T12 * c4;
    float TV12 = T10 * c2 + T11 * c4 + T12 * c5;

    float a = TV00 * T00 + TV01 * T01 + TV02 * T02 + 0.3f;
    float b = TV00 * T10 + TV01 * T11 + TV02 * T12;
    float c = TV10 * T10 + TV11 * T11 + TV12 * T12 + 0.3f;

    float denom = a * c - b * b;
    float dL_da = 0.0f, dL_db = 0.0f, dL_dc = 0.0f;
    float denom2inv = 1.0f / (denom * denom + 0.0000001f);

    float g00 = 0.0f, g01 = 0.0f, g02 = 0.0f, g11 = 0.0f, g12 = 0.0f, g22 = 0.0f;
    if (denom2inv != 0.0f) {
        dL_da = denom2inv * (-c * c * g_cx + 2.0f * b * c * g_cy + (denom - a * c) * g_cz);
        dL_dc = denom2inv * (-a * a * g_cz + 2.0f * a * b * g_cy + (denom - a * c) * g_cx);
        dL_db = denom2inv * 2.0f * (b * c * g_cx - (denom + 2.0f * b * b) * g_cy + a * b * g_cz);

        g00 = T00 * T00 * dL_da + T00 * T10 * dL_db + T10 * T10 * dL_dc;
        g11 = T01 * T01 * dL_da + T01 * T11 * dL_db + T11 * T11 * dL_dc;
        g22 = T02 * T02 * dL_da + T02 * T12 * dL_db + T12 * T12 * dL_dc;
        float dc1 = 2.0f * T00 * T01 * dL_da + (T00 * T11 + T01 * T10) * dL_db + 2.0f * T10 * T11 * dL_dc;
        float dc2 = 2.0f * T00 * T02 * dL_da + (T00 * T12 + T02 * T10) * dL_db + 2.0f * T10 * T12 * dL_dc;
        float dc4 = 2.0f * T01 * T02 * dL_da + (T01 * T12 + T02 * T11) * dL_db + 2.0f * T11 * T12 * dL_dc;
        if (dL_dcov3D_out != nullptr) {
            dL_dcov3D_out[6 * idx + 0] = g00;
            dL_dcov3D_out[6 * idx + 1] = dc1;
            dL_dcov3D_out[6 * idx + 2] = dc2;
            dL_dcov3D_out[6 * idx + 3] = g11;
            dL_dcov3D_out[6 * idx + 4] = dc4;
            dL_dcov3D_out[6 * idx + 5] = g22;
        }
        g01 = 0.5f * dc1;
        g02 = 0.5f * dc2;
        g12 = 0.5f * dc4;
    }

    float dL_dT00 = 2.0f * TV00 * dL_da + TV10 * dL_db;
    float dL_dT01 = 2.0f * TV01 * dL_da + TV11 * dL_db;
    float dL_dT02 = 2.0f * TV02 * dL_da + TV12 * dL_db;
    float dL_dT10 = 2.0f * TV10 * dL_dc + TV00 * dL_db;
    float dL_dT11 = 2.0f * TV11 * dL_dc + TV01 * dL_db;
    float dL_dT12 = 2.0f * TV12 * dL_dc + TV02 * dL_db;

    float dL_dJ00 = dL_dT00 * W00 + dL_dT01 * W01 + dL_dT02 * W02;
    float dL_dJ02 = dL_dT00 * W20 + dL_dT01 * W21 + dL_dT02 * W22;
    float dL_dJ11 = dL_dT10 * W10 + dL_dT11 * W11 + dL_dT12 * W12;
    float dL_dJ12 = dL_dT10 * W20 + dL_dT11 * W21 + dL_dT12 * W22;

    float tz = inv_tz;
    float tz2 = tz * tz;
    float tz3 = tz2 * tz;
    float dL_dtx = x_grad_mul * (-focal_x * tz2 * dL_dJ02);
    float dL_dty = y_grad_mul * (-focal_y * tz2 * dL_dJ12);
    float dL_dtz = -focal_x * tz2 * dL_dJ00 - focal_y * tz2 * dL_dJ11
                 + (2.0f * focal_x * t.x) * tz3 * dL_dJ02
                 + (2.0f * focal_y * t.y) * tz3 * dL_dJ12 + g_dep;

    float3 dL_dm = transformVec4x3Transpose(make_float3(dL_dtx, dL_dty, dL_dtz), viewmatrix);
    float4 p_hom = transformPoint4x4(m, projmatrix);
    float mul1 = p_hom.x, mul2 = p_hom.y;
    float m_w = 1.0f / (p_hom.w + 0.0000001f);

    dL_dm.x += (projmatrix[0] * m_w - projmatrix[3] * mul1 * m_w * m_w) * gm2x
             + (projmatrix[1] * m_w - projmatrix[3] * mul2 * m_w * m_w) * gm2y;
    dL_dm.y += (projmatrix[4] * m_w - projmatrix[7] * mul1 * m_w * m_w) * gm2x
             + (projmatrix[5] * m_w - projmatrix[7] * mul2 * m_w * m_w) * gm2y;
    dL_dm.z += (projmatrix[8] * m_w - projmatrix[11] * mul1 * m_w * m_w) * gm2x
             + (projmatrix[9] * m_w - projmatrix[11] * mul2 * m_w * m_w) * gm2y;

    dL_dmeans[3 * idx + 0] = dL_dm.x;
    dL_dmeans[3 * idx + 1] = dL_dm.y;
    dL_dmeans[3 * idx + 2] = dL_dm.z;

    if (scales != nullptr && rotations != nullptr) {
        float r = rotations[4 * idx + 0], x = rotations[4 * idx + 1], y = rotations[4 * idx + 2], z = rotations[4 * idx + 3];
        float sx = scale_modifier * scales[3 * idx + 0];
        float sy = scale_modifier * scales[3 * idx + 1];
        float sz = scale_modifier * scales[3 * idx + 2];

        float R00 = 1.0f - 2.0f * (y * y + z * z), R01 = 2.0f * (x * y - r * z),         R02 = 2.0f * (x * z + r * y);
        float R10 = 2.0f * (x * y + r * z),         R11 = 1.0f - 2.0f * (x * x + z * z), R12 = 2.0f * (y * z - r * x);
        float R20 = 2.0f * (x * z - r * y),         R21 = 2.0f * (y * z + r * x),         R22 = 1.0f - 2.0f * (x * x + y * y);

        float M00 = R00 * sx, M01 = R01 * sy, M02 = R02 * sz;
        float M10 = R10 * sx, M11 = R11 * sy, M12 = R12 * sz;
        float M20 = R20 * sx, M21 = R21 * sy, M22 = R22 * sz;

        float dM00 = 2.0f * (g00 * M00 + g01 * M10 + g02 * M20);
        float dM01 = 2.0f * (g00 * M01 + g01 * M11 + g02 * M21);
        float dM02 = 2.0f * (g00 * M02 + g01 * M12 + g02 * M22);

        float dM10 = 2.0f * (g01 * M00 + g11 * M10 + g12 * M20);
        float dM11 = 2.0f * (g01 * M01 + g11 * M11 + g12 * M21);
        float dM12 = 2.0f * (g01 * M02 + g11 * M12 + g12 * M22);

        float dM20 = 2.0f * (g02 * M00 + g12 * M10 + g22 * M20);
        float dM21 = 2.0f * (g02 * M01 + g12 * M11 + g22 * M21);
        float dM22 = 2.0f * (g02 * M02 + g12 * M12 + g22 * M22);

        dL_dscale[3 * idx + 0] = scale_modifier * (dM00 * R00 + dM10 * R10 + dM20 * R20);
        dL_dscale[3 * idx + 1] = scale_modifier * (dM01 * R01 + dM11 * R11 + dM21 * R21);
        dL_dscale[3 * idx + 2] = scale_modifier * (dM02 * R02 + dM12 * R12 + dM22 * R22);

        float dR00 = dM00 * sx, dR01 = dM01 * sy, dR02 = dM02 * sz;
        float dR10 = dM10 * sx, dR11 = dM11 * sy, dR12 = dM12 * sz;
        float dR20 = dM20 * sx, dR21 = dM21 * sy, dR22 = dM22 * sz;

        dL_drot[4 * idx + 0] = 2.0f * z * (dR10 - dR01) + 2.0f * y * (dR02 - dR20) + 2.0f * x * (dR21 - dR12);
        dL_drot[4 * idx + 1] = 2.0f * y * (dR10 + dR01) + 2.0f * z * (dR20 + dR02) + 2.0f * r * (dR21 - dR12) - 4.0f * x * (dR11 + dR22);
        dL_drot[4 * idx + 2] = 2.0f * x * (dR10 + dR01) + 2.0f * r * (dR02 - dR20) + 2.0f * z * (dR21 + dR12) - 4.0f * y * (dR00 + dR22);
        dL_drot[4 * idx + 3] = 2.0f * r * (dR10 - dR01) + 2.0f * x * (dR20 + dR02) + 2.0f * y * (dR21 + dR12) - 4.0f * z * (dR00 + dR11);
    }
}

// Kernel B (16 threads/Gaussian, 100% coalesced SH): SH Backward + adds dL/dmeans_sh
__global__ void fast_sh_bwd_v3_kernel(
    int P, int D, int M, int M_rest,
    const float* __restrict__ means,
    const int* __restrict__ radii,
    const float* __restrict__ sh_dc,
    const float* __restrict__ sh_rest,
    const uint8_t* __restrict__ clamped,
    const float* __restrict__ cam_pos_ptr,
    const float* __restrict__ dL_dcolor,
    float* __restrict__ dL_dmeans,
    float* __restrict__ dL_dsh_dc,
    float* __restrict__ dL_dsh_rest
) {
    int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = global_tid >> 4;
    int k = global_tid & 15;
    if (idx >= P || radii[idx] <= 0) return;

    float gr = clamped[3 * idx + 0] ? 0.0f : dL_dcolor[3 * idx + 0];
    float gg = clamped[3 * idx + 1] ? 0.0f : dL_dcolor[3 * idx + 1];
    float gb = clamped[3 * idx + 2] ? 0.0f : dL_dcolor[3 * idx + 2];
    if (gr == 0.0f && gg == 0.0f && gb == 0.0f) return;

    float3 pos = make_float3(means[3 * idx], means[3 * idx + 1], means[3 * idx + 2]);
    float3 campos = make_float3(cam_pos_ptr[0], cam_pos_ptr[1], cam_pos_ptr[2]);
    float3 dir_orig = make_float3(pos.x - campos.x, pos.y - campos.y, pos.z - campos.z);
    float len2 = dir_orig.x * dir_orig.x + dir_orig.y * dir_orig.y + dir_orig.z * dir_orig.z;
    float inv_len = rsqrtf(len2);
    float x = dir_orig.x * inv_len, y = dir_orig.y * inv_len, z = dir_orig.z * inv_len;

    float basis = 0.0f, dbx = 0.0f, dby = 0.0f, dbz = 0.0f;
    int max_k = (D == 0) ? 1 : ((D == 1) ? 4 : ((D == 2) ? 9 : 16));

    if (k < max_k) {
        if (k == 0) {
            basis = SH_C0;
        } else if (k == 1) {
            basis = -SH_C1 * y; dby = -SH_C1;
        } else if (k == 2) {
            basis = SH_C1 * z; dbz = SH_C1;
        } else if (k == 3) {
            basis = -SH_C1 * x; dbx = -SH_C1;
        } else {
            float xx = x * x, yy = y * y, zz = z * z;
            float xy = x * y, yz = y * z, xz = x * z;
            switch (k) {
                case 4:  basis = SH_C2[0] * xy; dbx = SH_C2[0] * y; dby = SH_C2[0] * x; break;
                case 5:  basis = SH_C2[1] * yz; dby = SH_C2[1] * z; dbz = SH_C2[1] * y; break;
                case 6:  basis = SH_C2[2] * (2.0f * zz - xx - yy); dbx = -2.0f * SH_C2[2] * x; dby = -2.0f * SH_C2[2] * y; dbz = 4.0f * SH_C2[2] * z; break;
                case 7:  basis = SH_C2[3] * xz; dbx = SH_C2[3] * z; dbz = SH_C2[3] * x; break;
                case 8:  basis = SH_C2[4] * (xx - yy); dbx = 2.0f * SH_C2[4] * x; dby = -2.0f * SH_C2[4] * y; break;
                case 9:  basis = SH_C3[0] * y * (3.0f * xx - yy); dbx = SH_C3[0] * 6.0f * xy; dby = SH_C3[0] * (3.0f * xx - 3.0f * yy); break;
                case 10: basis = SH_C3[1] * xy * z; dbx = SH_C3[1] * yz; dby = SH_C3[1] * xz; dbz = SH_C3[1] * xy; break;
                case 11: basis = SH_C3[2] * y * (4.0f * zz - xx - yy); dbx = -SH_C3[2] * 2.0f * xy; dby = SH_C3[2] * (4.0f * zz - xx - 3.0f * yy); dbz = SH_C3[2] * 8.0f * yz; break;
                case 12: basis = SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy); dbx = -SH_C3[3] * 6.0f * xz; dby = -SH_C3[3] * 6.0f * yz; dbz = SH_C3[3] * (6.0f * zz - 3.0f * xx - 3.0f * yy); break;
                case 13: basis = SH_C3[4] * x * (4.0f * zz - xx - yy); dbx = SH_C3[4] * (4.0f * zz - 3.0f * xx - yy); dby = -SH_C3[4] * 2.0f * xy; dbz = SH_C3[4] * 8.0f * xz; break;
                case 14: basis = SH_C3[5] * z * (xx - yy); dbx = SH_C3[5] * 2.0f * xz; dby = -SH_C3[5] * 2.0f * yz; dbz = SH_C3[5] * (xx - yy); break;
                case 15: basis = SH_C3[6] * x * (xx - 3.0f * yy); dbx = SH_C3[6] * (3.0f * xx - 3.0f * yy); dby = -SH_C3[6] * 6.0f * xy; break;
            }
        }
    }

    const bool split_sh = (sh_rest != nullptr);
    float dot_sh_g = 0.0f;
    if (k == 0) {
        float* gdc = split_sh ? (dL_dsh_dc + (size_t)idx * 3) : (dL_dsh_dc + (size_t)idx * M * 3);
        gdc[0] = basis * gr;
        gdc[1] = basis * gg;
        gdc[2] = basis * gb;
    } else if (k < max_k) {
        const float* sr = split_sh ? (sh_rest + ((size_t)idx * M_rest + (k - 1)) * 3)
                                   : (sh_dc + ((size_t)idx * M + k) * 3);
        float* gsr = split_sh ? (dL_dsh_rest + ((size_t)idx * M_rest + (k - 1)) * 3)
                              : (dL_dsh_dc + ((size_t)idx * M + k) * 3);
        gsr[0] = basis * gr;
        gsr[1] = basis * gg;
        gsr[2] = basis * gb;
        dot_sh_g = sr[0] * gr + sr[1] * gg + sr[2] * gb;
    }

    float px = half_warp_reduce_sum(dbx * dot_sh_g);
    float py = half_warp_reduce_sum(dby * dot_sh_g);
    float pz = half_warp_reduce_sum(dbz * dot_sh_g);
    if (k == 0 && D > 0) {
        float dot = px * x + py * y + pz * z;
        dL_dmeans[3 * idx + 0] += (px - dot * x) * inv_len;
        dL_dmeans[3 * idx + 1] += (py - dot * y) * inv_len;
        dL_dmeans[3 * idx + 2] += (pz - dot * z) * inv_len;
    }
}

std::vector<torch::Tensor> fast_rasterize_forward_v3_impl(
    const torch::Tensor& bg,
    const torch::Tensor& means3D,
    const torch::Tensor& colors_precomp,
    const torch::Tensor& opacities,
    const torch::Tensor& scales,
    const torch::Tensor& rotations,
    float scale_modifier,
    const torch::Tensor& cov3D_precomp,
    const torch::Tensor& viewmatrix,
    const torch::Tensor& projmatrix,
    float tan_fovx,
    float tan_fovy,
    int image_height,
    int image_width,
    const torch::Tensor& sh_dc,
    const torch::Tensor& sh_rest,
    int degree,
    const torch::Tensor& campos,
    bool fast_exp,
    torch::Tensor* vis_out
) {
    const int P = (int)means3D.size(0);
    const int H = image_height;
    const int W = image_width;
    const bool split_sh = (sh_rest.numel() > 0);
    const int M_rest = split_sh ? (int)sh_rest.size(1) : 0;
    const int M = split_sh ? (1 + M_rest) : ((sh_dc.numel() > 0) ? (int)sh_dc.size(1) : 0);
    const int grid_x = (W + BLOCK_X - 1) / BLOCK_X;
    const int grid_y = (H + BLOCK_Y - 1) / BLOCK_Y;
    const int num_tiles = grid_x * grid_y;
    const float focal_y = H / (2.0f * tan_fovy);
    const float focal_x = W / (2.0f * tan_fovx);
    auto stream = at::cuda::getCurrentCUDAStream();

    auto fopts = means3D.options();
    auto iopts = means3D.options().dtype(torch::kInt32);
    auto u32opts = means3D.options().dtype(torch::kUInt32);
    auto u8opts = means3D.options().dtype(torch::kUInt8);

    auto out_color = torch::empty({3, H, W}, fopts);
    auto out_depth = torch::empty({1, H, W}, fopts);
    auto radii = torch::empty({P}, iopts);

    // Pack 6 per-Gaussian ctx-saved float tensors into ONE allocation (aligned to 16B)
    int64_t p_pad = ((int64_t)P + 3LL) & ~3LL;
    auto p_buf = torch::empty({p_pad * 17}, fopts);
    auto points_xy_image = p_buf.narrow(0, 0, (int64_t)P * 2).view({P, 2});
    auto conic_opacity   = p_buf.narrow(0, p_pad * 2, (int64_t)P * 4).view({P, 4});
    auto cov3Ds          = (cov3D_precomp.numel() > 0) ? cov3D_precomp : p_buf.narrow(0, p_pad * 6, (int64_t)P * 6).view({P, 6});
    auto rgb             = (colors_precomp.numel() > 0) ? colors_precomp : p_buf.narrow(0, p_pad * 12, (int64_t)P * 3).view({P, 3});
    auto depths          = p_buf.narrow(0, p_pad * 15, (int64_t)P);
    auto neg_log_thresh  = p_buf.narrow(0, p_pad * 16, (int64_t)P);
    auto clamped         = torch::empty({P * 3}, u8opts);

    auto final_T = torch::empty({H, W}, fopts);
    int64_t hw = (int64_t)H * W;
    auto u32_buf = torch::empty({hw + (int64_t)num_tiles * 3}, u32opts);
    auto n_contrib    = u32_buf.narrow(0, 0, hw).view({H, W});
    auto ranges       = u32_buf.narrow(0, hw, (int64_t)num_tiles * 2).view({num_tiles, 2});
    auto sorted_tiles = u32_buf.narrow(0, hw + (int64_t)num_tiles * 2, num_tiles);
    cudaMemsetAsync(ranges.data_ptr<uint32_t>(), 0, (size_t)num_tiles * 2 * sizeof(uint32_t), stream);

    if (vis_out != nullptr) {
        *vis_out = torch::empty({P}, fopts.dtype(torch::kBool));
    }

    if (P == 0) {
        out_color.copy_(bg.view({3, 1, 1}).expand({3, H, W}));
        cudaMemsetAsync(out_depth.data_ptr<float>(), 0, (size_t)H * W * sizeof(float), stream);
        auto empty_u32 = torch::empty({0}, u32opts);
        return {out_color, radii, out_depth, points_xy_image, depths, cov3Ds, rgb, clamped, conic_opacity, neg_log_thresh, final_T, n_contrib, ranges, sorted_tiles, empty_u32};
    }

    auto& ws = get_ws_v3();
    ws.ensure_P(P, fopts);

    int pre_blocks = (P + 255) / 256;
    fast_preprocess_fwd_v3_kernel<<<pre_blocks, 256, 0, stream>>>(
        P, degree, M,
        means3D.data_ptr<float>(),
        (scales.numel() > 0) ? scales.data_ptr<float>() : nullptr,
        scale_modifier,
        (rotations.numel() > 0) ? rotations.data_ptr<float>() : nullptr,
        opacities.data_ptr<float>(),
        (sh_dc.numel() > 0) ? sh_dc.data_ptr<float>() : nullptr,
        split_sh ? sh_rest.data_ptr<float>() : nullptr,
        M_rest,
        (colors_precomp.numel() > 0) ? colors_precomp.data_ptr<float>() : nullptr,
        (cov3D_precomp.numel() > 0) ? cov3D_precomp.data_ptr<float>() : nullptr,
        viewmatrix.data_ptr<float>(),
        projmatrix.data_ptr<float>(),
        campos.data_ptr<float>(),
        W, H, tan_fovx, tan_fovy, focal_x, focal_y,
        grid_x, grid_y,
        radii.data_ptr<int>(),
        reinterpret_cast<float2*>(points_xy_image.data_ptr<float>()),
        depths.data_ptr<float>(),
        cov3Ds.data_ptr<float>(),
        rgb.data_ptr<float>(),
        clamped.data_ptr<uint8_t>(),
        reinterpret_cast<float4*>(conic_opacity.data_ptr<float>()),
        neg_log_thresh.data_ptr<float>(),
        ws.tiles_touched.data_ptr<uint32_t>(),
        reinterpret_cast<int4*>(ws.tight_rects.data_ptr<int>()),
        ws.tile_masks.data_ptr<uint64_t>(),
        (vis_out != nullptr) ? vis_out->data_ptr<bool>() : nullptr
    );

    size_t scan_temp_bytes = 0;
    cub::DeviceScan::InclusiveSum(nullptr, scan_temp_bytes, ws.tiles_touched.data_ptr<uint32_t>(), ws.offsets.data_ptr<uint32_t>(), P, stream);
    ws.ensure_scan(scan_temp_bytes, fopts);
    cub::DeviceScan::InclusiveSum(ws.scan_temp.data_ptr(), scan_temp_bytes, ws.tiles_touched.data_ptr<uint32_t>(), ws.offsets.data_ptr<uint32_t>(), P, stream);

    uint32_t* h_nr = ws.get_pinned_counter();
    cudaMemcpyAsync(h_nr, ws.offsets.data_ptr<uint32_t>() + (P - 1), sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    uint32_t num_rendered = *h_nr;

    if (num_rendered == 0) {
        out_color.copy_(bg.view({3, 1, 1}).expand({3, H, W}));
        cudaMemsetAsync(out_depth.data_ptr<float>(), 0, (size_t)H * W * sizeof(float), stream);
        final_T.fill_(1.0f);
        cudaMemsetAsync(n_contrib.data_ptr<uint32_t>(), 0, (size_t)H * W * sizeof(uint32_t), stream);
        auto empty_u32 = torch::empty({0}, u32opts);
        return {out_color, radii, out_depth, points_xy_image, depths, cov3Ds, rgb, clamped, conic_opacity, neg_log_thresh, final_T, n_contrib, ranges, sorted_tiles, empty_u32};
    }

    ws.ensure_rendered(num_rendered, fopts);
    auto vals_sorted = torch::empty({(int64_t)num_rendered}, u32opts);

    fast_duplicate_with_keys_v3_kernel<<<pre_blocks, 256, 0, stream>>>(
        P,
        reinterpret_cast<const float2*>(points_xy_image.data_ptr<float>()),
        depths.data_ptr<float>(),
        reinterpret_cast<const float4*>(conic_opacity.data_ptr<float>()),
        neg_log_thresh.data_ptr<float>(),
        reinterpret_cast<const int4*>(ws.tight_rects.data_ptr<int>()),
        ws.tile_masks.data_ptr<uint64_t>(),
        ws.offsets.data_ptr<uint32_t>(),
        grid_x,
        ws.keys_unsorted.data_ptr<uint64_t>(),
        ws.vals_unsorted.data_ptr<uint32_t>()
    );

    int bit = (int)get_higher_msb((uint32_t)num_tiles);
    size_t sort_temp_bytes = 0;
    cub::DeviceRadixSort::SortPairs(
        nullptr, sort_temp_bytes,
        ws.keys_unsorted.data_ptr<uint64_t>(), ws.keys_sorted.data_ptr<uint64_t>(),
        ws.vals_unsorted.data_ptr<uint32_t>(), vals_sorted.data_ptr<uint32_t>(),
        (int)num_rendered, 0, 32 + bit, stream
    );
    ws.ensure_sort(sort_temp_bytes, fopts);
    cub::DeviceRadixSort::SortPairs(
        ws.sort_temp.data_ptr(), sort_temp_bytes,
        ws.keys_unsorted.data_ptr<uint64_t>(), ws.keys_sorted.data_ptr<uint64_t>(),
        ws.vals_unsorted.data_ptr<uint32_t>(), vals_sorted.data_ptr<uint32_t>(),
        (int)num_rendered, 0, 32 + bit, stream
    );

    fast_identify_tile_ranges_kernel<<<(num_rendered + 255) / 256, 256, 0, stream>>>(
        (int)num_rendered,
        ws.keys_sorted.data_ptr<uint64_t>(),
        reinterpret_cast<uint2*>(ranges.data_ptr<uint32_t>())
    );

    sort_tiles_by_work_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<const uint2*>(ranges.data_ptr<uint32_t>()),
        num_tiles,
        sorted_tiles.data_ptr<uint32_t>()
    );

    if (fast_exp) {
        fast_render_fwd_v3_kernel<true><<<num_tiles, BLOCK_SIZE, 0, stream>>>(
            sorted_tiles.data_ptr<uint32_t>(),
            reinterpret_cast<const uint2*>(ranges.data_ptr<uint32_t>()),
            vals_sorted.data_ptr<uint32_t>(),
            W, H, grid_x,
            reinterpret_cast<const float2*>(points_xy_image.data_ptr<float>()),
            rgb.data_ptr<float>(),
            reinterpret_cast<const float4*>(conic_opacity.data_ptr<float>()),
            neg_log_thresh.data_ptr<float>(),
            depths.data_ptr<float>(),
            bg.data_ptr<float>(),
            final_T.data_ptr<float>(),
            n_contrib.data_ptr<uint32_t>(),
            out_color.data_ptr<float>(),
            out_depth.data_ptr<float>()
        );
    } else {
        fast_render_fwd_v3_kernel<false><<<num_tiles, BLOCK_SIZE, 0, stream>>>(
            sorted_tiles.data_ptr<uint32_t>(),
            reinterpret_cast<const uint2*>(ranges.data_ptr<uint32_t>()),
            vals_sorted.data_ptr<uint32_t>(),
            W, H, grid_x,
            reinterpret_cast<const float2*>(points_xy_image.data_ptr<float>()),
            rgb.data_ptr<float>(),
            reinterpret_cast<const float4*>(conic_opacity.data_ptr<float>()),
            neg_log_thresh.data_ptr<float>(),
            depths.data_ptr<float>(),
            bg.data_ptr<float>(),
            final_T.data_ptr<float>(),
            n_contrib.data_ptr<uint32_t>(),
            out_color.data_ptr<float>(),
            out_depth.data_ptr<float>()
        );
    }

    return {out_color, radii, out_depth, points_xy_image, depths, cov3Ds, rgb, clamped, conic_opacity, neg_log_thresh, final_T, n_contrib, ranges, sorted_tiles, vals_sorted};
}

std::vector<torch::Tensor> fast_rasterize_forward_v3(
    const torch::Tensor& bg,
    const torch::Tensor& means3D,
    const torch::Tensor& colors_precomp,
    const torch::Tensor& opacities,
    const torch::Tensor& scales,
    const torch::Tensor& rotations,
    float scale_modifier,
    const torch::Tensor& cov3D_precomp,
    const torch::Tensor& viewmatrix,
    const torch::Tensor& projmatrix,
    float tan_fovx,
    float tan_fovy,
    int image_height,
    int image_width,
    const torch::Tensor& sh_dc,
    const torch::Tensor& sh_rest,
    int degree,
    const torch::Tensor& campos,
    bool fast_exp
) {
    return fast_rasterize_forward_v3_impl(
        bg, means3D, colors_precomp, opacities, scales, rotations,
        scale_modifier, cov3D_precomp, viewmatrix, projmatrix,
        tan_fovx, tan_fovy, image_height, image_width,
        sh_dc, sh_rest, degree, campos, fast_exp, nullptr
    );
}

std::vector<torch::Tensor> fast_rasterize_backward_v3(
    const torch::Tensor& bg,
    const torch::Tensor& means3D,
    const torch::Tensor& radii,
    const torch::Tensor& colors_precomp,
    const torch::Tensor& scales,
    const torch::Tensor& rotations,
    float scale_modifier,
    const torch::Tensor& cov3D_precomp,
    const torch::Tensor& viewmatrix,
    const torch::Tensor& projmatrix,
    float tan_fovx,
    float tan_fovy,
    const torch::Tensor& dL_dout_color,
    const torch::Tensor& dL_dout_depth,
    const torch::Tensor& sh_dc,
    const torch::Tensor& sh_rest,
    int degree,
    const torch::Tensor& campos,
    bool fast_exp,
    const torch::Tensor& points_xy_image,
    const torch::Tensor& depths,
    const torch::Tensor& cov3Ds,
    const torch::Tensor& rgb,
    const torch::Tensor& clamped,
    const torch::Tensor& conic_opacity,
    const torch::Tensor& neg_log_thresh,
    const torch::Tensor& final_T,
    const torch::Tensor& n_contrib,
    const torch::Tensor& ranges,
    const torch::Tensor& sorted_tiles,
    const torch::Tensor& point_list
) {
    const int P = (int)means3D.size(0);
    const int H = (int)dL_dout_color.size(1);
    const int W = (int)dL_dout_color.size(2);
    const bool split_sh = (sh_rest.numel() > 0);
    const int M_rest = split_sh ? (int)sh_rest.size(1) : 0;
    const int M = split_sh ? (1 + M_rest) : ((sh_dc.numel() > 0) ? (int)sh_dc.size(1) : 0);
    const int grid_x = (W + BLOCK_X - 1) / BLOCK_X;
    const int grid_y = (H + BLOCK_Y - 1) / BLOCK_Y;
    const int num_tiles = grid_x * grid_y;
    const float focal_y = H / (2.0f * tan_fovy);
    const float focal_x = W / (2.0f * tan_fovx);
    auto stream = at::cuda::getCurrentCUDAStream();

    auto fopts = means3D.options();
    auto empty_zero_f = [&](at::IntArrayRef shape) {
        auto t = torch::empty(shape, fopts);
        if (t.numel() > 0) cudaMemsetAsync(t.data_ptr<float>(), 0, (size_t)t.numel() * sizeof(float), stream);
        return t;
    };

    const bool need_cov3d_grad = (cov3D_precomp.numel() > 0);
    const bool need_col_grad = (colors_precomp.numel() > 0);
    auto& ws = get_ws_v3();
    ws.ensure_bwd_P(P, fopts);
    if (P > 0) cudaMemsetAsync(ws.bwd_internal.data_ptr<float>(), 0, (size_t)P * 7 * sizeof(float), stream);
    float* dL_dconic_ptr = ws.bwd_internal.data_ptr<float>();
    auto dL_dcolors = need_col_grad ? empty_zero_f({P, 3}) : ws.bwd_internal.narrow(0, (int64_t)P * 4, (int64_t)P * 3).view({P, 3});
    auto dL_dcov3D = need_cov3d_grad ? empty_zero_f({P, 6}) : torch::empty({0}, fopts);

    // Pack the 5 output Gaussian grads into ONE flat zeroed buffer (16-byte aligned slices!) -> 1 alloc + 1 memset!
    int64_t p_pad = ((int64_t)P + 3LL) & ~3LL;
    bool has_sc = (scales.numel() > 0);
    bool has_rot = (rotations.numel() > 0);
    int64_t total_out_f = p_pad * (3 + 1 + 3 + (has_sc ? 3 : 0) + (has_rot ? 4 : 0));
    auto out_pack = torch::empty({total_out_f}, fopts);
    if (total_out_f > 0) cudaMemsetAsync(out_pack.data_ptr<float>(), 0, (size_t)total_out_f * sizeof(float), stream);
    int64_t off_f = 0;
    auto dL_dmean2D    = out_pack.narrow(0, off_f, (int64_t)P * 3).view({P, 3}); off_f += p_pad * 3;
    auto dL_dopacity   = out_pack.narrow(0, off_f, (int64_t)P * 1).view({P, 1}); off_f += p_pad * 1;
    auto dL_dmeans3D   = out_pack.narrow(0, off_f, (int64_t)P * 3).view({P, 3}); off_f += p_pad * 3;
    auto dL_dscales    = has_sc  ? out_pack.narrow(0, off_f, (int64_t)P * 3).view({P, 3}) : torch::empty({0}, fopts); if (has_sc) off_f += p_pad * 3;
    auto dL_drotations = has_rot ? out_pack.narrow(0, off_f, (int64_t)P * 4).view({P, 4}) : torch::empty({0}, fopts);

    auto dL_dsh_dc = (sh_dc.numel() > 0) ? empty_zero_f(sh_dc.sizes()) : torch::empty({0}, fopts);
    auto dL_dsh_rest = split_sh ? empty_zero_f(sh_rest.sizes()) : torch::empty({0}, fopts);

    if (P == 0 || point_list.numel() == 0) {
        return {dL_dmean2D, dL_dcolors, dL_dopacity, dL_dmeans3D, dL_dcov3D, dL_dsh_dc, dL_dsh_rest, dL_dscales, dL_drotations};
    }

    bool has_depth_grad = (dL_dout_depth.numel() > 0);
    auto dL_ddepths = has_depth_grad ? empty_zero_f({P}) : torch::empty({0}, fopts);
    auto dL_col_c = dL_dout_color.is_contiguous() ? dL_dout_color : dL_dout_color.contiguous();
    auto dL_dep_c = has_depth_grad ? (dL_dout_depth.is_contiguous() ? dL_dout_depth : dL_dout_depth.contiguous()) : dL_dout_depth;

    auto launch_bwd = [&](auto has_dep_tag, auto fast_exp_tag) {
        fast_render_bwd_v3_kernel<decltype(has_dep_tag)::value, decltype(fast_exp_tag)::value><<<num_tiles, BLOCK_SIZE, 0, stream>>>(
            sorted_tiles.data_ptr<uint32_t>(),
            reinterpret_cast<const uint2*>(ranges.data_ptr<uint32_t>()),
            point_list.data_ptr<uint32_t>(),
            W, H, grid_x,
            bg.data_ptr<float>(),
            reinterpret_cast<const float2*>(points_xy_image.data_ptr<float>()),
            reinterpret_cast<const float4*>(conic_opacity.data_ptr<float>()),
            neg_log_thresh.data_ptr<float>(),
            rgb.data_ptr<float>(),
            depths.data_ptr<float>(),
            final_T.data_ptr<float>(),
            n_contrib.data_ptr<uint32_t>(),
            dL_col_c.data_ptr<float>(),
            has_depth_grad ? dL_dep_c.data_ptr<float>() : nullptr,
            dL_dmean2D.data_ptr<float>(),
            dL_dconic_ptr,
            dL_dopacity.data_ptr<float>(),
            dL_dcolors.data_ptr<float>(),
            has_depth_grad ? dL_ddepths.data_ptr<float>() : nullptr
        );
    };
    if (has_depth_grad) {
        if (fast_exp) launch_bwd(std::true_type{}, std::true_type{});
        else          launch_bwd(std::true_type{}, std::false_type{});
    } else {
        if (fast_exp) launch_bwd(std::false_type{}, std::true_type{});
        else          launch_bwd(std::false_type{}, std::false_type{});
    }

    // Split backward: 1t/Gaussian Cov2D+Scale+Rot (100% active) -> 16t/Gaussian coalesced SH (100% active)
    int pre_blocks = (P + 255) / 256;
    fast_cov2d_scale_rot_bwd_v3_kernel<<<pre_blocks, 256, 0, stream>>>(
        P,
        means3D.data_ptr<float>(),
        radii.data_ptr<int>(),
        cov3Ds.data_ptr<float>(),
        has_sc ? scales.data_ptr<float>() : nullptr,
        has_rot ? rotations.data_ptr<float>() : nullptr,
        scale_modifier,
        focal_x, focal_y, tan_fovx, tan_fovy,
        viewmatrix.data_ptr<float>(),
        projmatrix.data_ptr<float>(),
        dL_dconic_ptr,
        dL_dmean2D.data_ptr<float>(),
        has_depth_grad ? dL_ddepths.data_ptr<float>() : nullptr,
        dL_dmeans3D.data_ptr<float>(),
        need_cov3d_grad ? dL_dcov3D.data_ptr<float>() : nullptr,
        has_sc ? dL_dscales.data_ptr<float>() : nullptr,
        has_rot ? dL_drotations.data_ptr<float>() : nullptr
    );

    if (sh_dc.numel() > 0) {
        int sh_blocks = (P * 16 + 255) / 256;
        fast_sh_bwd_v3_kernel<<<sh_blocks, 256, 0, stream>>>(
            P, degree, M, M_rest,
            means3D.data_ptr<float>(),
            radii.data_ptr<int>(),
            sh_dc.data_ptr<float>(),
            split_sh ? sh_rest.data_ptr<float>() : nullptr,
            clamped.data_ptr<uint8_t>(),
            campos.data_ptr<float>(),
            dL_dcolors.data_ptr<float>(),
            dL_dmeans3D.data_ptr<float>(),
            dL_dsh_dc.data_ptr<float>(),
            split_sh ? dL_dsh_rest.data_ptr<float>() : nullptr
        );
    }

    return {dL_dmean2D, dL_dcolors, dL_dopacity, dL_dmeans3D, dL_dcov3D, dL_dsh_dc, dL_dsh_rest, dL_dscales, dL_drotations};
}

struct FastRasterizeSplitSHV3CppFn : public torch::autograd::Function<FastRasterizeSplitSHV3CppFn> {
    static torch::autograd::variable_list forward(
        torch::autograd::AutogradContext* ctx,
        const torch::Tensor& means3D,
        const torch::Tensor& means2D,
        const torch::Tensor& sh_dc,
        const torch::Tensor& sh_rest,
        const torch::Tensor& colors_precomp,
        const torch::Tensor& opacities,
        const torch::Tensor& scales,
        const torch::Tensor& rotations,
        const torch::Tensor& cov3Ds_precomp,
        const torch::Tensor& bg,
        const torch::Tensor& viewmatrix,
        const torch::Tensor& projmatrix,
        const torch::Tensor& campos,
        double scale_modifier,
        double tan_fovx,
        double tan_fovy,
        int64_t image_height,
        int64_t image_width,
        int64_t sh_degree,
        bool fast_exp
    ) {
        ctx->set_materialize_grads(false);
        auto contig = [](const torch::Tensor& t) {
            return (t.numel() > 0 && !t.is_contiguous()) ? t.contiguous() : t;
        };
        auto m3_t = contig(means3D);
        auto dc_t = contig(sh_dc);
        auto rs_t = contig(sh_rest);
        auto col_t = contig(colors_precomp);
        auto opa_t = contig(opacities);
        auto sc_t = contig(scales);
        auto rot_t = contig(rotations);
        auto cov_t = contig(cov3Ds_precomp);
        auto bg_c = contig(bg);
        auto view_c = contig(viewmatrix);
        auto proj_c = contig(projmatrix);
        auto cam_c = contig(campos);

        torch::Tensor vis_filter;
        auto res = fast_rasterize_forward_v3_impl(
            bg_c, m3_t, col_t, opa_t, sc_t, rot_t,
            (float)scale_modifier, cov_t, view_c, proj_c,
            (float)tan_fovx, (float)tan_fovy,
            (int)image_height, (int)image_width,
            dc_t, rs_t, (int)sh_degree, cam_c, fast_exp,
            &vis_filter
        );
        auto color = res[0];
        auto radii = res[1];
        auto depth = res[2];
        ctx->mark_non_differentiable({radii, vis_filter});

        ctx->saved_data["scale_modifier"] = scale_modifier;
        ctx->saved_data["tan_fovx"] = tan_fovx;
        ctx->saved_data["tan_fovy"] = tan_fovy;
        ctx->saved_data["image_height"] = image_height;
        ctx->saved_data["image_width"] = image_width;
        ctx->saved_data["sh_degree"] = sh_degree;
        ctx->saved_data["fast_exp"] = fast_exp;
        ctx->saved_data["has_dc"] = (sh_dc.numel() > 0);
        ctx->saved_data["has_rest"] = (sh_rest.numel() > 0);
        ctx->saved_data["has_col"] = (colors_precomp.numel() > 0);
        ctx->saved_data["has_sc"] = (scales.numel() > 0);
        ctx->saved_data["has_rot"] = (rotations.numel() > 0);
        ctx->saved_data["has_cov"] = (cov3Ds_precomp.numel() > 0);

        torch::autograd::variable_list to_save;
        to_save.reserve(24);
        to_save.push_back(bg_c);
        to_save.push_back(view_c);
        to_save.push_back(proj_c);
        to_save.push_back(cam_c);
        to_save.push_back(col_t);
        to_save.push_back(m3_t);
        to_save.push_back(sc_t);
        to_save.push_back(rot_t);
        to_save.push_back(cov_t);
        to_save.push_back(radii);
        to_save.push_back(dc_t);
        to_save.push_back(rs_t);
        for (size_t i = 3; i < res.size(); ++i) to_save.push_back(res[i]);
        ctx->save_for_backward(to_save);

        return {color, radii, depth, vis_filter};
    }

    static torch::autograd::variable_list backward(
        torch::autograd::AutogradContext* ctx,
        torch::autograd::variable_list grad_outputs
    ) {
        auto saved = ctx->get_saved_variables();
        const auto& bg_c = saved[0];
        const auto& view_c = saved[1];
        const auto& proj_c = saved[2];
        const auto& cam_c = saved[3];
        const auto& col_t = saved[4];
        const auto& m3_t = saved[5];
        const auto& sc_t = saved[6];
        const auto& rot_t = saved[7];
        const auto& cov_t = saved[8];
        const auto& radii = saved[9];
        const auto& dc_t = saved[10];
        const auto& rs_t = saved[11];

        int64_t H = ctx->saved_data["image_height"].toInt();
        int64_t W = ctx->saved_data["image_width"].toInt();
        torch::Tensor g_col = grad_outputs[0].defined()
            ? grad_outputs[0]
            : torch::zeros({3, H, W}, m3_t.options());
        torch::Tensor g_dep = (grad_outputs.size() > 2 && grad_outputs[2].defined() && grad_outputs[2].numel() > 0)
            ? grad_outputs[2]
            : torch::empty({0}, m3_t.options());

        auto bwd = fast_rasterize_backward_v3(
            bg_c, m3_t, radii, col_t, sc_t, rot_t,
            (float)ctx->saved_data["scale_modifier"].toDouble(),
            cov_t, view_c, proj_c,
            (float)ctx->saved_data["tan_fovx"].toDouble(),
            (float)ctx->saved_data["tan_fovy"].toDouble(),
            g_col, g_dep, dc_t, rs_t,
            (int)ctx->saved_data["sh_degree"].toInt(),
            cam_c,
            ctx->saved_data["fast_exp"].toBool(),
            saved[12], saved[13], saved[14], saved[15], saved[16], saved[17],
            saved[18], saved[19], saved[20], saved[21], saved[22], saved[23]
        );

        torch::Tensor undef;
        return {
            bwd[3],                                                    // means3D
            bwd[0],                                                    // means2D
            ctx->saved_data["has_dc"].toBool() ? bwd[5] : undef,       // sh_dc
            ctx->saved_data["has_rest"].toBool() ? bwd[6] : undef,     // sh_rest
            ctx->saved_data["has_col"].toBool() ? bwd[1] : undef,      // colors_precomp
            bwd[2],                                                    // opacities
            ctx->saved_data["has_sc"].toBool() ? bwd[7] : undef,       // scales
            ctx->saved_data["has_rot"].toBool() ? bwd[8] : undef,      // rotations
            ctx->saved_data["has_cov"].toBool() ? bwd[4] : undef,      // cov3Ds_precomp
            undef, undef, undef, undef,                                // bg, view, proj, campos
            undef, undef, undef, undef, undef, undef, undef            // scalars
        };
    }
};

std::vector<torch::Tensor> rasterize_split_sh_v3_autograd(
    const torch::Tensor& means3D,
    const torch::Tensor& means2D,
    const torch::Tensor& sh_dc,
    const torch::Tensor& sh_rest,
    const torch::Tensor& colors_precomp,
    const torch::Tensor& opacities,
    const torch::Tensor& scales,
    const torch::Tensor& rotations,
    const torch::Tensor& cov3Ds_precomp,
    const torch::Tensor& bg,
    const torch::Tensor& viewmatrix,
    const torch::Tensor& projmatrix,
    const torch::Tensor& campos,
    double scale_modifier,
    double tan_fovx,
    double tan_fovy,
    int64_t image_height,
    int64_t image_width,
    int64_t sh_degree,
    bool fast_exp
) {
    return FastRasterizeSplitSHV3CppFn::apply(
        means3D, means2D, sh_dc, sh_rest, colors_precomp, opacities,
        scales, rotations, cov3Ds_precomp, bg, viewmatrix, projmatrix, campos,
        scale_modifier, tan_fovx, tan_fovy, image_height, image_width, sh_degree, fast_exp
    );
}

// ============================================================================
// Part 4 (Round 10): Fast Rasterizer v4
//   - Cache-line-packed RenderGaussian (3x float4 = 48B: xy_thr_ext, con_o, rgbd)
//   - Zero-smem, zero-__syncthreads(), register-shuffle 8x4 warp-independent fwd & bwd
//   - 2 independent warps/CTA (64 threads): 48 warps/SM fwd, 32 warps/SM bwd, minimal tail skew
//   - Exact per-warp warp_max_contrib in bwd and per-warp saturation exit in fwd
// ============================================================================

struct __align__(16) RenderGaussian {
    float4 xy_thr_ext; // (xy.x, xy.y, neg_log_thresh, __uint_as_float(packed_ext_xy))
    float4 con_o;      // (conic.x, conic.y, conic.z, opacity)
    float4 rgbd;       // (r, g, b, depth)
};

__global__ void fast_preprocess_fwd_v4_kernel(
    int P, int D, int M,
    const float* __restrict__ orig_points,
    const float* __restrict__ scales,
    float scale_modifier,
    const float* __restrict__ rotations,
    const float* __restrict__ opacities,
    const float* __restrict__ shs,
    const float* __restrict__ sh_rest,
    int M_rest,
    const float* __restrict__ colors_precomp,
    const float* __restrict__ cov3D_precomp,
    const float* __restrict__ viewmatrix,
    const float* __restrict__ projmatrix,
    const float* __restrict__ cam_pos_ptr,
    int W, int H,
    float tan_fovx, float tan_fovy,
    float focal_x, float focal_y,
    int grid_x, int grid_y,
    int* __restrict__ radii,
    RenderGaussian* __restrict__ rgs,
    float* __restrict__ cov3Ds,
    uint8_t* __restrict__ clamped,
    uint32_t* __restrict__ tiles_touched,
    int4* __restrict__ tight_rects,
    uint64_t* __restrict__ tile_masks,
    bool* __restrict__ vis_filter
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P) return;

    radii[idx] = 0;
    if (vis_filter != nullptr) vis_filter[idx] = false;
    tiles_touched[idx] = 0;
    tile_masks[idx] = 0ULL;

    float3 p_orig = make_float3(orig_points[3 * idx], orig_points[3 * idx + 1], orig_points[3 * idx + 2]);
    float3 p_view = transformPoint4x3(p_orig, viewmatrix);
    if (p_view.z <= 0.2f) return;

    float4 p_hom = transformPoint4x4(p_orig, projmatrix);
    float p_w = 1.0f / (p_hom.w + 0.0000001f);
    float3 p_proj = make_float3(p_hom.x * p_w, p_hom.y * p_w, p_hom.z * p_w);

    float* cov3D;
    if (cov3D_precomp != nullptr) {
        cov3D = const_cast<float*>(cov3D_precomp + 6 * idx);
    } else {
        float3 sc = make_float3(scales[3 * idx], scales[3 * idx + 1], scales[3 * idx + 2]);
        float4 rot = make_float4(rotations[4 * idx], rotations[4 * idx + 1], rotations[4 * idx + 2], rotations[4 * idx + 3]);
        computeCov3D_device(sc, scale_modifier, rot, cov3Ds + 6 * idx);
        cov3D = cov3Ds + 6 * idx;
    }

    float3 cov = computeCov2D_device(p_orig, focal_x, focal_y, tan_fovx, tan_fovy, cov3D, viewmatrix);
    float det = cov.x * cov.z - cov.y * cov.y;
    if (det == 0.0f) return;
    float det_inv = 1.0f / det;
    float3 conic = make_float3(cov.z * det_inv, -cov.y * det_inv, cov.x * det_inv);

    float mid = 0.5f * (cov.x + cov.z);
    float disc = sqrtf(fmaxf(0.1f, mid * mid - det));
    float lambda1 = mid + disc;
    float lambda2 = mid - disc;
    int my_radius = (int)ceilf(3.0f * sqrtf(fmaxf(lambda1, lambda2)));
    float2 point_image = make_float2(ndc2Pix(p_proj.x, W), ndc2Pix(p_proj.y, H));

    int rmin_x = min(grid_x, max(0, (int)((point_image.x - my_radius) / BLOCK_X)));
    int rmin_y = min(grid_y, max(0, (int)((point_image.y - my_radius) / BLOCK_Y)));
    int rmax_x = min(grid_x, max(0, (int)((point_image.x + my_radius + BLOCK_X - 1) / BLOCK_X)));
    int rmax_y = min(grid_y, max(0, (int)((point_image.y + my_radius + BLOCK_Y - 1) / BLOCK_Y)));
    if ((rmax_x - rmin_x) * (rmax_y - rmin_y) == 0) return;

    float3 col;
    if (colors_precomp == nullptr) {
        float3 campos = make_float3(cam_pos_ptr[0], cam_pos_ptr[1], cam_pos_ptr[2]);
        col = computeColorFromSH_device(idx, D, M, p_orig, campos, shs, sh_rest, M_rest, clamped);
    } else {
        col = make_float3(colors_precomp[3 * idx + 0], colors_precomp[3 * idx + 1], colors_precomp[3 * idx + 2]);
    }

    float opa = opacities[idx];
    radii[idx] = my_radius;
    if (vis_filter != nullptr) vis_filter[idx] = (my_radius > 0);
    rgs[idx].con_o = make_float4(conic.x, conic.y, conic.z, opa);
    rgs[idx].rgbd = make_float4(col.x, col.y, col.z, p_view.z);

    if (opa < (1.0f / 255.0f)) {
        rgs[idx].xy_thr_ext = make_float4(point_image.x, point_image.y, 1.0f, 0.0f);
        tight_rects[idx] = make_int4(0, 0, 0, 0);
        return;
    }

    float t_thresh = 2.0f * logf(255.0f * opa) + 1e-4f;
    float neg_thr = -0.5f * t_thresh;

    float raw_ext_x = sqrtf(fmaxf(0.0f, t_thresh * cov.x));
    float raw_ext_y = sqrtf(fmaxf(0.0f, t_thresh * cov.z));
    uint32_t ex_u = min(65535U, (uint32_t)ceilf(raw_ext_x) + 1U);
    uint32_t ey_u = min(65535U, (uint32_t)ceilf(raw_ext_y) + 1U);
    uint32_t pext = ex_u | (ey_u << 16);
    rgs[idx].xy_thr_ext = make_float4(point_image.x, point_image.y, neg_thr, __uint_as_float(pext));

    float ext_x = fminf((float)my_radius, ceilf(raw_ext_x));
    float ext_y = fminf((float)my_radius, ceilf(raw_ext_y));

    int tmin_x = min(grid_x, max(0, (int)floorf((point_image.x - ext_x) / (float)BLOCK_X)));
    int tmin_y = min(grid_y, max(0, (int)floorf((point_image.y - ext_y) / (float)BLOCK_Y)));
    int tmax_x = min(grid_x, max(0, (int)floorf((point_image.x + ext_x) / (float)BLOCK_X) + 1));
    int tmax_y = min(grid_y, max(0, (int)floorf((point_image.y + ext_y) / (float)BLOCK_Y) + 1));
    tmin_x = max(tmin_x, rmin_x);
    tmin_y = max(tmin_y, rmin_y);
    tmax_x = min(tmax_x, rmax_x);
    tmax_y = min(tmax_y, rmax_y);

    if (tmin_x >= tmax_x || tmin_y >= tmax_y) {
        tight_rects[idx] = make_int4(0, 0, 0, 0);
        return;
    }

    int rw = tmax_x - tmin_x;
    int rh = tmax_y - tmin_y;
    int rect_tiles = rw * rh;
    uint32_t count = 0;
    uint64_t mask = 0ULL;

    if (rect_tiles <= 2) {
        count = (uint32_t)rect_tiles;
        mask = (1ULL << rect_tiles) - 1ULL;
    } else if (rect_tiles <= 64) {
        int bit = 0;
        for (int ty = tmin_y; ty < tmax_y; ++ty) {
            for (int tx = tmin_x; tx < tmax_x; ++tx, ++bit) {
                if (tile_intersects_ellipse(point_image.x, point_image.y, tx, ty, conic.x, conic.y, conic.z, t_thresh)) {
                    mask |= (1ULL << bit);
                    ++count;
                }
            }
        }
    } else {
        float det_c = conic.x * conic.z - conic.y * conic.y;
        float inv_a = 1.0f / conic.x;
        float y_xmin = (conic.y / conic.z) * raw_ext_x;
        for (int ty = tmin_y; ty < tmax_y; ++ty) {
            int tx_lo, tx_hi;
            if (ellipse_row_tile_span(point_image.x, point_image.y, ty, conic.x, conic.y, conic.z, det_c, inv_a, y_xmin, t_thresh, tmin_x, tmax_x, tx_lo, tx_hi)) {
                count += (uint32_t)(tx_hi - tx_lo + 1);
            }
        }
    }
    tiles_touched[idx] = count;
    tight_rects[idx] = make_int4(tmin_x, tmin_y, tmax_x, tmax_y);
    tile_masks[idx] = mask;
}

__global__ void fast_duplicate_with_keys_v4_kernel(
    int P,
    const RenderGaussian* __restrict__ rgs,
    const int4* __restrict__ tight_rects,
    const uint64_t* __restrict__ tile_masks,
    const uint32_t* __restrict__ offsets,
    int grid_x,
    uint64_t* __restrict__ keys_unsorted,
    uint32_t* __restrict__ values_unsorted
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P) return;

    uint32_t off = (idx == 0) ? 0 : offsets[idx - 1];
    uint32_t end_off = offsets[idx];
    if (off == end_off) return;

    int4 rect = tight_rects[idx];
    int tmin_x = rect.x, tmin_y = rect.y, tmax_x = rect.z, tmax_y = rect.w;
    int rw = tmax_x - tmin_x;
    int rh = tmax_y - tmin_y;
    int rect_tiles = rw * rh;

    uint32_t depth_bits = __float_as_uint(rgs[idx].rgbd.w);
    if (rect_tiles <= 64) {
        uint64_t mask = tile_masks[idx];
        while (mask) {
            int bit = __ffsll((long long)mask) - 1;
            mask &= (mask - 1ULL);
            int dy = bit / rw;
            int dx = bit - dy * rw;
            uint64_t tile_id = (uint64_t)((tmin_y + dy) * grid_x + (tmin_x + dx));
            keys_unsorted[off] = (tile_id << 32) | (uint64_t)depth_bits;
            values_unsorted[off] = (uint32_t)idx;
            ++off;
        }
    } else {
        float4 g0 = rgs[idx].xy_thr_ext;
        float4 con_o = rgs[idx].con_o;
        float t_thresh = -2.0f * g0.z;
        float det_c = con_o.x * con_o.z - con_o.y * con_o.y;
        float inv_a = 1.0f / con_o.x;
        float raw_ext_x = sqrtf(fmaxf(0.0f, t_thresh * con_o.z / det_c));
        float y_xmin = (con_o.y / con_o.z) * raw_ext_x;
        for (int ty = tmin_y; ty < tmax_y; ++ty) {
            int tx_lo, tx_hi;
            if (ellipse_row_tile_span(g0.x, g0.y, ty, con_o.x, con_o.y, con_o.z, det_c, inv_a, y_xmin, t_thresh, tmin_x, tmax_x, tx_lo, tx_hi)) {
                uint64_t row_base = (uint64_t)(ty * grid_x);
                for (int tx = tx_lo; tx <= tx_hi; ++tx) {
                    uint64_t tile_id = row_base + (uint64_t)tx;
                    keys_unsorted[off] = (tile_id << 32) | (uint64_t)depth_bits;
                    values_unsorted[off] = (uint32_t)idx;
                    ++off;
                }
            }
        }
    }
}

template <bool FAST_EXP>
__global__ void __launch_bounds__(64, 24)
fast_render_fwd_v4_kernel(
    const uint32_t* __restrict__ sorted_tile_ids,
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ point_list,
    int W, int H, int grid_x, int num_tiles,
    const RenderGaussian* __restrict__ rgs,
    const float* __restrict__ bg_color,
    float* __restrict__ final_T,
    uint32_t* __restrict__ n_contrib,
    float* __restrict__ out_color,
    float* __restrict__ out_depth
) {
    uint32_t global_warp = (blockIdx.x << 1) + (threadIdx.x >> 5);
    uint32_t tile_idx = global_warp >> 3;
    if (tile_idx >= (uint32_t)num_tiles) return;
    uint32_t sub_w = global_warp & 7U;
    uint32_t lane = threadIdx.x & 31;

    uint32_t tile_id = sorted_tile_ids[tile_idx];
    uint2 range = ranges[tile_id];
    uint32_t ty = tile_id / (uint32_t)grid_x;
    uint32_t tx = tile_id - ty * (uint32_t)grid_x;

    uint32_t wx0 = tx * BLOCK_X + ((sub_w & 1U) << 3);
    uint32_t wy0 = ty * BLOCK_Y + ((sub_w >> 1) << 2);
    uint32_t pix_x = wx0 + (lane & 7U);
    uint32_t pix_y = wy0 + (lane >> 3);
    bool inside = (pix_x < (uint32_t)W) && (pix_y < (uint32_t)H);
    uint32_t pix_id = W * pix_y + pix_x;
    float2 pixf = make_float2((float)pix_x, (float)pix_y);

    float fx0 = (float)wx0, fx1 = fx0 + 8.0f;
    float fy0 = (float)wy0, fy1 = fy0 + 4.0f;

    float T = 1.0f;
    uint32_t last_contributor = 0;
    float C0 = 0.0f, C1 = 0.0f, C2 = 0.0f, D_acc = 0.0f;
    bool done = !inside;

    uint32_t total = (range.y > range.x) ? (range.y - range.x) : 0U;
    for (uint32_t base = 0; base < total; base += 32U) {
        if (__all_sync(0xffffffff, done)) break;
        uint32_t j_lane = base + lane;
        bool keep = false;
        float4 l_g0 = make_float4(0.0f, 0.0f, 1.0f, 0.0f);
        float4 l_con = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 l_rgbd = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (j_lane < total) {
            int cid = (int)point_list[range.x + j_lane];
            l_g0 = __ldg(&rgs[cid].xy_thr_ext);
            uint32_t pext = __float_as_uint(l_g0.w);
            if (pext != 0U) {
                float ex = (float)(pext & 0xFFFFU);
                float ey = (float)(pext >> 16);
                keep = (l_g0.x - ex < fx1) && (l_g0.x + ex >= fx0)
                    && (l_g0.y - ey < fy1) && (l_g0.y + ey >= fy0);
                if (keep) {
                    l_con = __ldg(&rgs[cid].con_o);
                    l_rgbd = __ldg(&rgs[cid].rgbd);
                }
            }
        }
        uint32_t active = __ballot_sync(0xffffffff, keep);
        while (active) {
            int bit = __ffs((int)active) - 1;
            active &= (active - 1U);
            float xyx = __shfl_sync(0xffffffff, l_g0.x, bit);
            float xyy = __shfl_sync(0xffffffff, l_g0.y, bit);
            float thr = __shfl_sync(0xffffffff, l_g0.z, bit);
            float cx  = __shfl_sync(0xffffffff, l_con.x, bit);
            float cy  = __shfl_sync(0xffffffff, l_con.y, bit);
            float cz  = __shfl_sync(0xffffffff, l_con.z, bit);
            float opa = __shfl_sync(0xffffffff, l_con.w, bit);
            float cr  = __shfl_sync(0xffffffff, l_rgbd.x, bit);
            float cg  = __shfl_sync(0xffffffff, l_rgbd.y, bit);
            float cb  = __shfl_sync(0xffffffff, l_rgbd.z, bit);
            float cd  = __shfl_sync(0xffffffff, l_rgbd.w, bit);
            if (!done) {
                float dx = xyx - pixf.x;
                float dy = xyy - pixf.y;
                float power = -0.5f * (cx * dx * dx + cz * dy * dy) - cy * dx * dy;
                if (power <= 0.0f && power >= thr) {
                    float alpha = fminf(0.99f, opa * (FAST_EXP ? __expf(power) : expf(power)));
                    if (alpha >= 1.0f / 255.0f) {
                        float test_T = T * (1.0f - alpha);
                        if (test_T < 0.0001f) {
                            done = true;
                        } else {
                            float w = alpha * T;
                            C0 += cr * w;
                            C1 += cg * w;
                            C2 += cb * w;
                            D_acc += cd * w;
                            T = test_T;
                            last_contributor = base + (uint32_t)bit + 1U;
                        }
                    }
                }
            }
        }
    }

    if (inside) {
        final_T[pix_id] = T;
        n_contrib[pix_id] = last_contributor;
        out_color[0 * H * W + pix_id] = C0 + T * bg_color[0];
        out_color[1 * H * W + pix_id] = C1 + T * bg_color[1];
        out_color[2 * H * W + pix_id] = C2 + T * bg_color[2];
        out_depth[pix_id] = D_acc;
    }
}

template <bool HAS_DEPTH_GRAD, bool FAST_EXP>
__global__ void __launch_bounds__(64, 16)
fast_render_bwd_v4_kernel(
    const uint32_t* __restrict__ sorted_tile_ids,
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ point_list,
    int W, int H, int grid_x, int num_tiles,
    const float* __restrict__ bg_color,
    const RenderGaussian* __restrict__ rgs,
    const float* __restrict__ final_Ts,
    const uint32_t* __restrict__ n_contrib,
    const float* __restrict__ dL_dpixels,
    const float* __restrict__ dL_ddepth_img,
    float* __restrict__ dL_dmean2D,
    float* __restrict__ dL_dconic2D,
    float* __restrict__ dL_dopacity,
    float* __restrict__ dL_dcolors,
    float* __restrict__ dL_ddepths
) {
    uint32_t global_warp = (blockIdx.x << 1) + (threadIdx.x >> 5);
    uint32_t tile_idx = global_warp >> 3;
    if (tile_idx >= (uint32_t)num_tiles) return;
    uint32_t sub_w = global_warp & 7U;
    uint32_t lane = threadIdx.x & 31;

    uint32_t tile_id = sorted_tile_ids[tile_idx];
    uint2 range = ranges[tile_id];
    if (range.x >= range.y) return;

    uint32_t ty = tile_id / (uint32_t)grid_x;
    uint32_t tx = tile_id - ty * (uint32_t)grid_x;

    uint32_t wx0 = tx * BLOCK_X + ((sub_w & 1U) << 3);
    uint32_t wy0 = ty * BLOCK_Y + ((sub_w >> 1) << 2);
    uint32_t pix_x = wx0 + (lane & 7U);
    uint32_t pix_y = wy0 + (lane >> 3);
    bool inside = (pix_x < (uint32_t)W) && (pix_y < (uint32_t)H);
    uint32_t pix_id = W * pix_y + pix_x;
    float2 pixf = make_float2((float)pix_x, (float)pix_y);

    uint32_t last_contributor = inside ? n_contrib[pix_id] : 0U;
    uint32_t wmax = warp_reduce_max(last_contributor);
    uint32_t warp_max_contrib = __shfl_sync(0xffffffff, wmax, 0);
    if (warp_max_contrib == 0U) return;

    uint32_t eff_end = min(range.y, range.x + warp_max_contrib);
    uint32_t toDo = eff_end - range.x;

    float fx0 = (float)wx0, fx1 = fx0 + 8.0f;
    float fy0 = (float)wy0, fy1 = fy0 + 4.0f;

    const float T_final = inside ? final_Ts[pix_id] : 0.0f;
    float T = T_final;
    float dL_dpix0 = inside ? dL_dpixels[0 * H * W + pix_id] : 0.0f;
    float dL_dpix1 = inside ? dL_dpixels[1 * H * W + pix_id] : 0.0f;
    float dL_dpix2 = inside ? dL_dpixels[2 * H * W + pix_id] : 0.0f;
    float dL_dd = (HAS_DEPTH_GRAD && inside) ? dL_ddepth_img[pix_id] : 0.0f;

    float last_alpha = 0.0f;
    float last_c0 = 0.0f, last_c1 = 0.0f, last_c2 = 0.0f;
    float accum_r0 = 0.0f, accum_r1 = 0.0f, accum_r2 = 0.0f;
    float last_depth = 0.0f, accum_depth = 0.0f;
    const float ddelx_dx = 0.5f * W, ddely_dy = 0.5f * H;
    const float bg_dot = inside ? (bg_color[0] * dL_dpix0 + bg_color[1] * dL_dpix1 + bg_color[2] * dL_dpix2) : 0.0f;

    for (uint32_t base = 0; base < toDo; base += 32U) {
        uint32_t j_lane = base + lane;
        bool keep = false;
        int l_cid = 0;
        float4 l_g0 = make_float4(0.0f, 0.0f, 1.0f, 0.0f);
        float4 l_con = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 l_rgbd = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (j_lane < toDo) {
            l_cid = (int)point_list[eff_end - 1U - j_lane];
            l_g0 = __ldg(&rgs[l_cid].xy_thr_ext);
            uint32_t pext = __float_as_uint(l_g0.w);
            if (pext != 0U) {
                float ex = (float)(pext & 0xFFFFU);
                float ey = (float)(pext >> 16);
                keep = (l_g0.x - ex < fx1) && (l_g0.x + ex >= fx0)
                    && (l_g0.y - ey < fy1) && (l_g0.y + ey >= fy0);
                if (keep) {
                    l_con = __ldg(&rgs[l_cid].con_o);
                    l_rgbd = __ldg(&rgs[l_cid].rgbd);
                }
            }
        }
        uint32_t active = __ballot_sync(0xffffffff, keep);
        while (active) {
            int bit = __ffs((int)active) - 1;
            active &= (active - 1U);
            uint32_t c_idx = toDo - 1U - (base + (uint32_t)bit);

            int gid   = __shfl_sync(0xffffffff, l_cid, bit);
            float xyx = __shfl_sync(0xffffffff, l_g0.x, bit);
            float xyy = __shfl_sync(0xffffffff, l_g0.y, bit);
            float thr = __shfl_sync(0xffffffff, l_g0.z, bit);
            float cx  = __shfl_sync(0xffffffff, l_con.x, bit);
            float cy  = __shfl_sync(0xffffffff, l_con.y, bit);
            float cz  = __shfl_sync(0xffffffff, l_con.z, bit);
            float opa = __shfl_sync(0xffffffff, l_con.w, bit);
            float cr  = __shfl_sync(0xffffffff, l_rgbd.x, bit);
            float cg  = __shfl_sync(0xffffffff, l_rgbd.y, bit);
            float cb  = __shfl_sync(0xffffffff, l_rgbd.z, bit);
            float cd  = HAS_DEPTH_GRAD ? __shfl_sync(0xffffffff, l_rgbd.w, bit) : 0.0f;

            bool contributes = false;
            float s = 0.0f, sx = 0.0f, sy = 0.0f;
            float sxx = 0.0f, sxy = 0.0f, syy = 0.0f;
            float g_c0 = 0.0f, g_c1 = 0.0f, g_c2 = 0.0f, g_dep = 0.0f;

            if (inside && c_idx < last_contributor) {
                float dx = xyx - pixf.x;
                float dy = xyy - pixf.y;
                float power = -0.5f * (cx * dx * dx + cz * dy * dy) - cy * dx * dy;
                if (power <= 0.0f && power >= thr) {
                    float G = FAST_EXP ? __expf(power) : expf(power);
                    float alpha = fminf(0.99f, opa * G);
                    if (alpha >= 1.0f / 255.0f) {
                        contributes = true;
                        float inv_1ma = FAST_EXP ? __fdividef(1.0f, 1.0f - alpha) : (1.0f / (1.0f - alpha));
                        T = T * inv_1ma;
                        float dchannel_dcolor = alpha * T;
                        accum_r0 = last_alpha * last_c0 + (1.0f - last_alpha) * accum_r0;
                        accum_r1 = last_alpha * last_c1 + (1.0f - last_alpha) * accum_r1;
                        accum_r2 = last_alpha * last_c2 + (1.0f - last_alpha) * accum_r2;
                        last_c0 = cr; last_c1 = cg; last_c2 = cb;
                        float dL_dalpha = (cr - accum_r0) * dL_dpix0
                                        + (cg - accum_r1) * dL_dpix1
                                        + (cb - accum_r2) * dL_dpix2;
                        g_c0 = dchannel_dcolor * dL_dpix0;
                        g_c1 = dchannel_dcolor * dL_dpix1;
                        g_c2 = dchannel_dcolor * dL_dpix2;
                        if constexpr (HAS_DEPTH_GRAD) {
                            accum_depth = last_alpha * last_depth + (1.0f - last_alpha) * accum_depth;
                            last_depth = cd;
                            dL_dalpha += (cd - accum_depth) * dL_dd;
                            g_dep = dchannel_dcolor * dL_dd;
                        }
                        dL_dalpha *= T;
                        last_alpha = alpha;
                        dL_dalpha += (-T_final * inv_1ma) * bg_dot;
                        s = G * dL_dalpha;
                        sx = s * dx; sy = s * dy;
                        sxx = sx * dx; sxy = sx * dy; syy = sy * dy;
                    }
                }
            }

            unsigned int mask = __ballot_sync(0xffffffff, contributes);
            if (mask == 0U) continue;
            bool single = ((mask & (mask - 1U)) == 0U);
            if (!single) {
                s = warp_reduce_sum(s); sx = warp_reduce_sum(sx); sy = warp_reduce_sum(sy);
                sxx = warp_reduce_sum(sxx); sxy = warp_reduce_sum(sxy); syy = warp_reduce_sum(syy);
                g_c0 = warp_reduce_sum(g_c0); g_c1 = warp_reduce_sum(g_c1); g_c2 = warp_reduce_sum(g_c2);
                if constexpr (HAS_DEPTH_GRAD) g_dep = warp_reduce_sum(g_dep);
            }
            if (single ? contributes : (lane == 0)) {
                float wx = opa * sx, wy = opa * sy;
                atomicAdd(&dL_dmean2D[gid * 3 + 0], (-cx * wx - cy * wy) * ddelx_dx);
                atomicAdd(&dL_dmean2D[gid * 3 + 1], (-cz * wy - cy * wx) * ddely_dy);
                atomicAdd(&dL_dconic2D[gid * 4 + 0], -0.5f * opa * sxx);
                atomicAdd(&dL_dconic2D[gid * 4 + 1], -0.5f * opa * sxy);
                atomicAdd(&dL_dconic2D[gid * 4 + 3], -0.5f * opa * syy);
                atomicAdd(&dL_dopacity[gid], s);
                atomicAdd(&dL_dcolors[gid * 3 + 0], g_c0);
                atomicAdd(&dL_dcolors[gid * 3 + 1], g_c1);
                atomicAdd(&dL_dcolors[gid * 3 + 2], g_c2);
                if constexpr (HAS_DEPTH_GRAD) atomicAdd(&dL_ddepths[gid], g_dep);
            }
        }
    }
}

std::vector<torch::Tensor> fast_rasterize_forward_v4_impl(
    const torch::Tensor& bg,
    const torch::Tensor& means3D,
    const torch::Tensor& colors_precomp,
    const torch::Tensor& opacities,
    const torch::Tensor& scales,
    const torch::Tensor& rotations,
    float scale_modifier,
    const torch::Tensor& cov3D_precomp,
    const torch::Tensor& viewmatrix,
    const torch::Tensor& projmatrix,
    float tan_fovx,
    float tan_fovy,
    int image_height,
    int image_width,
    const torch::Tensor& sh_dc,
    const torch::Tensor& sh_rest,
    int degree,
    const torch::Tensor& campos,
    bool fast_exp,
    torch::Tensor* vis_out
) {
    const int P = (int)means3D.size(0);
    const int H = image_height;
    const int W = image_width;
    const bool split_sh = (sh_rest.numel() > 0);
    const int M_rest = split_sh ? (int)sh_rest.size(1) : 0;
    const int M = split_sh ? (1 + M_rest) : ((sh_dc.numel() > 0) ? (int)sh_dc.size(1) : 0);
    const int grid_x = (W + BLOCK_X - 1) / BLOCK_X;
    const int grid_y = (H + BLOCK_Y - 1) / BLOCK_Y;
    const int num_tiles = grid_x * grid_y;
    const float focal_y = H / (2.0f * tan_fovy);
    const float focal_x = W / (2.0f * tan_fovx);
    auto stream = at::cuda::getCurrentCUDAStream();

    auto fopts = means3D.options();
    auto iopts = fopts.dtype(torch::kInt32);
    auto u32opts = fopts.dtype(torch::kUInt32);
    auto u8opts = fopts.dtype(torch::kUInt8);

    auto out_color = torch::empty({3, H, W}, fopts);
    auto out_depth = torch::empty({1, H, W}, fopts);
    auto radii = torch::empty({P}, iopts);

    int64_t p_pad = ((int64_t)P + 3LL) & ~3LL;
    bool has_pre_cov = (cov3D_precomp.numel() > 0);
    auto p_buf = torch::empty({p_pad * (has_pre_cov ? 12 : 18)}, fopts);
    auto rgs_t  = p_buf.narrow(0, 0, (int64_t)P * 12);
    auto cov3Ds = has_pre_cov ? cov3D_precomp : p_buf.narrow(0, p_pad * 12, (int64_t)P * 6).view({P, 6});
    auto clamped = torch::empty({P * 3}, u8opts);

    auto final_T = torch::empty({H, W}, fopts);
    int64_t hw = (int64_t)H * W;
    auto u32_buf = torch::empty({hw + (int64_t)num_tiles * 3}, u32opts);
    auto n_contrib    = u32_buf.narrow(0, 0, hw).view({H, W});
    auto ranges       = u32_buf.narrow(0, hw, (int64_t)num_tiles * 2).view({num_tiles, 2});
    auto sorted_tiles = u32_buf.narrow(0, hw + (int64_t)num_tiles * 2, num_tiles);
    cudaMemsetAsync(ranges.data_ptr<uint32_t>(), 0, (size_t)num_tiles * 2 * sizeof(uint32_t), stream);

    if (vis_out != nullptr) {
        *vis_out = torch::empty({P}, fopts.dtype(torch::kBool));
    }

    if (P == 0) {
        out_color.copy_(bg.view({3, 1, 1}).expand({3, H, W}));
        cudaMemsetAsync(out_depth.data_ptr<float>(), 0, (size_t)H * W * sizeof(float), stream);
        auto empty_u32 = torch::empty({0}, u32opts);
        return {out_color, radii, out_depth, rgs_t, cov3Ds, clamped, final_T, n_contrib, ranges, sorted_tiles, empty_u32};
    }

    auto& ws = get_ws_v3();
    ws.ensure_P(P, fopts);

    int pre_blocks = (P + 255) / 256;
    fast_preprocess_fwd_v4_kernel<<<pre_blocks, 256, 0, stream>>>(
        P, degree, M,
        means3D.data_ptr<float>(),
        (scales.numel() > 0) ? scales.data_ptr<float>() : nullptr,
        scale_modifier,
        (rotations.numel() > 0) ? rotations.data_ptr<float>() : nullptr,
        opacities.data_ptr<float>(),
        (sh_dc.numel() > 0) ? sh_dc.data_ptr<float>() : nullptr,
        split_sh ? sh_rest.data_ptr<float>() : nullptr,
        M_rest,
        (colors_precomp.numel() > 0) ? colors_precomp.data_ptr<float>() : nullptr,
        has_pre_cov ? cov3D_precomp.data_ptr<float>() : nullptr,
        viewmatrix.data_ptr<float>(),
        projmatrix.data_ptr<float>(),
        campos.data_ptr<float>(),
        W, H, tan_fovx, tan_fovy, focal_x, focal_y,
        grid_x, grid_y,
        radii.data_ptr<int>(),
        reinterpret_cast<RenderGaussian*>(rgs_t.data_ptr<float>()),
        cov3Ds.data_ptr<float>(),
        clamped.data_ptr<uint8_t>(),
        ws.tiles_touched.data_ptr<uint32_t>(),
        reinterpret_cast<int4*>(ws.tight_rects.data_ptr<int>()),
        ws.tile_masks.data_ptr<uint64_t>(),
        (vis_out != nullptr) ? vis_out->data_ptr<bool>() : nullptr
    );

    size_t scan_temp_bytes = 0;
    cub::DeviceScan::InclusiveSum(nullptr, scan_temp_bytes, ws.tiles_touched.data_ptr<uint32_t>(), ws.offsets.data_ptr<uint32_t>(), P, stream);
    ws.ensure_scan(scan_temp_bytes, fopts);
    cub::DeviceScan::InclusiveSum(ws.scan_temp.data_ptr(), scan_temp_bytes, ws.tiles_touched.data_ptr<uint32_t>(), ws.offsets.data_ptr<uint32_t>(), P, stream);

    uint32_t* h_nr = ws.get_pinned_counter();
    cudaMemcpyAsync(h_nr, ws.offsets.data_ptr<uint32_t>() + (P - 1), sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    uint32_t num_rendered = *h_nr;

    if (num_rendered == 0) {
        out_color.copy_(bg.view({3, 1, 1}).expand({3, H, W}));
        cudaMemsetAsync(out_depth.data_ptr<float>(), 0, (size_t)H * W * sizeof(float), stream);
        final_T.fill_(1.0f);
        cudaMemsetAsync(n_contrib.data_ptr<uint32_t>(), 0, (size_t)H * W * sizeof(uint32_t), stream);
        auto empty_u32 = torch::empty({0}, u32opts);
        return {out_color, radii, out_depth, rgs_t, cov3Ds, clamped, final_T, n_contrib, ranges, sorted_tiles, empty_u32};
    }

    ws.ensure_rendered(num_rendered, fopts);
    auto vals_sorted = torch::empty({(int64_t)num_rendered}, u32opts);

    fast_duplicate_with_keys_v4_kernel<<<pre_blocks, 256, 0, stream>>>(
        P,
        reinterpret_cast<const RenderGaussian*>(rgs_t.data_ptr<float>()),
        reinterpret_cast<const int4*>(ws.tight_rects.data_ptr<int>()),
        ws.tile_masks.data_ptr<uint64_t>(),
        ws.offsets.data_ptr<uint32_t>(),
        grid_x,
        ws.keys_unsorted.data_ptr<uint64_t>(),
        ws.vals_unsorted.data_ptr<uint32_t>()
    );

    int tile_bits = 1;
    while ((1 << tile_bits) < num_tiles) ++tile_bits;
    int end_bit = 32 + tile_bits;

    size_t sort_temp_bytes = 0;
    cub::DeviceRadixSort::SortPairs(
        nullptr, sort_temp_bytes,
        ws.keys_unsorted.data_ptr<uint64_t>(), ws.keys_sorted.data_ptr<uint64_t>(),
        ws.vals_unsorted.data_ptr<uint32_t>(), vals_sorted.data_ptr<uint32_t>(),
        (int)num_rendered, 0, end_bit, stream
    );
    ws.ensure_sort(sort_temp_bytes, fopts);
    cub::DeviceRadixSort::SortPairs(
        ws.sort_temp.data_ptr(), sort_temp_bytes,
        ws.keys_unsorted.data_ptr<uint64_t>(), ws.keys_sorted.data_ptr<uint64_t>(),
        ws.vals_unsorted.data_ptr<uint32_t>(), vals_sorted.data_ptr<uint32_t>(),
        (int)num_rendered, 0, end_bit, stream
    );

    int id_blocks = ((int)num_rendered + 255) / 256;
    fast_identify_tile_ranges_kernel<<<id_blocks, 256, 0, stream>>>(
        (int)num_rendered, ws.keys_sorted.data_ptr<uint64_t>(), reinterpret_cast<uint2*>(ranges.data_ptr<uint32_t>())
    );

    sort_tiles_by_work_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<const uint2*>(ranges.data_ptr<uint32_t>()), num_tiles, sorted_tiles.data_ptr<uint32_t>()
    );

    int fwd_blocks = num_tiles * 4;
    if (fast_exp) {
        fast_render_fwd_v4_kernel<true><<<fwd_blocks, 64, 0, stream>>>(
            sorted_tiles.data_ptr<uint32_t>(),
            reinterpret_cast<const uint2*>(ranges.data_ptr<uint32_t>()),
            vals_sorted.data_ptr<uint32_t>(),
            W, H, grid_x, num_tiles,
            reinterpret_cast<const RenderGaussian*>(rgs_t.data_ptr<float>()),
            bg.data_ptr<float>(),
            final_T.data_ptr<float>(),
            n_contrib.data_ptr<uint32_t>(),
            out_color.data_ptr<float>(),
            out_depth.data_ptr<float>()
        );
    } else {
        fast_render_fwd_v4_kernel<false><<<fwd_blocks, 64, 0, stream>>>(
            sorted_tiles.data_ptr<uint32_t>(),
            reinterpret_cast<const uint2*>(ranges.data_ptr<uint32_t>()),
            vals_sorted.data_ptr<uint32_t>(),
            W, H, grid_x, num_tiles,
            reinterpret_cast<const RenderGaussian*>(rgs_t.data_ptr<float>()),
            bg.data_ptr<float>(),
            final_T.data_ptr<float>(),
            n_contrib.data_ptr<uint32_t>(),
            out_color.data_ptr<float>(),
            out_depth.data_ptr<float>()
        );
    }

    return {out_color, radii, out_depth, rgs_t, cov3Ds, clamped, final_T, n_contrib, ranges, sorted_tiles, vals_sorted};
}

std::vector<torch::Tensor> fast_rasterize_forward_v4(
    const torch::Tensor& bg,
    const torch::Tensor& means3D,
    const torch::Tensor& colors_precomp,
    const torch::Tensor& opacities,
    const torch::Tensor& scales,
    const torch::Tensor& rotations,
    float scale_modifier,
    const torch::Tensor& cov3D_precomp,
    const torch::Tensor& viewmatrix,
    const torch::Tensor& projmatrix,
    float tan_fovx,
    float tan_fovy,
    int image_height,
    int image_width,
    const torch::Tensor& sh_dc,
    const torch::Tensor& sh_rest,
    int degree,
    const torch::Tensor& campos,
    bool fast_exp
) {
    return fast_rasterize_forward_v4_impl(
        bg, means3D, colors_precomp, opacities, scales, rotations,
        scale_modifier, cov3D_precomp, viewmatrix, projmatrix,
        tan_fovx, tan_fovy, image_height, image_width,
        sh_dc, sh_rest, degree, campos, fast_exp, nullptr
    );
}

std::vector<torch::Tensor> fast_rasterize_backward_v4(
    const torch::Tensor& bg,
    const torch::Tensor& means3D,
    const torch::Tensor& radii,
    const torch::Tensor& colors_precomp,
    const torch::Tensor& scales,
    const torch::Tensor& rotations,
    float scale_modifier,
    const torch::Tensor& cov3D_precomp,
    const torch::Tensor& viewmatrix,
    const torch::Tensor& projmatrix,
    float tan_fovx,
    float tan_fovy,
    const torch::Tensor& dL_dout_color,
    const torch::Tensor& dL_dout_depth,
    const torch::Tensor& sh_dc,
    const torch::Tensor& sh_rest,
    int degree,
    const torch::Tensor& campos,
    bool fast_exp,
    const torch::Tensor& rgs_t,
    const torch::Tensor& cov3Ds,
    const torch::Tensor& clamped,
    const torch::Tensor& final_T,
    const torch::Tensor& n_contrib,
    const torch::Tensor& ranges,
    const torch::Tensor& sorted_tiles,
    const torch::Tensor& point_list
) {
    const int P = (int)means3D.size(0);
    const int H = (int)dL_dout_color.size(1);
    const int W = (int)dL_dout_color.size(2);
    const bool split_sh = (sh_rest.numel() > 0);
    const int M_rest = split_sh ? (int)sh_rest.size(1) : 0;
    const int M = split_sh ? (1 + M_rest) : ((sh_dc.numel() > 0) ? (int)sh_dc.size(1) : 0);
    const int grid_x = (W + BLOCK_X - 1) / BLOCK_X;
    const int grid_y = (H + BLOCK_Y - 1) / BLOCK_Y;
    const int num_tiles = grid_x * grid_y;
    const float focal_y = H / (2.0f * tan_fovy);
    const float focal_x = W / (2.0f * tan_fovx);
    auto stream = at::cuda::getCurrentCUDAStream();

    auto fopts = means3D.options();
    auto empty_zero_f = [&](at::IntArrayRef shape) {
        auto t = torch::empty(shape, fopts);
        if (t.numel() > 0) cudaMemsetAsync(t.data_ptr<float>(), 0, (size_t)t.numel() * sizeof(float), stream);
        return t;
    };

    const bool need_cov3d_grad = (cov3D_precomp.numel() > 0);
    const bool need_col_grad = (colors_precomp.numel() > 0);
    auto& ws = get_ws_v3();
    ws.ensure_bwd_P(P, fopts);
    if (P > 0) cudaMemsetAsync(ws.bwd_internal.data_ptr<float>(), 0, (size_t)P * 7 * sizeof(float), stream);
    float* dL_dconic2D_ptr = ws.bwd_internal.data_ptr<float>();
    auto dL_dcolors = need_col_grad ? empty_zero_f({P, 3}) : ws.bwd_internal.narrow(0, (int64_t)P * 4, (int64_t)P * 3).view({P, 3});
    auto dL_dcov3D = need_cov3d_grad ? empty_zero_f({P, 6}) : torch::empty({0}, fopts);

    int64_t p_pad = ((int64_t)P + 3LL) & ~3LL;
    bool has_sc = (scales.numel() > 0);
    bool has_rot = (rotations.numel() > 0);
    int64_t total_out_f = p_pad * (3 + 1 + 3 + (has_sc ? 3 : 0) + (has_rot ? 4 : 0));
    auto out_pack = torch::empty({total_out_f}, fopts);
    if (total_out_f > 0) cudaMemsetAsync(out_pack.data_ptr<float>(), 0, (size_t)total_out_f * sizeof(float), stream);
    int64_t off_f = 0;
    auto dL_dmean2D    = out_pack.narrow(0, off_f, (int64_t)P * 3).view({P, 3}); off_f += p_pad * 3;
    auto dL_dopacity   = out_pack.narrow(0, off_f, (int64_t)P * 1).view({P, 1}); off_f += p_pad * 1;
    auto dL_dmeans3D   = out_pack.narrow(0, off_f, (int64_t)P * 3).view({P, 3}); off_f += p_pad * 3;
    auto dL_dscales    = has_sc  ? out_pack.narrow(0, off_f, (int64_t)P * 3).view({P, 3}) : torch::empty({0}, fopts); if (has_sc) off_f += p_pad * 3;
    auto dL_drotations = has_rot ? out_pack.narrow(0, off_f, (int64_t)P * 4).view({P, 4}) : torch::empty({0}, fopts);

    auto dL_dsh_dc = (sh_dc.numel() > 0) ? empty_zero_f(sh_dc.sizes()) : torch::empty({0}, fopts);
    auto dL_dsh_rest = split_sh ? empty_zero_f(sh_rest.sizes()) : torch::empty({0}, fopts);

    if (P == 0 || point_list.numel() == 0) {
        return {dL_dmean2D, dL_dcolors, dL_dopacity, dL_dmeans3D, dL_dcov3D, dL_dsh_dc, dL_dsh_rest, dL_dscales, dL_drotations};
    }

    bool has_depth_grad = (dL_dout_depth.numel() > 0);
    auto dL_ddepths = has_depth_grad ? empty_zero_f({P}) : torch::empty({0}, fopts);
    float* dL_ddepths_ptr = has_depth_grad ? dL_ddepths.data_ptr<float>() : nullptr;
    auto dL_col_c = dL_dout_color.is_contiguous() ? dL_dout_color : dL_dout_color.contiguous();
    auto dL_dep_c = has_depth_grad ? (dL_dout_depth.is_contiguous() ? dL_dout_depth : dL_dout_depth.contiguous()) : dL_dout_depth;

    int bwd_blocks = num_tiles * 4;
    auto launch_bwd = [&](auto has_dep_tag, auto fast_exp_tag) {
        fast_render_bwd_v4_kernel<decltype(has_dep_tag)::value, decltype(fast_exp_tag)::value><<<bwd_blocks, 64, 0, stream>>>(
            sorted_tiles.data_ptr<uint32_t>(),
            reinterpret_cast<const uint2*>(ranges.data_ptr<uint32_t>()),
            point_list.data_ptr<uint32_t>(),
            W, H, grid_x, num_tiles,
            bg.data_ptr<float>(),
            reinterpret_cast<const RenderGaussian*>(rgs_t.data_ptr<float>()),
            final_T.data_ptr<float>(),
            n_contrib.data_ptr<uint32_t>(),
            dL_col_c.data_ptr<float>(),
            has_depth_grad ? dL_dep_c.data_ptr<float>() : nullptr,
            dL_dmean2D.data_ptr<float>(),
            dL_dconic2D_ptr,
            dL_dopacity.data_ptr<float>(),
            dL_dcolors.data_ptr<float>(),
            has_depth_grad ? dL_ddepths_ptr : nullptr
        );
    };
    if (has_depth_grad) {
        if (fast_exp) launch_bwd(std::true_type{}, std::true_type{});
        else          launch_bwd(std::true_type{}, std::false_type{});
    } else {
        if (fast_exp) launch_bwd(std::false_type{}, std::true_type{});
        else          launch_bwd(std::false_type{}, std::false_type{});
    }

    int pre_blocks = (P + 255) / 256;
    fast_cov2d_scale_rot_bwd_v3_kernel<<<pre_blocks, 256, 0, stream>>>(
        P,
        means3D.data_ptr<float>(),
        radii.data_ptr<int>(),
        cov3Ds.data_ptr<float>(),
        has_sc ? scales.data_ptr<float>() : nullptr,
        has_rot ? rotations.data_ptr<float>() : nullptr,
        scale_modifier,
        focal_x, focal_y, tan_fovx, tan_fovy,
        viewmatrix.data_ptr<float>(),
        projmatrix.data_ptr<float>(),
        dL_dconic2D_ptr,
        dL_dmean2D.data_ptr<float>(),
        has_depth_grad ? dL_ddepths_ptr : nullptr,
        dL_dmeans3D.data_ptr<float>(),
        need_cov3d_grad ? dL_dcov3D.data_ptr<float>() : nullptr,
        has_sc ? dL_dscales.data_ptr<float>() : nullptr,
        has_rot ? dL_drotations.data_ptr<float>() : nullptr
    );

    if (sh_dc.numel() > 0) {
        int sh_blocks = (P * 16 + 255) / 256;
        fast_sh_bwd_v3_kernel<<<sh_blocks, 256, 0, stream>>>(
            P, degree, M, M_rest,
            means3D.data_ptr<float>(),
            radii.data_ptr<int>(),
            sh_dc.data_ptr<float>(),
            split_sh ? sh_rest.data_ptr<float>() : nullptr,
            clamped.data_ptr<uint8_t>(),
            campos.data_ptr<float>(),
            dL_dcolors.data_ptr<float>(),
            dL_dmeans3D.data_ptr<float>(),
            dL_dsh_dc.data_ptr<float>(),
            split_sh ? dL_dsh_rest.data_ptr<float>() : nullptr
        );
    }

    return {dL_dmean2D, dL_dcolors, dL_dopacity, dL_dmeans3D, dL_dcov3D, dL_dsh_dc, dL_dsh_rest, dL_dscales, dL_drotations};
}

struct FastRasterizeSplitSHV4CppFn : public torch::autograd::Function<FastRasterizeSplitSHV4CppFn> {
    static torch::autograd::variable_list forward(
        torch::autograd::AutogradContext* ctx,
        const torch::Tensor& means3D,
        const torch::Tensor& means2D,
        const torch::Tensor& sh_dc,
        const torch::Tensor& sh_rest,
        const torch::Tensor& colors_precomp,
        const torch::Tensor& opacities,
        const torch::Tensor& scales,
        const torch::Tensor& rotations,
        const torch::Tensor& cov3Ds_precomp,
        const torch::Tensor& bg,
        const torch::Tensor& viewmatrix,
        const torch::Tensor& projmatrix,
        const torch::Tensor& campos,
        double scale_modifier,
        double tan_fovx,
        double tan_fovy,
        int64_t image_height,
        int64_t image_width,
        int64_t sh_degree,
        bool fast_exp
    ) {
        ctx->set_materialize_grads(false);
        auto contig = [](const torch::Tensor& t) {
            return (t.numel() > 0 && !t.is_contiguous()) ? t.contiguous() : t;
        };
        auto m3_t = contig(means3D);
        auto dc_t = contig(sh_dc);
        auto rs_t = contig(sh_rest);
        auto col_t = contig(colors_precomp);
        auto opa_t = contig(opacities);
        auto sc_t = contig(scales);
        auto rot_t = contig(rotations);
        auto cov_t = contig(cov3Ds_precomp);
        auto bg_c = contig(bg);
        auto view_c = contig(viewmatrix);
        auto proj_c = contig(projmatrix);
        auto cam_c = contig(campos);

        torch::Tensor vis_filter;
        auto res = fast_rasterize_forward_v4_impl(
            bg_c, m3_t, col_t, opa_t, sc_t, rot_t,
            (float)scale_modifier, cov_t, view_c, proj_c,
            (float)tan_fovx, (float)tan_fovy,
            (int)image_height, (int)image_width,
            dc_t, rs_t, (int)sh_degree, cam_c, fast_exp,
            &vis_filter
        );
        auto color = res[0];
        auto radii = res[1];
        auto depth = res[2];
        ctx->mark_non_differentiable({radii, vis_filter});

        ctx->saved_data["scale_modifier"] = scale_modifier;
        ctx->saved_data["tan_fovx"] = tan_fovx;
        ctx->saved_data["tan_fovy"] = tan_fovy;
        ctx->saved_data["image_height"] = image_height;
        ctx->saved_data["image_width"] = image_width;
        ctx->saved_data["sh_degree"] = sh_degree;
        ctx->saved_data["fast_exp"] = fast_exp;
        ctx->saved_data["has_dc"] = (sh_dc.numel() > 0);
        ctx->saved_data["has_rest"] = (sh_rest.numel() > 0);
        ctx->saved_data["has_col"] = (colors_precomp.numel() > 0);
        ctx->saved_data["has_sc"] = (scales.numel() > 0);
        ctx->saved_data["has_rot"] = (rotations.numel() > 0);
        ctx->saved_data["has_cov"] = (cov3Ds_precomp.numel() > 0);

        torch::autograd::variable_list to_save;
        to_save.reserve(20);
        to_save.push_back(bg_c);
        to_save.push_back(view_c);
        to_save.push_back(proj_c);
        to_save.push_back(cam_c);
        to_save.push_back(col_t);
        to_save.push_back(m3_t);
        to_save.push_back(sc_t);
        to_save.push_back(rot_t);
        to_save.push_back(cov_t);
        to_save.push_back(radii);
        to_save.push_back(dc_t);
        to_save.push_back(rs_t);
        for (size_t i = 3; i < res.size(); ++i) to_save.push_back(res[i]);
        ctx->save_for_backward(to_save);

        return {color, radii, depth, vis_filter};
    }

    static torch::autograd::variable_list backward(
        torch::autograd::AutogradContext* ctx,
        torch::autograd::variable_list grad_outputs
    ) {
        auto saved = ctx->get_saved_variables();
        int64_t H = ctx->saved_data["image_height"].toInt();
        int64_t W = ctx->saved_data["image_width"].toInt();
        torch::Tensor g_col = grad_outputs[0].defined()
            ? grad_outputs[0]
            : torch::zeros({3, H, W}, saved[5].options());
        torch::Tensor g_dep = (grad_outputs.size() > 2 && grad_outputs[2].defined() && grad_outputs[2].numel() > 0)
            ? grad_outputs[2]
            : torch::empty({0}, saved[5].options());

        auto bwd = fast_rasterize_backward_v4(
            saved[0], saved[5], saved[9], saved[4], saved[6], saved[7],
            (float)ctx->saved_data["scale_modifier"].toDouble(),
            saved[8], saved[1], saved[2],
            (float)ctx->saved_data["tan_fovx"].toDouble(),
            (float)ctx->saved_data["tan_fovy"].toDouble(),
            g_col, g_dep, saved[10], saved[11],
            (int)ctx->saved_data["sh_degree"].toInt(),
            saved[3],
            ctx->saved_data["fast_exp"].toBool(),
            saved[12], saved[13], saved[14], saved[15], saved[16], saved[17], saved[18], saved[19]
        );

        torch::Tensor undef;
        return {
            bwd[3],
            bwd[0],
            ctx->saved_data["has_dc"].toBool() ? bwd[5] : undef,
            ctx->saved_data["has_rest"].toBool() ? bwd[6] : undef,
            ctx->saved_data["has_col"].toBool() ? bwd[1] : undef,
            bwd[2],
            ctx->saved_data["has_sc"].toBool() ? bwd[7] : undef,
            ctx->saved_data["has_rot"].toBool() ? bwd[8] : undef,
            ctx->saved_data["has_cov"].toBool() ? bwd[4] : undef,
            undef, undef, undef, undef,
            undef, undef, undef, undef, undef, undef, undef
        };
    }
};

std::vector<torch::Tensor> rasterize_split_sh_v4_autograd(
    const torch::Tensor& means3D,
    const torch::Tensor& means2D,
    const torch::Tensor& sh_dc,
    const torch::Tensor& sh_rest,
    const torch::Tensor& colors_precomp,
    const torch::Tensor& opacities,
    const torch::Tensor& scales,
    const torch::Tensor& rotations,
    const torch::Tensor& cov3Ds_precomp,
    const torch::Tensor& bg,
    const torch::Tensor& viewmatrix,
    const torch::Tensor& projmatrix,
    const torch::Tensor& campos,
    double scale_modifier,
    double tan_fovx,
    double tan_fovy,
    int64_t image_height,
    int64_t image_width,
    int64_t sh_degree,
    bool fast_exp
) {
    return FastRasterizeSplitSHV4CppFn::apply(
        means3D, means2D, sh_dc, sh_rest, colors_precomp, opacities,
        scales, rotations, cov3Ds_precomp, bg, viewmatrix, projmatrix, campos,
        scale_modifier, tan_fovx, tan_fovy, image_height, image_width, sh_degree, fast_exp
    );
}

struct NonDiffRasterPack {
    torch::Tensor means2D;
    torch::Tensor sh_dc;
    torch::Tensor sh_rest;
    torch::Tensor bg;
    torch::Tensor viewmatrix;
    torch::Tensor projmatrix;
    torch::Tensor campos;
};

inline void accum_leaf_grad_rast(const torch::Tensor& leaf, const torch::Tensor& g) {
    auto& t = const_cast<torch::Tensor&>(leaf);
    if (!t.requires_grad()) return;
    if (!t.grad().defined()) {
        t.mutable_grad() = g;
    } else {
        t.mutable_grad().add_(g);
    }
}

struct FastRasterizeSplitSHV4DirectCppFn : public torch::autograd::Function<FastRasterizeSplitSHV4DirectCppFn> {
    static torch::autograd::variable_list forward(
        torch::autograd::AutogradContext* ctx,
        const torch::Tensor& means3D,
        const torch::Tensor& opacities,
        const torch::Tensor& scales,
        const torch::Tensor& rotations,
        const NonDiffRasterPack& pack,
        double scale_modifier,
        double tan_fovx,
        double tan_fovy,
        int64_t image_height,
        int64_t image_width,
        int64_t sh_degree,
        bool fast_exp
    ) {
        ctx->set_materialize_grads(false);
        auto contig = [](const torch::Tensor& t) {
            return (t.numel() > 0 && !t.is_contiguous()) ? t.contiguous() : t;
        };
        auto m3_t = contig(means3D);
        auto opa_t = contig(opacities);
        auto sc_t = contig(scales);
        auto rot_t = contig(rotations);
        auto dc_t = contig(pack.sh_dc);
        auto rs_t = contig(pack.sh_rest);
        auto bg_c = contig(pack.bg);
        auto view_c = contig(pack.viewmatrix);
        auto proj_c = contig(pack.projmatrix);
        auto cam_c = contig(pack.campos);
        auto empty_f = torch::empty({0}, m3_t.options());

        torch::Tensor vis_filter;
        auto res = fast_rasterize_forward_v4_impl(
            bg_c, m3_t, empty_f, opa_t, sc_t, rot_t,
            (float)scale_modifier, empty_f, view_c, proj_c,
            (float)tan_fovx, (float)tan_fovy,
            (int)image_height, (int)image_width,
            dc_t, rs_t, (int)sh_degree, cam_c, fast_exp,
            &vis_filter
        );
        auto color = res[0];
        auto radii = res[1];
        auto depth = res[2];
        ctx->mark_non_differentiable({radii, vis_filter});

        ctx->saved_data["scale_modifier"] = scale_modifier;
        ctx->saved_data["tan_fovx"] = tan_fovx;
        ctx->saved_data["tan_fovy"] = tan_fovy;
        ctx->saved_data["image_height"] = image_height;
        ctx->saved_data["image_width"] = image_width;
        ctx->saved_data["sh_degree"] = sh_degree;
        ctx->saved_data["fast_exp"] = fast_exp;

        torch::autograd::variable_list to_save;
        to_save.reserve(19);
        to_save.push_back(bg_c);         // 0
        to_save.push_back(view_c);       // 1
        to_save.push_back(proj_c);       // 2
        to_save.push_back(cam_c);        // 3
        to_save.push_back(m3_t);         // 4
        to_save.push_back(sc_t);         // 5
        to_save.push_back(rot_t);        // 6
        to_save.push_back(radii);        // 7
        to_save.push_back(pack.means2D); // 8
        to_save.push_back(pack.sh_dc);   // 9
        to_save.push_back(pack.sh_rest); // 10
        for (size_t i = 3; i < res.size(); ++i) to_save.push_back(res[i]); // 11..18
        ctx->save_for_backward(to_save);

        return {color, radii, depth, vis_filter};
    }

    static torch::autograd::variable_list backward(
        torch::autograd::AutogradContext* ctx,
        torch::autograd::variable_list grad_outputs
    ) {
        auto saved = ctx->get_saved_variables();
        int64_t H = ctx->saved_data["image_height"].toInt();
        int64_t W = ctx->saved_data["image_width"].toInt();
        auto empty_f = torch::empty({0}, saved[4].options());
        torch::Tensor g_col = grad_outputs[0].defined()
            ? grad_outputs[0]
            : torch::zeros({3, H, W}, saved[4].options());
        torch::Tensor g_dep = (grad_outputs.size() > 2 && grad_outputs[2].defined() && grad_outputs[2].numel() > 0)
            ? grad_outputs[2]
            : empty_f;

        auto dc_c = saved[9].is_contiguous() ? saved[9] : saved[9].contiguous();
        auto rs_c = (saved[10].numel() > 0 && !saved[10].is_contiguous()) ? saved[10].contiguous() : saved[10];

        auto bwd = fast_rasterize_backward_v4(
            saved[0], saved[4], saved[7], empty_f, saved[5], saved[6],
            (float)ctx->saved_data["scale_modifier"].toDouble(),
            empty_f, saved[1], saved[2],
            (float)ctx->saved_data["tan_fovx"].toDouble(),
            (float)ctx->saved_data["tan_fovy"].toDouble(),
            g_col, g_dep, dc_c, rs_c,
            (int)ctx->saved_data["sh_degree"].toInt(),
            saved[3],
            ctx->saved_data["fast_exp"].toBool(),
            saved[11], saved[12], saved[13], saved[14], saved[15], saved[16], saved[17], saved[18]
        );

        accum_leaf_grad_rast(saved[8], bwd[0]);  // means2D
        if (saved[9].numel() > 0)  accum_leaf_grad_rast(saved[9], bwd[5]);   // sh_dc
        if (saved[10].numel() > 0) accum_leaf_grad_rast(saved[10], bwd[6]);  // sh_rest

        torch::Tensor undef;
        return {
            bwd[3], // means3D
            bwd[2], // opacities
            bwd[7], // scales
            bwd[8], // rotations
            undef,  // pack
            undef, undef, undef, undef, undef, undef, undef
        };
    }
};

std::vector<torch::Tensor> rasterize_split_sh_v4_direct_autograd(
    const torch::Tensor& means3D,
    const torch::Tensor& means2D,
    const torch::Tensor& sh_dc,
    const torch::Tensor& sh_rest,
    const torch::Tensor& opacities,
    const torch::Tensor& scales,
    const torch::Tensor& rotations,
    const torch::Tensor& bg,
    const torch::Tensor& viewmatrix,
    const torch::Tensor& projmatrix,
    const torch::Tensor& campos,
    double scale_modifier,
    double tan_fovx,
    double tan_fovy,
    int64_t image_height,
    int64_t image_width,
    int64_t sh_degree,
    bool fast_exp
) {
    NonDiffRasterPack pack{means2D, sh_dc, sh_rest, bg, viewmatrix, projmatrix, campos};
    return FastRasterizeSplitSHV4DirectCppFn::apply(
        means3D, opacities, scales, rotations, pack,
        scale_modifier, tan_fovx, tan_fovy, image_height, image_width, sh_degree, fast_exp
    );
}

// =========================================================================
// V5: Tight 1/16-px AABB + Exact Ellipse-Rect 8x4 Sub-tile Culling,
//     39-bit Exact 5-Pass Radix Sort (depth27), Half-Tile 4-Warp (128t)
//     Zero-Smem L1-Sharing Render Fwd/Bwd, and 4-Reg-Freed accum_r Bwd.
// =========================================================================

__device__ __forceinline__ uint32_t encode_depth27(float d) {
    uint32_t bits = __float_as_uint(d);
    int exp = (int)((bits >> 23) & 0xFFU) - 124; // [0.125, 8192.0) exact 23-bit mantissa
    if (exp < 0) return 0U;
    if (exp > 15) return 0x7FFFFFFU;
    return ((uint32_t)exp << 23) | (bits & 0x7FFFFFU);
}

__device__ __forceinline__ bool ellipse_intersects_rect_v5(
    float gx, float gy, float thr, float cx, float cy, float cz,
    float fx0, float fx1_incl, float fy0, float fy1_incl
) {
    float dx_lo = gx - fx1_incl;
    float dx_hi = gx - fx0;
    float dy_lo = gy - fy1_incl;
    float dy_hi = gy - fy0;
    if (dx_lo <= 0.0f && dx_hi >= 0.0f && dy_lo <= 0.0f && dy_hi >= 0.0f) return true;
    float neg_thr = -thr;
    float cdx = fminf(fmaxf(0.0f, dx_lo), dx_hi);
    float cdy = fminf(fmaxf(0.0f, dy_lo), dy_hi);
    if (0.5f * (cx * cdx * cdx + cz * cdy * cdy) + cy * cdx * cdy <= neg_thr) return true;
    float inv_cx = __fdividef(1.0f, cx);
    float inv_cz = __fdividef(1.0f, cz);
    {
        float x = fminf(fmaxf(-cy * dy_lo * inv_cx, dx_lo), dx_hi);
        if (0.5f * (cx * x * x + cz * dy_lo * dy_lo) + cy * x * dy_lo <= neg_thr) return true;
    }
    {
        float x = fminf(fmaxf(-cy * dy_hi * inv_cx, dx_lo), dx_hi);
        if (0.5f * (cx * x * x + cz * dy_hi * dy_hi) + cy * x * dy_hi <= neg_thr) return true;
    }
    {
        float y = fminf(fmaxf(-cy * dx_lo * inv_cz, dy_lo), dy_hi);
        if (0.5f * (cx * dx_lo * dx_lo + cz * y * y) + cy * dx_lo * y <= neg_thr) return true;
    }
    {
        float y = fminf(fmaxf(-cy * dx_hi * inv_cz, dy_lo), dy_hi);
        if (0.5f * (cx * dx_hi * dx_hi + cz * y * y) + cy * dx_hi * y <= neg_thr) return true;
    }
    return false;
}

__global__ void fast_preprocess_fwd_v5_kernel(
    int P, int D, int M,
    const float* __restrict__ orig_points,
    const float* __restrict__ scales,
    float scale_modifier,
    const float* __restrict__ rotations,
    const float* __restrict__ opacities,
    const float* __restrict__ shs,
    const float* __restrict__ sh_rest,
    int M_rest,
    const float* __restrict__ colors_precomp,
    const float* __restrict__ cov3D_precomp,
    const float* __restrict__ viewmatrix,
    const float* __restrict__ projmatrix,
    const float* __restrict__ cam_pos_ptr,
    int W, int H,
    float tan_fovx, float tan_fovy,
    float focal_x, float focal_y,
    int grid_x, int grid_y,
    int* __restrict__ radii,
    RenderGaussian* __restrict__ rgs,
    float* __restrict__ cov3Ds,
    uint8_t* __restrict__ clamped,
    uint32_t* __restrict__ tiles_touched,
    int4* __restrict__ tight_rects,
    uint64_t* __restrict__ tile_masks,
    bool* __restrict__ vis_filter
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P) return;

    radii[idx] = 0;
    if (vis_filter != nullptr) vis_filter[idx] = false;
    tiles_touched[idx] = 0;

    float3 p_orig = make_float3(orig_points[3 * idx], orig_points[3 * idx + 1], orig_points[3 * idx + 2]);
    float3 p_view = transformPoint4x3(p_orig, viewmatrix);
    if (p_view.z <= 0.2f) return;

    float4 p_hom = transformPoint4x4(p_orig, projmatrix);
    float p_w = 1.0f / (p_hom.w + 0.0000001f);
    float3 p_proj = make_float3(p_hom.x * p_w, p_hom.y * p_w, p_hom.z * p_w);

    float* cov3D;
    if (cov3D_precomp != nullptr) {
        cov3D = const_cast<float*>(cov3D_precomp + 6 * idx);
    } else {
        float3 sc = make_float3(scales[3 * idx], scales[3 * idx + 1], scales[3 * idx + 2]);
        float4 rot = make_float4(rotations[4 * idx], rotations[4 * idx + 1], rotations[4 * idx + 2], rotations[4 * idx + 3]);
        computeCov3D_device(sc, scale_modifier, rot, cov3Ds + 6 * idx);
        cov3D = cov3Ds + 6 * idx;
    }

    float3 cov = computeCov2D_device(p_orig, focal_x, focal_y, tan_fovx, tan_fovy, cov3D, viewmatrix);
    float det = cov.x * cov.z - cov.y * cov.y;
    if (det == 0.0f) return;
    float det_inv = 1.0f / det;
    float3 conic = make_float3(cov.z * det_inv, -cov.y * det_inv, cov.x * det_inv);

    float mid = 0.5f * (cov.x + cov.z);
    float disc = sqrtf(fmaxf(0.1f, mid * mid - det));
    float lambda1 = mid + disc;
    float lambda2 = mid - disc;
    int my_radius = (int)ceilf(3.0f * sqrtf(fmaxf(lambda1, lambda2)));
    float2 point_image = make_float2(ndc2Pix(p_proj.x, W), ndc2Pix(p_proj.y, H));

    int rmin_x = min(grid_x, max(0, (int)((point_image.x - my_radius) / BLOCK_X)));
    int rmin_y = min(grid_y, max(0, (int)((point_image.y - my_radius) / BLOCK_Y)));
    int rmax_x = min(grid_x, max(0, (int)((point_image.x + my_radius + BLOCK_X - 1) / BLOCK_X)));
    int rmax_y = min(grid_y, max(0, (int)((point_image.y + my_radius + BLOCK_Y - 1) / BLOCK_Y)));
    if ((rmax_x - rmin_x) * (rmax_y - rmin_y) == 0) return;

    float3 col;
    if (colors_precomp == nullptr) {
        float3 campos = make_float3(cam_pos_ptr[0], cam_pos_ptr[1], cam_pos_ptr[2]);
        col = computeColorFromSH_device(idx, D, M, p_orig, campos, shs, sh_rest, M_rest, clamped);
    } else {
        col = make_float3(colors_precomp[3 * idx + 0], colors_precomp[3 * idx + 1], colors_precomp[3 * idx + 2]);
    }

    float opa = opacities[idx];
    radii[idx] = my_radius;
    if (vis_filter != nullptr) vis_filter[idx] = (my_radius > 0);
    rgs[idx].con_o = make_float4(conic.x, conic.y, conic.z, opa);
    rgs[idx].rgbd = make_float4(col.x, col.y, col.z, p_view.z);

    if (opa < (1.0f / 255.0f)) {
        rgs[idx].xy_thr_ext = make_float4(point_image.x, point_image.y, 1.0f, 0.0f);
        tight_rects[idx] = make_int4(0, 0, 0, 0);
        return;
    }

    float t_thresh = 2.0f * logf(255.0f * opa) + 1e-4f;
    float neg_thr = -0.5f * t_thresh;

    float raw_ext_x = sqrtf(fmaxf(0.0f, t_thresh * cov.x));
    float raw_ext_y = sqrtf(fmaxf(0.0f, t_thresh * cov.z));
    // Pack 1/16-pixel fixed-point tight extent (conservative +1 LSB = +0.0625 px)
    uint32_t ex_u = min(65535U, (uint32_t)ceilf(raw_ext_x * 16.0f) + 1U);
    uint32_t ey_u = min(65535U, (uint32_t)ceilf(raw_ext_y * 16.0f) + 1U);
    uint32_t pext = ex_u | (ey_u << 16);
    rgs[idx].xy_thr_ext = make_float4(point_image.x, point_image.y, neg_thr, __uint_as_float(pext));

    float ext_x = fminf((float)my_radius, ceilf(raw_ext_x));
    float ext_y = fminf((float)my_radius, ceilf(raw_ext_y));

    int tmin_x = min(grid_x, max(0, (int)floorf((point_image.x - ext_x) / (float)BLOCK_X)));
    int tmin_y = min(grid_y, max(0, (int)floorf((point_image.y - ext_y) / (float)BLOCK_Y)));
    int tmax_x = min(grid_x, max(0, (int)floorf((point_image.x + ext_x) / (float)BLOCK_X) + 1));
    int tmax_y = min(grid_y, max(0, (int)floorf((point_image.y + ext_y) / (float)BLOCK_Y) + 1));
    tmin_x = max(tmin_x, rmin_x);
    tmin_y = max(tmin_y, rmin_y);
    tmax_x = min(tmax_x, rmax_x);
    tmax_y = min(tmax_y, rmax_y);

    if (tmin_x >= tmax_x || tmin_y >= tmax_y) {
        tight_rects[idx] = make_int4(0, 0, 0, 0);
        return;
    }

    int rw = tmax_x - tmin_x;
    int rh = tmax_y - tmin_y;
    int rect_tiles = rw * rh;
    uint32_t count = 0;
    uint64_t mask = 0ULL;

    if (rect_tiles <= 2) {
        count = (uint32_t)rect_tiles;
        mask = (1ULL << rect_tiles) - 1ULL;
    } else if (rect_tiles <= 64) {
        int bit = 0;
        for (int ty = tmin_y; ty < tmax_y; ++ty) {
            for (int tx = tmin_x; tx < tmax_x; ++tx, ++bit) {
                if (tile_intersects_ellipse(point_image.x, point_image.y, tx, ty, conic.x, conic.y, conic.z, t_thresh)) {
                    mask |= (1ULL << bit);
                    ++count;
                }
            }
        }
    } else {
        float det_c = conic.x * conic.z - conic.y * conic.y;
        float inv_a = 1.0f / conic.x;
        float y_xmin = (conic.y / conic.z) * raw_ext_x;
        for (int ty = tmin_y; ty < tmax_y; ++ty) {
            int tx_lo, tx_hi;
            if (ellipse_row_tile_span(point_image.x, point_image.y, ty, conic.x, conic.y, conic.z, det_c, inv_a, y_xmin, t_thresh, tmin_x, tmax_x, tx_lo, tx_hi)) {
                count += (uint32_t)(tx_hi - tx_lo + 1);
            }
        }
    }
    tiles_touched[idx] = count;
    tight_rects[idx] = make_int4(tmin_x, tmin_y, tmax_x, tmax_y);
    tile_masks[idx] = mask;
}

__global__ void fast_duplicate_with_keys_v5_kernel(
    int P,
    const RenderGaussian* __restrict__ rgs,
    const int4* __restrict__ tight_rects,
    const uint64_t* __restrict__ tile_masks,
    const uint32_t* __restrict__ offsets,
    int grid_x,
    uint64_t* __restrict__ keys_unsorted,
    uint32_t* __restrict__ values_unsorted
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P) return;

    uint32_t off = (idx == 0) ? 0 : offsets[idx - 1];
    uint32_t end_off = offsets[idx];
    if (off == end_off) return;

    int4 rect = tight_rects[idx];
    int tmin_x = rect.x, tmin_y = rect.y, tmax_x = rect.z, tmax_y = rect.w;
    int rw = tmax_x - tmin_x;
    int rh = tmax_y - tmin_y;
    int rect_tiles = rw * rh;

    uint64_t d27 = (uint64_t)encode_depth27(rgs[idx].rgbd.w);
    if (rect_tiles <= 64) {
        uint64_t mask = tile_masks[idx];
        while (mask) {
            int bit = __ffsll((long long)mask) - 1;
            mask &= (mask - 1ULL);
            int dy = bit / rw;
            int dx = bit - dy * rw;
            uint64_t tile_id = (uint64_t)((tmin_y + dy) * grid_x + (tmin_x + dx));
            keys_unsorted[off] = (tile_id << 27) | d27;
            values_unsorted[off] = (uint32_t)idx;
            ++off;
        }
    } else {
        float4 g0 = rgs[idx].xy_thr_ext;
        float4 con_o = rgs[idx].con_o;
        float t_thresh = -2.0f * g0.z;
        float det_c = con_o.x * con_o.z - con_o.y * con_o.y;
        float inv_a = 1.0f / con_o.x;
        float raw_ext_x = sqrtf(fmaxf(0.0f, t_thresh * con_o.z / det_c));
        float y_xmin = (con_o.y / con_o.z) * raw_ext_x;
        for (int ty = tmin_y; ty < tmax_y; ++ty) {
            int tx_lo, tx_hi;
            if (ellipse_row_tile_span(g0.x, g0.y, ty, con_o.x, con_o.y, con_o.z, det_c, inv_a, y_xmin, t_thresh, tmin_x, tmax_x, tx_lo, tx_hi)) {
                uint64_t row_base = (uint64_t)(ty * grid_x);
                for (int tx = tx_lo; tx <= tx_hi; ++tx) {
                    uint64_t tile_id = row_base + (uint64_t)tx;
                    keys_unsorted[off] = (tile_id << 27) | d27;
                    values_unsorted[off] = (uint32_t)idx;
                    ++off;
                }
            }
        }
    }
}

__global__ void fast_identify_tile_ranges_v5_kernel(
    int L,
    const uint64_t* __restrict__ keys_sorted,
    uint2* __restrict__ ranges
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= L) return;

    uint32_t currtile = (uint32_t)(keys_sorted[idx] >> 27);
    if (idx == 0) {
        ranges[currtile].x = 0;
    } else {
        uint32_t prevtile = (uint32_t)(keys_sorted[idx - 1] >> 27);
        if (currtile != prevtile) {
            ranges[prevtile].y = (uint32_t)idx;
            ranges[currtile].x = (uint32_t)idx;
        }
    }
    if (idx == L - 1) {
        ranges[currtile].y = (uint32_t)L;
    }
}

template <bool FAST_EXP>
__global__ void __launch_bounds__(128, 8)
fast_render_fwd_v5_kernel(
    const uint32_t* __restrict__ sorted_tile_ids,
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ point_list,
    int W, int H, int grid_x, int num_tiles,
    const RenderGaussian* __restrict__ rgs,
    const float* __restrict__ bg_color,
    float* __restrict__ final_T,
    uint32_t* __restrict__ n_contrib,
    float* __restrict__ out_color,
    float* __restrict__ out_depth
) {
    uint32_t global_warp = (blockIdx.x << 2) + (threadIdx.x >> 5);
    uint32_t tile_idx = global_warp >> 3;
    if (tile_idx >= (uint32_t)num_tiles) return;
    uint32_t sub_w = global_warp & 7U;
    uint32_t lane = threadIdx.x & 31;

    uint32_t tile_id = sorted_tile_ids[tile_idx];
    uint2 range = ranges[tile_id];
    uint32_t ty = tile_id / (uint32_t)grid_x;
    uint32_t tx = tile_id - ty * (uint32_t)grid_x;

    uint32_t wx0 = tx * BLOCK_X + ((sub_w & 1U) << 3);
    uint32_t wy0 = ty * BLOCK_Y + ((sub_w >> 1) << 2);
    uint32_t pix_x = wx0 + (lane & 7U);
    uint32_t pix_y = wy0 + (lane >> 3);
    bool inside = (pix_x < (uint32_t)W) && (pix_y < (uint32_t)H);
    uint32_t pix_id = W * pix_y + pix_x;
    float pixf_x = (float)pix_x, pixf_y = (float)pix_y;

    float fx0 = (float)wx0, fx1 = fx0 + 7.0f;
    float fy0 = (float)wy0, fy1 = fy0 + 3.0f;

    float T = 1.0f;
    uint32_t last_contributor = 0;
    float C0 = 0.0f, C1 = 0.0f, C2 = 0.0f, D_acc = 0.0f;
    bool done = !inside;

    uint32_t total = (range.y > range.x) ? (range.y - range.x) : 0U;
    for (uint32_t base = 0; base < total; base += 32U) {
        if (__all_sync(0xffffffff, done)) break;
        uint32_t j_lane = base + lane;
        bool keep = false;
        float4 l_g0 = make_float4(0.0f, 0.0f, 1.0f, 0.0f);
        float4 l_con = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 l_rgbd = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (j_lane < total) {
            int cid = (int)point_list[range.x + j_lane];
            l_g0 = __ldg(&rgs[cid].xy_thr_ext);
            uint32_t pext = __float_as_uint(l_g0.w);
            if (pext != 0U) {
                float ex = (float)(pext & 0xFFFFU) * 0.0625f;
                float ey = (float)(pext >> 16) * 0.0625f;
                keep = (l_g0.x - ex <= fx1) && (l_g0.x + ex >= fx0)
                    && (l_g0.y - ey <= fy1) && (l_g0.y + ey >= fy0);
                if (keep) {
                    l_con = __ldg(&rgs[cid].con_o);
                    keep = ellipse_intersects_rect_v5(l_g0.x, l_g0.y, l_g0.z, l_con.x, l_con.y, l_con.z, fx0, fx1, fy0, fy1);
                    if (keep) l_rgbd = __ldg(&rgs[cid].rgbd);
                }
            }
        }
        uint32_t active = __ballot_sync(0xffffffff, keep);
        while (active) {
            int bit = __ffs((int)active) - 1;
            active &= (active - 1U);
            float xyx = __shfl_sync(0xffffffff, l_g0.x, bit);
            float xyy = __shfl_sync(0xffffffff, l_g0.y, bit);
            float thr = __shfl_sync(0xffffffff, l_g0.z, bit);
            float cx  = __shfl_sync(0xffffffff, l_con.x, bit);
            float cy  = __shfl_sync(0xffffffff, l_con.y, bit);
            float cz  = __shfl_sync(0xffffffff, l_con.z, bit);
            float opa = __shfl_sync(0xffffffff, l_con.w, bit);
            float cr  = __shfl_sync(0xffffffff, l_rgbd.x, bit);
            float cg  = __shfl_sync(0xffffffff, l_rgbd.y, bit);
            float cb  = __shfl_sync(0xffffffff, l_rgbd.z, bit);
            float cd  = __shfl_sync(0xffffffff, l_rgbd.w, bit);
            if (!done) {
                float dx = xyx - pixf_x;
                float dy = xyy - pixf_y;
                float power = -0.5f * (cx * dx * dx + cz * dy * dy) - cy * dx * dy;
                if (power <= 0.0f && power >= thr) {
                    float alpha = fminf(0.99f, opa * (FAST_EXP ? __expf(power) : expf(power)));
                    if (alpha >= 1.0f / 255.0f) {
                        float test_T = T * (1.0f - alpha);
                        if (test_T < 0.0001f) {
                            done = true;
                        } else {
                            float w = alpha * T;
                            C0 += cr * w; C1 += cg * w; C2 += cb * w; D_acc += cd * w;
                            T = test_T;
                            last_contributor = base + (uint32_t)bit + 1U;
                        }
                    }
                }
            }
        }
    }

    if (inside) {
        final_T[pix_id] = T;
        n_contrib[pix_id] = last_contributor;
        out_color[0 * H * W + pix_id] = C0 + T * bg_color[0];
        out_color[1 * H * W + pix_id] = C1 + T * bg_color[1];
        out_color[2 * H * W + pix_id] = C2 + T * bg_color[2];
        out_depth[pix_id] = D_acc;
    }
}

template <bool HAS_DEPTH_GRAD, bool FAST_EXP>
__global__ void __launch_bounds__(128, 8)
fast_render_bwd_v5_kernel(
    const uint32_t* __restrict__ sorted_tile_ids,
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ point_list,
    int W, int H, int grid_x, int num_tiles,
    const float* __restrict__ bg_color,
    const RenderGaussian* __restrict__ rgs,
    const float* __restrict__ final_Ts,
    const uint32_t* __restrict__ n_contrib,
    const float* __restrict__ dL_dpixels,
    const float* __restrict__ dL_ddepth_img,
    float* __restrict__ dL_dmean2D,
    float* __restrict__ dL_dconic2D,
    float* __restrict__ dL_dopacity,
    float* __restrict__ dL_dcolors,
    float* __restrict__ dL_ddepths
) {
    uint32_t global_warp = (blockIdx.x << 2) + (threadIdx.x >> 5);
    uint32_t tile_idx = global_warp >> 3;
    if (tile_idx >= (uint32_t)num_tiles) return;
    uint32_t sub_w = global_warp & 7U;
    uint32_t lane = threadIdx.x & 31;

    uint32_t tile_id = sorted_tile_ids[tile_idx];
    uint2 range = ranges[tile_id];
    if (range.x >= range.y) return;

    uint32_t ty = tile_id / (uint32_t)grid_x;
    uint32_t tx = tile_id - ty * (uint32_t)grid_x;

    uint32_t wx0 = tx * BLOCK_X + ((sub_w & 1U) << 3);
    uint32_t wy0 = ty * BLOCK_Y + ((sub_w >> 1) << 2);
    uint32_t pix_x = wx0 + (lane & 7U);
    uint32_t pix_y = wy0 + (lane >> 3);
    bool inside = (pix_x < (uint32_t)W) && (pix_y < (uint32_t)H);
    uint32_t pix_id = W * pix_y + pix_x;
    float pixf_x = (float)pix_x, pixf_y = (float)pix_y;

    uint32_t last_contributor = inside ? n_contrib[pix_id] : 0U;
    uint32_t wmax = warp_reduce_max(last_contributor);
    uint32_t warp_max_contrib = __shfl_sync(0xffffffff, wmax, 0);
    if (warp_max_contrib == 0U) return;

    uint32_t eff_end = min(range.y, range.x + warp_max_contrib);
    uint32_t toDo = eff_end - range.x;

    float fx0 = (float)wx0, fx1 = fx0 + 7.0f;
    float fy0 = (float)wy0, fy1 = fy0 + 3.0f;

    const float T_final = inside ? final_Ts[pix_id] : 0.0f;
    float T = T_final;
    float dL_dpix0 = inside ? dL_dpixels[0 * H * W + pix_id] : 0.0f;
    float dL_dpix1 = inside ? dL_dpixels[1 * H * W + pix_id] : 0.0f;
    float dL_dpix2 = inside ? dL_dpixels[2 * H * W + pix_id] : 0.0f;
    float dL_dd = (HAS_DEPTH_GRAD && inside) ? dL_ddepth_img[pix_id] : 0.0f;

    float accum_r0 = 0.0f, accum_r1 = 0.0f, accum_r2 = 0.0f;
    float accum_depth = 0.0f;
    const float ddelx_dx = 0.5f * W, ddely_dy = 0.5f * H;
    const float bg_dot = inside ? (bg_color[0] * dL_dpix0 + bg_color[1] * dL_dpix1 + bg_color[2] * dL_dpix2) : 0.0f;

    for (uint32_t base = 0; base < toDo; base += 32U) {
        uint32_t j_lane = base + lane;
        bool keep = false;
        int l_cid = 0;
        float4 l_g0 = make_float4(0.0f, 0.0f, 1.0f, 0.0f);
        float4 l_con = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 l_rgbd = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (j_lane < toDo) {
            l_cid = (int)point_list[eff_end - 1U - j_lane];
            l_g0 = __ldg(&rgs[l_cid].xy_thr_ext);
            uint32_t pext = __float_as_uint(l_g0.w);
            if (pext != 0U) {
                float ex = (float)(pext & 0xFFFFU) * 0.0625f;
                float ey = (float)(pext >> 16) * 0.0625f;
                keep = (l_g0.x - ex <= fx1) && (l_g0.x + ex >= fx0)
                    && (l_g0.y - ey <= fy1) && (l_g0.y + ey >= fy0);
                if (keep) {
                    l_con = __ldg(&rgs[l_cid].con_o);
                    keep = ellipse_intersects_rect_v5(l_g0.x, l_g0.y, l_g0.z, l_con.x, l_con.y, l_con.z, fx0, fx1, fy0, fy1);
                    if (keep) l_rgbd = __ldg(&rgs[l_cid].rgbd);
                }
            }
        }
        uint32_t active = __ballot_sync(0xffffffff, keep);
        while (active) {
            int bit = __ffs((int)active) - 1;
            active &= (active - 1U);
            uint32_t c_idx = toDo - 1U - (base + (uint32_t)bit);

            int gid   = __shfl_sync(0xffffffff, l_cid, bit);
            float xyx = __shfl_sync(0xffffffff, l_g0.x, bit);
            float xyy = __shfl_sync(0xffffffff, l_g0.y, bit);
            float thr = __shfl_sync(0xffffffff, l_g0.z, bit);
            float cx  = __shfl_sync(0xffffffff, l_con.x, bit);
            float cy  = __shfl_sync(0xffffffff, l_con.y, bit);
            float cz  = __shfl_sync(0xffffffff, l_con.z, bit);
            float opa = __shfl_sync(0xffffffff, l_con.w, bit);
            float cr  = __shfl_sync(0xffffffff, l_rgbd.x, bit);
            float cg  = __shfl_sync(0xffffffff, l_rgbd.y, bit);
            float cb  = __shfl_sync(0xffffffff, l_rgbd.z, bit);
            float cd  = HAS_DEPTH_GRAD ? __shfl_sync(0xffffffff, l_rgbd.w, bit) : 0.0f;

            bool contributes = false;
            float s = 0.0f, sx = 0.0f, sy = 0.0f;
            float sxx = 0.0f, sxy = 0.0f, syy = 0.0f;
            float g_c0 = 0.0f, g_c1 = 0.0f, g_c2 = 0.0f, g_dep = 0.0f;

            if (inside && c_idx < last_contributor) {
                float dx = xyx - pixf_x;
                float dy = xyy - pixf_y;
                float power = -0.5f * (cx * dx * dx + cz * dy * dy) - cy * dx * dy;
                if (power <= 0.0f && power >= thr) {
                    float G = FAST_EXP ? __expf(power) : expf(power);
                    float alpha = fminf(0.99f, opa * G);
                    if (alpha >= 1.0f / 255.0f) {
                        contributes = true;
                        float oma = 1.0f - alpha;
                        float inv_1ma = FAST_EXP ? __fdividef(1.0f, oma) : (1.0f / oma);
                        T = T * inv_1ma;
                        float dchannel_dcolor = alpha * T;
                        float dL_dalpha = (cr - accum_r0) * dL_dpix0
                                        + (cg - accum_r1) * dL_dpix1
                                        + (cb - accum_r2) * dL_dpix2;
                        accum_r0 = alpha * cr + oma * accum_r0;
                        accum_r1 = alpha * cg + oma * accum_r1;
                        accum_r2 = alpha * cb + oma * accum_r2;
                        g_c0 = dchannel_dcolor * dL_dpix0;
                        g_c1 = dchannel_dcolor * dL_dpix1;
                        g_c2 = dchannel_dcolor * dL_dpix2;
                        if constexpr (HAS_DEPTH_GRAD) {
                            dL_dalpha += (cd - accum_depth) * dL_dd;
                            accum_depth = alpha * cd + oma * accum_depth;
                            g_dep = dchannel_dcolor * dL_dd;
                        }
                        dL_dalpha *= T;
                        if (bg_dot != 0.0f) dL_dalpha += (-T_final * inv_1ma) * bg_dot;
                        s = G * dL_dalpha;
                        sx = s * dx; sy = s * dy;
                        sxx = sx * dx; sxy = sx * dy; syy = sy * dy;
                    }
                }
            }

            unsigned int mask = __ballot_sync(0xffffffff, contributes);
            if (mask == 0U) continue;
            bool single = ((mask & (mask - 1U)) == 0U);
            if (!single) {
                s = warp_reduce_sum(s); sx = warp_reduce_sum(sx); sy = warp_reduce_sum(sy);
                sxx = warp_reduce_sum(sxx); sxy = warp_reduce_sum(sxy); syy = warp_reduce_sum(syy);
                g_c0 = warp_reduce_sum(g_c0); g_c1 = warp_reduce_sum(g_c1); g_c2 = warp_reduce_sum(g_c2);
                if constexpr (HAS_DEPTH_GRAD) g_dep = warp_reduce_sum(g_dep);
            }
            if (single ? contributes : (lane == 0)) {
                float wx = opa * sx, wy = opa * sy;
                atomicAdd(&dL_dmean2D[gid * 3 + 0], (-cx * wx - cy * wy) * ddelx_dx);
                atomicAdd(&dL_dmean2D[gid * 3 + 1], (-cz * wy - cy * wx) * ddely_dy);
                atomicAdd(&dL_dconic2D[gid * 4 + 0], -0.5f * opa * sxx);
                atomicAdd(&dL_dconic2D[gid * 4 + 1], -0.5f * opa * sxy);
                atomicAdd(&dL_dconic2D[gid * 4 + 3], -0.5f * opa * syy);
                atomicAdd(&dL_dopacity[gid], s);
                atomicAdd(&dL_dcolors[gid * 3 + 0], g_c0);
                atomicAdd(&dL_dcolors[gid * 3 + 1], g_c1);
                atomicAdd(&dL_dcolors[gid * 3 + 2], g_c2);
                if constexpr (HAS_DEPTH_GRAD) atomicAdd(&dL_ddepths[gid], g_dep);
            }
        }
    }
}

std::vector<torch::Tensor> fast_rasterize_forward_v5_impl(
    const torch::Tensor& bg,
    const torch::Tensor& means3D,
    const torch::Tensor& colors_precomp,
    const torch::Tensor& opacities,
    const torch::Tensor& scales,
    const torch::Tensor& rotations,
    float scale_modifier,
    const torch::Tensor& cov3D_precomp,
    const torch::Tensor& viewmatrix,
    const torch::Tensor& projmatrix,
    float tan_fovx,
    float tan_fovy,
    int image_height,
    int image_width,
    const torch::Tensor& sh_dc,
    const torch::Tensor& sh_rest,
    int degree,
    const torch::Tensor& campos,
    bool fast_exp,
    torch::Tensor* vis_out
) {
    const int P = (int)means3D.size(0);
    const int H = image_height;
    const int W = image_width;
    const bool split_sh = (sh_rest.numel() > 0);
    const int M_rest = split_sh ? (int)sh_rest.size(1) : 0;
    const int M = split_sh ? (1 + M_rest) : ((sh_dc.numel() > 0) ? (int)sh_dc.size(1) : 0);
    const int grid_x = (W + BLOCK_X - 1) / BLOCK_X;
    const int grid_y = (H + BLOCK_Y - 1) / BLOCK_Y;
    const int num_tiles = grid_x * grid_y;
    const float focal_y = H / (2.0f * tan_fovy);
    const float focal_x = W / (2.0f * tan_fovx);

    auto fopts = means3D.options();
    auto iopts = means3D.options().dtype(torch::kInt32);
    auto u32opts = means3D.options().dtype(torch::kUInt32);
    auto u8opts = means3D.options().dtype(torch::kUInt8);
    auto stream = at::cuda::getCurrentCUDAStream();

    auto out_color = torch::empty({3, H, W}, fopts);
    auto out_depth = torch::empty({H, W}, fopts);
    auto radii = torch::empty({P}, iopts);
    if (vis_out != nullptr) {
        *vis_out = torch::empty({P}, means3D.options().dtype(torch::kBool));
    }
    auto final_T = torch::empty({H, W}, fopts);
    auto n_contrib = torch::empty({H, W}, u32opts);
    auto ranges = torch::empty({num_tiles, 2}, u32opts);
    auto sorted_tiles = torch::empty({num_tiles}, u32opts);

    auto rgs_t = torch::empty({P, 12}, fopts);
    auto cov3Ds = torch::empty({P, 6}, fopts);
    auto clamped = torch::empty({P, 3}, u8opts);

    if (P == 0) {
        out_color.copy_(bg.view({3, 1, 1}).expand({3, H, W}));
        cudaMemsetAsync(out_depth.data_ptr<float>(), 0, (size_t)H * W * sizeof(float), stream);
        final_T.fill_(1.0f);
        cudaMemsetAsync(n_contrib.data_ptr<uint32_t>(), 0, (size_t)H * W * sizeof(uint32_t), stream);
        cudaMemsetAsync(ranges.data_ptr<uint32_t>(), 0, (size_t)num_tiles * 2 * sizeof(uint32_t), stream);
        auto empty_u32 = torch::empty({0}, u32opts);
        return {out_color, radii, out_depth, rgs_t, cov3Ds, clamped, final_T, n_contrib, ranges, sorted_tiles, empty_u32};
    }

    auto& ws = get_ws_v3();
    ws.ensure_P(P, fopts);

    cudaMemsetAsync(clamped.data_ptr<uint8_t>(), 0, (size_t)P * 3 * sizeof(uint8_t), stream);
    cudaMemsetAsync(ranges.data_ptr<uint32_t>(), 0, (size_t)num_tiles * 2 * sizeof(uint32_t), stream);

    int pre_blocks = (P + 255) / 256;
    fast_preprocess_fwd_v5_kernel<<<pre_blocks, 256, 0, stream>>>(
        P, degree, M,
        means3D.data_ptr<float>(),
        (scales.numel() > 0) ? scales.data_ptr<float>() : nullptr,
        scale_modifier,
        (rotations.numel() > 0) ? rotations.data_ptr<float>() : nullptr,
        opacities.data_ptr<float>(),
        (sh_dc.numel() > 0) ? sh_dc.data_ptr<float>() : nullptr,
        split_sh ? sh_rest.data_ptr<float>() : nullptr,
        M_rest,
        (colors_precomp.numel() > 0) ? colors_precomp.data_ptr<float>() : nullptr,
        (cov3D_precomp.numel() > 0) ? cov3D_precomp.data_ptr<float>() : nullptr,
        viewmatrix.data_ptr<float>(),
        projmatrix.data_ptr<float>(),
        campos.data_ptr<float>(),
        W, H, tan_fovx, tan_fovy, focal_x, focal_y,
        grid_x, grid_y,
        radii.data_ptr<int>(),
        reinterpret_cast<RenderGaussian*>(rgs_t.data_ptr<float>()),
        cov3Ds.data_ptr<float>(),
        clamped.data_ptr<uint8_t>(),
        ws.tiles_touched.data_ptr<uint32_t>(),
        reinterpret_cast<int4*>(ws.tight_rects.data_ptr<int>()),
        ws.tile_masks.data_ptr<uint64_t>(),
        (vis_out != nullptr) ? vis_out->data_ptr<bool>() : nullptr
    );

    size_t scan_temp_bytes = 0;
    cub::DeviceScan::InclusiveSum(nullptr, scan_temp_bytes, ws.tiles_touched.data_ptr<uint32_t>(), ws.offsets.data_ptr<uint32_t>(), P, stream);
    ws.ensure_scan(scan_temp_bytes, fopts);
    cub::DeviceScan::InclusiveSum(ws.scan_temp.data_ptr(), scan_temp_bytes, ws.tiles_touched.data_ptr<uint32_t>(), ws.offsets.data_ptr<uint32_t>(), P, stream);

    uint32_t* h_nr = ws.get_pinned_counter();
    cudaMemcpyAsync(h_nr, ws.offsets.data_ptr<uint32_t>() + (P - 1), sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    uint32_t num_rendered = *h_nr;

    if (num_rendered == 0) {
        out_color.copy_(bg.view({3, 1, 1}).expand({3, H, W}));
        cudaMemsetAsync(out_depth.data_ptr<float>(), 0, (size_t)H * W * sizeof(float), stream);
        final_T.fill_(1.0f);
        cudaMemsetAsync(n_contrib.data_ptr<uint32_t>(), 0, (size_t)H * W * sizeof(uint32_t), stream);
        auto empty_u32 = torch::empty({0}, u32opts);
        return {out_color, radii, out_depth, rgs_t, cov3Ds, clamped, final_T, n_contrib, ranges, sorted_tiles, empty_u32};
    }

    ws.ensure_rendered(num_rendered, fopts);
    auto vals_sorted = torch::empty({(int64_t)num_rendered}, u32opts);

    fast_duplicate_with_keys_v5_kernel<<<pre_blocks, 256, 0, stream>>>(
        P,
        reinterpret_cast<const RenderGaussian*>(rgs_t.data_ptr<float>()),
        reinterpret_cast<const int4*>(ws.tight_rects.data_ptr<int>()),
        ws.tile_masks.data_ptr<uint64_t>(),
        ws.offsets.data_ptr<uint32_t>(),
        grid_x,
        ws.keys_unsorted.data_ptr<uint64_t>(),
        ws.vals_unsorted.data_ptr<uint32_t>()
    );

    int tile_bits = 1;
    while ((1 << tile_bits) < num_tiles) ++tile_bits;
    int end_bit = 27 + tile_bits; // 39 bits for 800x800 (2500 tiles) => 5 radix passes instead of 6!

    size_t sort_temp_bytes = 0;
    cub::DeviceRadixSort::SortPairs(
        nullptr, sort_temp_bytes,
        ws.keys_unsorted.data_ptr<uint64_t>(), ws.keys_sorted.data_ptr<uint64_t>(),
        ws.vals_unsorted.data_ptr<uint32_t>(), vals_sorted.data_ptr<uint32_t>(),
        (int)num_rendered, 0, end_bit, stream
    );
    ws.ensure_sort(sort_temp_bytes, fopts);
    cub::DeviceRadixSort::SortPairs(
        ws.sort_temp.data_ptr(), sort_temp_bytes,
        ws.keys_unsorted.data_ptr<uint64_t>(), ws.keys_sorted.data_ptr<uint64_t>(),
        ws.vals_unsorted.data_ptr<uint32_t>(), vals_sorted.data_ptr<uint32_t>(),
        (int)num_rendered, 0, end_bit, stream
    );

    int id_blocks = ((int)num_rendered + 255) / 256;
    fast_identify_tile_ranges_v5_kernel<<<id_blocks, 256, 0, stream>>>(
        (int)num_rendered, ws.keys_sorted.data_ptr<uint64_t>(), reinterpret_cast<uint2*>(ranges.data_ptr<uint32_t>())
    );

    sort_tiles_by_work_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<const uint2*>(ranges.data_ptr<uint32_t>()), num_tiles, sorted_tiles.data_ptr<uint32_t>()
    );

    int fwd_blocks = num_tiles * 2; // 4 warps/CTA = half-tile L1 sharing
    if (fast_exp) {
        fast_render_fwd_v5_kernel<true><<<fwd_blocks, 128, 0, stream>>>(
            sorted_tiles.data_ptr<uint32_t>(),
            reinterpret_cast<const uint2*>(ranges.data_ptr<uint32_t>()),
            vals_sorted.data_ptr<uint32_t>(),
            W, H, grid_x, num_tiles,
            reinterpret_cast<const RenderGaussian*>(rgs_t.data_ptr<float>()),
            bg.data_ptr<float>(),
            final_T.data_ptr<float>(),
            n_contrib.data_ptr<uint32_t>(),
            out_color.data_ptr<float>(),
            out_depth.data_ptr<float>()
        );
    } else {
        fast_render_fwd_v5_kernel<false><<<fwd_blocks, 128, 0, stream>>>(
            sorted_tiles.data_ptr<uint32_t>(),
            reinterpret_cast<const uint2*>(ranges.data_ptr<uint32_t>()),
            vals_sorted.data_ptr<uint32_t>(),
            W, H, grid_x, num_tiles,
            reinterpret_cast<const RenderGaussian*>(rgs_t.data_ptr<float>()),
            bg.data_ptr<float>(),
            final_T.data_ptr<float>(),
            n_contrib.data_ptr<uint32_t>(),
            out_color.data_ptr<float>(),
            out_depth.data_ptr<float>()
        );
    }

    return {out_color, radii, out_depth, rgs_t, cov3Ds, clamped, final_T, n_contrib, ranges, sorted_tiles, vals_sorted};
}

std::vector<torch::Tensor> fast_rasterize_forward_v5(
    const torch::Tensor& bg,
    const torch::Tensor& means3D,
    const torch::Tensor& colors_precomp,
    const torch::Tensor& opacities,
    const torch::Tensor& scales,
    const torch::Tensor& rotations,
    float scale_modifier,
    const torch::Tensor& cov3D_precomp,
    const torch::Tensor& viewmatrix,
    const torch::Tensor& projmatrix,
    float tan_fovx,
    float tan_fovy,
    int image_height,
    int image_width,
    const torch::Tensor& sh_dc,
    const torch::Tensor& sh_rest,
    int degree,
    const torch::Tensor& campos,
    bool fast_exp
) {
    return fast_rasterize_forward_v5_impl(
        bg, means3D, colors_precomp, opacities, scales, rotations,
        scale_modifier, cov3D_precomp, viewmatrix, projmatrix,
        tan_fovx, tan_fovy, image_height, image_width,
        sh_dc, sh_rest, degree, campos, fast_exp, nullptr
    );
}

std::vector<torch::Tensor> fast_rasterize_backward_v5(
    const torch::Tensor& bg,
    const torch::Tensor& means3D,
    const torch::Tensor& radii,
    const torch::Tensor& colors_precomp,
    const torch::Tensor& scales,
    const torch::Tensor& rotations,
    float scale_modifier,
    const torch::Tensor& cov3D_precomp,
    const torch::Tensor& viewmatrix,
    const torch::Tensor& projmatrix,
    float tan_fovx,
    float tan_fovy,
    const torch::Tensor& dL_dout_color,
    const torch::Tensor& dL_dout_depth,
    const torch::Tensor& sh_dc,
    const torch::Tensor& sh_rest,
    int degree,
    const torch::Tensor& campos,
    bool fast_exp,
    const torch::Tensor& rgs_t,
    const torch::Tensor& cov3Ds,
    const torch::Tensor& clamped,
    const torch::Tensor& final_T,
    const torch::Tensor& n_contrib,
    const torch::Tensor& ranges,
    const torch::Tensor& sorted_tiles,
    const torch::Tensor& point_list
) {
    const int P = (int)means3D.size(0);
    const int H = (int)dL_dout_color.size(1);
    const int W = (int)dL_dout_color.size(2);
    const bool split_sh = (sh_rest.numel() > 0);
    const int M_rest = split_sh ? (int)sh_rest.size(1) : 0;
    const int M = split_sh ? (1 + M_rest) : ((sh_dc.numel() > 0) ? (int)sh_dc.size(1) : 0);
    const int grid_x = (W + BLOCK_X - 1) / BLOCK_X;
    const int grid_y = (H + BLOCK_Y - 1) / BLOCK_Y;
    const int num_tiles = grid_x * grid_y;
    const float focal_y = H / (2.0f * tan_fovy);
    const float focal_x = W / (2.0f * tan_fovx);
    auto stream = at::cuda::getCurrentCUDAStream();

    auto fopts = means3D.options();
    auto empty_zero_f = [&](at::IntArrayRef shape) {
        auto t = torch::empty(shape, fopts);
        if (t.numel() > 0) cudaMemsetAsync(t.data_ptr<float>(), 0, (size_t)t.numel() * sizeof(float), stream);
        return t;
    };

    const bool need_cov3d_grad = (cov3D_precomp.numel() > 0);
    const bool need_col_grad = (colors_precomp.numel() > 0);
    auto& ws = get_ws_v3();
    ws.ensure_bwd_P(P, fopts);
    if (P > 0) cudaMemsetAsync(ws.bwd_internal.data_ptr<float>(), 0, (size_t)P * 7 * sizeof(float), stream);
    float* dL_dconic2D_ptr = ws.bwd_internal.data_ptr<float>();
    auto dL_dcolors = need_col_grad ? empty_zero_f({P, 3}) : ws.bwd_internal.narrow(0, (int64_t)P * 4, (int64_t)P * 3).view({P, 3});
    auto dL_dcov3D = need_cov3d_grad ? empty_zero_f({P, 6}) : torch::empty({0}, fopts);

    int64_t p_pad = ((int64_t)P + 3LL) & ~3LL;
    bool has_sc = (scales.numel() > 0);
    bool has_rot = (rotations.numel() > 0);
    int64_t total_out_f = p_pad * (3 + 1 + 3 + (has_sc ? 3 : 0) + (has_rot ? 4 : 0));
    auto out_pack = torch::empty({total_out_f}, fopts);
    if (total_out_f > 0) cudaMemsetAsync(out_pack.data_ptr<float>(), 0, (size_t)total_out_f * sizeof(float), stream);
    int64_t off_f = 0;
    auto dL_dmean2D    = out_pack.narrow(0, off_f, (int64_t)P * 3).view({P, 3}); off_f += p_pad * 3;
    auto dL_dopacity   = out_pack.narrow(0, off_f, (int64_t)P * 1).view({P, 1}); off_f += p_pad * 1;
    auto dL_dmeans3D   = out_pack.narrow(0, off_f, (int64_t)P * 3).view({P, 3}); off_f += p_pad * 3;
    auto dL_dscales    = has_sc  ? out_pack.narrow(0, off_f, (int64_t)P * 3).view({P, 3}) : torch::empty({0}, fopts); if (has_sc) off_f += p_pad * 3;
    auto dL_drotations = has_rot ? out_pack.narrow(0, off_f, (int64_t)P * 4).view({P, 4}) : torch::empty({0}, fopts);

    auto dL_dsh_dc = (sh_dc.numel() > 0) ? empty_zero_f(sh_dc.sizes()) : torch::empty({0}, fopts);
    auto dL_dsh_rest = split_sh ? empty_zero_f(sh_rest.sizes()) : torch::empty({0}, fopts);

    if (P == 0 || point_list.numel() == 0) {
        return {dL_dmean2D, dL_dcolors, dL_dopacity, dL_dmeans3D, dL_dcov3D, dL_dsh_dc, dL_dsh_rest, dL_dscales, dL_drotations};
    }

    bool has_depth_grad = (dL_dout_depth.numel() > 0);
    auto dL_ddepths = has_depth_grad ? empty_zero_f({P}) : torch::empty({0}, fopts);
    float* dL_ddepths_ptr = has_depth_grad ? dL_ddepths.data_ptr<float>() : nullptr;
    auto dL_col_c = dL_dout_color.is_contiguous() ? dL_dout_color : dL_dout_color.contiguous();
    auto dL_dep_c = has_depth_grad ? (dL_dout_depth.is_contiguous() ? dL_dout_depth : dL_dout_depth.contiguous()) : dL_dout_depth;

    int bwd_blocks = num_tiles * 2; // 4 warps/CTA = half-tile L1 sharing
    auto launch_bwd = [&](auto has_dep_tag, auto fast_exp_tag) {
        fast_render_bwd_v5_kernel<decltype(has_dep_tag)::value, decltype(fast_exp_tag)::value><<<bwd_blocks, 128, 0, stream>>>(
            sorted_tiles.data_ptr<uint32_t>(),
            reinterpret_cast<const uint2*>(ranges.data_ptr<uint32_t>()),
            point_list.data_ptr<uint32_t>(),
            W, H, grid_x, num_tiles,
            bg.data_ptr<float>(),
            reinterpret_cast<const RenderGaussian*>(rgs_t.data_ptr<float>()),
            final_T.data_ptr<float>(),
            n_contrib.data_ptr<uint32_t>(),
            dL_col_c.data_ptr<float>(),
            has_depth_grad ? dL_dep_c.data_ptr<float>() : nullptr,
            dL_dmean2D.data_ptr<float>(),
            dL_dconic2D_ptr,
            dL_dopacity.data_ptr<float>(),
            dL_dcolors.data_ptr<float>(),
            has_depth_grad ? dL_ddepths_ptr : nullptr
        );
    };
    if (has_depth_grad) {
        if (fast_exp) launch_bwd(std::true_type{}, std::true_type{});
        else          launch_bwd(std::true_type{}, std::false_type{});
    } else {
        if (fast_exp) launch_bwd(std::false_type{}, std::true_type{});
        else          launch_bwd(std::false_type{}, std::false_type{});
    }

    int pre_blocks = (P + 255) / 256;
    fast_cov2d_scale_rot_bwd_v3_kernel<<<pre_blocks, 256, 0, stream>>>(
        P,
        means3D.data_ptr<float>(),
        radii.data_ptr<int>(),
        cov3Ds.data_ptr<float>(),
        has_sc ? scales.data_ptr<float>() : nullptr,
        has_rot ? rotations.data_ptr<float>() : nullptr,
        scale_modifier,
        focal_x, focal_y, tan_fovx, tan_fovy,
        viewmatrix.data_ptr<float>(),
        projmatrix.data_ptr<float>(),
        dL_dconic2D_ptr,
        dL_dmean2D.data_ptr<float>(),
        has_depth_grad ? dL_ddepths_ptr : nullptr,
        dL_dmeans3D.data_ptr<float>(),
        need_cov3d_grad ? dL_dcov3D.data_ptr<float>() : nullptr,
        has_sc ? dL_dscales.data_ptr<float>() : nullptr,
        has_rot ? dL_drotations.data_ptr<float>() : nullptr
    );

    if (sh_dc.numel() > 0) {
        int sh_blocks = (P * 16 + 255) / 256;
        fast_sh_bwd_v3_kernel<<<sh_blocks, 256, 0, stream>>>(
            P, degree, M, M_rest,
            means3D.data_ptr<float>(),
            radii.data_ptr<int>(),
            sh_dc.data_ptr<float>(),
            split_sh ? sh_rest.data_ptr<float>() : nullptr,
            clamped.data_ptr<uint8_t>(),
            campos.data_ptr<float>(),
            dL_dcolors.data_ptr<float>(),
            dL_dmeans3D.data_ptr<float>(),
            dL_dsh_dc.data_ptr<float>(),
            split_sh ? dL_dsh_rest.data_ptr<float>() : nullptr
        );
    }

    return {dL_dmean2D, dL_dcolors, dL_dopacity, dL_dmeans3D, dL_dcov3D, dL_dsh_dc, dL_dsh_rest, dL_dscales, dL_drotations};
}

struct FastRasterizeSplitSHV5CppFn : public torch::autograd::Function<FastRasterizeSplitSHV5CppFn> {
    static torch::autograd::variable_list forward(
        torch::autograd::AutogradContext* ctx,
        const torch::Tensor& means3D,
        const torch::Tensor& means2D,
        const torch::Tensor& sh_dc,
        const torch::Tensor& sh_rest,
        const torch::Tensor& colors_precomp,
        const torch::Tensor& opacities,
        const torch::Tensor& scales,
        const torch::Tensor& rotations,
        const torch::Tensor& cov3Ds_precomp,
        const torch::Tensor& bg,
        const torch::Tensor& viewmatrix,
        const torch::Tensor& projmatrix,
        const torch::Tensor& campos,
        double scale_modifier,
        double tan_fovx,
        double tan_fovy,
        int64_t image_height,
        int64_t image_width,
        int64_t sh_degree,
        bool fast_exp
    ) {
        ctx->set_materialize_grads(false);
        auto m3_c  = means3D.is_contiguous() ? means3D : means3D.contiguous();
        auto dc_c  = (sh_dc.numel() > 0 && !sh_dc.is_contiguous()) ? sh_dc.contiguous() : sh_dc;
        auto rs_c  = (sh_rest.numel() > 0 && !sh_rest.is_contiguous()) ? sh_rest.contiguous() : sh_rest;
        auto col_c = (colors_precomp.numel() > 0 && !colors_precomp.is_contiguous()) ? colors_precomp.contiguous() : colors_precomp;
        auto opa_c = opacities.is_contiguous() ? opacities : opacities.contiguous();
        auto sc_c  = (scales.numel() > 0 && !scales.is_contiguous()) ? scales.contiguous() : scales;
        auto rot_c = (rotations.numel() > 0 && !rotations.is_contiguous()) ? rotations.contiguous() : rotations;
        auto cov_c = (cov3Ds_precomp.numel() > 0 && !cov3Ds_precomp.is_contiguous()) ? cov3Ds_precomp.contiguous() : cov3Ds_precomp;
        auto bg_c  = bg.is_contiguous() ? bg : bg.contiguous();
        auto vm_c  = viewmatrix.is_contiguous() ? viewmatrix : viewmatrix.contiguous();
        auto pm_c  = projmatrix.is_contiguous() ? projmatrix : projmatrix.contiguous();
        auto cp_c  = campos.is_contiguous() ? campos : campos.contiguous();

        torch::Tensor vis_filter;
        auto res = fast_rasterize_forward_v5_impl(
            bg_c, m3_c, col_c, opa_c, sc_c, rot_c,
            (float)scale_modifier, cov_c, vm_c, pm_c,
            (float)tan_fovx, (float)tan_fovy,
            (int)image_height, (int)image_width,
            dc_c, rs_c, (int)sh_degree, cp_c, fast_exp, &vis_filter
        );

        ctx->saved_data["scale_modifier"] = scale_modifier;
        ctx->saved_data["tan_fovx"] = tan_fovx;
        ctx->saved_data["tan_fovy"] = tan_fovy;
        ctx->saved_data["image_height"] = image_height;
        ctx->saved_data["image_width"] = image_width;
        ctx->saved_data["sh_degree"] = sh_degree;
        ctx->saved_data["fast_exp"] = fast_exp;
        ctx->saved_data["has_dc"]  = (sh_dc.numel() > 0);
        ctx->saved_data["has_rs"]  = (sh_rest.numel() > 0);
        ctx->saved_data["has_col"] = (colors_precomp.numel() > 0);
        ctx->saved_data["has_sc"]  = (scales.numel() > 0);
        ctx->saved_data["has_rot"] = (rotations.numel() > 0);
        ctx->saved_data["has_cov"] = (cov3Ds_precomp.numel() > 0);

        ctx->save_for_backward({
            bg_c, vm_c, pm_c, cp_c,
            col_c, m3_c, sc_c, rot_c, cov_c, res[1], dc_c, rs_c,
            res[3], res[4], res[5], res[6], res[7], res[8], res[9], res[10]
        });

        ctx->mark_non_differentiable({res[1], vis_filter});
        (void)means2D;
        return {res[0], res[1], res[2], vis_filter};
    }

    static torch::autograd::variable_list backward(
        torch::autograd::AutogradContext* ctx,
        torch::autograd::variable_list grad_outputs
    ) {
        auto saved = ctx->get_saved_variables();
        auto m3_c = saved[5];
        int64_t H = ctx->saved_data["image_height"].toInt();
        int64_t W = ctx->saved_data["image_width"].toInt();
        auto g_col = grad_outputs[0].defined()
            ? grad_outputs[0]
            : torch::zeros({3, H, W}, m3_c.options());
        auto g_dep = (grad_outputs[2].defined() && grad_outputs[2].numel() > 0)
            ? grad_outputs[2]
            : torch::empty({0}, m3_c.options());

        auto bwd = fast_rasterize_backward_v5(
            saved[0], m3_c, saved[9], saved[4], saved[6], saved[7],
            (float)ctx->saved_data["scale_modifier"].toDouble(),
            saved[8], saved[1], saved[2],
            (float)ctx->saved_data["tan_fovx"].toDouble(),
            (float)ctx->saved_data["tan_fovy"].toDouble(),
            g_col, g_dep, saved[10], saved[11],
            (int)ctx->saved_data["sh_degree"].toInt(),
            saved[3],
            ctx->saved_data["fast_exp"].toBool(),
            saved[12], saved[13], saved[14], saved[15], saved[16], saved[17], saved[18], saved[19]
        );

        torch::Tensor undef;
        return {
            bwd[3],
            bwd[0],
            ctx->saved_data["has_dc"].toBool()  ? bwd[5] : undef,
            ctx->saved_data["has_rs"].toBool()  ? bwd[6] : undef,
            ctx->saved_data["has_col"].toBool() ? bwd[1] : undef,
            bwd[2],
            ctx->saved_data["has_sc"].toBool()  ? bwd[7] : undef,
            ctx->saved_data["has_rot"].toBool() ? bwd[8] : undef,
            ctx->saved_data["has_cov"].toBool() ? bwd[4] : undef,
            undef, undef, undef, undef,
            undef, undef, undef, undef, undef, undef, undef
        };
    }
};

std::vector<torch::Tensor> rasterize_split_sh_v5_autograd(
    const torch::Tensor& means3D,
    const torch::Tensor& means2D,
    const torch::Tensor& sh_dc,
    const torch::Tensor& sh_rest,
    const torch::Tensor& colors_precomp,
    const torch::Tensor& opacities,
    const torch::Tensor& scales,
    const torch::Tensor& rotations,
    const torch::Tensor& cov3Ds_precomp,
    const torch::Tensor& bg,
    const torch::Tensor& viewmatrix,
    const torch::Tensor& projmatrix,
    const torch::Tensor& campos,
    double scale_modifier,
    double tan_fovx,
    double tan_fovy,
    int64_t image_height,
    int64_t image_width,
    int64_t sh_degree,
    bool fast_exp
) {
    return FastRasterizeSplitSHV5CppFn::apply(
        means3D, means2D, sh_dc, sh_rest, colors_precomp, opacities, scales, rotations, cov3Ds_precomp,
        bg, viewmatrix, projmatrix, campos,
        scale_modifier, tan_fovx, tan_fovy, image_height, image_width, sh_degree, fast_exp
    );
}

struct FastRasterizeSplitSHV5DirectCppFn : public torch::autograd::Function<FastRasterizeSplitSHV5DirectCppFn> {
    static torch::autograd::variable_list forward(
        torch::autograd::AutogradContext* ctx,
        const torch::Tensor& means3D,
        const torch::Tensor& opacities,
        const torch::Tensor& scales,
        const torch::Tensor& rotations,
        const NonDiffRasterPack& pack,
        double scale_modifier,
        double tan_fovx,
        double tan_fovy,
        int64_t image_height,
        int64_t image_width,
        int64_t sh_degree,
        bool fast_exp
    ) {
        ctx->set_materialize_grads(false);
        auto m3_c  = means3D.is_contiguous() ? means3D : means3D.contiguous();
        auto dc_c  = (pack.sh_dc.numel() > 0 && !pack.sh_dc.is_contiguous()) ? pack.sh_dc.contiguous() : pack.sh_dc;
        auto rs_c  = (pack.sh_rest.numel() > 0 && !pack.sh_rest.is_contiguous()) ? pack.sh_rest.contiguous() : pack.sh_rest;
        auto opa_c = opacities.is_contiguous() ? opacities : opacities.contiguous();
        auto sc_c  = (scales.numel() > 0 && !scales.is_contiguous()) ? scales.contiguous() : scales;
        auto rot_c = (rotations.numel() > 0 && !rotations.is_contiguous()) ? rotations.contiguous() : rotations;
        auto bg_c  = pack.bg.is_contiguous() ? pack.bg : pack.bg.contiguous();
        auto vm_c  = pack.viewmatrix.is_contiguous() ? pack.viewmatrix : pack.viewmatrix.contiguous();
        auto pm_c  = pack.projmatrix.is_contiguous() ? pack.projmatrix : pack.projmatrix.contiguous();
        auto cp_c  = pack.campos.is_contiguous() ? pack.campos : pack.campos.contiguous();
        auto empty = torch::empty({0}, m3_c.options());

        torch::Tensor vis_filter;
        auto res = fast_rasterize_forward_v5_impl(
            bg_c, m3_c, empty, opa_c, sc_c, rot_c,
            (float)scale_modifier, empty, vm_c, pm_c,
            (float)tan_fovx, (float)tan_fovy,
            (int)image_height, (int)image_width,
            dc_c, rs_c, (int)sh_degree, cp_c, fast_exp, &vis_filter
        );

        ctx->saved_data["scale_modifier"] = scale_modifier;
        ctx->saved_data["tan_fovx"] = tan_fovx;
        ctx->saved_data["tan_fovy"] = tan_fovy;
        ctx->saved_data["image_height"] = image_height;
        ctx->saved_data["image_width"] = image_width;
        ctx->saved_data["sh_degree"] = sh_degree;
        ctx->saved_data["fast_exp"] = fast_exp;

        ctx->save_for_backward({
            bg_c, vm_c, pm_c, cp_c,
            m3_c, sc_c, rot_c, res[1],
            pack.means2D, pack.sh_dc, pack.sh_rest,
            res[3], res[4], res[5], res[6], res[7], res[8], res[9], res[10]
        });

        ctx->mark_non_differentiable({res[1], vis_filter});
        return {res[0], res[1], res[2], vis_filter};
    }

    static torch::autograd::variable_list backward(
        torch::autograd::AutogradContext* ctx,
        torch::autograd::variable_list grad_outputs
    ) {
        auto saved = ctx->get_saved_variables();
        auto m3_c = saved[4];
        int64_t H = ctx->saved_data["image_height"].toInt();
        int64_t W = ctx->saved_data["image_width"].toInt();
        auto empty = torch::empty({0}, m3_c.options());
        auto g_col = grad_outputs[0].defined()
            ? grad_outputs[0]
            : torch::zeros({3, H, W}, m3_c.options());
        auto g_dep = (grad_outputs[2].defined() && grad_outputs[2].numel() > 0)
            ? grad_outputs[2]
            : empty;
        auto dc_c = (saved[9].numel() > 0 && !saved[9].is_contiguous()) ? saved[9].contiguous() : saved[9];
        auto rs_c = (saved[10].numel() > 0 && !saved[10].is_contiguous()) ? saved[10].contiguous() : saved[10];

        auto bwd = fast_rasterize_backward_v5(
            saved[0], m3_c, saved[7], empty, saved[5], saved[6],
            (float)ctx->saved_data["scale_modifier"].toDouble(),
            empty, saved[1], saved[2],
            (float)ctx->saved_data["tan_fovx"].toDouble(),
            (float)ctx->saved_data["tan_fovy"].toDouble(),
            g_col, g_dep, dc_c, rs_c,
            (int)ctx->saved_data["sh_degree"].toInt(),
            saved[3],
            ctx->saved_data["fast_exp"].toBool(),
            saved[11], saved[12], saved[13], saved[14], saved[15], saved[16], saved[17], saved[18]
        );

        accum_leaf_grad_rast(saved[8], bwd[0]);  // means2D
        if (saved[9].numel() > 0)  accum_leaf_grad_rast(saved[9], bwd[5]);   // sh_dc
        if (saved[10].numel() > 0) accum_leaf_grad_rast(saved[10], bwd[6]);  // sh_rest

        torch::Tensor undef;
        return {
            bwd[3], // means3D
            bwd[2], // opacities
            bwd[7], // scales
            bwd[8], // rotations
            undef,  // pack
            undef, undef, undef, undef, undef, undef, undef
        };
    }
};

std::vector<torch::Tensor> rasterize_split_sh_v5_direct_autograd(
    const torch::Tensor& means3D,
    const torch::Tensor& means2D,
    const torch::Tensor& sh_dc,
    const torch::Tensor& sh_rest,
    const torch::Tensor& opacities,
    const torch::Tensor& scales,
    const torch::Tensor& rotations,
    const torch::Tensor& bg,
    const torch::Tensor& viewmatrix,
    const torch::Tensor& projmatrix,
    const torch::Tensor& campos,
    double scale_modifier,
    double tan_fovx,
    double tan_fovy,
    int64_t image_height,
    int64_t image_width,
    int64_t sh_degree,
    bool fast_exp
) {
    NonDiffRasterPack pack{means2D, sh_dc, sh_rest, bg, viewmatrix, projmatrix, campos};
    return FastRasterizeSplitSHV5DirectCppFn::apply(
        means3D, opacities, scales, rotations, pack,
        scale_modifier, tan_fovx, tan_fovy, image_height, image_width, sh_degree, fast_exp
    );
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &fast_rasterize_forward, "Fast Gaussian rasterizer forward (tight tile culling + warp early exit)");
    m.def("backward", &fast_rasterize_backward, "Fast Gaussian rasterizer backward (warp-reduced atomics + max-contrib early start)");
    m.def("forward_split_sh", &fast_rasterize_forward_split_sh, "Fast Gaussian rasterizer forward with zero-copy split SH + cudaMemsetAsync");
    m.def("backward_split_sh", &fast_rasterize_backward_split_sh, "Fast Gaussian rasterizer backward with zero-copy split SH + cudaMemsetAsync");
    m.def("forward_v2", &fast_rasterize_forward_v2, "Fast Gaussian rasterizer v2 forward (bitmask + thresh skip + tile sort + 8x4 warps)");
    m.def("backward_v2", &fast_rasterize_backward_v2, "Fast Gaussian rasterizer v2 backward (thresh skip + 8x4 warps + 1-lane path + fused coalesced SH/cov2d bwd)");
    m.def("forward_v3", &fast_rasterize_forward_v3, "Fast Gaussian rasterizer v3 forward (8-bit warp AABB mask + 32-G ballot skip + O(H) ellipse + persistent workspace)");
    m.def("backward_v3", &fast_rasterize_backward_v3, "Fast Gaussian rasterizer v3 backward (warp AABB ballot skip + 4-CTA occupancy + split coalesced SH / Cov2D bwd + packed outputs)");
    m.def("rasterize_split_sh_v3_autograd", &rasterize_split_sh_v3_autograd, "C++ autograd Fast Gaussian rasterizer v3 (zero Python GIL + fused vis_filter)");
    m.def("forward_v4", &fast_rasterize_forward_v4, "Fast Gaussian rasterizer v4 forward (RenderGaussian 3xfloat4 + zero-smem register-shuffle 8x4 warp-indep)");
    m.def("backward_v4", &fast_rasterize_backward_v4, "Fast Gaussian rasterizer v4 backward (RenderGaussian 3xfloat4 + zero-smem register-shuffle 8x4 warp-indep)");
    m.def("rasterize_split_sh_v4_autograd", &rasterize_split_sh_v4_autograd, "C++ autograd Fast Gaussian rasterizer v4 (RenderGaussian 3xfloat4 + zero-smem warp-indep)");
    m.def("rasterize_split_sh_v4_direct_autograd", &rasterize_split_sh_v4_direct_autograd, "C++ direct-grad autograd Fast Gaussian rasterizer v4 (0 leaf AccumulateGrad)");
    m.def("forward_v5", &fast_rasterize_forward_v5, "Fast Gaussian rasterizer v5 forward (tight 1/16px AABB + exact ellipse-rect + 5-pass depth27 sort + 128t half-tile)");
    m.def("backward_v5", &fast_rasterize_backward_v5, "Fast Gaussian rasterizer v5 backward (exact ellipse-rect + 128t half-tile + 4-reg-freed accum_r)");
    m.def("rasterize_split_sh_v5_autograd", &rasterize_split_sh_v5_autograd, "C++ autograd Fast Gaussian rasterizer v5");
    m.def("rasterize_split_sh_v5_direct_autograd", &rasterize_split_sh_v5_direct_autograd, "C++ direct-grad autograd Fast Gaussian rasterizer v5");
}
