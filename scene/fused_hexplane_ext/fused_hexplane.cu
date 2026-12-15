#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cmath>
#include <vector>

namespace {

constexpr int C_DIM = 32;
constexpr int MAX_REG_PLANES = 32;

struct RegPlanesDesc {
    const float* ptrs[MAX_REG_PLANES];
    float* grad_ptrs[MAX_REG_PLANES];
    int C[MAX_REG_PLANES];
    int H[MAX_REG_PLANES];
    int W[MAX_REG_PLANES];
    float w_smooth[MAX_REG_PLANES];
    float w_l1[MAX_REG_PLANES];
    int cw_offsets[MAX_REG_PLANES + 1];
    int num_planes;
    int total_cw;
};

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

// ============================================================================
// Part 1: Fused Multi-Plane Regularization (Smoothness + L1)
// ============================================================================

__global__ void fused_reg_fwd_kernel(RegPlanesDesc desc, float* __restrict__ out_loss) {
    __shared__ float smem[8];
    int col_idx = blockIdx.x * blockDim.x + threadIdx.x;
    float local_sum = 0.0f;

    if (col_idx < desc.total_cw) {
        // Binary/linear search for plane id (num_planes <= 32, typically 12)
        int p = 0;
        while (p + 1 < desc.num_planes && col_idx >= desc.cw_offsets[p + 1]) {
            ++p;
        }
        int local_col = col_idx - desc.cw_offsets[p];
        int C = desc.C[p];
        int H = desc.H[p];
        int W = desc.W[p];
        int c = local_col / W;
        int x = local_col - c * W;

        const float* base = desc.ptrs[p] + (size_t)c * (H * W) + x;
        float w_sm = desc.w_smooth[p];
        float w_l1 = desc.w_l1[p];

        float sum_sq = 0.0f;
        float sum_l1 = 0.0f;

        float t0 = base[0];
        if (w_l1 != 0.0f) sum_l1 += fabsf(1.0f - t0);
        float t1 = base[W];
        if (w_l1 != 0.0f) sum_l1 += fabsf(1.0f - t1);

        for (int y = 2; y < H; ++y) {
            float t2 = base[(size_t)y * W];
            if (w_l1 != 0.0f) sum_l1 += fabsf(1.0f - t2);
            float d2 = (t2 - t1) - (t1 - t0);
            sum_sq += d2 * d2;
            t0 = t1;
            t1 = t2;
        }

        if (w_sm != 0.0f && H > 2) {
            local_sum += sum_sq * (w_sm / (float)((size_t)C * (H - 2) * W));
        }
        if (w_l1 != 0.0f) {
            local_sum += sum_l1 * (w_l1 / (float)((size_t)C * H * W));
        }
    }

    // Block reduction (blockDim.x == 256 -> 8 warps)
    float wsum = warp_reduce_sum(local_sum);
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    if (lane == 0) smem[warp_id] = wsum;
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) {
            atomicAdd(out_loss, val);
        }
    }
}

__global__ void fused_reg_bwd_kernel(RegPlanesDesc desc, const float* __restrict__ grad_out_ptr) {
    int col_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (col_idx >= desc.total_cw) return;

    float grad_out = grad_out_ptr[0];

    int p = 0;
    while (p + 1 < desc.num_planes && col_idx >= desc.cw_offsets[p + 1]) {
        ++p;
    }
    int local_col = col_idx - desc.cw_offsets[p];
    int C = desc.C[p];
    int H = desc.H[p];
    int W = desc.W[p];
    int c = local_col / W;
    int x = local_col - c * W;

    const float* base = desc.ptrs[p] + (size_t)c * (H * W) + x;
    float* gbase = desc.grad_ptrs[p] + (size_t)c * (H * W) + x;

    float w_sm = desc.w_smooth[p];
    float w_l1 = desc.w_l1[p];
    float s_sm = (w_sm != 0.0f && H > 2) ? (grad_out * 2.0f * w_sm / (float)((size_t)C * (H - 2) * W)) : 0.0f;
    float s_l1 = (w_l1 != 0.0f) ? (grad_out * w_l1 / (float)((size_t)C * H * W)) : 0.0f;

    // Stream down y = 0..H-1 keeping a sliding window of t and d2
    // d2(k) = (t[k+2] - t[k+1]) - (t[k+1] - t[k]) for k in 0..H-3
    float t_cur = base[0];
    float t_p1 = (H > 1) ? base[W] : 0.0f;
    float t_p2 = (H > 2) ? base[2 * W] : 0.0f;

    float d2_m2 = 0.0f; // d2[y - 2]
    float d2_m1 = 0.0f; // d2[y - 1]
    float d2_0  = (H > 2) ? ((t_p2 - t_p1) - (t_p1 - t_cur)) : 0.0f; // d2[0]

    for (int y = 0; y < H; ++y) {
        float g = 0.0f;
        if (s_sm != 0.0f) {
            float acc = 0.0f;
            if (y >= 2) acc += d2_m2;
            if (y >= 1 && y <= H - 2) acc -= 2.0f * d2_m1;
            if (y <= H - 3) acc += d2_0;
            g += s_sm * acc;
        }
        if (s_l1 != 0.0f) {
            float diff = 1.0f - t_cur;
            float sgn = (diff > 0.0f) ? -1.0f : ((diff < 0.0f) ? 1.0f : 0.0f);
            g += s_l1 * sgn;
        }
        gbase[(size_t)y * W] = g;

        // Advance sliding window
        t_cur = t_p1;
        t_p1 = t_p2;
        if (y + 3 < H) {
            t_p2 = base[(size_t)(y + 3) * W];
        }
        d2_m2 = d2_m1;
        d2_m1 = d2_0;
        if (y + 1 <= H - 3) {
            d2_0 = (t_p2 - t_p1) - (t_p1 - t_cur);
        } else {
            d2_0 = 0.0f;
        }
    }
}

torch::Tensor fused_regulation_forward(
    const std::vector<torch::Tensor>& planes,
    const std::vector<float>& w_smooth,
    const std::vector<float>& w_l1
) {
    int n = (int)planes.size();
    TORCH_CHECK(n > 0 && n <= MAX_REG_PLANES, "invalid num planes");
    RegPlanesDesc desc{};
    desc.num_planes = n;
    int offset = 0;
    for (int i = 0; i < n; ++i) {
        const auto& t = planes[i];
        TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == torch::kFloat32, "planes must be contiguous CUDA fp32");
        desc.ptrs[i] = t.data_ptr<float>();
        desc.C[i] = (int)t.size(1);
        desc.H[i] = (int)t.size(2);
        desc.W[i] = (int)t.size(3);
        desc.w_smooth[i] = w_smooth[i];
        desc.w_l1[i] = w_l1[i];
        desc.cw_offsets[i] = offset;
        offset += desc.C[i] * desc.W[i];
    }
    desc.cw_offsets[n] = offset;
    desc.total_cw = offset;

    auto out = torch::zeros({}, planes[0].options());
    int threads = 256;
    int blocks = (desc.total_cw + threads - 1) / threads;
    fused_reg_fwd_kernel<<<blocks, threads>>>(desc, out.data_ptr<float>());
    return out;
}

std::vector<torch::Tensor> fused_regulation_backward(
    const torch::Tensor& grad_out,
    const std::vector<torch::Tensor>& planes,
    const std::vector<float>& w_smooth,
    const std::vector<float>& w_l1
) {
    int n = (int)planes.size();
    RegPlanesDesc desc{};
    desc.num_planes = n;
    std::vector<torch::Tensor> grads;
    grads.reserve(n);
    int offset = 0;
    for (int i = 0; i < n; ++i) {
        const auto& t = planes[i];
        auto g = torch::empty_like(t);
        desc.ptrs[i] = t.data_ptr<float>();
        desc.grad_ptrs[i] = g.data_ptr<float>();
        desc.C[i] = (int)t.size(1);
        desc.H[i] = (int)t.size(2);
        desc.W[i] = (int)t.size(3);
        desc.w_smooth[i] = w_smooth[i];
        desc.w_l1[i] = w_l1[i];
        desc.cw_offsets[i] = offset;
        offset += desc.C[i] * desc.W[i];
        grads.push_back(std::move(g));
    }
    desc.cw_offsets[n] = offset;
    desc.total_cw = offset;

    int threads = 256;
    int blocks = (desc.total_cw + threads - 1) / threads;
    fused_reg_bwd_kernel<<<blocks, threads>>>(desc, grad_out.data_ptr<float>());
    return grads;
}

// ============================================================================
// Part 2: Fused HexPlane Forward + Backward (C = 32, uniform scalar time t)
// ============================================================================

// Transpose [1, 32, H, W] -> [H, W, 32] (for spatial planes)
__global__ void transpose_chw_to_hwc32_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int HW
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = HW * C_DIM;
    if (idx >= total) return;
    int hw = idx >> 5;
    int c = idx & 31;
    dst[idx] = src[(size_t)c * HW + hw];
}

// Transpose [H, W, 32] -> [1, 32, H, W]
__global__ void transpose_hwc32_to_chw_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int HW
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = HW * C_DIM;
    if (idx >= total) return;
    int c = idx / HW;
    int hw = idx - c * HW;
    dst[idx] = src[(size_t)hw * C_DIM + c];
}

// Slice time plane [1, 32, T, R] at (t0, t1, wt0, wt1) -> [R, 32]
__global__ void slice_time_plane_kernel(
    const float* __restrict__ g_xt,
    const float* __restrict__ g_yt,
    const float* __restrict__ g_zt,
    float* __restrict__ s_xt,
    float* __restrict__ s_yt,
    float* __restrict__ s_zt,
    int T, int Rx, int Ry, int Rz,
    int t0, int t1, float wt0, float wt1
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_x = Rx * C_DIM;
    int total_y = Ry * C_DIM;
    int total_z = Rz * C_DIM;
    if (idx < total_x) {
        int x = idx >> 5;
        int c = idx & 31;
        size_t base = (size_t)c * (T * Rx);
        s_xt[idx] = wt0 * g_xt[base + (size_t)t0 * Rx + x] + wt1 * g_xt[base + (size_t)t1 * Rx + x];
    } else if (idx < total_x + total_y) {
        int j = idx - total_x;
        int y = j >> 5;
        int c = j & 31;
        size_t base = (size_t)c * (T * Ry);
        s_yt[j] = wt0 * g_yt[base + (size_t)t0 * Ry + y] + wt1 * g_yt[base + (size_t)t1 * Ry + y];
    } else if (idx < total_x + total_y + total_z) {
        int j = idx - total_x - total_y;
        int z = j >> 5;
        int c = j & 31;
        size_t base = (size_t)c * (T * Rz);
        s_zt[j] = wt0 * g_zt[base + (size_t)t0 * Rz + z] + wt1 * g_zt[base + (size_t)t1 * Rz + z];
    }
}

// Scatter grad_S [R, 32] -> grad_grid [1, 32, T, R] (assumed zero-initialized!)
__global__ void scatter_time_plane_grad_kernel(
    const float* __restrict__ ds_xt,
    const float* __restrict__ ds_yt,
    const float* __restrict__ ds_zt,
    float* __restrict__ dg_xt,
    float* __restrict__ dg_yt,
    float* __restrict__ dg_zt,
    int T, int Rx, int Ry, int Rz,
    int t0, int t1, float wt0, float wt1
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_x = Rx * C_DIM;
    int total_y = Ry * C_DIM;
    int total_z = Rz * C_DIM;
    if (idx < total_x) {
        int x = idx >> 5;
        int c = idx & 31;
        float v = ds_xt[idx];
        size_t base = (size_t)c * (T * Rx);
        if (t0 == t1) {
            dg_xt[base + (size_t)t0 * Rx + x] = (wt0 + wt1) * v;
        } else {
            dg_xt[base + (size_t)t0 * Rx + x] = wt0 * v;
            dg_xt[base + (size_t)t1 * Rx + x] = wt1 * v;
        }
    } else if (idx < total_x + total_y) {
        int j = idx - total_x;
        int y = j >> 5;
        int c = j & 31;
        float v = ds_yt[j];
        size_t base = (size_t)c * (T * Ry);
        if (t0 == t1) {
            dg_yt[base + (size_t)t0 * Ry + y] = (wt0 + wt1) * v;
        } else {
            dg_yt[base + (size_t)t0 * Ry + y] = wt0 * v;
            dg_yt[base + (size_t)t1 * Ry + y] = wt1 * v;
        }
    } else if (idx < total_x + total_y + total_z) {
        int j = idx - total_x - total_y;
        int z = j >> 5;
        int c = j & 31;
        float v = ds_zt[j];
        size_t base = (size_t)c * (T * Rz);
        if (t0 == t1) {
            dg_zt[base + (size_t)t0 * Rz + z] = (wt0 + wt1) * v;
        } else {
            dg_zt[base + (size_t)t0 * Rz + z] = wt0 * v;
            dg_zt[base + (size_t)t1 * Rz + z] = wt1 * v;
        }
    }
}

__device__ __forceinline__ void coord_1d(float u, int R, int& i0, int& i1, float& w0, float& w1, float& gmult) {
    float limit = (float)(R - 1);
    float ix = ((u + 1.0f) * 0.5f) * limit;
    gmult = 0.5f * limit;
    if (ix <= 0.0f) {
        ix = 0.0f;
        gmult = 0.0f;
    } else if (ix >= limit) {
        ix = limit;
        gmult = 0.0f;
    }
    i0 = (int)floorf(ix);
    i1 = min(i0 + 1, R - 1);
    float f = ix - (float)i0;
    w0 = 1.0f - f;
    w1 = f;
}

__device__ __forceinline__ float bilinear_hwc32(
    const float* __restrict__ plane, int W,
    int x0, int x1, int y0, int y1,
    float wx0, float wx1, float wy0, float wy1,
    int c,
    float& g00, float& g01, float& g10, float& g11
) {
    g00 = plane[((size_t)y0 * W + x0) * C_DIM + c];
    g01 = plane[((size_t)y0 * W + x1) * C_DIM + c];
    g10 = plane[((size_t)y1 * W + x0) * C_DIM + c];
    g11 = plane[((size_t)y1 * W + x1) * C_DIM + c];
    return (wy0 * wx0) * g00 + (wy0 * wx1) * g01 + (wy1 * wx0) * g10 + (wy1 * wx1) * g11;
}

__global__ void hexplane_fwd_scale_kernel(
    const float* __restrict__ pts,    // [N, 3]
    const float* __restrict__ aabb,   // [2, 3]
    const float* __restrict__ xy,     // [Ry, Rx, 32]
    const float* __restrict__ xz,     // [Rz, Rx, 32]
    const float* __restrict__ yz,     // [Rz, Ry, 32]
    const float* __restrict__ s_xt,   // [Rx, 32]
    const float* __restrict__ s_yt,   // [Ry, 32]
    const float* __restrict__ s_zt,   // [Rz, 32]
    float* __restrict__ out,          // [N, out_stride]
    int N, int out_stride, int out_offset,
    int Rx, int Ry, int Rz
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int c = threadIdx.x & 31;
    if (warp_id >= N) return;

    float a0x = aabb[0], a0y = aabb[1], a0z = aabb[2];
    float inv_dx = 2.0f / (aabb[3] - a0x);
    float inv_dy = 2.0f / (aabb[4] - a0y);
    float inv_dz = 2.0f / (aabb[5] - a0z);

    float px = (pts[warp_id * 3 + 0] - a0x) * inv_dx - 1.0f;
    float py = (pts[warp_id * 3 + 1] - a0y) * inv_dy - 1.0f;
    float pz = (pts[warp_id * 3 + 2] - a0z) * inv_dz - 1.0f;

    int x0, x1, y0, y1, z0, z1;
    float wx0, wx1, wy0, wy1, wz0, wz1, gx, gy, gz;
    coord_1d(px, Rx, x0, x1, wx0, wx1, gx);
    coord_1d(py, Ry, y0, y1, wy0, wy1, gy);
    coord_1d(pz, Rz, z0, z1, wz0, wz1, gz);

    float g00, g01, g10, g11;
    float f0 = bilinear_hwc32(xy, Rx, x0, x1, y0, y1, wx0, wx1, wy0, wy1, c, g00, g01, g10, g11);
    float f1 = bilinear_hwc32(xz, Rx, x0, x1, z0, z1, wx0, wx1, wz0, wz1, c, g00, g01, g10, g11);
    float f2 = wx0 * s_xt[x0 * C_DIM + c] + wx1 * s_xt[x1 * C_DIM + c];
    float f3 = bilinear_hwc32(yz, Ry, y0, y1, z0, z1, wy0, wy1, wz0, wz1, c, g00, g01, g10, g11);
    float f4 = wy0 * s_yt[y0 * C_DIM + c] + wy1 * s_yt[y1 * C_DIM + c];
    float f5 = wz0 * s_zt[z0 * C_DIM + c] + wz1 * s_zt[z1 * C_DIM + c];

    float prod = ((((f0 * f1) * f2) * f3) * f4) * f5;
    out[(size_t)warp_id * out_stride + out_offset + c] = prod;
}

__global__ void hexplane_bwd_scale_kernel(
    const float* __restrict__ grad_out, // [N, out_stride]
    const float* __restrict__ pts,      // [N, 3]
    const float* __restrict__ aabb,     // [2, 3]
    const float* __restrict__ xy,       // [Ry, Rx, 32]
    const float* __restrict__ xz,       // [Rz, Rx, 32]
    const float* __restrict__ yz,       // [Rz, Ry, 32]
    const float* __restrict__ s_xt,     // [Rx, 32]
    const float* __restrict__ s_yt,     // [Ry, 32]
    const float* __restrict__ s_zt,     // [Rz, 32]
    float* __restrict__ grad_pts,       // [N, 3]
    float* __restrict__ d_xy,           // [Ry, Rx, 32]
    float* __restrict__ d_xz,           // [Rz, Rx, 32]
    float* __restrict__ d_yz,           // [Rz, Ry, 32]
    float* __restrict__ d_s_xt,         // [Rx, 32]
    float* __restrict__ d_s_yt,         // [Ry, 32]
    float* __restrict__ d_s_zt,         // [Rz, 32]
    int N, int out_stride, int out_offset,
    int Rx, int Ry, int Rz,
    bool accum_pts
) {
    extern __shared__ float smem[];
    float* sm_xt = smem;
    float* sm_yt = sm_xt + Rx * C_DIM;
    float* sm_zt = sm_yt + Ry * C_DIM;
    int sm_total = (Rx + Ry + Rz) * C_DIM;

    for (int k = threadIdx.x; k < sm_total; k += blockDim.x) {
        smem[k] = 0.0f;
    }
    __syncthreads();

    float a0x = aabb[0], a0y = aabb[1], a0z = aabb[2];
    float inv_dx = 2.0f / (aabb[3] - a0x);
    float inv_dy = 2.0f / (aabb[4] - a0y);
    float inv_dz = 2.0f / (aabb[5] - a0z);

    int c = threadIdx.x & 31;
    int warp_in_block = threadIdx.x >> 5;
    int warps_per_block = blockDim.x >> 5;
    int global_warp = blockIdx.x * warps_per_block + warp_in_block;
    int total_warps = gridDim.x * warps_per_block;

    for (int i = global_warp; i < N; i += total_warps) {
        float px = (pts[i * 3 + 0] - a0x) * inv_dx - 1.0f;
        float py = (pts[i * 3 + 1] - a0y) * inv_dy - 1.0f;
        float pz = (pts[i * 3 + 2] - a0z) * inv_dz - 1.0f;

        int x0, x1, y0, y1, z0, z1;
        float wx0, wx1, wy0, wy1, wz0, wz1, gx, gy, gz;
        coord_1d(px, Rx, x0, x1, wx0, wx1, gx);
        coord_1d(py, Ry, y0, y1, wy0, wy1, gy);
        coord_1d(pz, Rz, z0, z1, wz0, wz1, gz);

        float xy00, xy01, xy10, xy11;
        float f0 = bilinear_hwc32(xy, Rx, x0, x1, y0, y1, wx0, wx1, wy0, wy1, c, xy00, xy01, xy10, xy11);
        float xz00, xz01, xz10, xz11;
        float f1 = bilinear_hwc32(xz, Rx, x0, x1, z0, z1, wx0, wx1, wz0, wz1, c, xz00, xz01, xz10, xz11);
        float xt0 = s_xt[x0 * C_DIM + c];
        float xt1 = s_xt[x1 * C_DIM + c];
        float f2 = wx0 * xt0 + wx1 * xt1;
        float yz00, yz01, yz10, yz11;
        float f3 = bilinear_hwc32(yz, Ry, y0, y1, z0, z1, wy0, wy1, wz0, wz1, c, yz00, yz01, yz10, yz11);
        float yt0 = s_yt[y0 * C_DIM + c];
        float yt1 = s_yt[y1 * C_DIM + c];
        float f4 = wy0 * yt0 + wy1 * yt1;
        float zt0 = s_zt[z0 * C_DIM + c];
        float zt1 = s_zt[z1 * C_DIM + c];
        float f5 = wz0 * zt0 + wz1 * zt1;

        float go = grad_out[(size_t)i * out_stride + out_offset + c];
        float p01 = f0 * f1;
        float p23 = f2 * f3;
        float p45 = f4 * f5;

        float d0 = go * (f1 * p23 * p45);
        float d1 = go * (f0 * p23 * p45);
        float d2 = go * (p01 * f3 * p45);
        float d3 = go * (p01 * f2 * p45);
        float d4 = go * (p01 * p23 * f5);
        float d5 = go * (p01 * p23 * f4);

        // Grad w.r.t. pts (px, py, pz)
        float dpx = (d0 * (wy0 * (xy01 - xy00) + wy1 * (xy11 - xy10))
                   + d1 * (wz0 * (xz01 - xz00) + wz1 * (xz11 - xz10))
                   + d2 * (xt1 - xt0)) * gx;
        float dpy = (d0 * (wx0 * (xy10 - xy00) + wx1 * (xy11 - xy01))
                   + d3 * (wz0 * (yz01 - yz00) + wz1 * (yz11 - yz10))
                   + d4 * (yt1 - yt0)) * gy;
        float dpz = (d1 * (wx0 * (xz10 - xz00) + wx1 * (xz11 - xz01))
                   + d3 * (wy0 * (yz10 - yz00) + wy1 * (yz11 - yz01))
                   + d5 * (zt1 - zt0)) * gz;

        dpx = warp_reduce_sum(dpx);
        dpy = warp_reduce_sum(dpy);
        dpz = warp_reduce_sum(dpz);
        if (c == 0) {
            if (accum_pts) {
                grad_pts[i * 3 + 0] += dpx * inv_dx;
                grad_pts[i * 3 + 1] += dpy * inv_dy;
                grad_pts[i * 3 + 2] += dpz * inv_dz;
            } else {
                grad_pts[i * 3 + 0] = dpx * inv_dx;
                grad_pts[i * 3 + 1] = dpy * inv_dy;
                grad_pts[i * 3 + 2] = dpz * inv_dz;
            }
        }

        // Accumulate time plane grads into conflict-free shared memory
        atomicAdd(&sm_xt[x0 * C_DIM + c], wx0 * d2);
        atomicAdd(&sm_xt[x1 * C_DIM + c], wx1 * d2);
        atomicAdd(&sm_yt[y0 * C_DIM + c], wy0 * d4);
        atomicAdd(&sm_yt[y1 * C_DIM + c], wy1 * d4);
        atomicAdd(&sm_zt[z0 * C_DIM + c], wz0 * d5);
        atomicAdd(&sm_zt[z1 * C_DIM + c], wz1 * d5);

        // Accumulate spatial plane grads into coalesced HWC32 global buffers (L2-resident)
        atomicAdd(&d_xy[((size_t)y0 * Rx + x0) * C_DIM + c], (wy0 * wx0) * d0);
        atomicAdd(&d_xy[((size_t)y0 * Rx + x1) * C_DIM + c], (wy0 * wx1) * d0);
        atomicAdd(&d_xy[((size_t)y1 * Rx + x0) * C_DIM + c], (wy1 * wx0) * d0);
        atomicAdd(&d_xy[((size_t)y1 * Rx + x1) * C_DIM + c], (wy1 * wx1) * d0);

        atomicAdd(&d_xz[((size_t)z0 * Rx + x0) * C_DIM + c], (wz0 * wx0) * d1);
        atomicAdd(&d_xz[((size_t)z0 * Rx + x1) * C_DIM + c], (wz0 * wx1) * d1);
        atomicAdd(&d_xz[((size_t)z1 * Rx + x0) * C_DIM + c], (wz1 * wx0) * d1);
        atomicAdd(&d_xz[((size_t)z1 * Rx + x1) * C_DIM + c], (wz1 * wx1) * d1);

        atomicAdd(&d_yz[((size_t)z0 * Ry + y0) * C_DIM + c], (wz0 * wy0) * d3);
        atomicAdd(&d_yz[((size_t)z0 * Ry + y1) * C_DIM + c], (wz0 * wy1) * d3);
        atomicAdd(&d_yz[((size_t)z1 * Ry + y0) * C_DIM + c], (wz1 * wy0) * d3);
        atomicAdd(&d_yz[((size_t)z1 * Ry + y1) * C_DIM + c], (wz1 * wy1) * d3);
    }

    __syncthreads();
    // Flush shared-memory time-plane grads once per CTA
    for (int k = threadIdx.x; k < Rx * C_DIM; k += blockDim.x) {
        float v = sm_xt[k];
        if (v != 0.0f) atomicAdd(&d_s_xt[k], v);
    }
    for (int k = threadIdx.x; k < Ry * C_DIM; k += blockDim.x) {
        float v = sm_yt[k];
        if (v != 0.0f) atomicAdd(&d_s_yt[k], v);
    }
    for (int k = threadIdx.x; k < Rz * C_DIM; k += blockDim.x) {
        float v = sm_zt[k];
        if (v != 0.0f) atomicAdd(&d_s_zt[k], v);
    }
}

static void compute_time_weights(float t_scalar, int T, int& t0, int& t1, float& wt0, float& wt1) {
    float limit = (float)(T - 1);
    float it = ((t_scalar + 1.0f) * 0.5f) * limit;
    if (it <= 0.0f) it = 0.0f;
    else if (it >= limit) it = limit;
    t0 = (int)std::floor(it);
    t1 = std::min(t0 + 1, T - 1);
    float ft = it - (float)t0;
    wt0 = 1.0f - ft;
    wt1 = ft;
}

// Forward: takes pts [N,3], aabb [2,3], t_scalar, and 6*num_scales grids
// Returns: (out [N, 32*num_scales], list of transposed spatial planes & sliced time planes saved for bwd)
std::vector<torch::Tensor> fused_hexplane_forward(
    const torch::Tensor& pts,
    const torch::Tensor& aabb,
    double t_scalar,
    const std::vector<torch::Tensor>& grids_flat // 6 * num_scales tensors
) {
    int num_scales = (int)grids_flat.size() / 6;
    TORCH_CHECK(grids_flat.size() == (size_t)(num_scales * 6), "grids_flat must be multiple of 6");
    int N = (int)pts.size(0);
    int out_dim = num_scales * C_DIM;
    auto opts = pts.options();
    auto out = torch::empty({N, out_dim}, opts);

    std::vector<torch::Tensor> ret;
    ret.reserve(1 + num_scales * 6);
    ret.push_back(out);

    for (int s = 0; s < num_scales; ++s) {
        const auto& g_xy = grids_flat[s * 6 + 0];
        const auto& g_xz = grids_flat[s * 6 + 1];
        const auto& g_xt = grids_flat[s * 6 + 2];
        const auto& g_yz = grids_flat[s * 6 + 3];
        const auto& g_yt = grids_flat[s * 6 + 4];
        const auto& g_zt = grids_flat[s * 6 + 5];

        int Ry = (int)g_xy.size(2), Rx = (int)g_xy.size(3);
        int Rz = (int)g_xz.size(2);
        int T  = (int)g_xt.size(2);

        auto xy_hwc = torch::empty({Ry, Rx, C_DIM}, opts);
        auto xz_hwc = torch::empty({Rz, Rx, C_DIM}, opts);
        auto yz_hwc = torch::empty({Rz, Ry, C_DIM}, opts);
        auto s_xt = torch::empty({Rx, C_DIM}, opts);
        auto s_yt = torch::empty({Ry, C_DIM}, opts);
        auto s_zt = torch::empty({Rz, C_DIM}, opts);

        int threads = 256;
        transpose_chw_to_hwc32_kernel<<<(Ry * Rx * C_DIM + threads - 1) / threads, threads>>>(g_xy.data_ptr<float>(), xy_hwc.data_ptr<float>(), Ry * Rx);
        transpose_chw_to_hwc32_kernel<<<(Rz * Rx * C_DIM + threads - 1) / threads, threads>>>(g_xz.data_ptr<float>(), xz_hwc.data_ptr<float>(), Rz * Rx);
        transpose_chw_to_hwc32_kernel<<<(Rz * Ry * C_DIM + threads - 1) / threads, threads>>>(g_yz.data_ptr<float>(), yz_hwc.data_ptr<float>(), Rz * Ry);

        int t0, t1; float wt0, wt1;
        compute_time_weights((float)t_scalar, T, t0, t1, wt0, wt1);
        int total_s = (Rx + Ry + Rz) * C_DIM;
        slice_time_plane_kernel<<<(total_s + threads - 1) / threads, threads>>>(
            g_xt.data_ptr<float>(), g_yt.data_ptr<float>(), g_zt.data_ptr<float>(),
            s_xt.data_ptr<float>(), s_yt.data_ptr<float>(), s_zt.data_ptr<float>(),
            T, Rx, Ry, Rz, t0, t1, wt0, wt1
        );

        int warps_per_block = 8;
        int blocks_fwd = (N + warps_per_block - 1) / warps_per_block;
        hexplane_fwd_scale_kernel<<<blocks_fwd, warps_per_block * 32>>>(
            pts.data_ptr<float>(), aabb.data_ptr<float>(),
            xy_hwc.data_ptr<float>(), xz_hwc.data_ptr<float>(), yz_hwc.data_ptr<float>(),
            s_xt.data_ptr<float>(), s_yt.data_ptr<float>(), s_zt.data_ptr<float>(),
            out.data_ptr<float>(), N, out_dim, s * C_DIM, Rx, Ry, Rz
        );

        ret.push_back(std::move(xy_hwc));
        ret.push_back(std::move(xz_hwc));
        ret.push_back(std::move(yz_hwc));
        ret.push_back(std::move(s_xt));
        ret.push_back(std::move(s_yt));
        ret.push_back(std::move(s_zt));
    }
    return ret;
}

std::vector<torch::Tensor> fused_hexplane_backward(
    const torch::Tensor& grad_out,
    const torch::Tensor& pts,
    const torch::Tensor& aabb,
    double t_scalar,
    const std::vector<int64_t>& T_list,
    const std::vector<torch::Tensor>& saved_planes // 6 * num_scales: xy_hwc, xz_hwc, yz_hwc, s_xt, s_yt, s_zt
) {
    static bool smem_configured = false;
    if (!smem_configured) {
        cudaFuncSetAttribute(hexplane_bwd_scale_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304);
        smem_configured = true;
    }

    int num_scales = (int)saved_planes.size() / 6;
    int N = (int)pts.size(0);
    int out_dim = num_scales * C_DIM;
    auto opts = pts.options();

    auto grad_pts = torch::empty_like(pts);
    std::vector<torch::Tensor> ret;
    ret.reserve(1 + num_scales * 6);
    ret.push_back(grad_pts);

    auto go_contig = grad_out.is_contiguous() ? grad_out : grad_out.contiguous();

    for (int s = 0; s < num_scales; ++s) {
        const auto& xy_hwc = saved_planes[s * 6 + 0];
        const auto& xz_hwc = saved_planes[s * 6 + 1];
        const auto& yz_hwc = saved_planes[s * 6 + 2];
        const auto& s_xt   = saved_planes[s * 6 + 3];
        const auto& s_yt   = saved_planes[s * 6 + 4];
        const auto& s_zt   = saved_planes[s * 6 + 5];

        int Ry = (int)xy_hwc.size(0), Rx = (int)xy_hwc.size(1);
        int Rz = (int)xz_hwc.size(0);
        int T  = (int)T_list[s];

        auto d_xy_hwc = torch::zeros_like(xy_hwc);
        auto d_xz_hwc = torch::zeros_like(xz_hwc);
        auto d_yz_hwc = torch::zeros_like(yz_hwc);
        auto d_s_xt = torch::zeros_like(s_xt);
        auto d_s_yt = torch::zeros_like(s_yt);
        auto d_s_zt = torch::zeros_like(s_zt);

        size_t smem_bytes = (size_t)(Rx + Ry + Rz) * C_DIM * sizeof(float);
        int bwd_blocks = 108; // 1 persistent CTA per A100 SM for minimal global atomics on time planes
        int bwd_threads = 256; // 8 warps per CTA
        hexplane_bwd_scale_kernel<<<bwd_blocks, bwd_threads, smem_bytes>>>(
            go_contig.data_ptr<float>(), pts.data_ptr<float>(), aabb.data_ptr<float>(),
            xy_hwc.data_ptr<float>(), xz_hwc.data_ptr<float>(), yz_hwc.data_ptr<float>(),
            s_xt.data_ptr<float>(), s_yt.data_ptr<float>(), s_zt.data_ptr<float>(),
            grad_pts.data_ptr<float>(),
            d_xy_hwc.data_ptr<float>(), d_xz_hwc.data_ptr<float>(), d_yz_hwc.data_ptr<float>(),
            d_s_xt.data_ptr<float>(), d_s_yt.data_ptr<float>(), d_s_zt.data_ptr<float>(),
            N, out_dim, s * C_DIM, Rx, Ry, Rz, (s > 0)
        );

        auto dg_xy = torch::empty({1, C_DIM, Ry, Rx}, opts);
        auto dg_xz = torch::empty({1, C_DIM, Rz, Rx}, opts);
        auto dg_yz = torch::empty({1, C_DIM, Rz, Ry}, opts);
        auto dg_xt = torch::zeros({1, C_DIM, T, Rx}, opts);
        auto dg_yt = torch::zeros({1, C_DIM, T, Ry}, opts);
        auto dg_zt = torch::zeros({1, C_DIM, T, Rz}, opts);

        int threads = 256;
        transpose_hwc32_to_chw_kernel<<<(Ry * Rx * C_DIM + threads - 1) / threads, threads>>>(d_xy_hwc.data_ptr<float>(), dg_xy.data_ptr<float>(), Ry * Rx);
        transpose_hwc32_to_chw_kernel<<<(Rz * Rx * C_DIM + threads - 1) / threads, threads>>>(d_xz_hwc.data_ptr<float>(), dg_xz.data_ptr<float>(), Rz * Rx);
        transpose_hwc32_to_chw_kernel<<<(Rz * Ry * C_DIM + threads - 1) / threads, threads>>>(d_yz_hwc.data_ptr<float>(), dg_yz.data_ptr<float>(), Rz * Ry);

        int t0, t1; float wt0, wt1;
        compute_time_weights((float)t_scalar, T, t0, t1, wt0, wt1);
        int total_s = (Rx + Ry + Rz) * C_DIM;
        scatter_time_plane_grad_kernel<<<(total_s + threads - 1) / threads, threads>>>(
            d_s_xt.data_ptr<float>(), d_s_yt.data_ptr<float>(), d_s_zt.data_ptr<float>(),
            dg_xt.data_ptr<float>(), dg_yt.data_ptr<float>(), dg_zt.data_ptr<float>(),
            T, Rx, Ry, Rz, t0, t1, wt0, wt1
        );

        ret.push_back(std::move(dg_xy));
        ret.push_back(std::move(dg_xz));
        ret.push_back(std::move(dg_xt));
        ret.push_back(std::move(dg_yz));
        ret.push_back(std::move(dg_yt));
        ret.push_back(std::move(dg_zt));
    }
    return ret;
}

// ============================================================================
// Part 3: Single-Launch Multi-Group Vectorized MegaAdam
// ============================================================================

constexpr int MAX_ADAM_PARAMS = 64;
constexpr int ADAM_CHUNK_ELEMS = 2048; // 256 threads * 8 elems (2x float4)

struct MegaAdamDesc {
    float* p_ptrs[MAX_ADAM_PARAMS];
    const float* g_ptrs[MAX_ADAM_PARAMS];
    float* m_ptrs[MAX_ADAM_PARAMS];
    float* v_ptrs[MAX_ADAM_PARAMS];
    int64_t numels[MAX_ADAM_PARAMS];
    float step_sizes[MAX_ADAM_PARAMS];
    float inv_sqrt_bc2[MAX_ADAM_PARAMS];
    float beta1[MAX_ADAM_PARAMS];
    float beta2[MAX_ADAM_PARAMS];
    float eps[MAX_ADAM_PARAMS];
    int chunk_offsets[MAX_ADAM_PARAMS + 1];
    int num_params;
    int total_chunks;
};

__device__ __forceinline__ void adam_update_scalar(
    float& p, float g, float& m, float& v,
    float step_size, float inv_sqrt_bc2, float b1, float b2, float eps
) {
    float m_new = b1 * m + (1.0f - b1) * g;
    float v_new = b2 * v + (1.0f - b2) * g * g;
    float denom = sqrtf(v_new) * inv_sqrt_bc2 + eps;
    p -= step_size * (m_new / denom);
    m = m_new;
    v = v_new;
}

__global__ void mega_adam_step_kernel(MegaAdamDesc desc) {
    for (int chunk_id = blockIdx.x; chunk_id < desc.total_chunks; chunk_id += gridDim.x) {
        // Binary search for param index
        int lo = 0, hi = desc.num_params - 1;
        while (lo < hi) {
            int mid = (lo + hi + 1) >> 1;
            if (desc.chunk_offsets[mid] <= chunk_id) lo = mid;
            else hi = mid - 1;
        }
        int pi = lo;
        int local_chunk = chunk_id - desc.chunk_offsets[pi];
        int64_t start = (int64_t)local_chunk * ADAM_CHUNK_ELEMS;
        int64_t numel = desc.numels[pi];
        int64_t end = min(start + (int64_t)ADAM_CHUNK_ELEMS, numel);

        float* __restrict__ p_ptr = desc.p_ptrs[pi];
        const float* __restrict__ g_ptr = desc.g_ptrs[pi];
        float* __restrict__ m_ptr = desc.m_ptrs[pi];
        float* __restrict__ v_ptr = desc.v_ptrs[pi];
        float step_size = desc.step_sizes[pi];
        float isbc2 = desc.inv_sqrt_bc2[pi];
        float b1 = desc.beta1[pi];
        float b2 = desc.beta2[pi];
        float eps = desc.eps[pi];

        // Vectorized float4 bulk (only when all 4 pointers are 16-byte aligned)
        bool aligned16 = ((((uintptr_t)p_ptr | (uintptr_t)g_ptr | (uintptr_t)m_ptr | (uintptr_t)v_ptr) & 15ULL) == 0);
        if (aligned16) {
            int64_t vec_end = end & ~3LL;
            for (int64_t i = start + (int64_t)threadIdx.x * 4; i < vec_end; i += (int64_t)blockDim.x * 4) {
                float4 pv = *reinterpret_cast<const float4*>(p_ptr + i);
                float4 gv = *reinterpret_cast<const float4*>(g_ptr + i);
                float4 mv = *reinterpret_cast<const float4*>(m_ptr + i);
                float4 vv = *reinterpret_cast<const float4*>(v_ptr + i);

                adam_update_scalar(pv.x, gv.x, mv.x, vv.x, step_size, isbc2, b1, b2, eps);
                adam_update_scalar(pv.y, gv.y, mv.y, vv.y, step_size, isbc2, b1, b2, eps);
                adam_update_scalar(pv.z, gv.z, mv.z, vv.z, step_size, isbc2, b1, b2, eps);
                adam_update_scalar(pv.w, gv.w, mv.w, vv.w, step_size, isbc2, b1, b2, eps);

                *reinterpret_cast<float4*>(p_ptr + i) = pv;
                *reinterpret_cast<float4*>(m_ptr + i) = mv;
                *reinterpret_cast<float4*>(v_ptr + i) = vv;
            }
            int64_t tail_i = vec_end + threadIdx.x;
            if (tail_i < end) {
                float p = p_ptr[tail_i];
                float g = g_ptr[tail_i];
                float m = m_ptr[tail_i];
                float v = v_ptr[tail_i];
                adam_update_scalar(p, g, m, v, step_size, isbc2, b1, b2, eps);
                p_ptr[tail_i] = p;
                m_ptr[tail_i] = m;
                v_ptr[tail_i] = v;
            }
        } else {
            for (int64_t i = start + threadIdx.x; i < end; i += blockDim.x) {
                float p = p_ptr[i];
                float g = g_ptr[i];
                float m = m_ptr[i];
                float v = v_ptr[i];
                adam_update_scalar(p, g, m, v, step_size, isbc2, b1, b2, eps);
                p_ptr[i] = p;
                m_ptr[i] = m;
                v_ptr[i] = v;
            }
        }
    }
}

void mega_adam_step(
    const std::vector<torch::Tensor>& params,
    const std::vector<torch::Tensor>& grads,
    const std::vector<torch::Tensor>& exp_avgs,
    const std::vector<torch::Tensor>& exp_avg_sqs,
    const std::vector<double>& step_sizes,
    const std::vector<double>& inv_sqrt_bc2s,
    const std::vector<double>& beta1s,
    const std::vector<double>& beta2s,
    const std::vector<double>& epss
) {
    int n = (int)params.size();
    TORCH_CHECK(n > 0 && n <= MAX_ADAM_PARAMS, "invalid param count for mega_adam_step");
    MegaAdamDesc desc{};
    desc.num_params = n;
    int offset = 0;
    for (int i = 0; i < n; ++i) {
        int64_t numel = params[i].numel();
        desc.p_ptrs[i] = params[i].data_ptr<float>();
        desc.g_ptrs[i] = grads[i].data_ptr<float>();
        desc.m_ptrs[i] = exp_avgs[i].data_ptr<float>();
        desc.v_ptrs[i] = exp_avg_sqs[i].data_ptr<float>();
        desc.numels[i] = numel;
        desc.step_sizes[i] = (float)step_sizes[i];
        desc.inv_sqrt_bc2[i] = (float)inv_sqrt_bc2s[i];
        desc.beta1[i] = (float)beta1s[i];
        desc.beta2[i] = (float)beta2s[i];
        desc.eps[i] = (float)epss[i];
        desc.chunk_offsets[i] = offset;
        int nchunks = (int)((numel + ADAM_CHUNK_ELEMS - 1) / ADAM_CHUNK_ELEMS);
        offset += nchunks;
    }
    desc.chunk_offsets[n] = offset;
    desc.total_chunks = offset;
    if (offset == 0) return;

    int blocks = std::min(offset, 108 * 8);
    mega_adam_step_kernel<<<blocks, 256>>>(desc);
}

// ============================================================================
// Part 4: Fused Deformation MLP Kernels (W = 64)
//   4a. fused_bias_relu_fwd / fused_relu_bwd_db (for feature_out: [N, 64])
//   4b. fused_deform_heads_fwd / fused_deform_heads_bwd (for [N, 192] -> pts/sca/rot)
// ============================================================================

__global__ void fused_bias_relu_fwd_w64_kernel(
    const float* __restrict__ x,   // [N, 64]
    const float* __restrict__ b,   // [64]
    float* __restrict__ out,       // [N, 64]
    int N
) {
    __shared__ float sm_b[64];
    if (threadIdx.x < 64) sm_b[threadIdx.x] = b[threadIdx.x];
    __syncthreads();

    int idx2 = blockIdx.x * blockDim.x + threadIdx.x;
    int total2 = N * 32;
    if (idx2 >= total2) return;
    int col2 = idx2 & 31;
    float2 v = reinterpret_cast<const float2*>(x)[idx2];
    v.x = fmaxf(v.x + sm_b[col2 * 2 + 0], 0.0f);
    v.y = fmaxf(v.y + sm_b[col2 * 2 + 1], 0.0f);
    reinterpret_cast<float2*>(out)[idx2] = v;
}

__global__ void fused_relu_bwd_db_w64_kernel(
    const float* __restrict__ grad_out, // [N, 64]
    const float* __restrict__ y,        // [N, 64] (post-relu)
    float* __restrict__ grad_in,        // [N, 64]
    float* __restrict__ grad_b,         // [64] (zero-initialized)
    int N
) {
    __shared__ float sm_db[8][64];
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    int warps_per_block = blockDim.x >> 5;
    int global_warp = blockIdx.x * warps_per_block + warp_id;
    int total_warps = gridDim.x * warps_per_block;

    float db0 = 0.0f, db1 = 0.0f;
    const float2* go2 = reinterpret_cast<const float2*>(grad_out);
    const float2* y2 = reinterpret_cast<const float2*>(y);
    float2* gi2 = reinterpret_cast<float2*>(grad_in);

    for (int i = global_warp; i < N; i += total_warps) {
        size_t off = (size_t)i * 32 + lane;
        float2 g = go2[off];
        float2 yv = y2[off];
        g.x = (yv.x > 0.0f) ? g.x : 0.0f;
        g.y = (yv.y > 0.0f) ? g.y : 0.0f;
        gi2[off] = g;
        db0 += g.x;
        db1 += g.y;
    }

    sm_db[warp_id][lane * 2 + 0] = db0;
    sm_db[warp_id][lane * 2 + 1] = db1;
    __syncthreads();

    if (threadIdx.x < 64) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum += sm_db[w][threadIdx.x];
        atomicAdd(&grad_b[threadIdx.x], sum);
    }
}

torch::Tensor fused_bias_relu_fwd(const torch::Tensor& x, const torch::Tensor& b) {
    int N = (int)x.size(0);
    auto out = torch::empty_like(x);
    int threads = 256;
    int blocks = (N * 32 + threads - 1) / threads;
    fused_bias_relu_fwd_w64_kernel<<<blocks, threads>>>(x.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), N);
    return out;
}

std::vector<torch::Tensor> fused_relu_bwd_db(const torch::Tensor& grad_out, const torch::Tensor& y) {
    int N = (int)y.size(0);
    auto go_c = grad_out.is_contiguous() ? grad_out : grad_out.contiguous();
    auto grad_in = torch::empty_like(y);
    auto grad_b = torch::zeros({64}, y.options());
    fused_relu_bwd_db_w64_kernel<<<108, 256>>>(go_c.data_ptr<float>(), y.data_ptr<float>(), grad_in.data_ptr<float>(), grad_b.data_ptr<float>(), N);
    return {grad_in, grad_b};
}

// Fused ReLU(h1_pre [N, 192]) -> [pos2(64->3), sca2(64->3), rot2(64->4)] + [pts_base, scales_base, rot_base]
__global__ void fused_deform_heads_fwd_kernel(
    const float* __restrict__ h1_pre, // [N, 192]
    const float* __restrict__ pts_b,  // [N, 3]
    const float* __restrict__ sca_b,  // [N, 3]
    const float* __restrict__ rot_b,  // [N, 4]
    const float* __restrict__ Wp,     // [3, 64]
    const float* __restrict__ bp,     // [3]
    const float* __restrict__ Ws,     // [3, 64]
    const float* __restrict__ bs,     // [3]
    const float* __restrict__ Wr,     // [4, 64]
    const float* __restrict__ br,     // [4]
    float* __restrict__ out_pts,      // [N, 3]
    float* __restrict__ out_sca,      // [N, 3]
    float* __restrict__ out_rot,      // [N, 4]
    int N
) {
    __shared__ float sm_Wp[3][64];
    __shared__ float sm_Ws[3][64];
    __shared__ float sm_Wr[4][64];
    __shared__ float sm_bp[3];
    __shared__ float sm_bs[3];
    __shared__ float sm_br[4];

    for (int k = threadIdx.x; k < 192; k += blockDim.x) {
        sm_Wp[k >> 6][k & 63] = Wp[k];
        sm_Ws[k >> 6][k & 63] = Ws[k];
    }
    for (int k = threadIdx.x; k < 256; k += blockDim.x) {
        sm_Wr[k >> 6][k & 63] = Wr[k];
    }
    if (threadIdx.x < 3) {
        sm_bp[threadIdx.x] = bp[threadIdx.x];
        sm_bs[threadIdx.x] = bs[threadIdx.x];
    }
    if (threadIdx.x < 4) {
        sm_br[threadIdx.x] = br[threadIdx.x];
    }
    __syncthreads();

    int lane = threadIdx.x & 31;
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_id >= N) return;

    int k0 = lane * 2;
    int k1 = k0 + 1;
    const float2* row = reinterpret_cast<const float2*>(h1_pre + (size_t)warp_id * 192);

    // Head 0: pos (0..63 -> 3)
    float2 hp = row[lane];
    float ap0 = fmaxf(hp.x, 0.0f);
    float ap1 = fmaxf(hp.y, 0.0f);
    float p0 = warp_reduce_sum(ap0 * sm_Wp[0][k0] + ap1 * sm_Wp[0][k1]);
    float p1 = warp_reduce_sum(ap0 * sm_Wp[1][k0] + ap1 * sm_Wp[1][k1]);
    float p2 = warp_reduce_sum(ap0 * sm_Wp[2][k0] + ap1 * sm_Wp[2][k1]);
    if (lane == 0) {
        out_pts[warp_id * 3 + 0] = pts_b[warp_id * 3 + 0] + (p0 + sm_bp[0]);
        out_pts[warp_id * 3 + 1] = pts_b[warp_id * 3 + 1] + (p1 + sm_bp[1]);
        out_pts[warp_id * 3 + 2] = pts_b[warp_id * 3 + 2] + (p2 + sm_bp[2]);
    }

    // Head 1: scales (64..127 -> 3)
    float2 hs = row[32 + lane];
    float as0 = fmaxf(hs.x, 0.0f);
    float as1 = fmaxf(hs.y, 0.0f);
    float s0 = warp_reduce_sum(as0 * sm_Ws[0][k0] + as1 * sm_Ws[0][k1]);
    float s1 = warp_reduce_sum(as0 * sm_Ws[1][k0] + as1 * sm_Ws[1][k1]);
    float s2 = warp_reduce_sum(as0 * sm_Ws[2][k0] + as1 * sm_Ws[2][k1]);
    if (lane == 0) {
        out_sca[warp_id * 3 + 0] = sca_b[warp_id * 3 + 0] + (s0 + sm_bs[0]);
        out_sca[warp_id * 3 + 1] = sca_b[warp_id * 3 + 1] + (s1 + sm_bs[1]);
        out_sca[warp_id * 3 + 2] = sca_b[warp_id * 3 + 2] + (s2 + sm_bs[2]);
    }

    // Head 2: rotations (128..191 -> 4)
    float2 hr = row[64 + lane];
    float ar0 = fmaxf(hr.x, 0.0f);
    float ar1 = fmaxf(hr.y, 0.0f);
    float r0 = warp_reduce_sum(ar0 * sm_Wr[0][k0] + ar1 * sm_Wr[0][k1]);
    float r1 = warp_reduce_sum(ar0 * sm_Wr[1][k0] + ar1 * sm_Wr[1][k1]);
    float r2 = warp_reduce_sum(ar0 * sm_Wr[2][k0] + ar1 * sm_Wr[2][k1]);
    float r3 = warp_reduce_sum(ar0 * sm_Wr[3][k0] + ar1 * sm_Wr[3][k1]);
    if (lane == 0) {
        out_rot[warp_id * 4 + 0] = rot_b[warp_id * 4 + 0] + (r0 + sm_br[0]);
        out_rot[warp_id * 4 + 1] = rot_b[warp_id * 4 + 1] + (r1 + sm_br[1]);
        out_rot[warp_id * 4 + 2] = rot_b[warp_id * 4 + 2] + (r2 + sm_br[2]);
        out_rot[warp_id * 4 + 3] = rot_b[warp_id * 4 + 3] + (r3 + sm_br[3]);
    }
}

__global__ void fused_deform_heads_bwd_kernel(
    const float* __restrict__ h1_pre, // [N, 192]
    const float* __restrict__ gp,     // [N, 3]
    const float* __restrict__ gs,     // [N, 3]
    const float* __restrict__ gr,     // [N, 4]
    const float* __restrict__ Wp,     // [3, 64]
    const float* __restrict__ Ws,     // [3, 64]
    const float* __restrict__ Wr,     // [4, 64]
    float* __restrict__ d_h1_pre,     // [N, 192]
    float* __restrict__ dWp,          // [3, 64] (zeroed)
    float* __restrict__ dbp,          // [3] (zeroed)
    float* __restrict__ dWs,          // [3, 64] (zeroed)
    float* __restrict__ dbs,          // [3] (zeroed)
    float* __restrict__ dWr,          // [4, 64] (zeroed)
    float* __restrict__ dbr,          // [4] (zeroed)
    float* __restrict__ db1,          // [192] (zeroed)
    int N
) {
    __shared__ float sm_Wp[3][64];
    __shared__ float sm_Ws[3][64];
    __shared__ float sm_Wr[4][64];
    // Reduction buffer for 8 warps: 10*64 (dW) + 192 (db1) + 10 (db2) = 842 floats per warp?
    // Even simpler: reduce sequentially or use 8*64 = 512 floats scratch reused per output row!
    __shared__ float sm_red[8][64];
    __shared__ float sm_b2[8][10];

    for (int k = threadIdx.x; k < 192; k += blockDim.x) {
        sm_Wp[k >> 6][k & 63] = Wp[k];
        sm_Ws[k >> 6][k & 63] = Ws[k];
    }
    for (int k = threadIdx.x; k < 256; k += blockDim.x) {
        sm_Wr[k >> 6][k & 63] = Wr[k];
    }
    __syncthreads();

    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    int warps_per_block = blockDim.x >> 5; // 8
    int global_warp = blockIdx.x * warps_per_block + warp_id;
    int total_warps = gridDim.x * warps_per_block;

    int k0 = lane * 2;
    int k1 = k0 + 1;

    // Load lane weights into registers
    float wp00 = sm_Wp[0][k0], wp01 = sm_Wp[0][k1];
    float wp10 = sm_Wp[1][k0], wp11 = sm_Wp[1][k1];
    float wp20 = sm_Wp[2][k0], wp21 = sm_Wp[2][k1];

    float ws00 = sm_Ws[0][k0], ws01 = sm_Ws[0][k1];
    float ws10 = sm_Ws[1][k0], ws11 = sm_Ws[1][k1];
    float ws20 = sm_Ws[2][k0], ws21 = sm_Ws[2][k1];

    float wr00 = sm_Wr[0][k0], wr01 = sm_Wr[0][k1];
    float wr10 = sm_Wr[1][k0], wr11 = sm_Wr[1][k1];
    float wr20 = sm_Wr[2][k0], wr21 = sm_Wr[2][k1];
    float wr30 = sm_Wr[3][k0], wr31 = sm_Wr[3][k1];

    // Pure register accumulators (ZERO atomics inside N loop!)
    float a_dwp00 = 0.0f, a_dwp01 = 0.0f, a_dwp10 = 0.0f, a_dwp11 = 0.0f, a_dwp20 = 0.0f, a_dwp21 = 0.0f;
    float a_dws00 = 0.0f, a_dws01 = 0.0f, a_dws10 = 0.0f, a_dws11 = 0.0f, a_dws20 = 0.0f, a_dws21 = 0.0f;
    float a_dwr00 = 0.0f, a_dwr01 = 0.0f, a_dwr10 = 0.0f, a_dwr11 = 0.0f, a_dwr20 = 0.0f, a_dwr21 = 0.0f, a_dwr30 = 0.0f, a_dwr31 = 0.0f;
    float a_db1_p0 = 0.0f, a_db1_p1 = 0.0f, a_db1_s0 = 0.0f, a_db1_s1 = 0.0f, a_db1_r0 = 0.0f, a_db1_r1 = 0.0f;
    float a_dbp0 = 0.0f, a_dbp1 = 0.0f, a_dbp2 = 0.0f;
    float a_dbs0 = 0.0f, a_dbs1 = 0.0f, a_dbs2 = 0.0f;
    float a_dbr0 = 0.0f, a_dbr1 = 0.0f, a_dbr2 = 0.0f, a_dbr3 = 0.0f;

    for (int i = global_warp; i < N; i += total_warps) {
        const float2* row = reinterpret_cast<const float2*>(h1_pre + (size_t)i * 192);
        float2* drow = reinterpret_cast<float2*>(d_h1_pre + (size_t)i * 192);

        // Pos
        float gp0 = gp[i * 3 + 0], gp1 = gp[i * 3 + 1], gp2 = gp[i * 3 + 2];
        if (lane == 0) { a_dbp0 += gp0; a_dbp1 += gp1; a_dbp2 += gp2; }
        float2 hp = row[lane];
        float ap0 = (hp.x > 0.0f) ? hp.x : 0.0f;
        float ap1 = (hp.y > 0.0f) ? hp.y : 0.0f;
        a_dwp00 += gp0 * ap0; a_dwp01 += gp0 * ap1;
        a_dwp10 += gp1 * ap0; a_dwp11 += gp1 * ap1;
        a_dwp20 += gp2 * ap0; a_dwp21 += gp2 * ap1;
        float2 dhp;
        dhp.x = (hp.x > 0.0f) ? (gp0 * wp00 + gp1 * wp10 + gp2 * wp20) : 0.0f;
        dhp.y = (hp.y > 0.0f) ? (gp0 * wp01 + gp1 * wp11 + gp2 * wp21) : 0.0f;
        drow[lane] = dhp;
        a_db1_p0 += dhp.x; a_db1_p1 += dhp.y;

        // Scales
        float gs0 = gs[i * 3 + 0], gs1 = gs[i * 3 + 1], gs2 = gs[i * 3 + 2];
        if (lane == 0) { a_dbs0 += gs0; a_dbs1 += gs1; a_dbs2 += gs2; }
        float2 hs = row[32 + lane];
        float as0 = (hs.x > 0.0f) ? hs.x : 0.0f;
        float as1 = (hs.y > 0.0f) ? hs.y : 0.0f;
        a_dws00 += gs0 * as0; a_dws01 += gs0 * as1;
        a_dws10 += gs1 * as0; a_dws11 += gs1 * as1;
        a_dws20 += gs2 * as0; a_dws21 += gs2 * as1;
        float2 dhs;
        dhs.x = (hs.x > 0.0f) ? (gs0 * ws00 + gs1 * ws10 + gs2 * ws20) : 0.0f;
        dhs.y = (hs.y > 0.0f) ? (gs0 * ws01 + gs1 * ws11 + gs2 * ws21) : 0.0f;
        drow[32 + lane] = dhs;
        a_db1_s0 += dhs.x; a_db1_s1 += dhs.y;

        // Rotations
        float gr0 = gr[i * 4 + 0], gr1 = gr[i * 4 + 1], gr2 = gr[i * 4 + 2], gr3 = gr[i * 4 + 3];
        if (lane == 0) { a_dbr0 += gr0; a_dbr1 += gr1; a_dbr2 += gr2; a_dbr3 += gr3; }
        float2 hr = row[64 + lane];
        float ar0 = (hr.x > 0.0f) ? hr.x : 0.0f;
        float ar1 = (hr.y > 0.0f) ? hr.y : 0.0f;
        a_dwr00 += gr0 * ar0; a_dwr01 += gr0 * ar1;
        a_dwr10 += gr1 * ar0; a_dwr11 += gr1 * ar1;
        a_dwr20 += gr2 * ar0; a_dwr21 += gr2 * ar1;
        a_dwr30 += gr3 * ar0; a_dwr31 += gr3 * ar1;
        float2 dhr;
        dhr.x = (hr.x > 0.0f) ? (gr0 * wr00 + gr1 * wr10 + gr2 * wr20 + gr3 * wr30) : 0.0f;
        dhr.y = (hr.y > 0.0f) ? (gr0 * wr01 + gr1 * wr11 + gr2 * wr21 + gr3 * wr31) : 0.0f;
        drow[64 + lane] = dhr;
        a_db1_r0 += dhr.x; a_db1_r1 += dhr.y;
    }

    // Reduce across 8 warps using sm_red[8][64]
    auto flush_row64 = [&](float v0, float v1, float* dst) {
        sm_red[warp_id][k0] = v0;
        sm_red[warp_id][k1] = v1;
        __syncthreads();
        if (threadIdx.x < 64) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += sm_red[w][threadIdx.x];
            atomicAdd(&dst[threadIdx.x], sum);
        }
        __syncthreads();
    };

    flush_row64(a_dwp00, a_dwp01, dWp + 0);
    flush_row64(a_dwp10, a_dwp11, dWp + 64);
    flush_row64(a_dwp20, a_dwp21, dWp + 128);
    flush_row64(a_dws00, a_dws01, dWs + 0);
    flush_row64(a_dws10, a_dws11, dWs + 64);
    flush_row64(a_dws20, a_dws21, dWs + 128);
    flush_row64(a_dwr00, a_dwr01, dWr + 0);
    flush_row64(a_dwr10, a_dwr11, dWr + 64);
    flush_row64(a_dwr20, a_dwr21, dWr + 128);
    flush_row64(a_dwr30, a_dwr31, dWr + 192);
    flush_row64(a_db1_p0, a_db1_p1, db1 + 0);
    flush_row64(a_db1_s0, a_db1_s1, db1 + 64);
    flush_row64(a_db1_r0, a_db1_r1, db1 + 128);

    if (lane == 0) {
        sm_b2[warp_id][0] = a_dbp0; sm_b2[warp_id][1] = a_dbp1; sm_b2[warp_id][2] = a_dbp2;
        sm_b2[warp_id][3] = a_dbs0; sm_b2[warp_id][4] = a_dbs1; sm_b2[warp_id][5] = a_dbs2;
        sm_b2[warp_id][6] = a_dbr0; sm_b2[warp_id][7] = a_dbr1; sm_b2[warp_id][8] = a_dbr2; sm_b2[warp_id][9] = a_dbr3;
    }
    __syncthreads();
    if (threadIdx.x < 10) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum += sm_b2[w][threadIdx.x];
        if (threadIdx.x < 3) atomicAdd(&dbp[threadIdx.x], sum);
        else if (threadIdx.x < 6) atomicAdd(&dbs[threadIdx.x - 3], sum);
        else atomicAdd(&dbr[threadIdx.x - 6], sum);
    }
}

std::vector<torch::Tensor> fused_deform_heads_fwd(
    const torch::Tensor& h1_pre,
    const torch::Tensor& pts_b,
    const torch::Tensor& sca_b,
    const torch::Tensor& rot_b,
    const torch::Tensor& Wp, const torch::Tensor& bp,
    const torch::Tensor& Ws, const torch::Tensor& bs,
    const torch::Tensor& Wr, const torch::Tensor& br
) {
    int N = (int)h1_pre.size(0);
    auto opts = h1_pre.options();
    auto out_pts = torch::empty({N, 3}, opts);
    auto out_sca = torch::empty({N, 3}, opts);
    auto out_rot = torch::empty({N, 4}, opts);
    int warps_per_block = 8;
    int blocks = (N + warps_per_block - 1) / warps_per_block;
    fused_deform_heads_fwd_kernel<<<blocks, warps_per_block * 32>>>(
        h1_pre.data_ptr<float>(), pts_b.data_ptr<float>(), sca_b.data_ptr<float>(), rot_b.data_ptr<float>(),
        Wp.data_ptr<float>(), bp.data_ptr<float>(), Ws.data_ptr<float>(), bs.data_ptr<float>(),
        Wr.data_ptr<float>(), br.data_ptr<float>(),
        out_pts.data_ptr<float>(), out_sca.data_ptr<float>(), out_rot.data_ptr<float>(), N
    );
    return {out_pts, out_sca, out_rot};
}

std::vector<torch::Tensor> fused_deform_heads_bwd(
    const torch::Tensor& h1_pre,
    const torch::Tensor& gp,
    const torch::Tensor& gs,
    const torch::Tensor& gr,
    const torch::Tensor& Wp,
    const torch::Tensor& Ws,
    const torch::Tensor& Wr
) {
    int N = (int)h1_pre.size(0);
    auto opts = h1_pre.options();
    auto gp_c = gp.is_contiguous() ? gp : gp.contiguous();
    auto gs_c = gs.is_contiguous() ? gs : gs.contiguous();
    auto gr_c = gr.is_contiguous() ? gr : gr.contiguous();
    auto d_h1_pre = torch::empty_like(h1_pre);
    auto dWp = torch::zeros({3, 64}, opts);
    auto dbp = torch::zeros({3}, opts);
    auto dWs = torch::zeros({3, 64}, opts);
    auto dbs = torch::zeros({3}, opts);
    auto dWr = torch::zeros({4, 64}, opts);
    auto dbr = torch::zeros({4}, opts);
    auto db1 = torch::zeros({192}, opts);
    fused_deform_heads_bwd_kernel<<<108, 256>>>(
        h1_pre.data_ptr<float>(), gp_c.data_ptr<float>(), gs_c.data_ptr<float>(), gr_c.data_ptr<float>(),
        Wp.data_ptr<float>(), Ws.data_ptr<float>(), Wr.data_ptr<float>(),
        d_h1_pre.data_ptr<float>(), dWp.data_ptr<float>(), dbp.data_ptr<float>(),
        dWs.data_ptr<float>(), dbs.data_ptr<float>(), dWr.data_ptr<float>(), dbr.data_ptr<float>(),
        db1.data_ptr<float>(), N
    );
    return {d_h1_pre, dWp, dbp, dWs, dbs, dWr, dbr, db1};
}

// ============================================================================
// Part 5 (Round 6): Fused Tail Ops, Zero-Launch Memset, HexPlane v2, Fast MegaAdam
// ============================================================================

// --- 5a. Persistent 108-SM Regulation v2 (no tail wave, cudaMemsetAsync) ---

__global__ void fused_reg_fwd_v2_kernel(RegPlanesDesc desc, float* __restrict__ out_loss) {
    __shared__ float smem[8];
    float local_sum = 0.0f;
    int stride = gridDim.x * blockDim.x;
    for (int col_idx = blockIdx.x * blockDim.x + threadIdx.x; col_idx < desc.total_cw; col_idx += stride) {
        int p = 0;
        while (p + 1 < desc.num_planes && col_idx >= desc.cw_offsets[p + 1]) {
            ++p;
        }
        int local_col = col_idx - desc.cw_offsets[p];
        int C = desc.C[p];
        int H = desc.H[p];
        int W = desc.W[p];
        int c = local_col / W;
        int x = local_col - c * W;

        const float* base = desc.ptrs[p] + (size_t)c * (H * W) + x;
        float w_sm = desc.w_smooth[p];
        float w_l1 = desc.w_l1[p];

        float sum_sq = 0.0f;
        float sum_l1 = 0.0f;

        float t0 = base[0];
        if (w_l1 != 0.0f) sum_l1 += fabsf(1.0f - t0);
        float t1 = base[W];
        if (w_l1 != 0.0f) sum_l1 += fabsf(1.0f - t1);

        for (int y = 2; y < H; ++y) {
            float t2 = base[(size_t)y * W];
            if (w_l1 != 0.0f) sum_l1 += fabsf(1.0f - t2);
            float d2 = (t2 - t1) - (t1 - t0);
            sum_sq += d2 * d2;
            t0 = t1;
            t1 = t2;
        }

        if (w_sm != 0.0f && H > 2) {
            local_sum += sum_sq * (w_sm / (float)((size_t)C * (H - 2) * W));
        }
        if (w_l1 != 0.0f) {
            local_sum += sum_l1 * (w_l1 / (float)((size_t)C * H * W));
        }
    }

    float wsum = warp_reduce_sum(local_sum);
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    if (lane == 0) smem[warp_id] = wsum;
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) {
            atomicAdd(out_loss, val);
        }
    }
}

__global__ void fused_reg_bwd_v2_kernel(RegPlanesDesc desc, const float* __restrict__ grad_out_ptr) {
    float grad_out = grad_out_ptr[0];
    int stride = gridDim.x * blockDim.x;
    for (int col_idx = blockIdx.x * blockDim.x + threadIdx.x; col_idx < desc.total_cw; col_idx += stride) {
        int p = 0;
        while (p + 1 < desc.num_planes && col_idx >= desc.cw_offsets[p + 1]) {
            ++p;
        }
        int local_col = col_idx - desc.cw_offsets[p];
        int C = desc.C[p];
        int H = desc.H[p];
        int W = desc.W[p];
        int c = local_col / W;
        int x = local_col - c * W;

        const float* base = desc.ptrs[p] + (size_t)c * (H * W) + x;
        float* gbase = desc.grad_ptrs[p] + (size_t)c * (H * W) + x;

        float w_sm = desc.w_smooth[p];
        float w_l1 = desc.w_l1[p];
        float s_sm = (w_sm != 0.0f && H > 2) ? (grad_out * 2.0f * w_sm / (float)((size_t)C * (H - 2) * W)) : 0.0f;
        float s_l1 = (w_l1 != 0.0f) ? (grad_out * w_l1 / (float)((size_t)C * H * W)) : 0.0f;

        float t_cur = base[0];
        float t_p1 = (H > 1) ? base[W] : 0.0f;
        float t_p2 = (H > 2) ? base[2 * W] : 0.0f;

        float d2_m2 = 0.0f;
        float d2_m1 = 0.0f;
        float d2_0  = (H > 2) ? ((t_p2 - t_p1) - (t_p1 - t_cur)) : 0.0f;

        for (int y = 0; y < H; ++y) {
            float g = 0.0f;
            if (s_sm != 0.0f) {
                float acc = 0.0f;
                if (y >= 2) acc += d2_m2;
                if (y >= 1 && y <= H - 2) acc -= 2.0f * d2_m1;
                if (y <= H - 3) acc += d2_0;
                g += s_sm * acc;
            }
            if (s_l1 != 0.0f) {
                float diff = 1.0f - t_cur;
                float sgn = (diff > 0.0f) ? -1.0f : ((diff < 0.0f) ? 1.0f : 0.0f);
                g += s_l1 * sgn;
            }
            gbase[(size_t)y * W] = g;

            t_cur = t_p1;
            t_p1 = t_p2;
            if (y + 3 < H) {
                t_p2 = base[(size_t)(y + 3) * W];
            }
            d2_m2 = d2_m1;
            d2_m1 = d2_0;
            if (y + 1 <= H - 3) {
                d2_0 = (t_p2 - t_p1) - (t_p1 - t_cur);
            } else {
                d2_0 = 0.0f;
            }
        }
    }
}

torch::Tensor fused_regulation_forward_v2(
    const std::vector<torch::Tensor>& planes,
    const std::vector<float>& w_smooth,
    const std::vector<float>& w_l1
) {
    int n = (int)planes.size();
    TORCH_CHECK(n > 0 && n <= MAX_REG_PLANES, "invalid num planes");
    RegPlanesDesc desc{};
    desc.num_planes = n;
    int offset = 0;
    for (int i = 0; i < n; ++i) {
        const auto& t = planes[i];
        desc.ptrs[i] = t.data_ptr<float>();
        desc.C[i] = (int)t.size(1);
        desc.H[i] = (int)t.size(2);
        desc.W[i] = (int)t.size(3);
        desc.w_smooth[i] = w_smooth[i];
        desc.w_l1[i] = w_l1[i];
        desc.cw_offsets[i] = offset;
        offset += desc.C[i] * desc.W[i];
    }
    desc.cw_offsets[n] = offset;
    desc.total_cw = offset;

    auto stream = at::cuda::getCurrentCUDAStream();
    auto out = torch::empty({}, planes[0].options());
    cudaMemsetAsync(out.data_ptr<float>(), 0, sizeof(float), stream);
    fused_reg_fwd_v2_kernel<<<108, 256, 0, stream>>>(desc, out.data_ptr<float>());
    return out;
}

std::vector<torch::Tensor> fused_regulation_backward_v2(
    const torch::Tensor& grad_out,
    const std::vector<torch::Tensor>& planes,
    const std::vector<float>& w_smooth,
    const std::vector<float>& w_l1
) {
    int n = (int)planes.size();
    RegPlanesDesc desc{};
    desc.num_planes = n;
    std::vector<torch::Tensor> grads;
    grads.reserve(n);
    int offset = 0;
    for (int i = 0; i < n; ++i) {
        const auto& t = planes[i];
        auto g = torch::empty_like(t);
        desc.ptrs[i] = t.data_ptr<float>();
        desc.grad_ptrs[i] = g.data_ptr<float>();
        desc.C[i] = (int)t.size(1);
        desc.H[i] = (int)t.size(2);
        desc.W[i] = (int)t.size(3);
        desc.w_smooth[i] = w_smooth[i];
        desc.w_l1[i] = w_l1[i];
        desc.cw_offsets[i] = offset;
        offset += desc.C[i] * desc.W[i];
        grads.push_back(std::move(g));
    }
    desc.cw_offsets[n] = offset;
    desc.total_cw = offset;

    auto stream = at::cuda::getCurrentCUDAStream();
    fused_reg_bwd_v2_kernel<<<108, 256, 0, stream>>>(desc, grad_out.data_ptr<float>());
    return grads;
}

// --- 5b. Fused HexPlane v2 (Single prep launch, 2-scale fwd launch, 512-thread bwd, single finish launch, single memset) ---

constexpr int MAX_HP_SCALES = 4;
constexpr int MAX_HP_SEGS = MAX_HP_SCALES * 6;

struct HexPlanePrepDesc {
    const float* src[MAX_HP_SEGS];
    float* dst[MAX_HP_SEGS];
    int seg_offsets[MAX_HP_SEGS + 1];
    int dim_a[MAX_HP_SEGS]; // HW for spatial, R for time
    int dim_t[MAX_HP_SEGS]; // 0 for spatial, T for time
    int t0[MAX_HP_SEGS];
    int t1[MAX_HP_SEGS];
    float wt0[MAX_HP_SEGS];
    float wt1[MAX_HP_SEGS];
    int num_segs;
    int total_elems;
};

__global__ void prepare_hexplane_all_scales_kernel(HexPlanePrepDesc desc) {
    int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < desc.total_elems; idx += stride) {
        int lo = 0, hi = desc.num_segs - 1;
        while (lo < hi) {
            int mid = (lo + hi + 1) >> 1;
            if (desc.seg_offsets[mid] <= idx) lo = mid;
            else hi = mid - 1;
        }
        int seg = lo;
        int local = idx - desc.seg_offsets[seg];
        int c = local & 31;
        int pos = local >> 5;
        int T = desc.dim_t[seg];
        const float* src = desc.src[seg];
        float* dst = desc.dst[seg];
        if (T == 0) {
            int HW = desc.dim_a[seg];
            dst[local] = src[(size_t)c * HW + pos];
        } else {
            int R = desc.dim_a[seg];
            size_t base = (size_t)c * (T * R);
            dst[local] = desc.wt0[seg] * src[base + (size_t)desc.t0[seg] * R + pos]
                       + desc.wt1[seg] * src[base + (size_t)desc.t1[seg] * R + pos];
        }
    }
}

__global__ void finish_hexplane_bwd_all_scales_kernel(HexPlanePrepDesc desc) {
    int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < desc.total_elems; idx += stride) {
        int lo = 0, hi = desc.num_segs - 1;
        while (lo < hi) {
            int mid = (lo + hi + 1) >> 1;
            if (desc.seg_offsets[mid] <= idx) lo = mid;
            else hi = mid - 1;
        }
        int seg = lo;
        int local = idx - desc.seg_offsets[seg];
        int T = desc.dim_t[seg];
        const float* src = desc.src[seg];
        float* dst = desc.dst[seg];
        if (T == 0) {
            // src: [HW, 32], dst: [1, 32, HW] -> coalesced write on hw
            int HW = desc.dim_a[seg];
            int c = local / HW;
            int hw = local - c * HW;
            dst[local] = src[(size_t)hw * C_DIM + c];
        } else {
            // src: [R, 32], dst: [1, 32, T, R] (pre-zeroed via cudaMemsetAsync)
            int R = desc.dim_a[seg];
            int r = local >> 5;
            int c = local & 31;
            float v = src[local];
            size_t base = (size_t)c * (T * R);
            int t0 = desc.t0[seg], t1 = desc.t1[seg];
            float wt0 = desc.wt0[seg], wt1 = desc.wt1[seg];
            if (t0 == t1) {
                dst[base + (size_t)t0 * R + r] = (wt0 + wt1) * v;
            } else {
                dst[base + (size_t)t0 * R + r] = wt0 * v;
                dst[base + (size_t)t1 * R + r] = wt1 * v;
            }
        }
    }
}

__global__ void hexplane_fwd_2scales_kernel(
    const float* __restrict__ pts,    // [N, 3]
    const float* __restrict__ aabb,   // [2, 3]
    const float* __restrict__ xy0, const float* __restrict__ xz0, const float* __restrict__ yz0,
    const float* __restrict__ sxt0, const float* __restrict__ syt0, const float* __restrict__ szt0,
    int Rx0, int Ry0, int Rz0,
    const float* __restrict__ xy1, const float* __restrict__ xz1, const float* __restrict__ yz1,
    const float* __restrict__ sxt1, const float* __restrict__ syt1, const float* __restrict__ szt1,
    int Rx1, int Ry1, int Rz1,
    float* __restrict__ out,          // [N, 64]
    int N
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int c = threadIdx.x & 31;
    if (warp_id >= N) return;

    float a0x = aabb[0], a0y = aabb[1], a0z = aabb[2];
    float inv_dx = 2.0f / (aabb[3] - a0x);
    float inv_dy = 2.0f / (aabb[4] - a0y);
    float inv_dz = 2.0f / (aabb[5] - a0z);

    float px = (pts[warp_id * 3 + 0] - a0x) * inv_dx - 1.0f;
    float py = (pts[warp_id * 3 + 1] - a0y) * inv_dy - 1.0f;
    float pz = (pts[warp_id * 3 + 2] - a0z) * inv_dz - 1.0f;

    // Scale 0
    {
        int x0, x1, y0, y1, z0, z1;
        float wx0, wx1, wy0, wy1, wz0, wz1, gx, gy, gz;
        coord_1d(px, Rx0, x0, x1, wx0, wx1, gx);
        coord_1d(py, Ry0, y0, y1, wy0, wy1, gy);
        coord_1d(pz, Rz0, z0, z1, wz0, wz1, gz);
        float g00, g01, g10, g11;
        float f0 = bilinear_hwc32(xy0, Rx0, x0, x1, y0, y1, wx0, wx1, wy0, wy1, c, g00, g01, g10, g11);
        float f1 = bilinear_hwc32(xz0, Rx0, x0, x1, z0, z1, wx0, wx1, wz0, wz1, c, g00, g01, g10, g11);
        float f2 = wx0 * sxt0[x0 * C_DIM + c] + wx1 * sxt0[x1 * C_DIM + c];
        float f3 = bilinear_hwc32(yz0, Ry0, y0, y1, z0, z1, wy0, wy1, wz0, wz1, c, g00, g01, g10, g11);
        float f4 = wy0 * syt0[y0 * C_DIM + c] + wy1 * syt0[y1 * C_DIM + c];
        float f5 = wz0 * szt0[z0 * C_DIM + c] + wz1 * szt0[z1 * C_DIM + c];
        out[(size_t)warp_id * 64 + c] = ((((f0 * f1) * f2) * f3) * f4) * f5;
    }
    // Scale 1
    {
        int x0, x1, y0, y1, z0, z1;
        float wx0, wx1, wy0, wy1, wz0, wz1, gx, gy, gz;
        coord_1d(px, Rx1, x0, x1, wx0, wx1, gx);
        coord_1d(py, Ry1, y0, y1, wy0, wy1, gy);
        coord_1d(pz, Rz1, z0, z1, wz0, wz1, gz);
        float g00, g01, g10, g11;
        float f0 = bilinear_hwc32(xy1, Rx1, x0, x1, y0, y1, wx0, wx1, wy0, wy1, c, g00, g01, g10, g11);
        float f1 = bilinear_hwc32(xz1, Rx1, x0, x1, z0, z1, wx0, wx1, wz0, wz1, c, g00, g01, g10, g11);
        float f2 = wx0 * sxt1[x0 * C_DIM + c] + wx1 * sxt1[x1 * C_DIM + c];
        float f3 = bilinear_hwc32(yz1, Ry1, y0, y1, z0, z1, wy0, wy1, wz0, wz1, c, g00, g01, g10, g11);
        float f4 = wy0 * syt1[y0 * C_DIM + c] + wy1 * syt1[y1 * C_DIM + c];
        float f5 = wz0 * szt1[z0 * C_DIM + c] + wz1 * szt1[z1 * C_DIM + c];
        out[(size_t)warp_id * 64 + 32 + c] = ((((f0 * f1) * f2) * f3) * f4) * f5;
    }
}

__global__ __launch_bounds__(512, 1) void hexplane_bwd_scale_v2_kernel(
    const float* __restrict__ grad_out, // [N, out_stride]
    const float* __restrict__ pts,      // [N, 3]
    const float* __restrict__ aabb,     // [2, 3]
    const float* __restrict__ xy,       // [Ry, Rx, 32]
    const float* __restrict__ xz,       // [Rz, Rx, 32]
    const float* __restrict__ yz,       // [Rz, Ry, 32]
    const float* __restrict__ s_xt,     // [Rx, 32]
    const float* __restrict__ s_yt,     // [Ry, 32]
    const float* __restrict__ s_zt,     // [Rz, 32]
    float* __restrict__ grad_pts,       // [N, 3]
    float* __restrict__ d_xy,           // [Ry, Rx, 32]
    float* __restrict__ d_xz,           // [Rz, Rx, 32]
    float* __restrict__ d_yz,           // [Rz, Ry, 32]
    float* __restrict__ d_s_xt,         // [Rx, 32]
    float* __restrict__ d_s_yt,         // [Ry, 32]
    float* __restrict__ d_s_zt,         // [Rz, 32]
    int N, int out_stride, int out_offset,
    int Rx, int Ry, int Rz,
    bool accum_pts
) {
    extern __shared__ float smem[];
    float* sm_xt = smem;
    float* sm_yt = sm_xt + Rx * C_DIM;
    float* sm_zt = sm_yt + Ry * C_DIM;
    int sm_total = (Rx + Ry + Rz) * C_DIM;

    for (int k = threadIdx.x; k < sm_total; k += blockDim.x) {
        smem[k] = 0.0f;
    }
    __syncthreads();

    float a0x = aabb[0], a0y = aabb[1], a0z = aabb[2];
    float inv_dx = 2.0f / (aabb[3] - a0x);
    float inv_dy = 2.0f / (aabb[4] - a0y);
    float inv_dz = 2.0f / (aabb[5] - a0z);

    int c = threadIdx.x & 31;
    int warp_in_block = threadIdx.x >> 5;
    int warps_per_block = blockDim.x >> 5;
    int global_warp = blockIdx.x * warps_per_block + warp_in_block;
    int total_warps = gridDim.x * warps_per_block;

    for (int i = global_warp; i < N; i += total_warps) {
        float px = (pts[i * 3 + 0] - a0x) * inv_dx - 1.0f;
        float py = (pts[i * 3 + 1] - a0y) * inv_dy - 1.0f;
        float pz = (pts[i * 3 + 2] - a0z) * inv_dz - 1.0f;

        int x0, x1, y0, y1, z0, z1;
        float wx0, wx1, wy0, wy1, wz0, wz1, gx, gy, gz;
        coord_1d(px, Rx, x0, x1, wx0, wx1, gx);
        coord_1d(py, Ry, y0, y1, wy0, wy1, gy);
        coord_1d(pz, Rz, z0, z1, wz0, wz1, gz);

        float xy00, xy01, xy10, xy11;
        float f0 = bilinear_hwc32(xy, Rx, x0, x1, y0, y1, wx0, wx1, wy0, wy1, c, xy00, xy01, xy10, xy11);
        float xz00, xz01, xz10, xz11;
        float f1 = bilinear_hwc32(xz, Rx, x0, x1, z0, z1, wx0, wx1, wz0, wz1, c, xz00, xz01, xz10, xz11);
        float xt0 = s_xt[x0 * C_DIM + c];
        float xt1 = s_xt[x1 * C_DIM + c];
        float f2 = wx0 * xt0 + wx1 * xt1;
        float yz00, yz01, yz10, yz11;
        float f3 = bilinear_hwc32(yz, Ry, y0, y1, z0, z1, wy0, wy1, wz0, wz1, c, yz00, yz01, yz10, yz11);
        float yt0 = s_yt[y0 * C_DIM + c];
        float yt1 = s_yt[y1 * C_DIM + c];
        float f4 = wy0 * yt0 + wy1 * yt1;
        float zt0 = s_zt[z0 * C_DIM + c];
        float zt1 = s_zt[z1 * C_DIM + c];
        float f5 = wz0 * zt0 + wz1 * zt1;

        float go = grad_out[(size_t)i * out_stride + out_offset + c];
        float p01 = f0 * f1;
        float p23 = f2 * f3;
        float p45 = f4 * f5;

        float d0 = go * (f1 * p23 * p45);
        float d1 = go * (f0 * p23 * p45);
        float d2 = go * (p01 * f3 * p45);
        float d3 = go * (p01 * f2 * p45);
        float d4 = go * (p01 * p23 * f5);
        float d5 = go * (p01 * p23 * f4);

        float dpx = (d0 * (wy0 * (xy01 - xy00) + wy1 * (xy11 - xy10))
                   + d1 * (wz0 * (xz01 - xz00) + wz1 * (xz11 - xz10))
                   + d2 * (xt1 - xt0)) * gx;
        float dpy = (d0 * (wx0 * (xy10 - xy00) + wx1 * (xy11 - xy01))
                   + d3 * (wz0 * (yz01 - yz00) + wz1 * (yz11 - yz10))
                   + d4 * (yt1 - yt0)) * gy;
        float dpz = (d1 * (wx0 * (xz10 - xz00) + wx1 * (xz11 - xz01))
                   + d3 * (wy0 * (yz10 - yz00) + wy1 * (yz11 - yz01))
                   + d5 * (zt1 - zt0)) * gz;

        dpx = warp_reduce_sum(dpx);
        dpy = warp_reduce_sum(dpy);
        dpz = warp_reduce_sum(dpz);
        if (c == 0) {
            if (accum_pts) {
                grad_pts[i * 3 + 0] += dpx * inv_dx;
                grad_pts[i * 3 + 1] += dpy * inv_dy;
                grad_pts[i * 3 + 2] += dpz * inv_dz;
            } else {
                grad_pts[i * 3 + 0] = dpx * inv_dx;
                grad_pts[i * 3 + 1] = dpy * inv_dy;
                grad_pts[i * 3 + 2] = dpz * inv_dz;
            }
        }

        atomicAdd(&sm_xt[x0 * C_DIM + c], wx0 * d2);
        atomicAdd(&sm_xt[x1 * C_DIM + c], wx1 * d2);
        atomicAdd(&sm_yt[y0 * C_DIM + c], wy0 * d4);
        atomicAdd(&sm_yt[y1 * C_DIM + c], wy1 * d4);
        atomicAdd(&sm_zt[z0 * C_DIM + c], wz0 * d5);
        atomicAdd(&sm_zt[z1 * C_DIM + c], wz1 * d5);

        atomicAdd(&d_xy[((size_t)y0 * Rx + x0) * C_DIM + c], (wy0 * wx0) * d0);
        atomicAdd(&d_xy[((size_t)y0 * Rx + x1) * C_DIM + c], (wy0 * wx1) * d0);
        atomicAdd(&d_xy[((size_t)y1 * Rx + x0) * C_DIM + c], (wy1 * wx0) * d0);
        atomicAdd(&d_xy[((size_t)y1 * Rx + x1) * C_DIM + c], (wy1 * wx1) * d0);

        atomicAdd(&d_xz[((size_t)z0 * Rx + x0) * C_DIM + c], (wz0 * wx0) * d1);
        atomicAdd(&d_xz[((size_t)z0 * Rx + x1) * C_DIM + c], (wz0 * wx1) * d1);
        atomicAdd(&d_xz[((size_t)z1 * Rx + x0) * C_DIM + c], (wz1 * wx0) * d1);
        atomicAdd(&d_xz[((size_t)z1 * Rx + x1) * C_DIM + c], (wz1 * wx1) * d1);

        atomicAdd(&d_yz[((size_t)z0 * Ry + y0) * C_DIM + c], (wz0 * wy0) * d3);
        atomicAdd(&d_yz[((size_t)z0 * Ry + y1) * C_DIM + c], (wz0 * wy1) * d3);
        atomicAdd(&d_yz[((size_t)z1 * Ry + y0) * C_DIM + c], (wz1 * wy0) * d3);
        atomicAdd(&d_yz[((size_t)z1 * Ry + y1) * C_DIM + c], (wz1 * wy1) * d3);
    }

    __syncthreads();
    for (int k = threadIdx.x; k < Rx * C_DIM; k += blockDim.x) {
        float v = sm_xt[k];
        if (v != 0.0f) atomicAdd(&d_s_xt[k], v);
    }
    for (int k = threadIdx.x; k < Ry * C_DIM; k += blockDim.x) {
        float v = sm_yt[k];
        if (v != 0.0f) atomicAdd(&d_s_yt[k], v);
    }
    for (int k = threadIdx.x; k < Rz * C_DIM; k += blockDim.x) {
        float v = sm_zt[k];
        if (v != 0.0f) atomicAdd(&d_s_zt[k], v);
    }
}

// Returns {out [N, 32*num_scales], saved_buf [total_saved_floats]}
std::vector<torch::Tensor> fused_hexplane_forward_v2(
    const torch::Tensor& pts,
    const torch::Tensor& aabb,
    double t_scalar,
    const std::vector<torch::Tensor>& grids_flat
) {
    int num_scales = (int)grids_flat.size() / 6;
    TORCH_CHECK(num_scales > 0 && num_scales <= MAX_HP_SCALES && grids_flat.size() == (size_t)(num_scales * 6), "invalid grids_flat");
    int N = (int)pts.size(0);
    int out_dim = num_scales * C_DIM;
    auto opts = pts.options();
    auto stream = at::cuda::getCurrentCUDAStream();

    int Rx[MAX_HP_SCALES], Ry[MAX_HP_SCALES], Rz[MAX_HP_SCALES], T[MAX_HP_SCALES];
    int64_t off_xy[MAX_HP_SCALES], off_xz[MAX_HP_SCALES], off_yz[MAX_HP_SCALES];
    int64_t off_sxt[MAX_HP_SCALES], off_syt[MAX_HP_SCALES], off_szt[MAX_HP_SCALES];
    int64_t total_buf = 0;

    for (int s = 0; s < num_scales; ++s) {
        const auto& g_xy = grids_flat[s * 6 + 0];
        const auto& g_xz = grids_flat[s * 6 + 1];
        const auto& g_xt = grids_flat[s * 6 + 2];
        Ry[s] = (int)g_xy.size(2);
        Rx[s] = (int)g_xy.size(3);
        Rz[s] = (int)g_xz.size(2);
        T[s]  = (int)g_xt.size(2);

        off_xy[s] = total_buf; total_buf += (int64_t)Ry[s] * Rx[s] * C_DIM;
        off_xz[s] = total_buf; total_buf += (int64_t)Rz[s] * Rx[s] * C_DIM;
        off_yz[s] = total_buf; total_buf += (int64_t)Rz[s] * Ry[s] * C_DIM;
        off_sxt[s] = total_buf; total_buf += (int64_t)Rx[s] * C_DIM;
        off_syt[s] = total_buf; total_buf += (int64_t)Ry[s] * C_DIM;
        off_szt[s] = total_buf; total_buf += (int64_t)Rz[s] * C_DIM;
    }

    auto saved_buf = torch::empty({total_buf}, opts);
    auto out = torch::empty({N, out_dim}, opts);
    float* sb = saved_buf.data_ptr<float>();

    HexPlanePrepDesc pdesc{};
    int seg = 0;
    int elem_off = 0;
    for (int s = 0; s < num_scales; ++s) {
        int t0, t1; float wt0, wt1;
        compute_time_weights((float)t_scalar, T[s], t0, t1, wt0, wt1);
        // xy, xz, yz
        int hw_list[3] = {Ry[s] * Rx[s], Rz[s] * Rx[s], Rz[s] * Ry[s]};
        int g_idx[3] = {0, 1, 3};
        int64_t d_off[3] = {off_xy[s], off_xz[s], off_yz[s]};
        for (int k = 0; k < 3; ++k) {
            pdesc.src[seg] = grids_flat[s * 6 + g_idx[k]].data_ptr<float>();
            pdesc.dst[seg] = sb + d_off[k];
            pdesc.seg_offsets[seg] = elem_off;
            pdesc.dim_a[seg] = hw_list[k];
            pdesc.dim_t[seg] = 0;
            elem_off += hw_list[k] * C_DIM;
            ++seg;
        }
        // xt, yt, zt
        int r_list[3] = {Rx[s], Ry[s], Rz[s]};
        int gt_idx[3] = {2, 4, 5};
        int64_t dt_off[3] = {off_sxt[s], off_syt[s], off_szt[s]};
        for (int k = 0; k < 3; ++k) {
            pdesc.src[seg] = grids_flat[s * 6 + gt_idx[k]].data_ptr<float>();
            pdesc.dst[seg] = sb + dt_off[k];
            pdesc.seg_offsets[seg] = elem_off;
            pdesc.dim_a[seg] = r_list[k];
            pdesc.dim_t[seg] = T[s];
            pdesc.t0[seg] = t0; pdesc.t1[seg] = t1;
            pdesc.wt0[seg] = wt0; pdesc.wt1[seg] = wt1;
            elem_off += r_list[k] * C_DIM;
            ++seg;
        }
    }
    pdesc.seg_offsets[seg] = elem_off;
    pdesc.num_segs = seg;
    pdesc.total_elems = elem_off;

    int prep_blocks = std::min((elem_off + 255) / 256, 108 * 8);
    prepare_hexplane_all_scales_kernel<<<prep_blocks, 256, 0, stream>>>(pdesc);

    int warps_per_block = 8;
    int blocks_fwd = (N + warps_per_block - 1) / warps_per_block;
    if (num_scales == 2) {
        hexplane_fwd_2scales_kernel<<<blocks_fwd, warps_per_block * 32, 0, stream>>>(
            pts.data_ptr<float>(), aabb.data_ptr<float>(),
            sb + off_xy[0], sb + off_xz[0], sb + off_yz[0],
            sb + off_sxt[0], sb + off_syt[0], sb + off_szt[0],
            Rx[0], Ry[0], Rz[0],
            sb + off_xy[1], sb + off_xz[1], sb + off_yz[1],
            sb + off_sxt[1], sb + off_syt[1], sb + off_szt[1],
            Rx[1], Ry[1], Rz[1],
            out.data_ptr<float>(), N
        );
    } else {
        for (int s = 0; s < num_scales; ++s) {
            hexplane_fwd_scale_kernel<<<blocks_fwd, warps_per_block * 32, 0, stream>>>(
                pts.data_ptr<float>(), aabb.data_ptr<float>(),
                sb + off_xy[s], sb + off_xz[s], sb + off_yz[s],
                sb + off_sxt[s], sb + off_syt[s], sb + off_szt[s],
                out.data_ptr<float>(), N, out_dim, s * C_DIM, Rx[s], Ry[s], Rz[s]
            );
        }
    }
    return {out, saved_buf};
}

std::vector<torch::Tensor> fused_hexplane_backward_v2(
    const torch::Tensor& grad_out,
    const torch::Tensor& pts,
    const torch::Tensor& aabb,
    double t_scalar,
    const std::vector<int64_t>& dims_flat, // 4 * num_scales: [Rx, Ry, Rz, T] per scale
    const torch::Tensor& saved_buf
) {
    static bool smem_v2_configured = false;
    if (!smem_v2_configured) {
        cudaFuncSetAttribute(hexplane_bwd_scale_v2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304);
        smem_v2_configured = true;
    }

    int num_scales = (int)dims_flat.size() / 4;
    int N = (int)pts.size(0);
    int out_dim = num_scales * C_DIM;
    auto opts = pts.options();
    auto stream = at::cuda::getCurrentCUDAStream();

    auto grad_pts = torch::empty_like(pts);
    auto go_contig = grad_out.is_contiguous() ? grad_out : grad_out.contiguous();

    auto d_saved_buf = torch::empty_like(saved_buf);
    cudaMemsetAsync(d_saved_buf.data_ptr<float>(), 0, (size_t)d_saved_buf.numel() * sizeof(float), stream);

    const float* sb = saved_buf.data_ptr<float>();
    float* dsb = d_saved_buf.data_ptr<float>();

    std::vector<torch::Tensor> ret;
    ret.reserve(1 + num_scales * 6);
    ret.push_back(grad_pts);

    HexPlanePrepDesc fdesc{};
    int seg = 0;
    int elem_off = 0;
    int64_t buf_off = 0;

    for (int s = 0; s < num_scales; ++s) {
        int Rx = (int)dims_flat[s * 4 + 0];
        int Ry = (int)dims_flat[s * 4 + 1];
        int Rz = (int)dims_flat[s * 4 + 2];
        int T  = (int)dims_flat[s * 4 + 3];

        int64_t off_xy = buf_off; buf_off += (int64_t)Ry * Rx * C_DIM;
        int64_t off_xz = buf_off; buf_off += (int64_t)Rz * Rx * C_DIM;
        int64_t off_yz = buf_off; buf_off += (int64_t)Rz * Ry * C_DIM;
        int64_t off_sxt = buf_off; buf_off += (int64_t)Rx * C_DIM;
        int64_t off_syt = buf_off; buf_off += (int64_t)Ry * C_DIM;
        int64_t off_szt = buf_off; buf_off += (int64_t)Rz * C_DIM;

        size_t smem_bytes = (size_t)(Rx + Ry + Rz) * C_DIM * sizeof(float);
        hexplane_bwd_scale_v2_kernel<<<108, 512, smem_bytes, stream>>>(
            go_contig.data_ptr<float>(), pts.data_ptr<float>(), aabb.data_ptr<float>(),
            sb + off_xy, sb + off_xz, sb + off_yz,
            sb + off_sxt, sb + off_syt, sb + off_szt,
            grad_pts.data_ptr<float>(),
            dsb + off_xy, dsb + off_xz, dsb + off_yz,
            dsb + off_sxt, dsb + off_syt, dsb + off_szt,
            N, out_dim, s * C_DIM, Rx, Ry, Rz, (s > 0)
        );

        auto dg_xy = torch::empty({1, C_DIM, Ry, Rx}, opts);
        auto dg_xz = torch::empty({1, C_DIM, Rz, Rx}, opts);
        auto dg_xt = torch::empty({1, C_DIM, T, Rx}, opts);
        auto dg_yz = torch::empty({1, C_DIM, Rz, Ry}, opts);
        auto dg_yt = torch::empty({1, C_DIM, T, Ry}, opts);
        auto dg_zt = torch::empty({1, C_DIM, T, Rz}, opts);

        cudaMemsetAsync(dg_xt.data_ptr<float>(), 0, (size_t)dg_xt.numel() * sizeof(float), stream);
        cudaMemsetAsync(dg_yt.data_ptr<float>(), 0, (size_t)dg_yt.numel() * sizeof(float), stream);
        cudaMemsetAsync(dg_zt.data_ptr<float>(), 0, (size_t)dg_zt.numel() * sizeof(float), stream);

        int t0, t1; float wt0, wt1;
        compute_time_weights((float)t_scalar, T, t0, t1, wt0, wt1);

        // 3 spatial segments
        const float* sp_src[3] = {dsb + off_xy, dsb + off_xz, dsb + off_yz};
        float* sp_dst[3] = {dg_xy.data_ptr<float>(), dg_xz.data_ptr<float>(), dg_yz.data_ptr<float>()};
        int hw_list[3] = {Ry * Rx, Rz * Rx, Rz * Ry};
        for (int k = 0; k < 3; ++k) {
            fdesc.src[seg] = sp_src[k];
            fdesc.dst[seg] = sp_dst[k];
            fdesc.seg_offsets[seg] = elem_off;
            fdesc.dim_a[seg] = hw_list[k];
            fdesc.dim_t[seg] = 0;
            elem_off += hw_list[k] * C_DIM;
            ++seg;
        }
        // 3 time segments
        const float* tp_src[3] = {dsb + off_sxt, dsb + off_syt, dsb + off_szt};
        float* tp_dst[3] = {dg_xt.data_ptr<float>(), dg_yt.data_ptr<float>(), dg_zt.data_ptr<float>()};
        int r_list[3] = {Rx, Ry, Rz};
        for (int k = 0; k < 3; ++k) {
            fdesc.src[seg] = tp_src[k];
            fdesc.dst[seg] = tp_dst[k];
            fdesc.seg_offsets[seg] = elem_off;
            fdesc.dim_a[seg] = r_list[k];
            fdesc.dim_t[seg] = T;
            fdesc.t0[seg] = t0; fdesc.t1[seg] = t1;
            fdesc.wt0[seg] = wt0; fdesc.wt1[seg] = wt1;
            elem_off += r_list[k] * C_DIM;
            ++seg;
        }

        ret.push_back(std::move(dg_xy));
        ret.push_back(std::move(dg_xz));
        ret.push_back(std::move(dg_xt));
        ret.push_back(std::move(dg_yz));
        ret.push_back(std::move(dg_yt));
        ret.push_back(std::move(dg_zt));
    }
    fdesc.seg_offsets[seg] = elem_off;
    fdesc.num_segs = seg;
    fdesc.total_elems = elem_off;

    int fin_blocks = std::min((elem_off + 255) / 256, 108 * 8);
    finish_hexplane_bwd_all_scales_kernel<<<fin_blocks, 256, 0, stream>>>(fdesc);
    return ret;
}

// --- 5c. Fast C++ MegaAdam (reads p.grad() & increments CPU step in C++) ---

void mega_adam_step_fast(
    const std::vector<torch::Tensor>& params,
    const std::vector<torch::Tensor>& exp_avgs,
    const std::vector<torch::Tensor>& exp_avg_sqs,
    const std::vector<torch::Tensor>& step_tensors,
    const std::vector<double>& lrs,
    const std::vector<double>& beta1s,
    const std::vector<double>& beta2s,
    const std::vector<double>& epss
) {
    int n_in = (int)params.size();
    TORCH_CHECK(n_in <= MAX_ADAM_PARAMS, "too many params for mega_adam_step_fast");
    MegaAdamDesc desc{};
    std::vector<torch::Tensor> keep_grads;
    keep_grads.reserve(n_in);

    int active = 0;
    int offset = 0;
    for (int i = 0; i < n_in; ++i) {
        const auto& g_ref = params[i].grad();
        if (!g_ref.defined()) continue;
        torch::Tensor g = g_ref.is_contiguous() ? g_ref : g_ref.contiguous();

        double next_step = 1.0;
        const auto& st = step_tensors[i];
        if (!st.is_cuda() && st.scalar_type() == torch::kFloat32) {
            float* sp = st.data_ptr<float>();
            *sp += 1.0f;
            next_step = (double)(*sp);
        } else if (!st.is_cuda() && st.scalar_type() == torch::kFloat64) {
            double* sp = st.data_ptr<double>();
            *sp += 1.0;
            next_step = *sp;
        } else {
            st.add_(1.0);
            next_step = st.item<double>();
        }

        double b1 = beta1s[i];
        double b2 = beta2s[i];
        double bc1 = 1.0 - std::pow(b1, next_step);
        double bc2 = 1.0 - std::pow(b2, next_step);

        int64_t numel = params[i].numel();
        desc.p_ptrs[active] = params[i].data_ptr<float>();
        desc.g_ptrs[active] = g.data_ptr<float>();
        desc.m_ptrs[active] = exp_avgs[i].data_ptr<float>();
        desc.v_ptrs[active] = exp_avg_sqs[i].data_ptr<float>();
        desc.numels[active] = numel;
        desc.step_sizes[active] = (float)(lrs[i] / bc1);
        desc.inv_sqrt_bc2[active] = (float)(1.0 / std::sqrt(bc2));
        desc.beta1[active] = (float)b1;
        desc.beta2[active] = (float)b2;
        desc.eps[active] = (float)epss[i];
        desc.chunk_offsets[active] = offset;
        offset += (int)((numel + ADAM_CHUNK_ELEMS - 1) / ADAM_CHUNK_ELEMS);
        keep_grads.push_back(std::move(g));
        ++active;
    }
    if (active == 0 || offset == 0) return;
    desc.chunk_offsets[active] = offset;
    desc.num_params = active;
    desc.total_chunks = offset;

    auto stream = at::cuda::getCurrentCUDAStream();
    int blocks = std::min(offset, 108 * 8);
    mega_adam_step_kernel<<<blocks, 256, 0, stream>>>(desc);
}

// --- 5d. Pack W1/b1 via cudaMemcpyAsync + Fused Deform Heads + Activations ---

std::vector<torch::Tensor> pack_w1_b1(
    const torch::Tensor& W1p, const torch::Tensor& W1s, const torch::Tensor& W1r,
    const torch::Tensor& b1p, const torch::Tensor& b1s, const torch::Tensor& b1r
) {
    auto opts = W1p.options();
    auto stream = at::cuda::getCurrentCUDAStream();
    auto W1 = torch::empty({192, 64}, opts);
    auto b1 = torch::empty({192}, opts);
    float* w_dst = W1.data_ptr<float>();
    float* b_dst = b1.data_ptr<float>();
    const size_t w_bytes = 64 * 64 * sizeof(float);
    const size_t b_bytes = 64 * sizeof(float);
    cudaMemcpyAsync(w_dst + 0,        W1p.data_ptr<float>(), w_bytes, cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(w_dst + 64 * 64,  W1s.data_ptr<float>(), w_bytes, cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(w_dst + 128 * 64, W1r.data_ptr<float>(), w_bytes, cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(b_dst + 0,        b1p.data_ptr<float>(), b_bytes, cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(b_dst + 64,       b1s.data_ptr<float>(), b_bytes, cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(b_dst + 128,      b1r.data_ptr<float>(), b_bytes, cudaMemcpyDeviceToDevice, stream);
    return {W1, b1};
}

std::vector<torch::Tensor> fused_relu_bwd_db_v2(const torch::Tensor& grad_out, const torch::Tensor& y) {
    int N = (int)y.size(0);
    auto stream = at::cuda::getCurrentCUDAStream();
    auto go_c = grad_out.is_contiguous() ? grad_out : grad_out.contiguous();
    auto grad_in = torch::empty_like(y);
    auto grad_b = torch::empty({64}, y.options());
    cudaMemsetAsync(grad_b.data_ptr<float>(), 0, 64 * sizeof(float), stream);
    fused_relu_bwd_db_w64_kernel<<<108, 256, 0, stream>>>(
        go_c.data_ptr<float>(), y.data_ptr<float>(), grad_in.data_ptr<float>(), grad_b.data_ptr<float>(), N
    );
    return {grad_in, grad_b};
}

__global__ void fused_deform_heads_act_fwd_kernel(
    const float* __restrict__ h1_pre, // [N, 192]
    const float* __restrict__ pts_b,  // [N, 3]
    const float* __restrict__ sca_b,  // [N, 3]
    const float* __restrict__ rot_b,  // [N, 4]
    const float* __restrict__ opa_b,  // [N, 1]
    const float* __restrict__ Wp, const float* __restrict__ bp,
    const float* __restrict__ Ws, const float* __restrict__ bs,
    const float* __restrict__ Wr, const float* __restrict__ br,
    float* __restrict__ out_pts,      // [N, 3]
    float* __restrict__ out_sca,      // [N, 3] (post-exp)
    float* __restrict__ out_rot,      // [N, 4] (post-normalize)
    float* __restrict__ rot_inv_norm, // [N] (>0 normal, <0 clamped)
    float* __restrict__ out_opa,      // [N, 1] (post-sigmoid)
    int N
) {
    __shared__ float sm_Wp[3][64];
    __shared__ float sm_Ws[3][64];
    __shared__ float sm_Wr[4][64];
    __shared__ float sm_bp[3];
    __shared__ float sm_bs[3];
    __shared__ float sm_br[4];

    for (int k = threadIdx.x; k < 192; k += blockDim.x) {
        sm_Wp[k >> 6][k & 63] = Wp[k];
        sm_Ws[k >> 6][k & 63] = Ws[k];
    }
    for (int k = threadIdx.x; k < 256; k += blockDim.x) {
        sm_Wr[k >> 6][k & 63] = Wr[k];
    }
    if (threadIdx.x < 3) {
        sm_bp[threadIdx.x] = bp[threadIdx.x];
        sm_bs[threadIdx.x] = bs[threadIdx.x];
    }
    if (threadIdx.x < 4) {
        sm_br[threadIdx.x] = br[threadIdx.x];
    }
    __syncthreads();

    int lane = threadIdx.x & 31;
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_id >= N) return;

    int k0 = lane * 2;
    int k1 = k0 + 1;
    const float2* row = reinterpret_cast<const float2*>(h1_pre + (size_t)warp_id * 192);

    // Head 0: pos
    float2 hp = row[lane];
    float ap0 = fmaxf(hp.x, 0.0f);
    float ap1 = fmaxf(hp.y, 0.0f);
    float p0 = warp_reduce_sum(ap0 * sm_Wp[0][k0] + ap1 * sm_Wp[0][k1]);
    float p1 = warp_reduce_sum(ap0 * sm_Wp[1][k0] + ap1 * sm_Wp[1][k1]);
    float p2 = warp_reduce_sum(ap0 * sm_Wp[2][k0] + ap1 * sm_Wp[2][k1]);
    if (lane == 0) {
        out_pts[warp_id * 3 + 0] = pts_b[warp_id * 3 + 0] + (p0 + sm_bp[0]);
        out_pts[warp_id * 3 + 1] = pts_b[warp_id * 3 + 1] + (p1 + sm_bp[1]);
        out_pts[warp_id * 3 + 2] = pts_b[warp_id * 3 + 2] + (p2 + sm_bp[2]);
    }

    // Head 1: scales + exp
    float2 hs = row[32 + lane];
    float as0 = fmaxf(hs.x, 0.0f);
    float as1 = fmaxf(hs.y, 0.0f);
    float s0 = warp_reduce_sum(as0 * sm_Ws[0][k0] + as1 * sm_Ws[0][k1]);
    float s1 = warp_reduce_sum(as0 * sm_Ws[1][k0] + as1 * sm_Ws[1][k1]);
    float s2 = warp_reduce_sum(as0 * sm_Ws[2][k0] + as1 * sm_Ws[2][k1]);
    if (lane == 0) {
        out_sca[warp_id * 3 + 0] = expf(sca_b[warp_id * 3 + 0] + (s0 + sm_bs[0]));
        out_sca[warp_id * 3 + 1] = expf(sca_b[warp_id * 3 + 1] + (s1 + sm_bs[1]));
        out_sca[warp_id * 3 + 2] = expf(sca_b[warp_id * 3 + 2] + (s2 + sm_bs[2]));
    }

    // Head 2: rotations + F.normalize (eps=1e-12) + opacity sigmoid
    float2 hr = row[64 + lane];
    float ar0 = fmaxf(hr.x, 0.0f);
    float ar1 = fmaxf(hr.y, 0.0f);
    float r0 = warp_reduce_sum(ar0 * sm_Wr[0][k0] + ar1 * sm_Wr[0][k1]);
    float r1 = warp_reduce_sum(ar0 * sm_Wr[1][k0] + ar1 * sm_Wr[1][k1]);
    float r2 = warp_reduce_sum(ar0 * sm_Wr[2][k0] + ar1 * sm_Wr[2][k1]);
    float r3 = warp_reduce_sum(ar0 * sm_Wr[3][k0] + ar1 * sm_Wr[3][k1]);
    if (lane == 0) {
        float rr0 = rot_b[warp_id * 4 + 0] + (r0 + sm_br[0]);
        float rr1 = rot_b[warp_id * 4 + 1] + (r1 + sm_br[1]);
        float rr2 = rot_b[warp_id * 4 + 2] + (r2 + sm_br[2]);
        float rr3 = rot_b[warp_id * 4 + 3] + (r3 + sm_br[3]);
        float nrm = sqrtf(rr0 * rr0 + rr1 * rr1 + rr2 * rr2 + rr3 * rr3);
        const float eps = 1e-12f;
        float inv_n = (nrm >= eps) ? (1.0f / nrm) : (1.0f / eps);
        out_rot[warp_id * 4 + 0] = rr0 * inv_n;
        out_rot[warp_id * 4 + 1] = rr1 * inv_n;
        out_rot[warp_id * 4 + 2] = rr2 * inv_n;
        out_rot[warp_id * 4 + 3] = rr3 * inv_n;
        rot_inv_norm[warp_id] = (nrm >= eps) ? inv_n : -inv_n;

        float op = opa_b[warp_id];
        out_opa[warp_id] = 1.0f / (1.0f + expf(-op));
    }
}

__global__ __launch_bounds__(256, 2) void fused_deform_heads_act_bwd_kernel(
    const float* __restrict__ h1_pre,
    const float* __restrict__ gp,
    const float* __restrict__ gs,          // grad w.r.t. post-exp scales
    const float* __restrict__ gr,          // grad w.r.t. post-norm rot
    const float* __restrict__ go,          // grad w.r.t. post-sigmoid opa
    const float* __restrict__ out_sca,     // post-exp scales
    const float* __restrict__ out_rot,     // post-norm rot
    const float* __restrict__ rot_inv_norm,
    const float* __restrict__ out_opa,     // post-sigmoid opa
    const float* __restrict__ Wp,
    const float* __restrict__ Ws,
    const float* __restrict__ Wr,
    float* __restrict__ d_h1_pre,
    float* __restrict__ d_sca_b,
    float* __restrict__ d_rot_b,
    float* __restrict__ d_opa_b,
    float* __restrict__ dWp,
    float* __restrict__ dbp,
    float* __restrict__ dWs,
    float* __restrict__ dbs,
    float* __restrict__ dWr,
    float* __restrict__ dbr,
    float* __restrict__ db1,
    int N
) {
    __shared__ float sm_Wp[3][64];
    __shared__ float sm_Ws[3][64];
    __shared__ float sm_Wr[4][64];
    __shared__ float sm_red[8][64];
    __shared__ float sm_b2[8][10];

    for (int k = threadIdx.x; k < 192; k += blockDim.x) {
        sm_Wp[k >> 6][k & 63] = Wp[k];
        sm_Ws[k >> 6][k & 63] = Ws[k];
    }
    for (int k = threadIdx.x; k < 256; k += blockDim.x) {
        sm_Wr[k >> 6][k & 63] = Wr[k];
    }
    __syncthreads();

    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    int warps_per_block = blockDim.x >> 5;
    int global_warp = blockIdx.x * warps_per_block + warp_id;
    int total_warps = gridDim.x * warps_per_block;

    int k0 = lane * 2;
    int k1 = k0 + 1;

    // Keep weights in shared memory (broadcasts to all lanes in 1 cycle) to avoid register spills!
    float a_dwp00 = 0.0f, a_dwp01 = 0.0f, a_dwp10 = 0.0f, a_dwp11 = 0.0f, a_dwp20 = 0.0f, a_dwp21 = 0.0f;
    float a_dws00 = 0.0f, a_dws01 = 0.0f, a_dws10 = 0.0f, a_dws11 = 0.0f, a_dws20 = 0.0f, a_dws21 = 0.0f;
    float a_dwr00 = 0.0f, a_dwr01 = 0.0f, a_dwr10 = 0.0f, a_dwr11 = 0.0f, a_dwr20 = 0.0f, a_dwr21 = 0.0f, a_dwr30 = 0.0f, a_dwr31 = 0.0f;
    float a_db1_p0 = 0.0f, a_db1_p1 = 0.0f, a_db1_s0 = 0.0f, a_db1_s1 = 0.0f, a_db1_r0 = 0.0f, a_db1_r1 = 0.0f;
    float a_dbp0 = 0.0f, a_dbp1 = 0.0f, a_dbp2 = 0.0f;
    float a_dbs0 = 0.0f, a_dbs1 = 0.0f, a_dbs2 = 0.0f;
    float a_dbr0 = 0.0f, a_dbr1 = 0.0f, a_dbr2 = 0.0f, a_dbr3 = 0.0f;

    const float4* gr4 = reinterpret_cast<const float4*>(gr);
    const float4* u4  = reinterpret_cast<const float4*>(out_rot);
    float4* drot4     = reinterpret_cast<float4*>(d_rot_b);

    for (int i = global_warp; i < N; i += total_warps) {
        const float2* row = reinterpret_cast<const float2*>(h1_pre + (size_t)i * 192);
        float2* drow = reinterpret_cast<float2*>(d_h1_pre + (size_t)i * 192);

        // Pos
        float gp0 = __ldg(&gp[i * 3 + 0]), gp1 = __ldg(&gp[i * 3 + 1]), gp2 = __ldg(&gp[i * 3 + 2]);
        if (lane == 0) { a_dbp0 += gp0; a_dbp1 += gp1; a_dbp2 += gp2; }
        float2 hp = row[lane];
        float ap0 = (hp.x > 0.0f) ? hp.x : 0.0f;
        float ap1 = (hp.y > 0.0f) ? hp.y : 0.0f;
        a_dwp00 += gp0 * ap0; a_dwp01 += gp0 * ap1;
        a_dwp10 += gp1 * ap0; a_dwp11 += gp1 * ap1;
        a_dwp20 += gp2 * ap0; a_dwp21 += gp2 * ap1;
        float2 dhp;
        dhp.x = (hp.x > 0.0f) ? (gp0 * sm_Wp[0][k0] + gp1 * sm_Wp[1][k0] + gp2 * sm_Wp[2][k0]) : 0.0f;
        dhp.y = (hp.y > 0.0f) ? (gp0 * sm_Wp[0][k1] + gp1 * sm_Wp[1][k1] + gp2 * sm_Wp[2][k1]) : 0.0f;
        drow[lane] = dhp;
        a_db1_p0 += dhp.x; a_db1_p1 += dhp.y;

        // Scales (exp backward fused)
        float gs0 = __ldg(&gs[i * 3 + 0]) * __ldg(&out_sca[i * 3 + 0]);
        float gs1 = __ldg(&gs[i * 3 + 1]) * __ldg(&out_sca[i * 3 + 1]);
        float gs2 = __ldg(&gs[i * 3 + 2]) * __ldg(&out_sca[i * 3 + 2]);
        if (lane == 0) {
            d_sca_b[i * 3 + 0] = gs0;
            d_sca_b[i * 3 + 1] = gs1;
            d_sca_b[i * 3 + 2] = gs2;
            a_dbs0 += gs0; a_dbs1 += gs1; a_dbs2 += gs2;
        }
        float2 hs = row[32 + lane];
        float as0 = (hs.x > 0.0f) ? hs.x : 0.0f;
        float as1 = (hs.y > 0.0f) ? hs.y : 0.0f;
        a_dws00 += gs0 * as0; a_dws01 += gs0 * as1;
        a_dws10 += gs1 * as0; a_dws11 += gs1 * as1;
        a_dws20 += gs2 * as0; a_dws21 += gs2 * as1;
        float2 dhs;
        dhs.x = (hs.x > 0.0f) ? (gs0 * sm_Ws[0][k0] + gs1 * sm_Ws[1][k0] + gs2 * sm_Ws[2][k0]) : 0.0f;
        dhs.y = (hs.y > 0.0f) ? (gs0 * sm_Ws[0][k1] + gs1 * sm_Ws[1][k1] + gs2 * sm_Ws[2][k1]) : 0.0f;
        drow[32 + lane] = dhs;
        a_db1_s0 += dhs.x; a_db1_s1 += dhs.y;

        // Rotations (normalize backward fused) + Opacity (sigmoid backward fused)
        float4 grv = __ldg(&gr4[i]);
        float s_inv = __ldg(&rot_inv_norm[i]);
        float gr0, gr1, gr2, gr3;
        if (s_inv >= 0.0f) {
            float4 uv = __ldg(&u4[i]);
            float dot = grv.x * uv.x + grv.y * uv.y + grv.z * uv.z + grv.w * uv.w;
            gr0 = (grv.x - dot * uv.x) * s_inv;
            gr1 = (grv.y - dot * uv.y) * s_inv;
            gr2 = (grv.z - dot * uv.z) * s_inv;
            gr3 = (grv.w - dot * uv.w) * s_inv;
        } else {
            float inv_eps = -s_inv;
            gr0 = grv.x * inv_eps;
            gr1 = grv.y * inv_eps;
            gr2 = grv.z * inv_eps;
            gr3 = grv.w * inv_eps;
        }
        if (lane == 0) {
            drot4[i] = make_float4(gr0, gr1, gr2, gr3);
            a_dbr0 += gr0; a_dbr1 += gr1; a_dbr2 += gr2; a_dbr3 += gr3;
            float oa = __ldg(&out_opa[i]);
            d_opa_b[i] = __ldg(&go[i]) * oa * (1.0f - oa);
        }
        float2 hr = row[64 + lane];
        float ar0 = (hr.x > 0.0f) ? hr.x : 0.0f;
        float ar1 = (hr.y > 0.0f) ? hr.y : 0.0f;
        a_dwr00 += gr0 * ar0; a_dwr01 += gr0 * ar1;
        a_dwr10 += gr1 * ar0; a_dwr11 += gr1 * ar1;
        a_dwr20 += gr2 * ar0; a_dwr21 += gr2 * ar1;
        a_dwr30 += gr3 * ar0; a_dwr31 += gr3 * ar1;
        float2 dhr;
        dhr.x = (hr.x > 0.0f) ? (gr0 * sm_Wr[0][k0] + gr1 * sm_Wr[1][k0] + gr2 * sm_Wr[2][k0] + gr3 * sm_Wr[3][k0]) : 0.0f;
        dhr.y = (hr.y > 0.0f) ? (gr0 * sm_Wr[0][k1] + gr1 * sm_Wr[1][k1] + gr2 * sm_Wr[2][k1] + gr3 * sm_Wr[3][k1]) : 0.0f;
        drow[64 + lane] = dhr;
        a_db1_r0 += dhr.x; a_db1_r1 += dhr.y;
    }

    auto flush_row64 = [&](float v0, float v1, float* dst) {
        sm_red[warp_id][k0] = v0;
        sm_red[warp_id][k1] = v1;
        __syncthreads();
        if (threadIdx.x < 64) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += sm_red[w][threadIdx.x];
            atomicAdd(&dst[threadIdx.x], sum);
        }
        __syncthreads();
    };

    flush_row64(a_dwp00, a_dwp01, dWp + 0);
    flush_row64(a_dwp10, a_dwp11, dWp + 64);
    flush_row64(a_dwp20, a_dwp21, dWp + 128);
    flush_row64(a_dws00, a_dws01, dWs + 0);
    flush_row64(a_dws10, a_dws11, dWs + 64);
    flush_row64(a_dws20, a_dws21, dWs + 128);
    flush_row64(a_dwr00, a_dwr01, dWr + 0);
    flush_row64(a_dwr10, a_dwr11, dWr + 64);
    flush_row64(a_dwr20, a_dwr21, dWr + 128);
    flush_row64(a_dwr30, a_dwr31, dWr + 192);
    flush_row64(a_db1_p0, a_db1_p1, db1 + 0);
    flush_row64(a_db1_s0, a_db1_s1, db1 + 64);
    flush_row64(a_db1_r0, a_db1_r1, db1 + 128);

    if (lane == 0) {
        sm_b2[warp_id][0] = a_dbp0; sm_b2[warp_id][1] = a_dbp1; sm_b2[warp_id][2] = a_dbp2;
        sm_b2[warp_id][3] = a_dbs0; sm_b2[warp_id][4] = a_dbs1; sm_b2[warp_id][5] = a_dbs2;
        sm_b2[warp_id][6] = a_dbr0; sm_b2[warp_id][7] = a_dbr1; sm_b2[warp_id][8] = a_dbr2; sm_b2[warp_id][9] = a_dbr3;
    }
    __syncthreads();
    if (threadIdx.x < 10) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum += sm_b2[w][threadIdx.x];
        if (threadIdx.x < 3) atomicAdd(&dbp[threadIdx.x], sum);
        else if (threadIdx.x < 6) atomicAdd(&dbs[threadIdx.x - 3], sum);
        else atomicAdd(&dbr[threadIdx.x - 6], sum);
    }
}

std::vector<torch::Tensor> fused_deform_heads_act_fwd(
    const torch::Tensor& h1_pre,
    const torch::Tensor& pts_b,
    const torch::Tensor& sca_b,
    const torch::Tensor& rot_b,
    const torch::Tensor& opa_b,
    const torch::Tensor& Wp, const torch::Tensor& bp,
    const torch::Tensor& Ws, const torch::Tensor& bs,
    const torch::Tensor& Wr, const torch::Tensor& br
) {
    int N = (int)h1_pre.size(0);
    auto opts = h1_pre.options();
    auto stream = at::cuda::getCurrentCUDAStream();
    auto out_pts = torch::empty({N, 3}, opts);
    auto out_sca = torch::empty({N, 3}, opts);
    auto out_rot = torch::empty({N, 4}, opts);
    auto rot_inv_norm = torch::empty({N}, opts);
    auto out_opa = torch::empty({N, 1}, opts);
    int warps_per_block = 8;
    int blocks = (N + warps_per_block - 1) / warps_per_block;
    fused_deform_heads_act_fwd_kernel<<<blocks, warps_per_block * 32, 0, stream>>>(
        h1_pre.data_ptr<float>(), pts_b.data_ptr<float>(), sca_b.data_ptr<float>(),
        rot_b.data_ptr<float>(), opa_b.data_ptr<float>(),
        Wp.data_ptr<float>(), bp.data_ptr<float>(),
        Ws.data_ptr<float>(), bs.data_ptr<float>(),
        Wr.data_ptr<float>(), br.data_ptr<float>(),
        out_pts.data_ptr<float>(), out_sca.data_ptr<float>(), out_rot.data_ptr<float>(),
        rot_inv_norm.data_ptr<float>(), out_opa.data_ptr<float>(), N
    );
    return {out_pts, out_sca, out_rot, rot_inv_norm, out_opa};
}

std::vector<torch::Tensor> fused_deform_heads_act_bwd(
    const torch::Tensor& h1_pre,
    const torch::Tensor& gp,
    const torch::Tensor& gs,
    const torch::Tensor& gr,
    const torch::Tensor& go,
    const torch::Tensor& out_sca,
    const torch::Tensor& out_rot,
    const torch::Tensor& rot_inv_norm,
    const torch::Tensor& out_opa,
    const torch::Tensor& Wp,
    const torch::Tensor& Ws,
    const torch::Tensor& Wr
) {
    int N = (int)h1_pre.size(0);
    auto opts = h1_pre.options();
    auto stream = at::cuda::getCurrentCUDAStream();
    auto gp_c = gp.is_contiguous() ? gp : gp.contiguous();
    auto gs_c = gs.is_contiguous() ? gs : gs.contiguous();
    auto gr_c = gr.is_contiguous() ? gr : gr.contiguous();
    auto go_c = go.is_contiguous() ? go : go.contiguous();
    auto d_h1_pre = torch::empty_like(h1_pre);
    auto d_sca_b = torch::empty({N, 3}, opts);
    auto d_rot_b = torch::empty({N, 4}, opts);
    auto d_opa_b = torch::empty({N, 1}, opts);

    auto small_buf = torch::empty({844}, opts);
    cudaMemsetAsync(small_buf.data_ptr<float>(), 0, 844 * sizeof(float), stream);
    auto dWp = small_buf.narrow(0, 0, 192).view({3, 64});
    auto dbp = small_buf.narrow(0, 192, 3);
    auto dWs = small_buf.narrow(0, 196, 192).view({3, 64});
    auto dbs = small_buf.narrow(0, 388, 3);
    auto dWr = small_buf.narrow(0, 392, 256).view({4, 64});
    auto dbr = small_buf.narrow(0, 648, 4);
    auto db1 = small_buf.narrow(0, 652, 192);

    fused_deform_heads_act_bwd_kernel<<<216, 256, 0, stream>>>(
        h1_pre.data_ptr<float>(), gp_c.data_ptr<float>(), gs_c.data_ptr<float>(),
        gr_c.data_ptr<float>(), go_c.data_ptr<float>(),
        out_sca.data_ptr<float>(), out_rot.data_ptr<float>(),
        rot_inv_norm.data_ptr<float>(), out_opa.data_ptr<float>(),
        Wp.data_ptr<float>(), Ws.data_ptr<float>(), Wr.data_ptr<float>(),
        d_h1_pre.data_ptr<float>(), d_sca_b.data_ptr<float>(), d_rot_b.data_ptr<float>(), d_opa_b.data_ptr<float>(),
        dWp.data_ptr<float>(), dbp.data_ptr<float>(),
        dWs.data_ptr<float>(), dbs.data_ptr<float>(),
        dWr.data_ptr<float>(), dbr.data_ptr<float>(),
        db1.data_ptr<float>(), N
    );
    return {d_h1_pre, d_sca_b, d_rot_b, d_opa_b, dWp, dbp, dWs, dbs, dWr, dbr, db1};
}

// Standalone fused Gaussian activations (for coarse stage / fallback)
__global__ void fused_gaussian_act_fwd_kernel(
    const float* __restrict__ sca_in,
    const float* __restrict__ rot_in,
    const float* __restrict__ opa_in,
    float* __restrict__ out_sca,
    float* __restrict__ out_rot,
    float* __restrict__ rot_inv_norm,
    float* __restrict__ out_opa,
    int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    out_sca[i * 3 + 0] = expf(sca_in[i * 3 + 0]);
    out_sca[i * 3 + 1] = expf(sca_in[i * 3 + 1]);
    out_sca[i * 3 + 2] = expf(sca_in[i * 3 + 2]);

    float r0 = rot_in[i * 4 + 0], r1 = rot_in[i * 4 + 1], r2 = rot_in[i * 4 + 2], r3 = rot_in[i * 4 + 3];
    float nrm = sqrtf(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3);
    const float eps = 1e-12f;
    float inv_n = (nrm >= eps) ? (1.0f / nrm) : (1.0f / eps);
    out_rot[i * 4 + 0] = r0 * inv_n;
    out_rot[i * 4 + 1] = r1 * inv_n;
    out_rot[i * 4 + 2] = r2 * inv_n;
    out_rot[i * 4 + 3] = r3 * inv_n;
    rot_inv_norm[i] = (nrm >= eps) ? inv_n : -inv_n;

    out_opa[i] = 1.0f / (1.0f + expf(-opa_in[i]));
}

__global__ void fused_gaussian_act_bwd_kernel(
    const float* __restrict__ gs,
    const float* __restrict__ gr,
    const float* __restrict__ go,
    const float* __restrict__ out_sca,
    const float* __restrict__ out_rot,
    const float* __restrict__ rot_inv_norm,
    const float* __restrict__ out_opa,
    float* __restrict__ d_sca,
    float* __restrict__ d_rot,
    float* __restrict__ d_opa,
    int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    d_sca[i * 3 + 0] = gs[i * 3 + 0] * out_sca[i * 3 + 0];
    d_sca[i * 3 + 1] = gs[i * 3 + 1] * out_sca[i * 3 + 1];
    d_sca[i * 3 + 2] = gs[i * 3 + 2] * out_sca[i * 3 + 2];

    float g0 = gr[i * 4 + 0], g1 = gr[i * 4 + 1], g2 = gr[i * 4 + 2], g3 = gr[i * 4 + 3];
    float s_inv = rot_inv_norm[i];
    if (s_inv >= 0.0f) {
        float u0 = out_rot[i * 4 + 0], u1 = out_rot[i * 4 + 1], u2 = out_rot[i * 4 + 2], u3 = out_rot[i * 4 + 3];
        float dot = g0 * u0 + g1 * u1 + g2 * u2 + g3 * u3;
        d_rot[i * 4 + 0] = (g0 - dot * u0) * s_inv;
        d_rot[i * 4 + 1] = (g1 - dot * u1) * s_inv;
        d_rot[i * 4 + 2] = (g2 - dot * u2) * s_inv;
        d_rot[i * 4 + 3] = (g3 - dot * u3) * s_inv;
    } else {
        float inv_eps = -s_inv;
        d_rot[i * 4 + 0] = g0 * inv_eps;
        d_rot[i * 4 + 1] = g1 * inv_eps;
        d_rot[i * 4 + 2] = g2 * inv_eps;
        d_rot[i * 4 + 3] = g3 * inv_eps;
    }

    float oa = out_opa[i];
    d_opa[i] = go[i] * oa * (1.0f - oa);
}

std::vector<torch::Tensor> fused_gaussian_act_fwd(
    const torch::Tensor& sca_in,
    const torch::Tensor& rot_in,
    const torch::Tensor& opa_in
) {
    int N = (int)sca_in.size(0);
    auto opts = sca_in.options();
    auto stream = at::cuda::getCurrentCUDAStream();
    auto out_sca = torch::empty({N, 3}, opts);
    auto out_rot = torch::empty({N, 4}, opts);
    auto rot_inv_norm = torch::empty({N}, opts);
    auto out_opa = torch::empty({N, 1}, opts);
    int blocks = (N + 255) / 256;
    fused_gaussian_act_fwd_kernel<<<blocks, 256, 0, stream>>>(
        sca_in.data_ptr<float>(), rot_in.data_ptr<float>(), opa_in.data_ptr<float>(),
        out_sca.data_ptr<float>(), out_rot.data_ptr<float>(),
        rot_inv_norm.data_ptr<float>(), out_opa.data_ptr<float>(), N
    );
    return {out_sca, out_rot, rot_inv_norm, out_opa};
}

std::vector<torch::Tensor> fused_gaussian_act_bwd(
    const torch::Tensor& gs,
    const torch::Tensor& gr,
    const torch::Tensor& go,
    const torch::Tensor& out_sca,
    const torch::Tensor& out_rot,
    const torch::Tensor& rot_inv_norm,
    const torch::Tensor& out_opa
) {
    int N = (int)out_sca.size(0);
    auto opts = out_sca.options();
    auto stream = at::cuda::getCurrentCUDAStream();
    auto gs_c = gs.is_contiguous() ? gs : gs.contiguous();
    auto gr_c = gr.is_contiguous() ? gr : gr.contiguous();
    auto go_c = go.is_contiguous() ? go : go.contiguous();
    auto d_sca = torch::empty({N, 3}, opts);
    auto d_rot = torch::empty({N, 4}, opts);
    auto d_opa = torch::empty({N, 1}, opts);
    int blocks = (N + 255) / 256;
    fused_gaussian_act_bwd_kernel<<<blocks, 256, 0, stream>>>(
        gs_c.data_ptr<float>(), gr_c.data_ptr<float>(), go_c.data_ptr<float>(),
        out_sca.data_ptr<float>(), out_rot.data_ptr<float>(),
        rot_inv_norm.data_ptr<float>(), out_opa.data_ptr<float>(),
        d_sca.data_ptr<float>(), d_rot.data_ptr<float>(), d_opa.data_ptr<float>(), N
    );
    return {d_sca, d_rot, d_opa};
}

// --- 5e. Fused L1 Loss Forward & Backward ---

__global__ void fused_l1_loss_fwd_kernel(
    const float* __restrict__ pred,
    const float* __restrict__ target,
    float* __restrict__ out,
    int64_t numel
) {
    __shared__ double smem[8];
    int64_t n4 = numel >> 2;
    const float4* p4 = reinterpret_cast<const float4*>(pred);
    const float4* t4 = reinterpret_cast<const float4*>(target);
    double sum = 0.0;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        float4 a = p4[i];
        float4 b = t4[i];
        sum += (double)fabsf(a.x - b.x) + (double)fabsf(a.y - b.y)
             + (double)fabsf(a.z - b.z) + (double)fabsf(a.w - b.w);
    }
    int64_t tail = (n4 << 2) + (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tail < numel) {
        sum += (double)fabsf(pred[tail] - target[tail]);
    }
    // Warp reduce in double
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    if (lane == 0) smem[warp_id] = sum;
    __syncthreads();
    if (warp_id == 0) {
        double v = (lane < 8) ? smem[lane] : 0.0;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            v += __shfl_down_sync(0xffffffff, v, offset);
        }
        if (lane == 0) {
            atomicAdd(out, (float)(v / (double)numel));
        }
    }
}

__global__ void fused_l1_loss_bwd_kernel(
    const float* __restrict__ grad_out_ptr,
    const float* __restrict__ pred,
    const float* __restrict__ target,
    float* __restrict__ grad_pred,
    int64_t numel
) {
    float scale = grad_out_ptr[0] / (float)numel;
    int64_t n4 = numel >> 2;
    const float4* p4 = reinterpret_cast<const float4*>(pred);
    const float4* t4 = reinterpret_cast<const float4*>(target);
    float4* g4 = reinterpret_cast<float4*>(grad_pred);
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        float4 a = p4[i];
        float4 b = t4[i];
        float4 o;
        float dx = a.x - b.x; o.x = (dx > 0.0f) ? scale : ((dx < 0.0f) ? -scale : 0.0f);
        float dy = a.y - b.y; o.y = (dy > 0.0f) ? scale : ((dy < 0.0f) ? -scale : 0.0f);
        float dz = a.z - b.z; o.z = (dz > 0.0f) ? scale : ((dz < 0.0f) ? -scale : 0.0f);
        float dw = a.w - b.w; o.w = (dw > 0.0f) ? scale : ((dw < 0.0f) ? -scale : 0.0f);
        g4[i] = o;
    }
    int64_t tail = (n4 << 2) + (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tail < numel) {
        float d = pred[tail] - target[tail];
        grad_pred[tail] = (d > 0.0f) ? scale : ((d < 0.0f) ? -scale : 0.0f);
    }
}

torch::Tensor fused_l1_loss_fwd(const torch::Tensor& pred, const torch::Tensor& target) {
    auto stream = at::cuda::getCurrentCUDAStream();
    int64_t numel = pred.numel();
    auto out = torch::empty({}, pred.options());
    cudaMemsetAsync(out.data_ptr<float>(), 0, sizeof(float), stream);
    if (numel == 0) return out;
    int blocks = (int)std::min<int64_t>((numel / 4 + 255) / 256 + 1, 108 * 4);
    fused_l1_loss_fwd_kernel<<<blocks, 256, 0, stream>>>(
        pred.data_ptr<float>(), target.data_ptr<float>(), out.data_ptr<float>(), numel
    );
    return out;
}

torch::Tensor fused_l1_loss_bwd(
    const torch::Tensor& grad_out,
    const torch::Tensor& pred,
    const torch::Tensor& target
) {
    auto stream = at::cuda::getCurrentCUDAStream();
    int64_t numel = pred.numel();
    auto grad_pred = torch::empty_like(pred);
    if (numel == 0) return grad_pred;
    int blocks = (int)std::min<int64_t>((numel / 4 + 255) / 256 + 1, 108 * 4);
    fused_l1_loss_bwd_kernel<<<blocks, 256, 0, stream>>>(
        grad_out.data_ptr<float>(), pred.data_ptr<float>(), target.data_ptr<float>(),
        grad_pred.data_ptr<float>(), numel
    );
    return grad_pred;
}

// --- 5f. Fused Densification Stats (max_radii2D + xyz_gradient_accum + denom) ---

__global__ void fused_densification_stats_kernel(
    float* __restrict__ max_radii2D,
    const int* __restrict__ radii,
    const float* __restrict__ grad2d,
    float* __restrict__ xyz_grad_accum,
    float* __restrict__ denom,
    int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    int r = radii[i];
    if (r > 0) {
        float rf = (float)r;
        if (rf > max_radii2D[i]) max_radii2D[i] = rf;
        float gx = grad2d[i * 3 + 0];
        float gy = grad2d[i * 3 + 1];
        xyz_grad_accum[i] += sqrtf(gx * gx + gy * gy);
        denom[i] += 1.0f;
    }
}

void fused_densification_stats(
    torch::Tensor max_radii2D,
    const torch::Tensor& radii,
    const torch::Tensor& grad2d,
    torch::Tensor xyz_grad_accum,
    torch::Tensor denom
) {
    int N = (int)radii.size(0);
    if (N == 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    int blocks = (N + 255) / 256;
    fused_densification_stats_kernel<<<blocks, 256, 0, stream>>>(
        max_radii2D.data_ptr<float>(),
        radii.data_ptr<int>(),
        grad2d.data_ptr<float>(),
        xyz_grad_accum.data_ptr<float>(),
        denom.data_ptr<float>(),
        N
    );
}

// ============================================================================
// Part 6 (Round 9): float4 Element-Parallel Regulation v3, 32x32 Shared-Mem
// Tiled HexPlane Prep/Finish v3, Low-Register 768-Thread HexPlane Bwd v3
// ============================================================================

struct RegV3Desc {
    const float* ptrs[MAX_REG_PLANES];
    float* grad_ptrs[MAX_REG_PLANES];
    int C[MAX_REG_PLANES];
    int H[MAX_REG_PLANES];
    int W4[MAX_REG_PLANES];
    float s_sm[MAX_REG_PLANES]; // w_smooth / (C*(H-2)*W) for fwd, or 2*w_smooth/... for bwd
    float s_l1[MAX_REG_PLANES]; // w_l1 / (C*H*W)
    int elem4_offsets[MAX_REG_PLANES + 1];
    int num_planes;
    int total_elem4;
};

__global__ void fused_reg_fwd_v3_kernel(RegV3Desc desc, float* __restrict__ out_loss) {
    __shared__ float smem[8];
    float local_sum = 0.0f;
    int stride = gridDim.x * blockDim.x;

    for (int idx4 = blockIdx.x * blockDim.x + threadIdx.x; idx4 < desc.total_elem4; idx4 += stride) {
        int lo = 0, hi = desc.num_planes - 1;
        while (lo < hi) {
            int mid = (lo + hi + 1) >> 1;
            if (desc.elem4_offsets[mid] <= idx4) lo = mid;
            else hi = mid - 1;
        }
        int p = lo;
        int local = idx4 - desc.elem4_offsets[p];
        int H = desc.H[p];
        int W4 = desc.W4[p];
        int hw4 = H * W4;
        int c = local / hw4;
        int rem = local - c * hw4;
        int y = rem / W4;
        int x4 = rem - y * W4;

        const float4* p4 = reinterpret_cast<const float4*>(desc.ptrs[p]) + (size_t)c * hw4;
        float4 v0 = __ldg(&p4[y * W4 + x4]);

        float s_l1 = desc.s_l1[p];
        if (s_l1 != 0.0f) {
            local_sum += s_l1 * (fabsf(1.0f - v0.x) + fabsf(1.0f - v0.y) + fabsf(1.0f - v0.z) + fabsf(1.0f - v0.w));
        }
        float s_sm = desc.s_sm[p];
        if (s_sm != 0.0f && y + 2 < H) {
            float4 v1 = __ldg(&p4[(y + 1) * W4 + x4]);
            float4 v2 = __ldg(&p4[(y + 2) * W4 + x4]);
            float dx = (v2.x - v1.x) - (v1.x - v0.x);
            float dy = (v2.y - v1.y) - (v1.y - v0.y);
            float dz = (v2.z - v1.z) - (v1.z - v0.z);
            float dw = (v2.w - v1.w) - (v1.w - v0.w);
            local_sum += s_sm * (dx * dx + dy * dy + dz * dz + dw * dw);
        }
    }

    float wsum = warp_reduce_sum(local_sum);
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    if (lane == 0) smem[warp_id] = wsum;
    __syncthreads();
    if (warp_id == 0) {
        float val = (lane < 8) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) atomicAdd(out_loss, val);
    }
}

template <bool ACCUM>
__global__ void fused_reg_bwd_v3_kernel(RegV3Desc desc, const float* __restrict__ grad_out_ptr) {
    float grad_out = grad_out_ptr[0];
    int stride = gridDim.x * blockDim.x;

    for (int idx4 = blockIdx.x * blockDim.x + threadIdx.x; idx4 < desc.total_elem4; idx4 += stride) {
        int lo = 0, hi = desc.num_planes - 1;
        while (lo < hi) {
            int mid = (lo + hi + 1) >> 1;
            if (desc.elem4_offsets[mid] <= idx4) lo = mid;
            else hi = mid - 1;
        }
        int p = lo;
        int local = idx4 - desc.elem4_offsets[p];
        int H = desc.H[p];
        int W4 = desc.W4[p];
        int hw4 = H * W4;
        int c = local / hw4;
        int rem = local - c * hw4;
        int y = rem / W4;
        int x4 = rem - y * W4;

        const float4* p4 = reinterpret_cast<const float4*>(desc.ptrs[p]) + (size_t)c * hw4;
        float4* g4 = reinterpret_cast<float4*>(desc.grad_ptrs[p]) + (size_t)c * hw4;

        float4 vc = __ldg(&p4[y * W4 + x4]);
        float gx = 0.0f, gy = 0.0f, gz = 0.0f, gw = 0.0f;

        float s_sm = grad_out * desc.s_sm[p];
        if (s_sm != 0.0f && H > 2) {
            float ax = 0.0f, ay = 0.0f, az = 0.0f, aw = 0.0f;
            float4 vm1 = (y >= 1) ? __ldg(&p4[(y - 1) * W4 + x4]) : make_float4(0,0,0,0);
            float4 vp1 = (y + 1 < H) ? __ldg(&p4[(y + 1) * W4 + x4]) : make_float4(0,0,0,0);
            if (y >= 2) {
                float4 vm2 = __ldg(&p4[(y - 2) * W4 + x4]);
                ax += (vc.x - vm1.x) - (vm1.x - vm2.x);
                ay += (vc.y - vm1.y) - (vm1.y - vm2.y);
                az += (vc.z - vm1.z) - (vm1.z - vm2.z);
                aw += (vc.w - vm1.w) - (vm1.w - vm2.w);
            }
            if (y >= 1 && y <= H - 2) {
                ax -= 2.0f * ((vp1.x - vc.x) - (vc.x - vm1.x));
                ay -= 2.0f * ((vp1.y - vc.y) - (vc.y - vm1.y));
                az -= 2.0f * ((vp1.z - vc.z) - (vc.z - vm1.z));
                aw -= 2.0f * ((vp1.w - vc.w) - (vc.w - vm1.w));
            }
            if (y <= H - 3) {
                float4 vp2 = __ldg(&p4[(y + 2) * W4 + x4]);
                ax += (vp2.x - vp1.x) - (vp1.x - vc.x);
                ay += (vp2.y - vp1.y) - (vp1.y - vc.y);
                az += (vp2.z - vp1.z) - (vp1.z - vc.z);
                aw += (vp2.w - vp1.w) - (vp1.w - vc.w);
            }
            gx += s_sm * ax; gy += s_sm * ay; gz += s_sm * az; gw += s_sm * aw;
        }
        float s_l1 = grad_out * desc.s_l1[p];
        if (s_l1 != 0.0f) {
            float dx = 1.0f - vc.x; gx += s_l1 * ((dx > 0.0f) ? -1.0f : ((dx < 0.0f) ? 1.0f : 0.0f));
            float dy = 1.0f - vc.y; gy += s_l1 * ((dy > 0.0f) ? -1.0f : ((dy < 0.0f) ? 1.0f : 0.0f));
            float dz = 1.0f - vc.z; gz += s_l1 * ((dz > 0.0f) ? -1.0f : ((dz < 0.0f) ? 1.0f : 0.0f));
            float dw = 1.0f - vc.w; gw += s_l1 * ((dw > 0.0f) ? -1.0f : ((dw < 0.0f) ? 1.0f : 0.0f));
        }
        if constexpr (ACCUM) {
            float4 prev = g4[y * W4 + x4];
            g4[y * W4 + x4] = make_float4(prev.x + gx, prev.y + gy, prev.z + gz, prev.w + gw);
        } else {
            g4[y * W4 + x4] = make_float4(gx, gy, gz, gw);
        }
    }
}

torch::Tensor fused_regulation_forward_v3(
    const std::vector<torch::Tensor>& planes,
    const std::vector<float>& w_smooth,
    const std::vector<float>& w_l1
) {
    int n = (int)planes.size();
    for (int i = 0; i < n; ++i) {
        if ((planes[i].size(3) & 3) != 0) {
            return fused_regulation_forward_v2(planes, w_smooth, w_l1);
        }
    }
    RegV3Desc desc{};
    desc.num_planes = n;
    int offset = 0;
    for (int i = 0; i < n; ++i) {
        const auto& t = planes[i];
        int C = (int)t.size(1), H = (int)t.size(2), W = (int)t.size(3);
        desc.ptrs[i] = t.data_ptr<float>();
        desc.C[i] = C; desc.H[i] = H; desc.W4[i] = W >> 2;
        desc.s_sm[i] = (w_smooth[i] != 0.0f && H > 2) ? (w_smooth[i] / (float)((size_t)C * (H - 2) * W)) : 0.0f;
        desc.s_l1[i] = (w_l1[i] != 0.0f) ? (w_l1[i] / (float)((size_t)C * H * W)) : 0.0f;
        desc.elem4_offsets[i] = offset;
        offset += C * H * (W >> 2);
    }
    desc.elem4_offsets[n] = offset;
    desc.total_elem4 = offset;

    auto stream = at::cuda::getCurrentCUDAStream();
    auto out = torch::empty({}, planes[0].options());
    cudaMemsetAsync(out.data_ptr<float>(), 0, sizeof(float), stream);
    int blocks = std::min((offset + 255) / 256, 108 * 4);
    fused_reg_fwd_v3_kernel<<<blocks, 256, 0, stream>>>(desc, out.data_ptr<float>());
    return out;
}

std::vector<torch::Tensor> fused_regulation_backward_v3(
    const torch::Tensor& grad_out,
    const std::vector<torch::Tensor>& planes,
    const std::vector<float>& w_smooth,
    const std::vector<float>& w_l1
) {
    int n = (int)planes.size();
    for (int i = 0; i < n; ++i) {
        if ((planes[i].size(3) & 3) != 0) {
            return fused_regulation_backward_v2(grad_out, planes, w_smooth, w_l1);
        }
    }
    int64_t total_floats = 0;
    for (int i = 0; i < n; ++i) {
        total_floats += ((planes[i].numel() + 3LL) & ~3LL);
    }
    auto packed = torch::empty({total_floats}, planes[0].options());

    RegV3Desc desc{};
    desc.num_planes = n;
    std::vector<torch::Tensor> grads;
    grads.reserve(n);
    int offset = 0;
    int64_t p_off = 0;
    for (int i = 0; i < n; ++i) {
        const auto& t = planes[i];
        int64_t numel = t.numel();
        auto g = packed.narrow(0, p_off, numel).view(t.sizes());
        p_off += ((numel + 3LL) & ~3LL);
        int C = (int)t.size(1), H = (int)t.size(2), W = (int)t.size(3);
        desc.ptrs[i] = t.data_ptr<float>();
        desc.grad_ptrs[i] = g.data_ptr<float>();
        desc.C[i] = C; desc.H[i] = H; desc.W4[i] = W >> 2;
        desc.s_sm[i] = (w_smooth[i] != 0.0f && H > 2) ? (2.0f * w_smooth[i] / (float)((size_t)C * (H - 2) * W)) : 0.0f;
        desc.s_l1[i] = (w_l1[i] != 0.0f) ? (w_l1[i] / (float)((size_t)C * H * W)) : 0.0f;
        desc.elem4_offsets[i] = offset;
        offset += C * H * (W >> 2);
        grads.push_back(std::move(g));
    }
    desc.elem4_offsets[n] = offset;
    desc.total_elem4 = offset;

    auto stream = at::cuda::getCurrentCUDAStream();
    int blocks = std::min((offset + 255) / 256, 108 * 4);
    fused_reg_bwd_v3_kernel<false><<<blocks, 256, 0, stream>>>(desc, grad_out.data_ptr<float>());
    return grads;
}

// --- 6b. 32x32 Shared-Memory Tiled HexPlane Prep & Finish v3 ---

struct HexPlaneTileDesc {
    const float* src[MAX_HP_SEGS];
    float* dst[MAX_HP_SEGS];
    int tile_offsets[MAX_HP_SEGS + 1]; // number of 32-element tiles along HW or R
    int dim_a[MAX_HP_SEGS];            // HW for spatial, R for time (multiple of 32)
    int dim_t[MAX_HP_SEGS];            // 0 for spatial, T for time
    int t0[MAX_HP_SEGS];
    int t1[MAX_HP_SEGS];
    float wt0[MAX_HP_SEGS];
    float wt1[MAX_HP_SEGS];
    int num_segs;
    int total_tiles;
};

__global__ void prepare_hexplane_tiled_v3_kernel(HexPlaneTileDesc desc) {
    __shared__ float smem[32][33];
    int tx = threadIdx.x & 31;
    int ty = threadIdx.x >> 5; // 0..7 (8 warps = 256 threads)

    for (int tile_id = blockIdx.x; tile_id < desc.total_tiles; tile_id += gridDim.x) {
        int lo = 0, hi = desc.num_segs - 1;
        while (lo < hi) {
            int mid = (lo + hi + 1) >> 1;
            if (desc.tile_offsets[mid] <= tile_id) lo = mid;
            else hi = mid - 1;
        }
        int seg = lo;
        int pos_base = (tile_id - desc.tile_offsets[seg]) << 5;
        int T = desc.dim_t[seg];
        const float* src = desc.src[seg];
        float* dst = desc.dst[seg];

        if (T == 0) {
            int HW = desc.dim_a[seg];
            #pragma unroll
            for (int r = 0; r < 32; r += 8) {
                int c = r + ty;
                smem[c][tx] = __ldg(&src[(size_t)c * HW + pos_base + tx]);
            }
        } else {
            int R = desc.dim_a[seg];
            int t0 = desc.t0[seg], t1 = desc.t1[seg];
            float wt0 = desc.wt0[seg], wt1 = desc.wt1[seg];
            size_t tr = (size_t)T * R;
            #pragma unroll
            for (int r = 0; r < 32; r += 8) {
                int c = r + ty;
                size_t base = (size_t)c * tr;
                smem[c][tx] = wt0 * __ldg(&src[base + (size_t)t0 * R + pos_base + tx])
                            + wt1 * __ldg(&src[base + (size_t)t1 * R + pos_base + tx]);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < 32; r += 8) {
            int p = r + ty;
            dst[(size_t)(pos_base + p) * C_DIM + tx] = smem[tx][p];
        }
        __syncthreads();
    }
}

template <bool ACCUM>
__global__ void finish_hexplane_bwd_tiled_v3_kernel(HexPlaneTileDesc desc) {
    __shared__ float smem[32][33];
    int tx = threadIdx.x & 31;
    int ty = threadIdx.x >> 5;

    for (int tile_id = blockIdx.x; tile_id < desc.total_tiles; tile_id += gridDim.x) {
        int lo = 0, hi = desc.num_segs - 1;
        while (lo < hi) {
            int mid = (lo + hi + 1) >> 1;
            if (desc.tile_offsets[mid] <= tile_id) lo = mid;
            else hi = mid - 1;
        }
        int seg = lo;
        int pos_base = (tile_id - desc.tile_offsets[seg]) << 5;
        int T = desc.dim_t[seg];
        const float* src = desc.src[seg];
        float* dst = desc.dst[seg];

        #pragma unroll
        for (int r = 0; r < 32; r += 8) {
            int p = r + ty;
            smem[p][tx] = __ldg(&src[(size_t)(pos_base + p) * C_DIM + tx]);
        }
        __syncthreads();

        if (T == 0) {
            int HW = desc.dim_a[seg];
            #pragma unroll
            for (int r = 0; r < 32; r += 8) {
                int c = r + ty;
                if constexpr (ACCUM) {
                    dst[(size_t)c * HW + pos_base + tx] += smem[tx][c];
                } else {
                    dst[(size_t)c * HW + pos_base + tx] = smem[tx][c];
                }
            }
        } else {
            int R = desc.dim_a[seg];
            int t0 = desc.t0[seg], t1 = desc.t1[seg];
            float wt0 = desc.wt0[seg], wt1 = desc.wt1[seg];
            size_t tr = (size_t)T * R;
            #pragma unroll
            for (int r = 0; r < 32; r += 8) {
                int c = r + ty;
                float v = smem[tx][c];
                size_t base = (size_t)c * tr;
                if (t0 == t1) {
                    if constexpr (ACCUM) dst[base + (size_t)t0 * R + pos_base + tx] += (wt0 + wt1) * v;
                    else                 dst[base + (size_t)t0 * R + pos_base + tx] = (wt0 + wt1) * v;
                } else {
                    if constexpr (ACCUM) {
                        dst[base + (size_t)t0 * R + pos_base + tx] += wt0 * v;
                        dst[base + (size_t)t1 * R + pos_base + tx] += wt1 * v;
                    } else {
                        dst[base + (size_t)t0 * R + pos_base + tx] = wt0 * v;
                        dst[base + (size_t)t1 * R + pos_base + tx] = wt1 * v;
                    }
                }
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ float bilinear_hwc32_ldg(
    const float* __restrict__ plane, int W,
    int x0, int x1, int y0, int y1,
    float wx0, float wx1, float wy0, float wy1, int c,
    float& v00, float& v01, float& v10, float& v11
) {
    v00 = __ldg(&plane[((size_t)y0 * W + x0) * C_DIM + c]);
    v01 = __ldg(&plane[((size_t)y0 * W + x1) * C_DIM + c]);
    v10 = __ldg(&plane[((size_t)y1 * W + x0) * C_DIM + c]);
    v11 = __ldg(&plane[((size_t)y1 * W + x1) * C_DIM + c]);
    return wy0 * (wx0 * v00 + wx1 * v01) + wy1 * (wx0 * v10 + wx1 * v11);
}

// Low-register 768-thread (24 warps/SM) __ldg HexPlane Backward v3
__global__ __launch_bounds__(768, 1) void hexplane_bwd_scale_v3_kernel(
    const float* __restrict__ grad_out,
    const float* __restrict__ pts,
    const float* __restrict__ aabb,
    const float* __restrict__ xy,
    const float* __restrict__ xz,
    const float* __restrict__ yz,
    const float* __restrict__ s_xt,
    const float* __restrict__ s_yt,
    const float* __restrict__ s_zt,
    float* __restrict__ grad_pts,
    float* __restrict__ d_xy,
    float* __restrict__ d_xz,
    float* __restrict__ d_yz,
    float* __restrict__ d_s_xt,
    float* __restrict__ d_s_yt,
    float* __restrict__ d_s_zt,
    int N, int out_stride, int out_offset,
    int Rx, int Ry, int Rz,
    bool accum_pts
) {
    extern __shared__ float smem[];
    float* sm_xt = smem;
    float* sm_yt = sm_xt + Rx * C_DIM;
    float* sm_zt = sm_yt + Ry * C_DIM;
    int sm_total = (Rx + Ry + Rz) * C_DIM;

    for (int k = threadIdx.x; k < sm_total; k += blockDim.x) {
        smem[k] = 0.0f;
    }
    __syncthreads();

    float a0x = aabb[0], a0y = aabb[1], a0z = aabb[2];
    float inv_dx = 2.0f / (aabb[3] - a0x);
    float inv_dy = 2.0f / (aabb[4] - a0y);
    float inv_dz = 2.0f / (aabb[5] - a0z);

    int c = threadIdx.x & 31;
    int warp_in_block = threadIdx.x >> 5;
    int warps_per_block = blockDim.x >> 5;
    int global_warp = blockIdx.x * warps_per_block + warp_in_block;
    int total_warps = gridDim.x * warps_per_block;

    for (int i = global_warp; i < N; i += total_warps) {
        float px = (__ldg(&pts[i * 3 + 0]) - a0x) * inv_dx - 1.0f;
        float py = (__ldg(&pts[i * 3 + 1]) - a0y) * inv_dy - 1.0f;
        float pz = (__ldg(&pts[i * 3 + 2]) - a0z) * inv_dz - 1.0f;

        int x0, x1, y0, y1, z0, z1;
        float wx0, wx1, wy0, wy1, wz0, wz1, gx, gy, gz;
        coord_1d(px, Rx, x0, x1, wx0, wx1, gx);
        coord_1d(py, Ry, y0, y1, wy0, wy1, gy);
        coord_1d(pz, Rz, z0, z1, wz0, wz1, gz);

        // Compute directional slopes immediately to free 9 registers!
        float f0, dx_xy, dy_xy;
        {
            float v00, v01, v10, v11;
            f0 = bilinear_hwc32_ldg(xy, Rx, x0, x1, y0, y1, wx0, wx1, wy0, wy1, c, v00, v01, v10, v11);
            dx_xy = wy0 * (v01 - v00) + wy1 * (v11 - v10);
            dy_xy = wx0 * (v10 - v00) + wx1 * (v11 - v01);
        }
        float f1, dx_xz, dz_xz;
        {
            float v00, v01, v10, v11;
            f1 = bilinear_hwc32_ldg(xz, Rx, x0, x1, z0, z1, wx0, wx1, wz0, wz1, c, v00, v01, v10, v11);
            dx_xz = wz0 * (v01 - v00) + wz1 * (v11 - v10);
            dz_xz = wx0 * (v10 - v00) + wx1 * (v11 - v01);
        }
        float f2, dxt;
        {
            float t0 = __ldg(&s_xt[x0 * C_DIM + c]);
            float t1 = __ldg(&s_xt[x1 * C_DIM + c]);
            f2 = wx0 * t0 + wx1 * t1;
            dxt = t1 - t0;
        }
        float f3, dy_yz, dz_yz;
        {
            float v00, v01, v10, v11;
            f3 = bilinear_hwc32_ldg(yz, Ry, y0, y1, z0, z1, wy0, wy1, wz0, wz1, c, v00, v01, v10, v11);
            dy_yz = wz0 * (v01 - v00) + wz1 * (v11 - v10);
            dz_yz = wy0 * (v10 - v00) + wy1 * (v11 - v01);
        }
        float f4, dyt;
        {
            float t0 = __ldg(&s_yt[y0 * C_DIM + c]);
            float t1 = __ldg(&s_yt[y1 * C_DIM + c]);
            f4 = wy0 * t0 + wy1 * t1;
            dyt = t1 - t0;
        }
        float f5, dzt;
        {
            float t0 = __ldg(&s_zt[z0 * C_DIM + c]);
            float t1 = __ldg(&s_zt[z1 * C_DIM + c]);
            f5 = wz0 * t0 + wz1 * t1;
            dzt = t1 - t0;
        }

        float go = __ldg(&grad_out[(size_t)i * out_stride + out_offset + c]);
        float p01 = f0 * f1;
        float p23 = f2 * f3;
        float p45 = f4 * f5;

        float d0 = go * (f1 * p23 * p45);
        float d1 = go * (f0 * p23 * p45);
        float d2 = go * (p01 * f3 * p45);
        float d3 = go * (p01 * f2 * p45);
        float d4 = go * (p01 * p23 * f5);
        float d5 = go * (p01 * p23 * f4);

        float dpx = warp_reduce_sum((d0 * dx_xy + d1 * dx_xz + d2 * dxt) * gx);
        float dpy = warp_reduce_sum((d0 * dy_xy + d3 * dy_yz + d4 * dyt) * gy);
        float dpz = warp_reduce_sum((d1 * dz_xz + d3 * dz_yz + d5 * dzt) * gz);
        if (c == 0) {
            if (accum_pts) {
                grad_pts[i * 3 + 0] += dpx * inv_dx;
                grad_pts[i * 3 + 1] += dpy * inv_dy;
                grad_pts[i * 3 + 2] += dpz * inv_dz;
            } else {
                grad_pts[i * 3 + 0] = dpx * inv_dx;
                grad_pts[i * 3 + 1] = dpy * inv_dy;
                grad_pts[i * 3 + 2] = dpz * inv_dz;
            }
        }

        atomicAdd(&sm_xt[x0 * C_DIM + c], wx0 * d2);
        atomicAdd(&sm_xt[x1 * C_DIM + c], wx1 * d2);
        atomicAdd(&sm_yt[y0 * C_DIM + c], wy0 * d4);
        atomicAdd(&sm_yt[y1 * C_DIM + c], wy1 * d4);
        atomicAdd(&sm_zt[z0 * C_DIM + c], wz0 * d5);
        atomicAdd(&sm_zt[z1 * C_DIM + c], wz1 * d5);

        atomicAdd(&d_xy[((size_t)y0 * Rx + x0) * C_DIM + c], (wy0 * wx0) * d0);
        atomicAdd(&d_xy[((size_t)y0 * Rx + x1) * C_DIM + c], (wy0 * wx1) * d0);
        atomicAdd(&d_xy[((size_t)y1 * Rx + x0) * C_DIM + c], (wy1 * wx0) * d0);
        atomicAdd(&d_xy[((size_t)y1 * Rx + x1) * C_DIM + c], (wy1 * wx1) * d0);

        atomicAdd(&d_xz[((size_t)z0 * Rx + x0) * C_DIM + c], (wz0 * wx0) * d1);
        atomicAdd(&d_xz[((size_t)z0 * Rx + x1) * C_DIM + c], (wz0 * wx1) * d1);
        atomicAdd(&d_xz[((size_t)z1 * Rx + x0) * C_DIM + c], (wz1 * wx0) * d1);
        atomicAdd(&d_xz[((size_t)z1 * Rx + x1) * C_DIM + c], (wz1 * wx1) * d1);

        atomicAdd(&d_yz[((size_t)z0 * Ry + y0) * C_DIM + c], (wz0 * wy0) * d3);
        atomicAdd(&d_yz[((size_t)z0 * Ry + y1) * C_DIM + c], (wz0 * wy1) * d3);
        atomicAdd(&d_yz[((size_t)z1 * Ry + y0) * C_DIM + c], (wz1 * wy0) * d3);
        atomicAdd(&d_yz[((size_t)z1 * Ry + y1) * C_DIM + c], (wz1 * wy1) * d3);
    }

    __syncthreads();
    for (int k = threadIdx.x; k < Rx * C_DIM; k += blockDim.x) {
        float v = sm_xt[k];
        if (v != 0.0f) atomicAdd(&d_s_xt[k], v);
    }
    for (int k = threadIdx.x; k < Ry * C_DIM; k += blockDim.x) {
        float v = sm_yt[k];
        if (v != 0.0f) atomicAdd(&d_s_yt[k], v);
    }
    for (int k = threadIdx.x; k < Rz * C_DIM; k += blockDim.x) {
        float v = sm_zt[k];
        if (v != 0.0f) atomicAdd(&d_s_zt[k], v);
    }
}


// ============================================================================
// Part 7: Generalized C=16 Multi-Scale (3-scale HyperNeRF) HexPlane Kernels
// ============================================================================

constexpr int C_DIM_16 = 16;

__device__ __forceinline__ float halfwarp_reduce_sum(float val) {
    unsigned mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(mask, val, offset, 16);
    }
    return val;
}

__global__ void prepare_hexplane_tiled_c16_kernel(HexPlaneTileDesc desc) {
    __shared__ float smem[16][33];
    int tx = threadIdx.x & 31;
    int ty = threadIdx.x >> 5; // 0..7
    int sc = threadIdx.x & 15;
    int sp0 = threadIdx.x >> 4; // 0..15

    for (int tile_id = blockIdx.x; tile_id < desc.total_tiles; tile_id += gridDim.x) {
        int lo = 0, hi = desc.num_segs - 1;
        while (lo < hi) {
            int mid = (lo + hi + 1) >> 1;
            if (desc.tile_offsets[mid] <= tile_id) lo = mid;
            else hi = mid - 1;
        }
        int seg = lo;
        int pos_base = (tile_id - desc.tile_offsets[seg]) << 5;
        int T = desc.dim_t[seg];
        const float* src = desc.src[seg];
        float* dst = desc.dst[seg];

        if (T == 0) {
            int HW = desc.dim_a[seg];
            #pragma unroll
            for (int r = 0; r < 16; r += 8) {
                int c = r + ty;
                smem[c][tx] = __ldg(&src[(size_t)c * HW + pos_base + tx]);
            }
        } else {
            int R = desc.dim_a[seg];
            int t0 = desc.t0[seg], t1 = desc.t1[seg];
            float wt0 = desc.wt0[seg], wt1 = desc.wt1[seg];
            size_t tr = (size_t)T * R;
            #pragma unroll
            for (int r = 0; r < 16; r += 8) {
                int c = r + ty;
                size_t base = (size_t)c * tr;
                smem[c][tx] = wt0 * __ldg(&src[base + (size_t)t0 * R + pos_base + tx])
                            + wt1 * __ldg(&src[base + (size_t)t1 * R + pos_base + tx]);
            }
        }
        __syncthreads();
        dst[(size_t)(pos_base + sp0) * C_DIM_16 + sc]      = smem[sc][sp0];
        dst[(size_t)(pos_base + sp0 + 16) * C_DIM_16 + sc] = smem[sc][sp0 + 16];
        __syncthreads();
    }
}

template <bool ACCUM>
__global__ void finish_hexplane_bwd_tiled_c16_kernel(HexPlaneTileDesc desc) {
    __shared__ float smem[16][33];
    int tx = threadIdx.x & 31;
    int ty = threadIdx.x >> 5;
    int sc = threadIdx.x & 15;
    int sp0 = threadIdx.x >> 4;

    for (int tile_id = blockIdx.x; tile_id < desc.total_tiles; tile_id += gridDim.x) {
        int lo = 0, hi = desc.num_segs - 1;
        while (lo < hi) {
            int mid = (lo + hi + 1) >> 1;
            if (desc.tile_offsets[mid] <= tile_id) lo = mid;
            else hi = mid - 1;
        }
        int seg = lo;
        int pos_base = (tile_id - desc.tile_offsets[seg]) << 5;
        int T = desc.dim_t[seg];
        const float* src = desc.src[seg];
        float* dst = desc.dst[seg];

        smem[sc][sp0]      = __ldg(&src[(size_t)(pos_base + sp0) * C_DIM_16 + sc]);
        smem[sc][sp0 + 16] = __ldg(&src[(size_t)(pos_base + sp0 + 16) * C_DIM_16 + sc]);
        __syncthreads();

        if (T == 0) {
            int HW = desc.dim_a[seg];
            #pragma unroll
            for (int r = 0; r < 16; r += 8) {
                int c = r + ty;
                if constexpr (ACCUM) {
                    dst[(size_t)c * HW + pos_base + tx] += smem[c][tx];
                } else {
                    dst[(size_t)c * HW + pos_base + tx] = smem[c][tx];
                }
            }
        } else {
            int R = desc.dim_a[seg];
            int t0 = desc.t0[seg], t1 = desc.t1[seg];
            float wt0 = desc.wt0[seg], wt1 = desc.wt1[seg];
            size_t tr = (size_t)T * R;
            #pragma unroll
            for (int r = 0; r < 16; r += 8) {
                int c = r + ty;
                float v = smem[c][tx];
                size_t base = (size_t)c * tr;
                if (t0 == t1) {
                    if constexpr (ACCUM) dst[base + (size_t)t0 * R + pos_base + tx] += (wt0 + wt1) * v;
                    else                 dst[base + (size_t)t0 * R + pos_base + tx] = (wt0 + wt1) * v;
                } else {
                    if constexpr (ACCUM) {
                        dst[base + (size_t)t0 * R + pos_base + tx] += wt0 * v;
                        dst[base + (size_t)t1 * R + pos_base + tx] += wt1 * v;
                    } else {
                        dst[base + (size_t)t0 * R + pos_base + tx] = wt0 * v;
                        dst[base + (size_t)t1 * R + pos_base + tx] = wt1 * v;
                    }
                }
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ float bilinear_hwc16_ldg(
    const float* __restrict__ plane, int W,
    int x0, int x1, int y0, int y1,
    float wx0, float wx1, float wy0, float wy1, int c,
    float& v00, float& v01, float& v10, float& v11
) {
    v00 = __ldg(&plane[((size_t)y0 * W + x0) * C_DIM_16 + c]);
    v01 = __ldg(&plane[((size_t)y0 * W + x1) * C_DIM_16 + c]);
    v10 = __ldg(&plane[((size_t)y1 * W + x0) * C_DIM_16 + c]);
    v11 = __ldg(&plane[((size_t)y1 * W + x1) * C_DIM_16 + c]);
    return wy0 * (wx0 * v00 + wx1 * v01) + wy1 * (wx0 * v10 + wx1 * v11);
}

__global__ void hexplane_fwd_3scales_c16_kernel(
    const float* __restrict__ pts,
    const float* __restrict__ aabb,
    const float* __restrict__ xy0, const float* __restrict__ xz0, const float* __restrict__ yz0,
    const float* __restrict__ sxt0, const float* __restrict__ syt0, const float* __restrict__ szt0,
    int Rx0, int Ry0, int Rz0,
    const float* __restrict__ xy1, const float* __restrict__ xz1, const float* __restrict__ yz1,
    const float* __restrict__ sxt1, const float* __restrict__ syt1, const float* __restrict__ szt1,
    int Rx1, int Ry1, int Rz1,
    const float* __restrict__ xy2, const float* __restrict__ xz2, const float* __restrict__ yz2,
    const float* __restrict__ sxt2, const float* __restrict__ syt2, const float* __restrict__ szt2,
    int Rx2, int Ry2, int Rz2,
    float* __restrict__ out, // [N, 48]
    int N
) {
    int pt_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 4;
    int c = threadIdx.x & 15;
    if (pt_id >= N) return;

    float a0x = aabb[0], a0y = aabb[1], a0z = aabb[2];
    float inv_dx = 2.0f / (aabb[3] - a0x);
    float inv_dy = 2.0f / (aabb[4] - a0y);
    float inv_dz = 2.0f / (aabb[5] - a0z);

    float px = (__ldg(&pts[pt_id * 3 + 0]) - a0x) * inv_dx - 1.0f;
    float py = (__ldg(&pts[pt_id * 3 + 1]) - a0y) * inv_dy - 1.0f;
    float pz = (__ldg(&pts[pt_id * 3 + 2]) - a0z) * inv_dz - 1.0f;

    auto eval_scale = [&](
        const float* xy, const float* xz, const float* yz,
        const float* sxt, const float* syt, const float* szt,
        int Rx, int Ry, int Rz, int col_off
    ) {
        int x0, x1, y0, y1, z0, z1;
        float wx0, wx1, wy0, wy1, wz0, wz1, gx, gy, gz;
        coord_1d(px, Rx, x0, x1, wx0, wx1, gx);
        coord_1d(py, Ry, y0, y1, wy0, wy1, gy);
        coord_1d(pz, Rz, z0, z1, wz0, wz1, gz);
        float v00, v01, v10, v11;
        float f0 = bilinear_hwc16_ldg(xy, Rx, x0, x1, y0, y1, wx0, wx1, wy0, wy1, c, v00, v01, v10, v11);
        float f1 = bilinear_hwc16_ldg(xz, Rx, x0, x1, z0, z1, wx0, wx1, wz0, wz1, c, v00, v01, v10, v11);
        float f2 = wx0 * __ldg(&sxt[x0 * C_DIM_16 + c]) + wx1 * __ldg(&sxt[x1 * C_DIM_16 + c]);
        float f3 = bilinear_hwc16_ldg(yz, Ry, y0, y1, z0, z1, wy0, wy1, wz0, wz1, c, v00, v01, v10, v11);
        float f4 = wy0 * __ldg(&syt[y0 * C_DIM_16 + c]) + wy1 * __ldg(&syt[y1 * C_DIM_16 + c]);
        float f5 = wz0 * __ldg(&szt[z0 * C_DIM_16 + c]) + wz1 * __ldg(&szt[z1 * C_DIM_16 + c]);
        out[(size_t)pt_id * 48 + col_off + c] = ((((f0 * f1) * f2) * f3) * f4) * f5;
    };

    eval_scale(xy0, xz0, yz0, sxt0, syt0, szt0, Rx0, Ry0, Rz0, 0);
    eval_scale(xy1, xz1, yz1, sxt1, syt1, szt1, Rx1, Ry1, Rz1, 16);
    eval_scale(xy2, xz2, yz2, sxt2, syt2, szt2, Rx2, Ry2, Rz2, 32);
}

__global__ void hexplane_fwd_scale_c16_kernel(
    const float* __restrict__ pts,
    const float* __restrict__ aabb,
    const float* __restrict__ xy, const float* __restrict__ xz, const float* __restrict__ yz,
    const float* __restrict__ sxt, const float* __restrict__ syt, const float* __restrict__ szt,
    float* __restrict__ out,
    int N, int out_stride, int out_offset,
    int Rx, int Ry, int Rz
) {
    int pt_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 4;
    int c = threadIdx.x & 15;
    if (pt_id >= N) return;

    float a0x = aabb[0], a0y = aabb[1], a0z = aabb[2];
    float inv_dx = 2.0f / (aabb[3] - a0x);
    float inv_dy = 2.0f / (aabb[4] - a0y);
    float inv_dz = 2.0f / (aabb[5] - a0z);

    float px = (__ldg(&pts[pt_id * 3 + 0]) - a0x) * inv_dx - 1.0f;
    float py = (__ldg(&pts[pt_id * 3 + 1]) - a0y) * inv_dy - 1.0f;
    float pz = (__ldg(&pts[pt_id * 3 + 2]) - a0z) * inv_dz - 1.0f;

    int x0, x1, y0, y1, z0, z1;
    float wx0, wx1, wy0, wy1, wz0, wz1, gx, gy, gz;
    coord_1d(px, Rx, x0, x1, wx0, wx1, gx);
    coord_1d(py, Ry, y0, y1, wy0, wy1, gy);
    coord_1d(pz, Rz, z0, z1, wz0, wz1, gz);
    float v00, v01, v10, v11;
    float f0 = bilinear_hwc16_ldg(xy, Rx, x0, x1, y0, y1, wx0, wx1, wy0, wy1, c, v00, v01, v10, v11);
    float f1 = bilinear_hwc16_ldg(xz, Rx, x0, x1, z0, z1, wx0, wx1, wz0, wz1, c, v00, v01, v10, v11);
    float f2 = wx0 * __ldg(&sxt[x0 * C_DIM_16 + c]) + wx1 * __ldg(&sxt[x1 * C_DIM_16 + c]);
    float f3 = bilinear_hwc16_ldg(yz, Ry, y0, y1, z0, z1, wy0, wy1, wz0, wz1, c, v00, v01, v10, v11);
    float f4 = wy0 * __ldg(&syt[y0 * C_DIM_16 + c]) + wy1 * __ldg(&syt[y1 * C_DIM_16 + c]);
    float f5 = wz0 * __ldg(&szt[z0 * C_DIM_16 + c]) + wz1 * __ldg(&szt[z1 * C_DIM_16 + c]);
    out[(size_t)pt_id * out_stride + out_offset + c] = ((((f0 * f1) * f2) * f3) * f4) * f5;
}

__global__ __launch_bounds__(512, 2) void hexplane_bwd_scale_c16_kernel(
    const float* __restrict__ grad_out,
    const float* __restrict__ pts,
    const float* __restrict__ aabb,
    const float* __restrict__ xy,
    const float* __restrict__ xz,
    const float* __restrict__ yz,
    const float* __restrict__ s_xt,
    const float* __restrict__ s_yt,
    const float* __restrict__ s_zt,
    float* __restrict__ grad_pts,
    float* __restrict__ d_xy,
    float* __restrict__ d_xz,
    float* __restrict__ d_yz,
    float* __restrict__ d_s_xt,
    float* __restrict__ d_s_yt,
    float* __restrict__ d_s_zt,
    int N, int out_stride, int out_offset,
    int Rx, int Ry, int Rz,
    bool accum_pts
) {
    extern __shared__ float smem[];
    float* sm_xt = smem;
    float* sm_yt = sm_xt + Rx * C_DIM_16;
    float* sm_zt = sm_yt + Ry * C_DIM_16;
    int sm_total = (Rx + Ry + Rz) * C_DIM_16;

    for (int k = threadIdx.x; k < sm_total; k += blockDim.x) {
        smem[k] = 0.0f;
    }
    __syncthreads();

    float a0x = aabb[0], a0y = aabb[1], a0z = aabb[2];
    float inv_dx = 2.0f / (aabb[3] - a0x);
    float inv_dy = 2.0f / (aabb[4] - a0y);
    float inv_dz = 2.0f / (aabb[5] - a0z);

    int c = threadIdx.x & 15;
    int hw_in_block = threadIdx.x >> 4;
    int hws_per_block = blockDim.x >> 4;
    int global_hw = blockIdx.x * hws_per_block + hw_in_block;
    int total_hws = gridDim.x * hws_per_block;

    for (int i = global_hw; i < N; i += total_hws) {
        float px = (__ldg(&pts[i * 3 + 0]) - a0x) * inv_dx - 1.0f;
        float py = (__ldg(&pts[i * 3 + 1]) - a0y) * inv_dy - 1.0f;
        float pz = (__ldg(&pts[i * 3 + 2]) - a0z) * inv_dz - 1.0f;

        int x0, x1, y0, y1, z0, z1;
        float wx0, wx1, wy0, wy1, wz0, wz1, gx, gy, gz;
        coord_1d(px, Rx, x0, x1, wx0, wx1, gx);
        coord_1d(py, Ry, y0, y1, wy0, wy1, gy);
        coord_1d(pz, Rz, z0, z1, wz0, wz1, gz);

        float f0, dx_xy, dy_xy;
        {
            float v00, v01, v10, v11;
            f0 = bilinear_hwc16_ldg(xy, Rx, x0, x1, y0, y1, wx0, wx1, wy0, wy1, c, v00, v01, v10, v11);
            dx_xy = wy0 * (v01 - v00) + wy1 * (v11 - v10);
            dy_xy = wx0 * (v10 - v00) + wx1 * (v11 - v01);
        }
        float f1, dx_xz, dz_xz;
        {
            float v00, v01, v10, v11;
            f1 = bilinear_hwc16_ldg(xz, Rx, x0, x1, z0, z1, wx0, wx1, wz0, wz1, c, v00, v01, v10, v11);
            dx_xz = wz0 * (v01 - v00) + wz1 * (v11 - v10);
            dz_xz = wx0 * (v10 - v00) + wx1 * (v11 - v01);
        }
        float f2, dxt;
        {
            float t0 = __ldg(&s_xt[x0 * C_DIM_16 + c]);
            float t1 = __ldg(&s_xt[x1 * C_DIM_16 + c]);
            f2 = wx0 * t0 + wx1 * t1;
            dxt = t1 - t0;
        }
        float f3, dy_yz, dz_yz;
        {
            float v00, v01, v10, v11;
            f3 = bilinear_hwc16_ldg(yz, Ry, y0, y1, z0, z1, wy0, wy1, wz0, wz1, c, v00, v01, v10, v11);
            dy_yz = wz0 * (v01 - v00) + wz1 * (v11 - v10);
            dz_yz = wy0 * (v10 - v00) + wy1 * (v11 - v01);
        }
        float f4, dyt;
        {
            float t0 = __ldg(&s_yt[y0 * C_DIM_16 + c]);
            float t1 = __ldg(&s_yt[y1 * C_DIM_16 + c]);
            f4 = wy0 * t0 + wy1 * t1;
            dyt = t1 - t0;
        }
        float f5, dzt;
        {
            float t0 = __ldg(&s_zt[z0 * C_DIM_16 + c]);
            float t1 = __ldg(&s_zt[z1 * C_DIM_16 + c]);
            f5 = wz0 * t0 + wz1 * t1;
            dzt = t1 - t0;
        }

        float go = __ldg(&grad_out[(size_t)i * out_stride + out_offset + c]);
        float p01 = f0 * f1;
        float p23 = f2 * f3;
        float p45 = f4 * f5;

        float d0 = go * (f1 * p23 * p45);
        float d1 = go * (f0 * p23 * p45);
        float d2 = go * (p01 * f3 * p45);
        float d3 = go * (p01 * f2 * p45);
        float d4 = go * (p01 * p23 * f5);
        float d5 = go * (p01 * p23 * f4);

        float dpx = halfwarp_reduce_sum((d0 * dx_xy + d1 * dx_xz + d2 * dxt) * gx);
        float dpy = halfwarp_reduce_sum((d0 * dy_xy + d3 * dy_yz + d4 * dyt) * gy);
        float dpz = halfwarp_reduce_sum((d1 * dz_xz + d3 * dz_yz + d5 * dzt) * gz);
        if (c == 0) {
            if (accum_pts) {
                grad_pts[i * 3 + 0] += dpx * inv_dx;
                grad_pts[i * 3 + 1] += dpy * inv_dy;
                grad_pts[i * 3 + 2] += dpz * inv_dz;
            } else {
                grad_pts[i * 3 + 0] = dpx * inv_dx;
                grad_pts[i * 3 + 1] = dpy * inv_dy;
                grad_pts[i * 3 + 2] = dpz * inv_dz;
            }
        }

        atomicAdd(&sm_xt[x0 * C_DIM_16 + c], wx0 * d2);
        atomicAdd(&sm_xt[x1 * C_DIM_16 + c], wx1 * d2);
        atomicAdd(&sm_yt[y0 * C_DIM_16 + c], wy0 * d4);
        atomicAdd(&sm_yt[y1 * C_DIM_16 + c], wy1 * d4);
        atomicAdd(&sm_zt[z0 * C_DIM_16 + c], wz0 * d5);
        atomicAdd(&sm_zt[z1 * C_DIM_16 + c], wz1 * d5);

        atomicAdd(&d_xy[((size_t)y0 * Rx + x0) * C_DIM_16 + c], (wy0 * wx0) * d0);
        atomicAdd(&d_xy[((size_t)y0 * Rx + x1) * C_DIM_16 + c], (wy0 * wx1) * d0);
        atomicAdd(&d_xy[((size_t)y1 * Rx + x0) * C_DIM_16 + c], (wy1 * wx0) * d0);
        atomicAdd(&d_xy[((size_t)y1 * Rx + x1) * C_DIM_16 + c], (wy1 * wx1) * d0);

        atomicAdd(&d_xz[((size_t)z0 * Rx + x0) * C_DIM_16 + c], (wz0 * wx0) * d1);
        atomicAdd(&d_xz[((size_t)z0 * Rx + x1) * C_DIM_16 + c], (wz0 * wx1) * d1);
        atomicAdd(&d_xz[((size_t)z1 * Rx + x0) * C_DIM_16 + c], (wz1 * wx0) * d1);
        atomicAdd(&d_xz[((size_t)z1 * Rx + x1) * C_DIM_16 + c], (wz1 * wx1) * d1);

        atomicAdd(&d_yz[((size_t)z0 * Ry + y0) * C_DIM_16 + c], (wz0 * wy0) * d3);
        atomicAdd(&d_yz[((size_t)z0 * Ry + y1) * C_DIM_16 + c], (wz0 * wy1) * d3);
        atomicAdd(&d_yz[((size_t)z1 * Ry + y0) * C_DIM_16 + c], (wz1 * wy0) * d3);
        atomicAdd(&d_yz[((size_t)z1 * Ry + y1) * C_DIM_16 + c], (wz1 * wy1) * d3);
    }

    __syncthreads();
    for (int k = threadIdx.x; k < Rx * C_DIM_16; k += blockDim.x) {
        float v = sm_xt[k];
        if (v != 0.0f) atomicAdd(&d_s_xt[k], v);
    }
    for (int k = threadIdx.x; k < Ry * C_DIM_16; k += blockDim.x) {
        float v = sm_yt[k];
        if (v != 0.0f) atomicAdd(&d_s_yt[k], v);
    }
    for (int k = threadIdx.x; k < Rz * C_DIM_16; k += blockDim.x) {
        float v = sm_zt[k];
        if (v != 0.0f) atomicAdd(&d_s_zt[k], v);
    }
}

std::vector<torch::Tensor> fused_hexplane_forward_v3_c16(
    const torch::Tensor& pts,
    const torch::Tensor& aabb,
    double t_scalar,
    const std::vector<torch::Tensor>& grids_flat
) {
    int num_scales = (int)grids_flat.size() / 6;
    int N = (int)pts.size(0);
    int out_dim = num_scales * C_DIM_16;
    auto opts = pts.options();
    auto stream = at::cuda::getCurrentCUDAStream();

    int Rx[MAX_HP_SCALES], Ry[MAX_HP_SCALES], Rz[MAX_HP_SCALES], T[MAX_HP_SCALES];
    int64_t off_xy[MAX_HP_SCALES], off_xz[MAX_HP_SCALES], off_yz[MAX_HP_SCALES];
    int64_t off_sxt[MAX_HP_SCALES], off_syt[MAX_HP_SCALES], off_szt[MAX_HP_SCALES];
    int64_t total_buf = 0;

    for (int s = 0; s < num_scales; ++s) {
        Ry[s] = (int)grids_flat[s * 6 + 0].size(2);
        Rx[s] = (int)grids_flat[s * 6 + 0].size(3);
        Rz[s] = (int)grids_flat[s * 6 + 1].size(2);
        T[s]  = (int)grids_flat[s * 6 + 2].size(2);
        off_xy[s] = total_buf; total_buf += (int64_t)Ry[s] * Rx[s] * C_DIM_16;
        off_xz[s] = total_buf; total_buf += (int64_t)Rz[s] * Rx[s] * C_DIM_16;
        off_yz[s] = total_buf; total_buf += (int64_t)Rz[s] * Ry[s] * C_DIM_16;
        off_sxt[s] = total_buf; total_buf += (int64_t)Rx[s] * C_DIM_16;
        off_syt[s] = total_buf; total_buf += (int64_t)Ry[s] * C_DIM_16;
        off_szt[s] = total_buf; total_buf += (int64_t)Rz[s] * C_DIM_16;
    }

    auto saved_buf = torch::empty({total_buf}, opts);
    auto out = torch::empty({N, out_dim}, opts);
    float* sb = saved_buf.data_ptr<float>();

    HexPlaneTileDesc tdesc{};
    int seg = 0, tile_off = 0;
    for (int s = 0; s < num_scales; ++s) {
        int t0, t1; float wt0, wt1;
        compute_time_weights((float)t_scalar, T[s], t0, t1, wt0, wt1);
        int hw_list[3] = {Ry[s] * Rx[s], Rz[s] * Rx[s], Rz[s] * Ry[s]};
        int g_idx[3] = {0, 1, 3};
        int64_t d_off[3] = {off_xy[s], off_xz[s], off_yz[s]};
        for (int k = 0; k < 3; ++k) {
            tdesc.src[seg] = grids_flat[s * 6 + g_idx[k]].data_ptr<float>();
            tdesc.dst[seg] = sb + d_off[k];
            tdesc.tile_offsets[seg] = tile_off;
            tdesc.dim_a[seg] = hw_list[k];
            tdesc.dim_t[seg] = 0;
            tile_off += (hw_list[k] >> 5);
            ++seg;
        }
        int r_list[3] = {Rx[s], Ry[s], Rz[s]};
        int gt_idx[3] = {2, 4, 5};
        int64_t dt_off[3] = {off_sxt[s], off_syt[s], off_szt[s]};
        for (int k = 0; k < 3; ++k) {
            tdesc.src[seg] = grids_flat[s * 6 + gt_idx[k]].data_ptr<float>();
            tdesc.dst[seg] = sb + dt_off[k];
            tdesc.tile_offsets[seg] = tile_off;
            tdesc.dim_a[seg] = r_list[k];
            tdesc.dim_t[seg] = T[s];
            tdesc.t0[seg] = t0; tdesc.t1[seg] = t1;
            tdesc.wt0[seg] = wt0; tdesc.wt1[seg] = wt1;
            tile_off += (r_list[k] >> 5);
            ++seg;
        }
    }
    tdesc.tile_offsets[seg] = tile_off;
    tdesc.num_segs = seg;
    tdesc.total_tiles = tile_off;

    int prep_blocks = std::min(tile_off, 108 * 8);
    prepare_hexplane_tiled_c16_kernel<<<prep_blocks, 256, 0, stream>>>(tdesc);

    int pts_per_block = 16; // 256 threads / 16
    int blocks_fwd = (N + pts_per_block - 1) / pts_per_block;
    if (num_scales == 3) {
        hexplane_fwd_3scales_c16_kernel<<<blocks_fwd, 256, 0, stream>>>(
            pts.data_ptr<float>(), aabb.data_ptr<float>(),
            sb + off_xy[0], sb + off_xz[0], sb + off_yz[0],
            sb + off_sxt[0], sb + off_syt[0], sb + off_szt[0],
            Rx[0], Ry[0], Rz[0],
            sb + off_xy[1], sb + off_xz[1], sb + off_yz[1],
            sb + off_sxt[1], sb + off_syt[1], sb + off_szt[1],
            Rx[1], Ry[1], Rz[1],
            sb + off_xy[2], sb + off_xz[2], sb + off_yz[2],
            sb + off_sxt[2], sb + off_syt[2], sb + off_szt[2],
            Rx[2], Ry[2], Rz[2],
            out.data_ptr<float>(), N
        );
    } else {
        for (int s = 0; s < num_scales; ++s) {
            hexplane_fwd_scale_c16_kernel<<<blocks_fwd, 256, 0, stream>>>(
                pts.data_ptr<float>(), aabb.data_ptr<float>(),
                sb + off_xy[s], sb + off_xz[s], sb + off_yz[s],
                sb + off_sxt[s], sb + off_syt[s], sb + off_szt[s],
                out.data_ptr<float>(), N, out_dim, s * C_DIM_16, Rx[s], Ry[s], Rz[s]
            );
        }
    }
    return {out, saved_buf};
}

std::vector<torch::Tensor> fused_hexplane_backward_v3_c16_impl(
    const torch::Tensor& grad_out,
    const torch::Tensor& pts,
    const torch::Tensor& aabb,
    double t_scalar,
    const std::vector<int64_t>& dims_flat,
    const torch::Tensor& saved_buf
) {
    static bool smem_cfg_c16 = false;
    if (!smem_cfg_c16) {
        cudaFuncSetAttribute(hexplane_bwd_scale_c16_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
        smem_cfg_c16 = true;
    }
    int num_scales = (int)dims_flat.size() / 4;
    int N = (int)pts.size(0);
    int out_dim = num_scales * C_DIM_16;
    auto opts = pts.options();
    auto stream = at::cuda::getCurrentCUDAStream();

    auto grad_pts = torch::empty_like(pts);
    auto go_contig = grad_out.is_contiguous() ? grad_out : grad_out.contiguous();

    static torch::Tensor d_saved_ws_c16;
    int64_t sb_numel = saved_buf.numel();
    if (!d_saved_ws_c16.defined() || d_saved_ws_c16.numel() < sb_numel || d_saved_ws_c16.device() != pts.device()) {
        d_saved_ws_c16 = torch::empty({sb_numel}, opts);
    }
    cudaMemsetAsync(d_saved_ws_c16.data_ptr<float>(), 0, (size_t)sb_numel * sizeof(float), stream);

    const float* sb = saved_buf.data_ptr<float>();
    float* dsb = d_saved_ws_c16.data_ptr<float>();

    int64_t total_g_floats = 0;
    for (int s = 0; s < num_scales; ++s) {
        int Rx = (int)dims_flat[s * 4 + 0];
        int Ry = (int)dims_flat[s * 4 + 1];
        int Rz = (int)dims_flat[s * 4 + 2];
        int T  = (int)dims_flat[s * 4 + 3];
        total_g_floats += (int64_t)C_DIM_16 * (Ry * Rx + Rz * Rx + Rz * Ry + T * (Rx + Ry + Rz));
    }
    auto g_packed = torch::empty({total_g_floats}, opts);
    cudaMemsetAsync(g_packed.data_ptr<float>(), 0, (size_t)total_g_floats * sizeof(float), stream);

    std::vector<torch::Tensor> results;
    results.reserve(1 + num_scales * 6);
    results.push_back(grad_pts);

    HexPlaneTileDesc fdesc{};
    int seg = 0, tile_off = 0;
    int64_t buf_off = 0, g_off = 0;

    for (int s = 0; s < num_scales; ++s) {
        int Rx = (int)dims_flat[s * 4 + 0];
        int Ry = (int)dims_flat[s * 4 + 1];
        int Rz = (int)dims_flat[s * 4 + 2];
        int T  = (int)dims_flat[s * 4 + 3];

        int64_t off_xy = buf_off; buf_off += (int64_t)Ry * Rx * C_DIM_16;
        int64_t off_xz = buf_off; buf_off += (int64_t)Rz * Rx * C_DIM_16;
        int64_t off_yz = buf_off; buf_off += (int64_t)Rz * Ry * C_DIM_16;
        int64_t off_sxt = buf_off; buf_off += (int64_t)Rx * C_DIM_16;
        int64_t off_syt = buf_off; buf_off += (int64_t)Ry * C_DIM_16;
        int64_t off_szt = buf_off; buf_off += (int64_t)Rz * C_DIM_16;

        size_t smem_bytes = (size_t)(Rx + Ry + Rz) * C_DIM_16 * sizeof(float);
        hexplane_bwd_scale_c16_kernel<<<216, 512, smem_bytes, stream>>>(
            go_contig.data_ptr<float>(), pts.data_ptr<float>(), aabb.data_ptr<float>(),
            sb + off_xy, sb + off_xz, sb + off_yz,
            sb + off_sxt, sb + off_syt, sb + off_szt,
            grad_pts.data_ptr<float>(),
            dsb + off_xy, dsb + off_xz, dsb + off_yz,
            dsb + off_sxt, dsb + off_syt, dsb + off_szt,
            N, out_dim, s * C_DIM_16, Rx, Ry, Rz, (s > 0)
        );

        auto slice_g = [&](int64_t d2, int64_t d3) {
            int64_t sz = (int64_t)C_DIM_16 * d2 * d3;
            auto t = g_packed.narrow(0, g_off, sz).view({1, C_DIM_16, d2, d3});
            g_off += sz;
            return t;
        };
        auto g_xy = slice_g(Ry, Rx);
        auto g_xz = slice_g(Rz, Rx);
        auto g_xt = slice_g(T, Rx);
        auto g_yz = slice_g(Rz, Ry);
        auto g_yt = slice_g(T, Ry);
        auto g_zt = slice_g(T, Rz);

        int t0, t1; float wt0, wt1;
        compute_time_weights((float)t_scalar, T, t0, t1, wt0, wt1);

        const float* sp_src[3] = {dsb + off_xy, dsb + off_xz, dsb + off_yz};
        float* sp_dst[3] = {g_xy.data_ptr<float>(), g_xz.data_ptr<float>(), g_yz.data_ptr<float>()};
        int hw_list[3] = {Ry * Rx, Rz * Rx, Rz * Ry};
        for (int k = 0; k < 3; ++k) {
            fdesc.src[seg] = sp_src[k];
            fdesc.dst[seg] = sp_dst[k];
            fdesc.tile_offsets[seg] = tile_off;
            fdesc.dim_a[seg] = hw_list[k];
            fdesc.dim_t[seg] = 0;
            tile_off += (hw_list[k] >> 5);
            ++seg;
        }
        const float* tp_src[3] = {dsb + off_sxt, dsb + off_syt, dsb + off_szt};
        float* tp_dst[3] = {g_xt.data_ptr<float>(), g_yt.data_ptr<float>(), g_zt.data_ptr<float>()};
        int r_list[3] = {Rx, Ry, Rz};
        for (int k = 0; k < 3; ++k) {
            fdesc.src[seg] = tp_src[k];
            fdesc.dst[seg] = tp_dst[k];
            fdesc.tile_offsets[seg] = tile_off;
            fdesc.dim_a[seg] = r_list[k];
            fdesc.dim_t[seg] = T;
            fdesc.t0[seg] = t0; fdesc.t1[seg] = t1;
            fdesc.wt0[seg] = wt0; fdesc.wt1[seg] = wt1;
            tile_off += (r_list[k] >> 5);
            ++seg;
        }
        results.push_back(std::move(g_xy));
        results.push_back(std::move(g_xz));
        results.push_back(std::move(g_xt));
        results.push_back(std::move(g_yz));
        results.push_back(std::move(g_yt));
        results.push_back(std::move(g_zt));
    }
    fdesc.tile_offsets[seg] = tile_off;
    fdesc.num_segs = seg;
    fdesc.total_tiles = tile_off;
    int fin_blocks = std::min(tile_off, 108 * 8);
    finish_hexplane_bwd_tiled_c16_kernel<false><<<fin_blocks, 256, 0, stream>>>(fdesc);
    return results;
}

std::vector<torch::Tensor> fused_hexplane_forward_v3(
    const torch::Tensor& pts,
    const torch::Tensor& aabb,
    double t_scalar,
    const std::vector<torch::Tensor>& grids_flat
) {
    if (!grids_flat.empty() && grids_flat[0].size(1) == C_DIM_16) {
        return fused_hexplane_forward_v3_c16(pts, aabb, t_scalar, grids_flat);
    }
    int num_scales = (int)grids_flat.size() / 6;
    for (int s = 0; s < num_scales; ++s) {
        int Ry = (int)grids_flat[s * 6 + 0].size(2);
        int Rx = (int)grids_flat[s * 6 + 0].size(3);
        int Rz = (int)grids_flat[s * 6 + 1].size(2);
        if ((Rx & 31) != 0 || (Ry & 31) != 0 || (Rz & 31) != 0) {
            return fused_hexplane_forward_v2(pts, aabb, t_scalar, grids_flat);
        }
    }

    int N = (int)pts.size(0);
    int out_dim = num_scales * C_DIM;
    auto opts = pts.options();
    auto stream = at::cuda::getCurrentCUDAStream();

    int Rx[MAX_HP_SCALES], Ry[MAX_HP_SCALES], Rz[MAX_HP_SCALES], T[MAX_HP_SCALES];
    int64_t off_xy[MAX_HP_SCALES], off_xz[MAX_HP_SCALES], off_yz[MAX_HP_SCALES];
    int64_t off_sxt[MAX_HP_SCALES], off_syt[MAX_HP_SCALES], off_szt[MAX_HP_SCALES];
    int64_t total_buf = 0;

    for (int s = 0; s < num_scales; ++s) {
        Ry[s] = (int)grids_flat[s * 6 + 0].size(2);
        Rx[s] = (int)grids_flat[s * 6 + 0].size(3);
        Rz[s] = (int)grids_flat[s * 6 + 1].size(2);
        T[s]  = (int)grids_flat[s * 6 + 2].size(2);
        off_xy[s] = total_buf; total_buf += (int64_t)Ry[s] * Rx[s] * C_DIM;
        off_xz[s] = total_buf; total_buf += (int64_t)Rz[s] * Rx[s] * C_DIM;
        off_yz[s] = total_buf; total_buf += (int64_t)Rz[s] * Ry[s] * C_DIM;
        off_sxt[s] = total_buf; total_buf += (int64_t)Rx[s] * C_DIM;
        off_syt[s] = total_buf; total_buf += (int64_t)Ry[s] * C_DIM;
        off_szt[s] = total_buf; total_buf += (int64_t)Rz[s] * C_DIM;
    }

    auto saved_buf = torch::empty({total_buf}, opts);
    auto out = torch::empty({N, out_dim}, opts);
    float* sb = saved_buf.data_ptr<float>();

    HexPlaneTileDesc tdesc{};
    int seg = 0, tile_off = 0;
    for (int s = 0; s < num_scales; ++s) {
        int t0, t1; float wt0, wt1;
        compute_time_weights((float)t_scalar, T[s], t0, t1, wt0, wt1);
        int hw_list[3] = {Ry[s] * Rx[s], Rz[s] * Rx[s], Rz[s] * Ry[s]};
        int g_idx[3] = {0, 1, 3};
        int64_t d_off[3] = {off_xy[s], off_xz[s], off_yz[s]};
        for (int k = 0; k < 3; ++k) {
            tdesc.src[seg] = grids_flat[s * 6 + g_idx[k]].data_ptr<float>();
            tdesc.dst[seg] = sb + d_off[k];
            tdesc.tile_offsets[seg] = tile_off;
            tdesc.dim_a[seg] = hw_list[k];
            tdesc.dim_t[seg] = 0;
            tile_off += (hw_list[k] >> 5);
            ++seg;
        }
        int r_list[3] = {Rx[s], Ry[s], Rz[s]};
        int gt_idx[3] = {2, 4, 5};
        int64_t dt_off[3] = {off_sxt[s], off_syt[s], off_szt[s]};
        for (int k = 0; k < 3; ++k) {
            tdesc.src[seg] = grids_flat[s * 6 + gt_idx[k]].data_ptr<float>();
            tdesc.dst[seg] = sb + dt_off[k];
            tdesc.tile_offsets[seg] = tile_off;
            tdesc.dim_a[seg] = r_list[k];
            tdesc.dim_t[seg] = T[s];
            tdesc.t0[seg] = t0; tdesc.t1[seg] = t1;
            tdesc.wt0[seg] = wt0; tdesc.wt1[seg] = wt1;
            tile_off += (r_list[k] >> 5);
            ++seg;
        }
    }
    tdesc.tile_offsets[seg] = tile_off;
    tdesc.num_segs = seg;
    tdesc.total_tiles = tile_off;

    int prep_blocks = std::min(tile_off, 108 * 8);
    prepare_hexplane_tiled_v3_kernel<<<prep_blocks, 256, 0, stream>>>(tdesc);

    int warps_per_block = 8;
    int blocks_fwd = (N + warps_per_block - 1) / warps_per_block;
    if (num_scales == 2) {
        hexplane_fwd_2scales_kernel<<<blocks_fwd, warps_per_block * 32, 0, stream>>>(
            pts.data_ptr<float>(), aabb.data_ptr<float>(),
            sb + off_xy[0], sb + off_xz[0], sb + off_yz[0],
            sb + off_sxt[0], sb + off_syt[0], sb + off_szt[0],
            Rx[0], Ry[0], Rz[0],
            sb + off_xy[1], sb + off_xz[1], sb + off_yz[1],
            sb + off_sxt[1], sb + off_syt[1], sb + off_szt[1],
            Rx[1], Ry[1], Rz[1],
            out.data_ptr<float>(), N
        );
    } else {
        for (int s = 0; s < num_scales; ++s) {
            hexplane_fwd_scale_kernel<<<blocks_fwd, warps_per_block * 32, 0, stream>>>(
                pts.data_ptr<float>(), aabb.data_ptr<float>(),
                sb + off_xy[s], sb + off_xz[s], sb + off_yz[s],
                sb + off_sxt[s], sb + off_syt[s], sb + off_szt[s],
                out.data_ptr<float>(), N, out_dim, s * C_DIM, Rx[s], Ry[s], Rz[s]
            );
        }
    }
    return {out, saved_buf};
}

std::vector<torch::Tensor> fused_hexplane_backward_v3_impl(
    const torch::Tensor& grad_out,
    const torch::Tensor& pts,
    const torch::Tensor& aabb,
    double t_scalar,
    const std::vector<int64_t>& dims_flat,
    const torch::Tensor& saved_buf,
    bool use_v4_768
) {
    static bool smem_v2_cfg_v3 = false;
    if (!smem_v2_cfg_v3) {
        cudaFuncSetAttribute(hexplane_bwd_scale_v2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304);
        cudaFuncSetAttribute(hexplane_bwd_scale_v3_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304);
        smem_v2_cfg_v3 = true;
    }

    int num_scales = (int)dims_flat.size() / 4;
    if (grad_out.size(1) == (int64_t)num_scales * C_DIM_16) {
        return fused_hexplane_backward_v3_c16_impl(grad_out, pts, aabb, t_scalar, dims_flat, saved_buf);
    }
    for (int s = 0; s < num_scales; ++s) {
        if ((dims_flat[s * 4 + 0] & 31) != 0 || (dims_flat[s * 4 + 1] & 31) != 0 || (dims_flat[s * 4 + 2] & 31) != 0) {
            return fused_hexplane_backward_v2(grad_out, pts, aabb, t_scalar, dims_flat, saved_buf);
        }
    }

    int N = (int)pts.size(0);
    int out_dim = num_scales * C_DIM;
    auto opts = pts.options();
    auto stream = at::cuda::getCurrentCUDAStream();

    auto grad_pts = torch::empty_like(pts);
    auto go_contig = grad_out.is_contiguous() ? grad_out : grad_out.contiguous();

    // Persistent scratch d_saved_buf to avoid per-step allocation
    static torch::Tensor d_saved_ws;
    int64_t sb_numel = saved_buf.numel();
    if (!d_saved_ws.defined() || d_saved_ws.numel() < sb_numel || d_saved_ws.device() != pts.device()) {
        d_saved_ws = torch::empty({sb_numel}, opts);
    }
    cudaMemsetAsync(d_saved_ws.data_ptr<float>(), 0, (size_t)sb_numel * sizeof(float), stream);

    const float* sb = saved_buf.data_ptr<float>();
    float* dsb = d_saved_ws.data_ptr<float>();

    // Single packed output buffer: spatial planes first, time planes contiguously at end (1 memset!)
    int64_t total_sp = 0, total_tp = 0;
    for (int s = 0; s < num_scales; ++s) {
        int Rx = (int)dims_flat[s * 4 + 0];
        int Ry = (int)dims_flat[s * 4 + 1];
        int Rz = (int)dims_flat[s * 4 + 2];
        int T  = (int)dims_flat[s * 4 + 3];
        total_sp += (int64_t)C_DIM * ((int64_t)Ry * Rx + (int64_t)Rz * Rx + (int64_t)Rz * Ry);
        total_tp += (int64_t)C_DIM * T * (Rx + Ry + Rz);
    }
    auto packed_dg = torch::empty({total_sp + total_tp}, opts);
    if (total_tp > 0) {
        cudaMemsetAsync(packed_dg.data_ptr<float>() + total_sp, 0, (size_t)total_tp * sizeof(float), stream);
    }

    std::vector<torch::Tensor> ret;
    ret.reserve(1 + num_scales * 6);
    ret.push_back(grad_pts);

    HexPlaneTileDesc fdesc{};
    int seg = 0, tile_off = 0;
    int64_t buf_off = 0;
    int64_t sp_off = 0;
    int64_t tp_off = total_sp;

    for (int s = 0; s < num_scales; ++s) {
        int Rx = (int)dims_flat[s * 4 + 0];
        int Ry = (int)dims_flat[s * 4 + 1];
        int Rz = (int)dims_flat[s * 4 + 2];
        int T  = (int)dims_flat[s * 4 + 3];

        int64_t off_xy = buf_off; buf_off += (int64_t)Ry * Rx * C_DIM;
        int64_t off_xz = buf_off; buf_off += (int64_t)Rz * Rx * C_DIM;
        int64_t off_yz = buf_off; buf_off += (int64_t)Rz * Ry * C_DIM;
        int64_t off_sxt = buf_off; buf_off += (int64_t)Rx * C_DIM;
        int64_t off_syt = buf_off; buf_off += (int64_t)Ry * C_DIM;
        int64_t off_szt = buf_off; buf_off += (int64_t)Rz * C_DIM;

        size_t smem_bytes = (size_t)(Rx + Ry + Rz) * C_DIM * sizeof(float);
        if (use_v4_768) {
            hexplane_bwd_scale_v3_kernel<<<108, 768, smem_bytes, stream>>>(
                go_contig.data_ptr<float>(), pts.data_ptr<float>(), aabb.data_ptr<float>(),
                sb + off_xy, sb + off_xz, sb + off_yz,
                sb + off_sxt, sb + off_syt, sb + off_szt,
                grad_pts.data_ptr<float>(),
                dsb + off_xy, dsb + off_xz, dsb + off_yz,
                dsb + off_sxt, dsb + off_syt, dsb + off_szt,
                N, out_dim, s * C_DIM, Rx, Ry, Rz, (s > 0)
            );
        } else {
            hexplane_bwd_scale_v2_kernel<<<108, 512, smem_bytes, stream>>>(
                go_contig.data_ptr<float>(), pts.data_ptr<float>(), aabb.data_ptr<float>(),
                sb + off_xy, sb + off_xz, sb + off_yz,
                sb + off_sxt, sb + off_syt, sb + off_szt,
                grad_pts.data_ptr<float>(),
                dsb + off_xy, dsb + off_xz, dsb + off_yz,
                dsb + off_sxt, dsb + off_syt, dsb + off_szt,
                N, out_dim, s * C_DIM, Rx, Ry, Rz, (s > 0)
            );
        }

        int64_t n_xy = (int64_t)C_DIM * Ry * Rx;
        int64_t n_xz = (int64_t)C_DIM * Rz * Rx;
        int64_t n_yz = (int64_t)C_DIM * Rz * Ry;
        int64_t n_xt = (int64_t)C_DIM * T * Rx;
        int64_t n_yt = (int64_t)C_DIM * T * Ry;
        int64_t n_zt = (int64_t)C_DIM * T * Rz;

        auto dg_xy = packed_dg.narrow(0, sp_off, n_xy).view({1, C_DIM, Ry, Rx}); sp_off += n_xy;
        auto dg_xz = packed_dg.narrow(0, sp_off, n_xz).view({1, C_DIM, Rz, Rx}); sp_off += n_xz;
        auto dg_yz = packed_dg.narrow(0, sp_off, n_yz).view({1, C_DIM, Rz, Ry}); sp_off += n_yz;
        auto dg_xt = packed_dg.narrow(0, tp_off, n_xt).view({1, C_DIM, T, Rx});  tp_off += n_xt;
        auto dg_yt = packed_dg.narrow(0, tp_off, n_yt).view({1, C_DIM, T, Ry});  tp_off += n_yt;
        auto dg_zt = packed_dg.narrow(0, tp_off, n_zt).view({1, C_DIM, T, Rz});  tp_off += n_zt;

        int t0, t1; float wt0, wt1;
        compute_time_weights((float)t_scalar, T, t0, t1, wt0, wt1);

        const float* sp_src[3] = {dsb + off_xy, dsb + off_xz, dsb + off_yz};
        float* sp_dst[3] = {dg_xy.data_ptr<float>(), dg_xz.data_ptr<float>(), dg_yz.data_ptr<float>()};
        int hw_list[3] = {Ry * Rx, Rz * Rx, Rz * Ry};
        for (int k = 0; k < 3; ++k) {
            fdesc.src[seg] = sp_src[k];
            fdesc.dst[seg] = sp_dst[k];
            fdesc.tile_offsets[seg] = tile_off;
            fdesc.dim_a[seg] = hw_list[k];
            fdesc.dim_t[seg] = 0;
            tile_off += (hw_list[k] >> 5);
            ++seg;
        }
        const float* tp_src[3] = {dsb + off_sxt, dsb + off_syt, dsb + off_szt};
        float* tp_dst[3] = {dg_xt.data_ptr<float>(), dg_yt.data_ptr<float>(), dg_zt.data_ptr<float>()};
        int r_list[3] = {Rx, Ry, Rz};
        for (int k = 0; k < 3; ++k) {
            fdesc.src[seg] = tp_src[k];
            fdesc.dst[seg] = tp_dst[k];
            fdesc.tile_offsets[seg] = tile_off;
            fdesc.dim_a[seg] = r_list[k];
            fdesc.dim_t[seg] = T;
            fdesc.t0[seg] = t0; fdesc.t1[seg] = t1;
            fdesc.wt0[seg] = wt0; fdesc.wt1[seg] = wt1;
            tile_off += (r_list[k] >> 5);
            ++seg;
        }

        ret.push_back(std::move(dg_xy));
        ret.push_back(std::move(dg_xz));
        ret.push_back(std::move(dg_xt));
        ret.push_back(std::move(dg_yz));
        ret.push_back(std::move(dg_yt));
        ret.push_back(std::move(dg_zt));
    }
    fdesc.tile_offsets[seg] = tile_off;
    fdesc.num_segs = seg;
    fdesc.total_tiles = tile_off;

    int fin_blocks = std::min(tile_off, 108 * 8);
    finish_hexplane_bwd_tiled_v3_kernel<false><<<fin_blocks, 256, 0, stream>>>(fdesc);
    return ret;
}

std::vector<torch::Tensor> fused_hexplane_backward_v3(
    const torch::Tensor& grad_out,
    const torch::Tensor& pts,
    const torch::Tensor& aabb,
    double t_scalar,
    const std::vector<int64_t>& dims_flat,
    const torch::Tensor& saved_buf
) {
    return fused_hexplane_backward_v3_impl(grad_out, pts, aabb, t_scalar, dims_flat, saved_buf, false);
}

std::vector<torch::Tensor> fused_hexplane_backward_v4(
    const torch::Tensor& grad_out,
    const torch::Tensor& pts,
    const torch::Tensor& aabb,
    double t_scalar,
    const std::vector<int64_t>& dims_flat,
    const torch::Tensor& saved_buf
) {
    return fused_hexplane_backward_v3_impl(grad_out, pts, aabb, t_scalar, dims_flat, saved_buf, true);
}

// ============================================================================
// Part 7: Pure C++ Autograd Functions & Fast Zero-Grad (Zero Python GIL!)
// ============================================================================

void fast_zero_grad(const std::vector<torch::Tensor>& params) {
    for (const auto& p : params) {
        const_cast<torch::Tensor&>(p).mutable_grad().reset();
    }
}

struct FusedL1LossCppFn : public torch::autograd::Function<FusedL1LossCppFn> {
    static torch::Tensor forward(
        torch::autograd::AutogradContext* ctx,
        const torch::Tensor& pred,
        const torch::Tensor& target
    ) {
        auto pred_c = pred.is_contiguous() ? pred : pred.contiguous();
        auto tgt_c = target.is_contiguous() ? target : target.contiguous();
        ctx->save_for_backward({pred_c, tgt_c});
        ctx->saved_data["tgt_req_grad"] = target.requires_grad();
        return fused_l1_loss_fwd(pred_c, tgt_c);
    }

    static torch::autograd::variable_list backward(
        torch::autograd::AutogradContext* ctx,
        torch::autograd::variable_list grad_outputs
    ) {
        auto saved = ctx->get_saved_variables();
        auto go = grad_outputs[0].is_contiguous() ? grad_outputs[0] : grad_outputs[0].contiguous();
        auto gp = fused_l1_loss_bwd(go, saved[0], saved[1]);
        torch::Tensor gt = ctx->saved_data["tgt_req_grad"].toBool() ? (-gp) : torch::Tensor();
        return {gp, gt};
    }
};

torch::Tensor fused_l1_loss_autograd(const torch::Tensor& pred, const torch::Tensor& target) {
    return FusedL1LossCppFn::apply(pred, target);
}

struct FusedRegulationCppFn : public torch::autograd::Function<FusedRegulationCppFn> {
    static torch::Tensor forward(
        torch::autograd::AutogradContext* ctx,
        at::TensorList planes_in,
        const std::vector<double>& w_smooth_d,
        const std::vector<double>& w_l1_d,
        bool use_v3
    ) {
        std::vector<torch::Tensor> planes_c;
        planes_c.reserve(planes_in.size());
        for (const auto& p : planes_in) {
            planes_c.push_back(p.is_contiguous() ? p : p.contiguous());
        }
        std::vector<float> w_sm(w_smooth_d.begin(), w_smooth_d.end());
        std::vector<float> w_l1(w_l1_d.begin(), w_l1_d.end());
        auto out = use_v3
            ? fused_regulation_forward_v3(planes_c, w_sm, w_l1)
            : fused_regulation_forward_v2(planes_c, w_sm, w_l1);
        ctx->saved_data["w_smooth"] = w_smooth_d;
        ctx->saved_data["w_l1"] = w_l1_d;
        ctx->saved_data["use_v3"] = use_v3;
        ctx->save_for_backward(planes_c);
        return out;
    }

    static torch::autograd::variable_list backward(
        torch::autograd::AutogradContext* ctx,
        torch::autograd::variable_list grad_outputs
    ) {
        auto planes_c = ctx->get_saved_variables();
        auto go = grad_outputs[0].is_contiguous() ? grad_outputs[0] : grad_outputs[0].contiguous();
        auto w_sm_d = ctx->saved_data["w_smooth"].toDoubleVector();
        auto w_l1_d = ctx->saved_data["w_l1"].toDoubleVector();
        bool use_v3 = ctx->saved_data["use_v3"].toBool();
        std::vector<float> w_sm(w_sm_d.begin(), w_sm_d.end());
        std::vector<float> w_l1(w_l1_d.begin(), w_l1_d.end());
        auto grads = use_v3
            ? fused_regulation_backward_v3(go, planes_c, w_sm, w_l1)
            : fused_regulation_backward_v2(go, planes_c, w_sm, w_l1);
        torch::autograd::variable_list out;
        out.reserve(grads.size() + 3);
        for (auto& g : grads) out.push_back(std::move(g));
        out.emplace_back(); // w_smooth
        out.emplace_back(); // w_l1
        out.emplace_back(); // use_v3
        return out;
    }
};

torch::Tensor fused_regulation_autograd(
    const std::vector<torch::Tensor>& planes,
    const std::vector<double>& w_smooth,
    const std::vector<double>& w_l1,
    bool use_v3
) {
    return FusedRegulationCppFn::apply(at::TensorList(planes), w_smooth, w_l1, use_v3);
}

struct FusedHexPlaneDeformActCppFn : public torch::autograd::Function<FusedHexPlaneDeformActCppFn> {
    static torch::autograd::variable_list forward(
        torch::autograd::AutogradContext* ctx,
        const torch::Tensor& pts_base,
        const torch::Tensor& sca_base,
        const torch::Tensor& rot_base,
        const torch::Tensor& opa_base,
        const torch::Tensor& aabb,
        const torch::Tensor& W0, const torch::Tensor& b0,
        const torch::Tensor& W1p, const torch::Tensor& b1p,
        const torch::Tensor& W1s, const torch::Tensor& b1s,
        const torch::Tensor& W1r, const torch::Tensor& b1r,
        const torch::Tensor& Wp, const torch::Tensor& bp,
        const torch::Tensor& Ws, const torch::Tensor& bs,
        const torch::Tensor& Wr, const torch::Tensor& br,
        at::TensorList grids_in,
        double t_scalar,
        const std::vector<int64_t>& dims_flat,
        bool use_tf32,
        int64_t hp_ver
    ) {
        auto contig = [](const torch::Tensor& t) {
            return t.is_contiguous() ? t : t.contiguous();
        };
        auto pts_c = contig(pts_base);
        auto aabb_c = contig(aabb);
        std::vector<torch::Tensor> grids_list;
        grids_list.reserve(grids_in.size());
        for (const auto& g : grids_in) grids_list.push_back(contig(g));

        auto hp_res = (hp_ver >= 3)
            ? fused_hexplane_forward_v3(pts_c, aabb_c, t_scalar, grids_list)
            : fused_hexplane_forward_v2(pts_c, aabb_c, t_scalar, grids_list);
        auto grid_feature = hp_res[0];
        auto saved_buf = hp_res[1];

        auto packed_w1b1 = pack_w1_b1(
            contig(W1p), contig(W1s), contig(W1r),
            contig(b1p), contig(b1s), contig(b1r)
        );
        auto W1 = packed_w1b1[0];
        auto b1 = packed_w1b1[1];

        torch::Tensor h_relu, h1_pre;
        {
            bool prev_tf32 = at::globalContext().allowTF32CuBLAS();
            if (use_tf32 && !prev_tf32) at::globalContext().setAllowTF32CuBLAS(true);
            auto pre0 = at::mm(grid_feature, W0.t());
            h_relu = fused_bias_relu_fwd(pre0, contig(b0));
            h1_pre = at::addmm(b1, h_relu, W1.t());
            if (use_tf32 && !prev_tf32) at::globalContext().setAllowTF32CuBLAS(prev_tf32);
        }

        auto heads = fused_deform_heads_act_fwd(
            h1_pre, pts_c, contig(sca_base), contig(rot_base), contig(opa_base),
            contig(Wp), contig(bp), contig(Ws), contig(bs), contig(Wr), contig(br)
        );
        auto out_p = heads[0];
        auto out_s = heads[1];
        auto out_r = heads[2];
        auto rot_inv_norm = heads[3];
        auto out_o = heads[4];

        ctx->saved_data["t_scalar"] = t_scalar;
        ctx->saved_data["dims_flat"] = dims_flat;
        ctx->saved_data["use_tf32"] = use_tf32;
        ctx->saved_data["hp_ver"] = hp_ver;
        ctx->save_for_backward({
            pts_c, aabb_c, saved_buf,
            grid_feature, W0, W1, h_relu, h1_pre,
            out_s, out_r, rot_inv_norm, out_o, Wp, Ws, Wr
        });
        return {out_p, out_s, out_r, out_o};
    }

    static torch::autograd::variable_list backward(
        torch::autograd::AutogradContext* ctx,
        torch::autograd::variable_list grad_outputs
    ) {
        auto saved = ctx->get_saved_variables();
        const auto& pts_c = saved[0];
        const auto& aabb_c = saved[1];
        const auto& saved_buf = saved[2];
        const auto& grid_feature = saved[3];
        const auto& W0 = saved[4];
        const auto& W1 = saved[5];
        const auto& h_relu = saved[6];
        const auto& h1_pre = saved[7];
        const auto& out_s = saved[8];
        const auto& out_r = saved[9];
        const auto& rot_inv_norm = saved[10];
        const auto& out_o = saved[11];
        const auto& Wp = saved[12];
        const auto& Ws = saved[13];
        const auto& Wr = saved[14];

        const auto& gp = grad_outputs[0];
        const auto& gs = grad_outputs[1];
        const auto& gr = grad_outputs[2];
        const auto& go = grad_outputs[3];

        auto hb = fused_deform_heads_act_bwd(
            h1_pre, gp, gs, gr, go, out_s, out_r, rot_inv_norm, out_o, Wp, Ws, Wr
        );
        const auto& d_h1 = hb[0];
        const auto& d_sca_b = hb[1];
        const auto& d_rot_b = hb[2];
        const auto& d_opa_b = hb[3];
        const auto& dWp = hb[4]; const auto& dbp = hb[5];
        const auto& dWs = hb[6]; const auto& dbs = hb[7];
        const auto& dWr = hb[8]; const auto& dbr = hb[9];
        const auto& db1 = hb[10];

        bool use_tf32 = ctx->saved_data["use_tf32"].toBool();
        torch::Tensor d_W1, db0, d_grid, d_W0;
        {
            bool prev_tf32 = at::globalContext().allowTF32CuBLAS();
            if (use_tf32 && !prev_tf32) at::globalContext().setAllowTF32CuBLAS(true);
            auto d_h_relu = at::mm(d_h1, W1);
            d_W1 = at::mm(d_h1.t(), h_relu);
            auto rb = fused_relu_bwd_db_v2(d_h_relu, h_relu);
            const auto& gi0 = rb[0];
            db0 = rb[1];
            d_grid = at::mm(gi0, W0);
            d_W0 = at::mm(gi0.t(), grid_feature);
            if (use_tf32 && !prev_tf32) at::globalContext().setAllowTF32CuBLAS(prev_tf32);
        }

        double t_scalar = ctx->saved_data["t_scalar"].toDouble();
        auto dims_flat = ctx->saved_data["dims_flat"].toIntVector();
        int64_t hp_ver = ctx->saved_data["hp_ver"].toInt();

        auto hp_bwd = (hp_ver >= 4)
            ? fused_hexplane_backward_v4(d_grid, pts_c, aabb_c, t_scalar, dims_flat, saved_buf)
            : ((hp_ver == 3)
                ? fused_hexplane_backward_v3(d_grid, pts_c, aabb_c, t_scalar, dims_flat, saved_buf)
                : fused_hexplane_backward_v2(d_grid, pts_c, aabb_c, t_scalar, dims_flat, saved_buf));
        auto d_pts_total = hp_bwd[0].add_(gp);

        torch::autograd::variable_list out;
        out.reserve(19 + (hp_bwd.size() - 1) + 4);
        out.push_back(std::move(d_pts_total));
        out.push_back(d_sca_b);
        out.push_back(d_rot_b);
        out.push_back(d_opa_b);
        out.emplace_back(); // aabb
        out.push_back(std::move(d_W0));
        out.push_back(std::move(db0));
        out.push_back(d_W1.narrow(0, 0, 64));
        out.push_back(db1.narrow(0, 0, 64));
        out.push_back(d_W1.narrow(0, 64, 64));
        out.push_back(db1.narrow(0, 64, 64));
        out.push_back(d_W1.narrow(0, 128, 64));
        out.push_back(db1.narrow(0, 128, 64));
        out.push_back(dWp); out.push_back(dbp);
        out.push_back(dWs); out.push_back(dbs);
        out.push_back(dWr); out.push_back(dbr);
        for (size_t i = 1; i < hp_bwd.size(); ++i) {
            out.push_back(std::move(hp_bwd[i]));
        }
        out.emplace_back(); // t_scalar
        out.emplace_back(); // dims_flat
        out.emplace_back(); // use_tf32
        out.emplace_back(); // use_v3
        return out;
    }
};

std::vector<torch::Tensor> fused_hexplane_deform_act_autograd(
    const torch::Tensor& pts_base,
    const torch::Tensor& sca_base,
    const torch::Tensor& rot_base,
    const torch::Tensor& opa_base,
    const torch::Tensor& aabb,
    const torch::Tensor& W0, const torch::Tensor& b0,
    const torch::Tensor& W1p, const torch::Tensor& b1p,
    const torch::Tensor& W1s, const torch::Tensor& b1s,
    const torch::Tensor& W1r, const torch::Tensor& b1r,
    const torch::Tensor& Wp, const torch::Tensor& bp,
    const torch::Tensor& Ws, const torch::Tensor& bs,
    const torch::Tensor& Wr, const torch::Tensor& br,
    const std::vector<torch::Tensor>& grids_flat,
    double t_scalar,
    const std::vector<int64_t>& dims_flat,
    bool use_tf32,
    bool use_v3
) {
    return FusedHexPlaneDeformActCppFn::apply(
        pts_base, sca_base, rot_base, opa_base, aabb,
        W0, b0, W1p, b1p, W1s, b1s, W1r, b1r,
        Wp, bp, Ws, bs, Wr, br,
        at::TensorList(grids_flat), t_scalar, dims_flat, use_tf32, (int64_t)(use_v3 ? 3 : 2)
    );
}

std::vector<torch::Tensor> fused_hexplane_deform_act_autograd_v4(
    const torch::Tensor& pts_base,
    const torch::Tensor& sca_base,
    const torch::Tensor& rot_base,
    const torch::Tensor& opa_base,
    const torch::Tensor& aabb,
    const torch::Tensor& W0, const torch::Tensor& b0,
    const torch::Tensor& W1p, const torch::Tensor& b1p,
    const torch::Tensor& W1s, const torch::Tensor& b1s,
    const torch::Tensor& W1r, const torch::Tensor& b1r,
    const torch::Tensor& Wp, const torch::Tensor& bp,
    const torch::Tensor& Ws, const torch::Tensor& bs,
    const torch::Tensor& Wr, const torch::Tensor& br,
    const std::vector<torch::Tensor>& grids_flat,
    double t_scalar,
    const std::vector<int64_t>& dims_flat,
    bool use_tf32
) {
    return FusedHexPlaneDeformActCppFn::apply(
        pts_base, sca_base, rot_base, opa_base, aabb,
        W0, b0, W1p, b1p, W1s, b1s, W1r, b1r,
        Wp, bp, Ws, bs, Wr, br,
        at::TensorList(grids_flat), t_scalar, dims_flat, use_tf32, (int64_t)4
    );
}

// ============================================================================
// Part 8 (Round 11): Direct-Grad C++ Autograd + Persistent C++ Plans + cuBLAS + pack_w1_b1 kernel
// ============================================================================

struct TensorVecPack {
    std::vector<torch::Tensor> vec;
};

inline void accum_leaf_grad(const torch::Tensor& leaf, const torch::Tensor& g) {
    auto& t = const_cast<torch::Tensor&>(leaf);
    if (!t.requires_grad()) return;
    if (!t.grad().defined()) {
        t.mutable_grad() = g;
    } else {
        t.mutable_grad().add_(g);
    }
}

__global__ void pack_w1_b1_kernel(
    const float4* __restrict__ W1p, const float4* __restrict__ W1s, const float4* __restrict__ W1r,
    const float4* __restrict__ b1p, const float4* __restrict__ b1s, const float4* __restrict__ b1r,
    float4* __restrict__ W1_out, float4* __restrict__ b1_out
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    // 3 * 1024 = 3072 float4s for W1, 3 * 16 = 48 float4s for b1 -> 3120 float4s total!
    if (tid < 1024) {
        W1_out[tid] = W1p[tid];
    } else if (tid < 2048) {
        W1_out[tid] = W1s[tid - 1024];
    } else if (tid < 3072) {
        W1_out[tid] = W1r[tid - 2048];
    } else if (tid < 3088) {
        b1_out[tid - 3072] = b1p[tid - 3072];
    } else if (tid < 3104) {
        b1_out[tid - 3072] = b1s[tid - 3088];
    } else if (tid < 3120) {
        b1_out[tid - 3072] = b1r[tid - 3104];
    }
}

inline void cublas_gemm_f32(
    cublasHandle_t handle,
    cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k,
    const float* A, int lda,
    const float* B, int ldb,
    float* C, int ldc,
    bool use_tf32
) {
    float alpha = 1.0f, beta = 0.0f;
    cublasGemmEx(
        handle, transa, transb, m, n, k,
        &alpha, A, CUDA_R_32F, lda,
        B, CUDA_R_32F, ldb,
        &beta, C, CUDA_R_32F, ldc,
        use_tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F,
        use_tf32 ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT
    );
}

void fused_regulation_backward_v3_direct(
    const torch::Tensor& grad_out,
    const std::vector<torch::Tensor>& planes,
    const std::vector<float>& w_smooth,
    const std::vector<float>& w_l1
) {
    int n = (int)planes.size();
    bool can_v3 = true;
    bool all_have_grad = true;
    for (int i = 0; i < n; ++i) {
        if ((planes[i].size(3) & 3) != 0) can_v3 = false;
        const auto& g = planes[i].grad();
        if (!g.defined() || !g.is_contiguous() || g.sizes() != planes[i].sizes()) {
            all_have_grad = false;
        }
    }
    if (!can_v3) {
        auto grads = fused_regulation_backward_v2(grad_out, planes, w_smooth, w_l1);
        for (int i = 0; i < n; ++i) accum_leaf_grad(planes[i], grads[i]);
        return;
    }

    RegV3Desc desc{};
    desc.num_planes = n;
    int offset = 0;
    auto stream = at::cuda::getCurrentCUDAStream();

    if (all_have_grad) {
        for (int i = 0; i < n; ++i) {
            const auto& t = planes[i];
            int C = (int)t.size(1), H = (int)t.size(2), W = (int)t.size(3);
            desc.ptrs[i] = t.data_ptr<float>();
            desc.grad_ptrs[i] = t.grad().data_ptr<float>();
            desc.C[i] = C; desc.H[i] = H; desc.W4[i] = W >> 2;
            desc.s_sm[i] = (w_smooth[i] != 0.0f && H > 2) ? (2.0f * w_smooth[i] / (float)((size_t)C * (H - 2) * W)) : 0.0f;
            desc.s_l1[i] = (w_l1[i] != 0.0f) ? (w_l1[i] / (float)((size_t)C * H * W)) : 0.0f;
            desc.elem4_offsets[i] = offset;
            offset += C * H * (W >> 2);
        }
        desc.elem4_offsets[n] = offset;
        desc.total_elem4 = offset;
        int blocks = std::min((offset + 255) / 256, 108 * 4);
        fused_reg_bwd_v3_kernel<true><<<blocks, 256, 0, stream>>>(desc, grad_out.data_ptr<float>());
        return;
    }

    int64_t total_floats = 0;
    for (int i = 0; i < n; ++i) total_floats += ((planes[i].numel() + 3LL) & ~3LL);
    auto packed = torch::empty({total_floats}, planes[0].options());
    std::vector<torch::Tensor> grads;
    grads.reserve(n);
    int64_t p_off = 0;
    for (int i = 0; i < n; ++i) {
        const auto& t = planes[i];
        int64_t numel = t.numel();
        auto g = packed.narrow(0, p_off, numel).view(t.sizes());
        p_off += ((numel + 3LL) & ~3LL);
        int C = (int)t.size(1), H = (int)t.size(2), W = (int)t.size(3);
        desc.ptrs[i] = t.data_ptr<float>();
        desc.grad_ptrs[i] = g.data_ptr<float>();
        desc.C[i] = C; desc.H[i] = H; desc.W4[i] = W >> 2;
        desc.s_sm[i] = (w_smooth[i] != 0.0f && H > 2) ? (2.0f * w_smooth[i] / (float)((size_t)C * (H - 2) * W)) : 0.0f;
        desc.s_l1[i] = (w_l1[i] != 0.0f) ? (w_l1[i] / (float)((size_t)C * H * W)) : 0.0f;
        desc.elem4_offsets[i] = offset;
        offset += C * H * (W >> 2);
        grads.push_back(std::move(g));
    }
    desc.elem4_offsets[n] = offset;
    desc.total_elem4 = offset;
    int blocks = std::min((offset + 255) / 256, 108 * 4);
    fused_reg_bwd_v3_kernel<false><<<blocks, 256, 0, stream>>>(desc, grad_out.data_ptr<float>());
    for (int i = 0; i < n; ++i) accum_leaf_grad(planes[i], grads[i]);
}


torch::Tensor fused_hexplane_backward_v4_direct_c16(
    const torch::Tensor& grad_out,
    const torch::Tensor& pts,
    const torch::Tensor& aabb,
    double t_scalar,
    const std::vector<int64_t>& dims_flat,
    const torch::Tensor& saved_buf,
    const std::vector<torch::Tensor>& grids_flat
) {
    static bool smem_cfg_c16 = false;
    if (!smem_cfg_c16) {
        cudaFuncSetAttribute(hexplane_bwd_scale_c16_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
        smem_cfg_c16 = true;
    }
    int num_scales = (int)dims_flat.size() / 4;
    int N = (int)pts.size(0);
    int out_dim = num_scales * C_DIM_16;
    auto opts = pts.options();
    auto stream = at::cuda::getCurrentCUDAStream();

    bool all_have_grad = true;
    for (const auto& g : grids_flat) {
        const auto& gr = g.grad();
        if (!gr.defined() || !gr.is_contiguous() || gr.sizes() != g.sizes()) {
            all_have_grad = false;
            break;
        }
    }
    if (!all_have_grad) {
        auto bwd = fused_hexplane_backward_v3_c16_impl(grad_out, pts, aabb, t_scalar, dims_flat, saved_buf);
        for (size_t i = 0; i < grids_flat.size(); ++i) accum_leaf_grad(grids_flat[i], bwd[i + 1]);
        return bwd[0];
    }

    auto grad_pts = torch::empty_like(pts);
    auto go_contig = grad_out.is_contiguous() ? grad_out : grad_out.contiguous();

    static torch::Tensor d_saved_ws_c16_d;
    int64_t sb_numel = saved_buf.numel();
    if (!d_saved_ws_c16_d.defined() || d_saved_ws_c16_d.numel() < sb_numel || d_saved_ws_c16_d.device() != pts.device()) {
        d_saved_ws_c16_d = torch::empty({sb_numel}, opts);
    }
    cudaMemsetAsync(d_saved_ws_c16_d.data_ptr<float>(), 0, (size_t)sb_numel * sizeof(float), stream);

    const float* sb = saved_buf.data_ptr<float>();
    float* dsb = d_saved_ws_c16_d.data_ptr<float>();

    HexPlaneTileDesc fdesc{};
    int seg = 0, tile_off = 0;
    int64_t buf_off = 0;

    for (int s = 0; s < num_scales; ++s) {
        int Rx = (int)dims_flat[s * 4 + 0];
        int Ry = (int)dims_flat[s * 4 + 1];
        int Rz = (int)dims_flat[s * 4 + 2];
        int T  = (int)dims_flat[s * 4 + 3];

        int64_t off_xy = buf_off; buf_off += (int64_t)Ry * Rx * C_DIM_16;
        int64_t off_xz = buf_off; buf_off += (int64_t)Rz * Rx * C_DIM_16;
        int64_t off_yz = buf_off; buf_off += (int64_t)Rz * Ry * C_DIM_16;
        int64_t off_sxt = buf_off; buf_off += (int64_t)Rx * C_DIM_16;
        int64_t off_syt = buf_off; buf_off += (int64_t)Ry * C_DIM_16;
        int64_t off_szt = buf_off; buf_off += (int64_t)Rz * C_DIM_16;

        size_t smem_bytes = (size_t)(Rx + Ry + Rz) * C_DIM_16 * sizeof(float);
        hexplane_bwd_scale_c16_kernel<<<216, 512, smem_bytes, stream>>>(
            go_contig.data_ptr<float>(), pts.data_ptr<float>(), aabb.data_ptr<float>(),
            sb + off_xy, sb + off_xz, sb + off_yz,
            sb + off_sxt, sb + off_syt, sb + off_szt,
            grad_pts.data_ptr<float>(),
            dsb + off_xy, dsb + off_xz, dsb + off_yz,
            dsb + off_sxt, dsb + off_syt, dsb + off_szt,
            N, out_dim, s * C_DIM_16, Rx, Ry, Rz, (s > 0)
        );

        int t0, t1; float wt0, wt1;
        compute_time_weights((float)t_scalar, T, t0, t1, wt0, wt1);

        const float* sp_src[3] = {dsb + off_xy, dsb + off_xz, dsb + off_yz};
        float* sp_dst[3] = {
            grids_flat[s * 6 + 0].grad().data_ptr<float>(),
            grids_flat[s * 6 + 1].grad().data_ptr<float>(),
            grids_flat[s * 6 + 3].grad().data_ptr<float>()
        };
        int hw_list[3] = {Ry * Rx, Rz * Rx, Rz * Ry};
        for (int k = 0; k < 3; ++k) {
            fdesc.src[seg] = sp_src[k];
            fdesc.dst[seg] = sp_dst[k];
            fdesc.tile_offsets[seg] = tile_off;
            fdesc.dim_a[seg] = hw_list[k];
            fdesc.dim_t[seg] = 0;
            tile_off += (hw_list[k] >> 5);
            ++seg;
        }
        const float* tp_src[3] = {dsb + off_sxt, dsb + off_syt, dsb + off_szt};
        float* tp_dst[3] = {
            grids_flat[s * 6 + 2].grad().data_ptr<float>(),
            grids_flat[s * 6 + 4].grad().data_ptr<float>(),
            grids_flat[s * 6 + 5].grad().data_ptr<float>()
        };
        int r_list[3] = {Rx, Ry, Rz};
        for (int k = 0; k < 3; ++k) {
            fdesc.src[seg] = tp_src[k];
            fdesc.dst[seg] = tp_dst[k];
            fdesc.tile_offsets[seg] = tile_off;
            fdesc.dim_a[seg] = r_list[k];
            fdesc.dim_t[seg] = T;
            fdesc.t0[seg] = t0; fdesc.t1[seg] = t1;
            fdesc.wt0[seg] = wt0; fdesc.wt1[seg] = wt1;
            tile_off += (r_list[k] >> 5);
            ++seg;
        }
    }
    fdesc.tile_offsets[seg] = tile_off;
    fdesc.num_segs = seg;
    fdesc.total_tiles = tile_off;
    int fin_blocks = std::min(tile_off, 108 * 8);
    finish_hexplane_bwd_tiled_c16_kernel<true><<<fin_blocks, 256, 0, stream>>>(fdesc);
    return grad_pts;
}

torch::Tensor fused_hexplane_backward_v4_direct(
    const torch::Tensor& grad_out,
    const torch::Tensor& pts,
    const torch::Tensor& aabb,
    double t_scalar,
    const std::vector<int64_t>& dims_flat,
    const torch::Tensor& saved_buf,
    const std::vector<torch::Tensor>& grids_flat,
    bool use_v4_768
) {
    if (!grids_flat.empty() && grids_flat[0].size(1) == C_DIM_16) {
        return fused_hexplane_backward_v4_direct_c16(grad_out, pts, aabb, t_scalar, dims_flat, saved_buf, grids_flat);
    }
    static bool smem_cfg = false;
    if (!smem_cfg) {
        cudaFuncSetAttribute(hexplane_bwd_scale_v2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304);
        cudaFuncSetAttribute(hexplane_bwd_scale_v3_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304);
        smem_cfg = true;
    }
    int num_scales = (int)dims_flat.size() / 4;
    for (int s = 0; s < num_scales; ++s) {
        if ((dims_flat[s * 4 + 0] & 31) != 0 || (dims_flat[s * 4 + 1] & 31) != 0 || (dims_flat[s * 4 + 2] & 31) != 0) {
            auto bwd = fused_hexplane_backward_v2(grad_out, pts, aabb, t_scalar, dims_flat, saved_buf);
            for (size_t i = 0; i < grids_flat.size(); ++i) accum_leaf_grad(grids_flat[i], bwd[i + 1]);
            return bwd[0];
        }
    }

    int N = (int)pts.size(0);
    int out_dim = num_scales * C_DIM;
    auto opts = pts.options();
    auto stream = at::cuda::getCurrentCUDAStream();

    auto grad_pts = torch::empty_like(pts);
    auto go_contig = grad_out.is_contiguous() ? grad_out : grad_out.contiguous();

    static torch::Tensor d_saved_ws;
    int64_t sb_numel = saved_buf.numel();
    if (!d_saved_ws.defined() || d_saved_ws.numel() < sb_numel || d_saved_ws.device() != pts.device()) {
        d_saved_ws = torch::empty({sb_numel}, opts);
    }
    cudaMemsetAsync(d_saved_ws.data_ptr<float>(), 0, (size_t)sb_numel * sizeof(float), stream);

    const float* sb = saved_buf.data_ptr<float>();
    float* dsb = d_saved_ws.data_ptr<float>();

    bool all_have_grad = true;
    for (const auto& g : grids_flat) {
        const auto& gr = g.grad();
        if (!gr.defined() || !gr.is_contiguous() || gr.sizes() != g.sizes()) {
            all_have_grad = false;
            break;
        }
    }

    HexPlaneTileDesc fdesc{};
    int seg = 0, tile_off = 0;
    int64_t buf_off = 0;

    if (all_have_grad) {
        for (int s = 0; s < num_scales; ++s) {
            int Rx = (int)dims_flat[s * 4 + 0];
            int Ry = (int)dims_flat[s * 4 + 1];
            int Rz = (int)dims_flat[s * 4 + 2];
            int T  = (int)dims_flat[s * 4 + 3];

            int64_t off_xy = buf_off; buf_off += (int64_t)Ry * Rx * C_DIM;
            int64_t off_xz = buf_off; buf_off += (int64_t)Rz * Rx * C_DIM;
            int64_t off_yz = buf_off; buf_off += (int64_t)Rz * Ry * C_DIM;
            int64_t off_sxt = buf_off; buf_off += (int64_t)Rx * C_DIM;
            int64_t off_syt = buf_off; buf_off += (int64_t)Ry * C_DIM;
            int64_t off_szt = buf_off; buf_off += (int64_t)Rz * C_DIM;

            size_t smem_bytes = (size_t)(Rx + Ry + Rz) * C_DIM * sizeof(float);
            if (use_v4_768) {
                hexplane_bwd_scale_v3_kernel<<<108, 768, smem_bytes, stream>>>(
                    go_contig.data_ptr<float>(), pts.data_ptr<float>(), aabb.data_ptr<float>(),
                    sb + off_xy, sb + off_xz, sb + off_yz,
                    sb + off_sxt, sb + off_syt, sb + off_szt,
                    grad_pts.data_ptr<float>(),
                    dsb + off_xy, dsb + off_xz, dsb + off_yz,
                    dsb + off_sxt, dsb + off_syt, dsb + off_szt,
                    N, out_dim, s * C_DIM, Rx, Ry, Rz, (s > 0)
                );
            } else {
                hexplane_bwd_scale_v2_kernel<<<108, 512, smem_bytes, stream>>>(
                    go_contig.data_ptr<float>(), pts.data_ptr<float>(), aabb.data_ptr<float>(),
                    sb + off_xy, sb + off_xz, sb + off_yz,
                    sb + off_sxt, sb + off_syt, sb + off_szt,
                    grad_pts.data_ptr<float>(),
                    dsb + off_xy, dsb + off_xz, dsb + off_yz,
                    dsb + off_sxt, dsb + off_syt, dsb + off_szt,
                    N, out_dim, s * C_DIM, Rx, Ry, Rz, (s > 0)
                );
            }

            int t0, t1; float wt0, wt1;
            compute_time_weights((float)t_scalar, T, t0, t1, wt0, wt1);

            const float* sp_src[3] = {dsb + off_xy, dsb + off_xz, dsb + off_yz};
            float* sp_dst[3] = {
                grids_flat[s * 6 + 0].grad().data_ptr<float>(),
                grids_flat[s * 6 + 1].grad().data_ptr<float>(),
                grids_flat[s * 6 + 3].grad().data_ptr<float>()
            };
            int hw_list[3] = {Ry * Rx, Rz * Rx, Rz * Ry};
            for (int k = 0; k < 3; ++k) {
                fdesc.src[seg] = sp_src[k];
                fdesc.dst[seg] = sp_dst[k];
                fdesc.tile_offsets[seg] = tile_off;
                fdesc.dim_a[seg] = hw_list[k];
                fdesc.dim_t[seg] = 0;
                tile_off += (hw_list[k] >> 5);
                ++seg;
            }
            const float* tp_src[3] = {dsb + off_sxt, dsb + off_syt, dsb + off_szt};
            float* tp_dst[3] = {
                grids_flat[s * 6 + 2].grad().data_ptr<float>(),
                grids_flat[s * 6 + 4].grad().data_ptr<float>(),
                grids_flat[s * 6 + 5].grad().data_ptr<float>()
            };
            int r_list[3] = {Rx, Ry, Rz};
            for (int k = 0; k < 3; ++k) {
                fdesc.src[seg] = tp_src[k];
                fdesc.dst[seg] = tp_dst[k];
                fdesc.tile_offsets[seg] = tile_off;
                fdesc.dim_a[seg] = r_list[k];
                fdesc.dim_t[seg] = T;
                fdesc.t0[seg] = t0; fdesc.t1[seg] = t1;
                fdesc.wt0[seg] = wt0; fdesc.wt1[seg] = wt1;
                tile_off += (r_list[k] >> 5);
                ++seg;
            }
        }
        fdesc.tile_offsets[seg] = tile_off;
        fdesc.num_segs = seg;
        fdesc.total_tiles = tile_off;
        int fin_blocks = std::min(tile_off, 108 * 8);
        finish_hexplane_bwd_tiled_v3_kernel<true><<<fin_blocks, 256, 0, stream>>>(fdesc);
        return grad_pts;
    }

    auto bwd = fused_hexplane_backward_v3_impl(grad_out, pts, aabb, t_scalar, dims_flat, saved_buf, use_v4_768);
    for (size_t i = 0; i < grids_flat.size(); ++i) accum_leaf_grad(grids_flat[i], bwd[i + 1]);
    return bwd[0];
}

struct FusedRegulationDirectCppFn : public torch::autograd::Function<FusedRegulationDirectCppFn> {
    static torch::Tensor forward(
        torch::autograd::AutogradContext* ctx,
        const torch::Tensor& anchor,
        const TensorVecPack& planes_pack,
        const std::vector<double>& w_smooth_d,
        const std::vector<double>& w_l1_d
    ) {
        std::vector<float> w_sm(w_smooth_d.begin(), w_smooth_d.end());
        std::vector<float> w_l1(w_l1_d.begin(), w_l1_d.end());
        auto out = fused_regulation_forward_v3(planes_pack.vec, w_sm, w_l1);
        ctx->saved_data["w_smooth"] = w_smooth_d;
        ctx->saved_data["w_l1"] = w_l1_d;
        ctx->save_for_backward(planes_pack.vec);
        return out;
    }

    static torch::autograd::variable_list backward(
        torch::autograd::AutogradContext* ctx,
        torch::autograd::variable_list grad_outputs
    ) {
        auto planes = ctx->get_saved_variables();
        auto go = grad_outputs[0].is_contiguous() ? grad_outputs[0] : grad_outputs[0].contiguous();
        auto w_sm_d = ctx->saved_data["w_smooth"].toDoubleVector();
        auto w_l1_d = ctx->saved_data["w_l1"].toDoubleVector();
        std::vector<float> w_sm(w_sm_d.begin(), w_sm_d.end());
        std::vector<float> w_l1(w_l1_d.begin(), w_l1_d.end());
        fused_regulation_backward_v3_direct(go, planes, w_sm, w_l1);
        return {torch::Tensor(), torch::Tensor(), torch::Tensor(), torch::Tensor()};
    }
};

struct HexPlaneRegPlan {
    std::vector<torch::Tensor> planes;
    std::vector<double> w_smooth;
    std::vector<double> w_l1;

    HexPlaneRegPlan(std::vector<torch::Tensor> p, std::vector<double> ws, std::vector<double> wl)
        : planes(std::move(p)), w_smooth(std::move(ws)), w_l1(std::move(wl)) {}

    torch::Tensor forward_direct() const {
        TensorVecPack pack{planes};
        return FusedRegulationDirectCppFn::apply(planes[0], pack, w_smooth, w_l1);
    }
};

struct FusedHexPlaneDeformActDirectCppFn : public torch::autograd::Function<FusedHexPlaneDeformActDirectCppFn> {
    static torch::autograd::variable_list forward(
        torch::autograd::AutogradContext* ctx,
        const torch::Tensor& anchor_pts,
        const TensorVecPack& base_pack,   // [pts_base, sca_base, rot_base, opa_base, aabb]
        const TensorVecPack& mlp_pack,    // [W0, b0, W1p, b1p, W1s, b1s, W1r, b1r, Wp, bp, Ws, bs, Wr, br]
        const TensorVecPack& grids_pack,  // [12 grids]
        double t_scalar,
        const std::vector<int64_t>& dims_flat,
        bool use_tf32,
        bool use_v4_768
    ) {
        const auto& pts_c  = base_pack.vec[0];
        const auto& sca_b  = base_pack.vec[1];
        const auto& rot_b  = base_pack.vec[2];
        const auto& opa_b  = base_pack.vec[3];
        const auto& aabb_c = base_pack.vec[4];
        const auto& W0  = mlp_pack.vec[0];  const auto& b0  = mlp_pack.vec[1];
        const auto& W1p = mlp_pack.vec[2];  const auto& b1p = mlp_pack.vec[3];
        const auto& W1s = mlp_pack.vec[4];  const auto& b1s = mlp_pack.vec[5];
        const auto& W1r = mlp_pack.vec[6];  const auto& b1r = mlp_pack.vec[7];
        const auto& Wp  = mlp_pack.vec[8];  const auto& bp  = mlp_pack.vec[9];
        const auto& Ws  = mlp_pack.vec[10]; const auto& bs  = mlp_pack.vec[11];
        const auto& Wr  = mlp_pack.vec[12]; const auto& br  = mlp_pack.vec[13];

        auto hp_res = fused_hexplane_forward_v3(pts_c, aabb_c, t_scalar, grids_pack.vec);
        auto grid_feature = hp_res[0];
        auto saved_buf = hp_res[1];

        auto opts = pts_c.options();
        auto stream = at::cuda::getCurrentCUDAStream();
        auto W1 = torch::empty({192, 64}, opts);
        auto b1 = torch::empty({192}, opts);
        pack_w1_b1_kernel<<<13, 256, 0, stream>>>(
            reinterpret_cast<const float4*>(W1p.data_ptr<float>()),
            reinterpret_cast<const float4*>(W1s.data_ptr<float>()),
            reinterpret_cast<const float4*>(W1r.data_ptr<float>()),
            reinterpret_cast<const float4*>(b1p.data_ptr<float>()),
            reinterpret_cast<const float4*>(b1s.data_ptr<float>()),
            reinterpret_cast<const float4*>(b1r.data_ptr<float>()),
            reinterpret_cast<float4*>(W1.data_ptr<float>()),
            reinterpret_cast<float4*>(b1.data_ptr<float>())
        );

        int N = (int)pts_c.size(0);
        auto handle = at::cuda::getCurrentCUDABlasHandle();
        auto pre0 = torch::empty({N, 64}, opts);
        cublas_gemm_f32(
            handle, CUBLAS_OP_T, CUBLAS_OP_N, 64, N, 64,
            W0.data_ptr<float>(), 64,
            grid_feature.data_ptr<float>(), 64,
            pre0.data_ptr<float>(), 64,
            use_tf32
        );
        auto h_relu = fused_bias_relu_fwd(pre0, b0);

        torch::Tensor h1_pre;
        {
            bool prev_tf32 = at::globalContext().allowTF32CuBLAS();
            if (use_tf32 && !prev_tf32) at::globalContext().setAllowTF32CuBLAS(true);
            h1_pre = at::addmm(b1, h_relu, W1.t());
            if (use_tf32 && !prev_tf32) at::globalContext().setAllowTF32CuBLAS(prev_tf32);
        }

        auto heads = fused_deform_heads_act_fwd(
            h1_pre, pts_c, sca_b, rot_b, opa_b,
            Wp, bp, Ws, bs, Wr, br
        );
        auto out_p = heads[0];
        auto out_s = heads[1];
        auto out_r = heads[2];
        auto rot_inv_norm = heads[3];
        auto out_o = heads[4];

        ctx->saved_data["t_scalar"] = t_scalar;
        ctx->saved_data["dims_flat"] = dims_flat;
        ctx->saved_data["use_tf32"] = use_tf32;
        ctx->saved_data["use_v4_768"] = use_v4_768;
        ctx->saved_data["n_grids"] = (int64_t)grids_pack.vec.size();

        torch::autograd::variable_list to_save;
        to_save.reserve(28 + grids_pack.vec.size());
        // 0..4: base_pack
        for (const auto& t : base_pack.vec) to_save.push_back(t);
        // 5..18: mlp_pack (14)
        for (const auto& t : mlp_pack.vec) to_save.push_back(t);
        // 19..27: saved intermediates (9)
        to_save.push_back(saved_buf);
        to_save.push_back(grid_feature);
        to_save.push_back(W1);
        to_save.push_back(h_relu);
        to_save.push_back(h1_pre);
        to_save.push_back(out_s);
        to_save.push_back(out_r);
        to_save.push_back(rot_inv_norm);
        to_save.push_back(out_o);
        // 28..: grids
        for (const auto& g : grids_pack.vec) to_save.push_back(g);
        ctx->save_for_backward(to_save);

        return {out_p, out_s, out_r, out_o};
    }

    static torch::autograd::variable_list backward(
        torch::autograd::AutogradContext* ctx,
        torch::autograd::variable_list grad_outputs
    ) {
        auto saved = ctx->get_saved_variables();
        const auto& pts_c  = saved[0];
        const auto& sca_b  = saved[1];
        const auto& rot_b  = saved[2];
        const auto& opa_b  = saved[3];
        const auto& aabb_c = saved[4];

        const auto& W0  = saved[5];  const auto& b0  = saved[6];
        const auto& W1p = saved[7];  const auto& b1p = saved[8];
        const auto& W1s = saved[9];  const auto& b1s = saved[10];
        const auto& W1r = saved[11]; const auto& b1r = saved[12];
        const auto& Wp  = saved[13]; const auto& bp  = saved[14];
        const auto& Ws  = saved[15]; const auto& bs  = saved[16];
        const auto& Wr  = saved[17]; const auto& br  = saved[18];

        const auto& saved_buf    = saved[19];
        const auto& grid_feature = saved[20];
        const auto& W1           = saved[21];
        const auto& h_relu       = saved[22];
        const auto& h1_pre       = saved[23];
        const auto& out_s        = saved[24];
        const auto& out_r        = saved[25];
        const auto& rot_inv_norm = saved[26];
        const auto& out_o        = saved[27];

        int64_t n_grids = ctx->saved_data["n_grids"].toInt();
        std::vector<torch::Tensor> grids_flat(saved.begin() + 28, saved.begin() + 28 + n_grids);

        const auto& gp = grad_outputs[0];
        const auto& gs = grad_outputs[1];
        const auto& gr = grad_outputs[2];
        const auto& go = grad_outputs[3];

        auto hb = fused_deform_heads_act_bwd(
            h1_pre, gp, gs, gr, go, out_s, out_r, rot_inv_norm, out_o, Wp, Ws, Wr
        );
        const auto& d_h1    = hb[0];
        const auto& d_sca_b = hb[1];
        const auto& d_rot_b = hb[2];
        const auto& d_opa_b = hb[3];
        const auto& dWp = hb[4]; const auto& dbp = hb[5];
        const auto& dWs = hb[6]; const auto& dbs = hb[7];
        const auto& dWr = hb[8]; const auto& dbr = hb[9];
        const auto& db1 = hb[10];

        bool use_tf32 = ctx->saved_data["use_tf32"].toBool();
        int N = (int)pts_c.size(0);
        auto opts = pts_c.options();
        auto handle = at::cuda::getCurrentCUDABlasHandle();

        auto d_h_relu = torch::empty({N, 64}, opts);
        cublas_gemm_f32(
            handle, CUBLAS_OP_N, CUBLAS_OP_N, 64, N, 192,
            W1.data_ptr<float>(), 64,
            d_h1.data_ptr<float>(), 192,
            d_h_relu.data_ptr<float>(), 64,
            use_tf32
        );
        auto d_W1 = torch::empty({192, 64}, opts);
        cublas_gemm_f32(
            handle, CUBLAS_OP_N, CUBLAS_OP_T, 64, 192, N,
            h_relu.data_ptr<float>(), 64,
            d_h1.data_ptr<float>(), 192,
            d_W1.data_ptr<float>(), 64,
            use_tf32
        );

        auto rb = fused_relu_bwd_db_v2(d_h_relu, h_relu);
        const auto& gi0 = rb[0];
        const auto& db0 = rb[1];

        auto d_grid = torch::empty({N, 64}, opts);
        cublas_gemm_f32(
            handle, CUBLAS_OP_N, CUBLAS_OP_N, 64, N, 64,
            W0.data_ptr<float>(), 64,
            gi0.data_ptr<float>(), 64,
            d_grid.data_ptr<float>(), 64,
            use_tf32
        );
        auto d_W0 = torch::empty({64, 64}, opts);
        cublas_gemm_f32(
            handle, CUBLAS_OP_N, CUBLAS_OP_T, 64, 64, N,
            grid_feature.data_ptr<float>(), 64,
            gi0.data_ptr<float>(), 64,
            d_W0.data_ptr<float>(), 64,
            use_tf32
        );

        double t_scalar = ctx->saved_data["t_scalar"].toDouble();
        auto dims_flat = ctx->saved_data["dims_flat"].toIntVector();
        bool use_v4_768 = ctx->saved_data["use_v4_768"].toBool();

        auto d_pts = fused_hexplane_backward_v4_direct(
            d_grid, pts_c, aabb_c, t_scalar, dims_flat, saved_buf, grids_flat, use_v4_768
        );
        d_pts.add_(gp);

        accum_leaf_grad(pts_c, d_pts);
        accum_leaf_grad(sca_b, d_sca_b);
        accum_leaf_grad(rot_b, d_rot_b);
        accum_leaf_grad(opa_b, d_opa_b);
        accum_leaf_grad(W0,  d_W0);
        accum_leaf_grad(b0,  db0);
        accum_leaf_grad(W1p, d_W1.narrow(0, 0, 64));
        accum_leaf_grad(b1p, db1.narrow(0, 0, 64));
        accum_leaf_grad(W1s, d_W1.narrow(0, 64, 64));
        accum_leaf_grad(b1s, db1.narrow(0, 64, 64));
        accum_leaf_grad(W1r, d_W1.narrow(0, 128, 64));
        accum_leaf_grad(b1r, db1.narrow(0, 128, 64));
        accum_leaf_grad(Wp,  dWp); accum_leaf_grad(bp, dbp);
        accum_leaf_grad(Ws,  dWs); accum_leaf_grad(bs, dbs);
        accum_leaf_grad(Wr,  dWr); accum_leaf_grad(br, dbr);

        torch::Tensor undef;
        return {undef, undef, undef, undef, undef, undef, undef, undef};
    }
};

struct DeformMlpPlan {
    torch::Tensor aabb;
    std::vector<torch::Tensor> mlp;
    std::vector<torch::Tensor> grids;
    std::vector<int64_t> dims_flat;
    bool use_tf32;
    bool use_v4_768;
    bool use_tc;

    DeformMlpPlan(
        torch::Tensor aabb_,
        std::vector<torch::Tensor> mlp_,
        std::vector<torch::Tensor> grids_,
        std::vector<int64_t> dims_,
        bool tf32_, bool v4_, bool tc_ = false
    ) : aabb(aabb_.is_contiguous() ? aabb_ : aabb_.contiguous()),
        dims_flat(std::move(dims_)), use_tf32(tf32_), use_v4_768(v4_), use_tc(tc_) {
        mlp.reserve(mlp_.size());
        for (auto& t : mlp_) mlp.push_back(t.is_contiguous() ? t : t.contiguous());
        grids.reserve(grids_.size());
        for (auto& g : grids_) grids.push_back(g.is_contiguous() ? g : g.contiguous());
    }

    std::vector<torch::Tensor> forward_direct(
        const torch::Tensor& pts_base,
        const torch::Tensor& sca_base,
        const torch::Tensor& rot_base,
        const torch::Tensor& opa_base,
        double t_scalar
    ) const;
};

// =========================================================================
// Round 12 (OPT_FUSED_MLP_TC): Single-Kernel Persistent TF32 Tensor-Core
// Deformation MLP + 3 Heads + Gaussian Activations (Forward & Backward).
// Eliminates h1_pre[N,192], d_h1[N,192], pre0[N,64], d_h_relu[N,64], gi0[N,64]
// and replaces 13 kernels (pack_w1_b1 + 6 cutlass GEMMs + 2 splitKreduce +
// bias_relu + relu_bwd + heads_fwd/bwd) with 2 persistent SMEM-resident kernels.
// =========================================================================

__device__ __forceinline__ uint32_t f32_to_tf32_tc(float x) {
    uint32_t r;
    asm volatile("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ void mma_m16n8k8_tf32_tc(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}

// Bidirectional zero-bank-conflict swizzle (preserves 16B float4 alignment!)
__device__ __forceinline__ int swz64_tc(int row, int col) {
    return (row << 6) | (col ^ (((row & 3) << 3) | (row & 4)));
}

template <int UNROLL_K>
__device__ __forceinline__ void gemm_16x64x64_nt_bias_tc(
    const uint32_t* __restrict__ sm_A_warp,
    const uint32_t* __restrict__ sm_W,
    const float* __restrict__ sm_b,
    float c[8][4],
    int g, int t
) {
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
        float b_ev = sm_b[nb * 8 + 2 * t + 0];
        float b_od = sm_b[nb * 8 + 2 * t + 1];
        c[nb][0] = b_ev; c[nb][1] = b_od;
        c[nb][2] = b_ev; c[nb][3] = b_od;
    }
    int g_swz0 = ((g & 3) << 3) | (g & 4);
    #pragma unroll UNROLL_K
    for (int kb = 0; kb < 8; ++kb) {
        int k0 = kb * 8 + t;
        int k1 = k0 + 4;
        int k0s = k0 ^ g_swz0;
        int k1s = k1 ^ g_swz0;
        uint32_t a0 = sm_A_warp[(g << 6) | k0s];
        uint32_t a1 = sm_A_warp[((g + 8) << 6) | k0s];
        uint32_t a2 = sm_A_warp[(g << 6) | k1s];
        uint32_t a3 = sm_A_warp[((g + 8) << 6) | k1s];
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            int n_row = nb * 8 + g;
            uint32_t b0 = sm_W[(n_row << 6) | k0s];
            uint32_t b1 = sm_W[(n_row << 6) | k1s];
            mma_m16n8k8_tf32_tc(
                c[nb][0], c[nb][1], c[nb][2], c[nb][3],
                a0, a1, a2, a3, b0, b1,
                c[nb][0], c[nb][1], c[nb][2], c[nb][3]
            );
        }
    }
}

template <int UNROLL_K>
__device__ __forceinline__ void gemm_16x64x64_nn_accum_tc(
    const uint32_t* __restrict__ sm_A_warp,
    const uint32_t* __restrict__ sm_W,
    float c[8][4],
    int g, int t
) {
    int g_swz0 = ((g & 3) << 3) | (g & 4);
    int t_swz0 = (t & 3) << 3;
    int t_swz1 = ((t & 3) << 3) | 4;
    #pragma unroll UNROLL_K
    for (int kb = 0; kb < 8; ++kb) {
        int k0 = kb * 8 + t;
        int k1 = k0 + 4;
        int k0s = k0 ^ g_swz0;
        int k1s = k1 ^ g_swz0;
        uint32_t a0 = sm_A_warp[(g << 6) | k0s];
        uint32_t a1 = sm_A_warp[((g + 8) << 6) | k0s];
        uint32_t a2 = sm_A_warp[(g << 6) | k1s];
        uint32_t a3 = sm_A_warp[((g + 8) << 6) | k1s];
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            int n_col = nb * 8 + g;
            uint32_t b0 = sm_W[(k0 << 6) | (n_col ^ t_swz0)];
            uint32_t b1 = sm_W[(k1 << 6) | (n_col ^ t_swz1)];
            mma_m16n8k8_tf32_tc(
                c[nb][0], c[nb][1], c[nb][2], c[nb][3],
                a0, a1, a2, a3, b0, b1,
                c[nb][0], c[nb][1], c[nb][2], c[nb][3]
            );
        }
    }
}

template <int UNROLL_K>
__device__ __forceinline__ void gemm_dw_16x32x128_accum_tc(
    const uint32_t* __restrict__ sm_A,
    const uint32_t* __restrict__ sm_B,
    int m_base, int n_base,
    float acc[4][4],
    int g, int t
) {
    int m0 = m_base + g;
    int m1 = m0 + 8;
    int t_swz0 = (t & 3) << 3;
    int t_swz1 = ((t & 3) << 3) | 4;
    #pragma unroll UNROLL_K
    for (int kb = 0; kb < 16; ++kb) {
        int k0 = kb * 8 + t;
        int k1 = k0 + 4;
        uint32_t a0 = sm_A[(k0 << 6) | (m0 ^ t_swz0)];
        uint32_t a1 = sm_A[(k0 << 6) | (m1 ^ t_swz0)];
        uint32_t a2 = sm_A[(k1 << 6) | (m0 ^ t_swz1)];
        uint32_t a3 = sm_A[(k1 << 6) | (m1 ^ t_swz1)];
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            int nc = n_base + nb * 8 + g;
            uint32_t b0 = sm_B[(k0 << 6) | (nc ^ t_swz0)];
            uint32_t b1 = sm_B[(k1 << 6) | (nc ^ t_swz1)];
            mma_m16n8k8_tf32_tc(
                acc[nb][0], acc[nb][1], acc[nb][2], acc[nb][3],
                a0, a1, a2, a3, b0, b1,
                acc[nb][0], acc[nb][1], acc[nb][2], acc[nb][3]
            );
        }
    }
}

__global__ void __launch_bounds__(256, 1)
fused_deform_mlp_heads_act_fwd_tc_kernel(
    const float* __restrict__ grid_feat,
    const float* __restrict__ pts,
    const float* __restrict__ sca_b,
    const float* __restrict__ rot_b,
    const float* __restrict__ opa_b,
    const float* __restrict__ W0,  const float* __restrict__ b0,
    const float* __restrict__ W1p, const float* __restrict__ b1p,
    const float* __restrict__ W1s, const float* __restrict__ b1s,
    const float* __restrict__ W1r, const float* __restrict__ b1r,
    const float* __restrict__ Wp,  const float* __restrict__ bp,
    const float* __restrict__ Ws,  const float* __restrict__ bs,
    const float* __restrict__ Wr,  const float* __restrict__ br,
    float* __restrict__ h_relu_out,
    float* __restrict__ out_p,
    float* __restrict__ out_s,
    float* __restrict__ out_r,
    float* __restrict__ rot_inv_norm,
    float* __restrict__ out_o,
    int N
) {
    constexpr int BM = 128;
    extern __shared__ uint32_t smem_tc[];
    uint32_t* sm_W0  = smem_tc;
    uint32_t* sm_W1p = sm_W0  + 4096;
    uint32_t* sm_W1s = sm_W1p + 4096;
    uint32_t* sm_W1r = sm_W1s + 4096;
    uint32_t* sm_buf = sm_W1r + 4096; // [128, 64]
    float* sm_b0  = reinterpret_cast<float*>(sm_buf + BM * 64);
    float* sm_b1p = sm_b0  + 64;
    float* sm_b1s = sm_b1p + 64;
    float* sm_b1r = sm_b1s + 64;
    float* sm_Wp  = sm_b1r + 64;
    float* sm_Ws  = sm_Wp  + 192;
    float* sm_Wr  = sm_Ws  + 192;
    float* sm_bp  = sm_Wr  + 256;
    float* sm_bs  = sm_bp  + 3;
    float* sm_br  = sm_bs  + 3;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    for (int idx = tid; idx < 1024; idx += 256) {
        int row = idx >> 4;
        int c4  = (idx & 15) << 2;
        int dst = swz64_tc(row, c4);
        auto load4 = [&](const float* src, uint32_t* sm) {
            float4 v = reinterpret_cast<const float4*>(src)[idx];
            sm[dst+0]=f32_to_tf32_tc(v.x); sm[dst+1]=f32_to_tf32_tc(v.y);
            sm[dst+2]=f32_to_tf32_tc(v.z); sm[dst+3]=f32_to_tf32_tc(v.w);
        };
        load4(W0, sm_W0); load4(W1p, sm_W1p); load4(W1s, sm_W1s); load4(W1r, sm_W1r);
    }
    if (tid < 64) { sm_b0[tid]=b0[tid]; sm_b1p[tid]=b1p[tid]; sm_b1s[tid]=b1s[tid]; sm_b1r[tid]=b1r[tid]; }
    if (tid < 192) { sm_Wp[tid]=Wp[tid]; sm_Ws[tid]=Ws[tid]; }
    sm_Wr[tid] = Wr[tid];
    if (tid < 3) { sm_bp[tid]=bp[tid]; sm_bs[tid]=bs[tid]; }
    if (tid < 4) { sm_br[tid]=br[tid]; }
    __syncthreads();

    uint32_t* sm_A_warp = sm_buf + warp_id * 1024;
    const int g_swz0 = ((g & 3) << 3) | (g & 4);
    const int total_tiles = (N + BM - 1) / BM;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        int warp_row0 = tile * BM + warp_id * 16;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            int f4_idx = s * 32 + lane;
            int r = f4_idx >> 4;
            int c4 = (f4_idx & 15) << 2;
            int gr = warp_row0 + r;
            float4 v = (gr < N) ? reinterpret_cast<const float4*>(grid_feat + (size_t)gr * 64)[c4 >> 2] : make_float4(0,0,0,0);
            int dst = swz64_tc(r, c4);
            sm_A_warp[dst+0]=f32_to_tf32_tc(v.x); sm_A_warp[dst+1]=f32_to_tf32_tc(v.y);
            sm_A_warp[dst+2]=f32_to_tf32_tc(v.z); sm_A_warp[dst+3]=f32_to_tf32_tc(v.w);
        }
        __syncwarp();

        float h0[8][4];
        gemm_16x64x64_nt_bias_tc<8>(sm_A_warp, sm_W0, sm_b0, h0, g, t);
        int gr0 = warp_row0 + g;
        int gr1 = warp_row0 + g + 8;
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            float v0 = fmaxf(0.0f, h0[nb][0]), v1 = fmaxf(0.0f, h0[nb][1]);
            float v2 = fmaxf(0.0f, h0[nb][2]), v3 = fmaxf(0.0f, h0[nb][3]);
            int col_ev = nb * 8 + 2 * t;
            int cs_ev = col_ev ^ g_swz0;
            int cs_od = (col_ev + 1) ^ g_swz0;
            sm_A_warp[(g << 6) | cs_ev]       = f32_to_tf32_tc(v0);
            sm_A_warp[(g << 6) | cs_od]       = f32_to_tf32_tc(v1);
            sm_A_warp[((g + 8) << 6) | cs_ev] = f32_to_tf32_tc(v2);
            sm_A_warp[((g + 8) << 6) | cs_od] = f32_to_tf32_tc(v3);
            if (gr0 < N) reinterpret_cast<float2*>(h_relu_out + (size_t)gr0 * 64)[nb * 4 + t] = make_float2(v0, v1);
            if (gr1 < N) reinterpret_cast<float2*>(h_relu_out + (size_t)gr1 * 64)[nb * 4 + t] = make_float2(v2, v3);
        }
        __syncwarp();

        auto red4 = [](float v) {
            v += __shfl_xor_sync(0xffffffff, v, 1);
            v += __shfl_xor_sync(0xffffffff, v, 2);
            return v;
        };

        // Pos head
        {
            float c[8][4];
            gemm_16x64x64_nt_bias_tc<8>(sm_A_warp, sm_W1p, sm_b1p, c, g, t);
            float p0_0=0,p0_1=0,p0_2=0,p1_0=0,p1_1=0,p1_2=0;
            #pragma unroll
            for (int nb = 0; nb < 8; ++nb) {
                float a0=fmaxf(0.f,c[nb][0]), a1=fmaxf(0.f,c[nb][1]), a2=fmaxf(0.f,c[nb][2]), a3=fmaxf(0.f,c[nb][3]);
                int c0=nb*8+2*t, c1=c0+1;
                p0_0=fmaf(a0,sm_Wp[c0],fmaf(a1,sm_Wp[c1],p0_0));
                p0_1=fmaf(a0,sm_Wp[64+c0],fmaf(a1,sm_Wp[64+c1],p0_1));
                p0_2=fmaf(a0,sm_Wp[128+c0],fmaf(a1,sm_Wp[128+c1],p0_2));
                p1_0=fmaf(a2,sm_Wp[c0],fmaf(a3,sm_Wp[c1],p1_0));
                p1_1=fmaf(a2,sm_Wp[64+c0],fmaf(a3,sm_Wp[64+c1],p1_1));
                p1_2=fmaf(a2,sm_Wp[128+c0],fmaf(a3,sm_Wp[128+c1],p1_2));
            }
            p0_0=red4(p0_0); p0_1=red4(p0_1); p0_2=red4(p0_2);
            p1_0=red4(p1_0); p1_1=red4(p1_1); p1_2=red4(p1_2);
            if (t == 0) {
                if (gr0 < N) { out_p[gr0*3+0]=pts[gr0*3+0]+p0_0+sm_bp[0]; out_p[gr0*3+1]=pts[gr0*3+1]+p0_1+sm_bp[1]; out_p[gr0*3+2]=pts[gr0*3+2]+p0_2+sm_bp[2]; }
                if (gr1 < N) { out_p[gr1*3+0]=pts[gr1*3+0]+p1_0+sm_bp[0]; out_p[gr1*3+1]=pts[gr1*3+1]+p1_1+sm_bp[1]; out_p[gr1*3+2]=pts[gr1*3+2]+p1_2+sm_bp[2]; }
            }
        }
        // Scale head
        {
            float c[8][4];
            gemm_16x64x64_nt_bias_tc<8>(sm_A_warp, sm_W1s, sm_b1s, c, g, t);
            float s0_0=0,s0_1=0,s0_2=0,s1_0=0,s1_1=0,s1_2=0;
            #pragma unroll
            for (int nb = 0; nb < 8; ++nb) {
                float a0=fmaxf(0.f,c[nb][0]), a1=fmaxf(0.f,c[nb][1]), a2=fmaxf(0.f,c[nb][2]), a3=fmaxf(0.f,c[nb][3]);
                int c0=nb*8+2*t, c1=c0+1;
                s0_0=fmaf(a0,sm_Ws[c0],fmaf(a1,sm_Ws[c1],s0_0));
                s0_1=fmaf(a0,sm_Ws[64+c0],fmaf(a1,sm_Ws[64+c1],s0_1));
                s0_2=fmaf(a0,sm_Ws[128+c0],fmaf(a1,sm_Ws[128+c1],s0_2));
                s1_0=fmaf(a2,sm_Ws[c0],fmaf(a3,sm_Ws[c1],s1_0));
                s1_1=fmaf(a2,sm_Ws[64+c0],fmaf(a3,sm_Ws[64+c1],s1_1));
                s1_2=fmaf(a2,sm_Ws[128+c0],fmaf(a3,sm_Ws[128+c1],s1_2));
            }
            s0_0=red4(s0_0); s0_1=red4(s0_1); s0_2=red4(s0_2);
            s1_0=red4(s1_0); s1_1=red4(s1_1); s1_2=red4(s1_2);
            if (t == 0) {
                if (gr0 < N) { out_s[gr0*3+0]=expf(sca_b[gr0*3+0]+s0_0+sm_bs[0]); out_s[gr0*3+1]=expf(sca_b[gr0*3+1]+s0_1+sm_bs[1]); out_s[gr0*3+2]=expf(sca_b[gr0*3+2]+s0_2+sm_bs[2]); }
                if (gr1 < N) { out_s[gr1*3+0]=expf(sca_b[gr1*3+0]+s1_0+sm_bs[0]); out_s[gr1*3+1]=expf(sca_b[gr1*3+1]+s1_1+sm_bs[1]); out_s[gr1*3+2]=expf(sca_b[gr1*3+2]+s1_2+sm_bs[2]); }
            }
        }
        // Rot head + opacity
        {
            float c[8][4];
            gemm_16x64x64_nt_bias_tc<8>(sm_A_warp, sm_W1r, sm_b1r, c, g, t);
            float r0_0=0,r0_1=0,r0_2=0,r0_3=0,r1_0=0,r1_1=0,r1_2=0,r1_3=0;
            #pragma unroll
            for (int nb = 0; nb < 8; ++nb) {
                float a0=fmaxf(0.f,c[nb][0]), a1=fmaxf(0.f,c[nb][1]), a2=fmaxf(0.f,c[nb][2]), a3=fmaxf(0.f,c[nb][3]);
                int c0=nb*8+2*t, c1=c0+1;
                r0_0=fmaf(a0,sm_Wr[c0],fmaf(a1,sm_Wr[c1],r0_0));
                r0_1=fmaf(a0,sm_Wr[64+c0],fmaf(a1,sm_Wr[64+c1],r0_1));
                r0_2=fmaf(a0,sm_Wr[128+c0],fmaf(a1,sm_Wr[128+c1],r0_2));
                r0_3=fmaf(a0,sm_Wr[192+c0],fmaf(a1,sm_Wr[192+c1],r0_3));
                r1_0=fmaf(a2,sm_Wr[c0],fmaf(a3,sm_Wr[c1],r1_0));
                r1_1=fmaf(a2,sm_Wr[64+c0],fmaf(a3,sm_Wr[64+c1],r1_1));
                r1_2=fmaf(a2,sm_Wr[128+c0],fmaf(a3,sm_Wr[128+c1],r1_2));
                r1_3=fmaf(a2,sm_Wr[192+c0],fmaf(a3,sm_Wr[192+c1],r1_3));
            }
            r0_0=red4(r0_0); r0_1=red4(r0_1); r0_2=red4(r0_2); r0_3=red4(r0_3);
            r1_0=red4(r1_0); r1_1=red4(r1_1); r1_2=red4(r1_2); r1_3=red4(r1_3);
            if (t == 0) {
                if (gr0 < N) {
                    float q0=rot_b[gr0*4+0]+r0_0+sm_br[0], q1=rot_b[gr0*4+1]+r0_1+sm_br[1], q2=rot_b[gr0*4+2]+r0_2+sm_br[2], q3=rot_b[gr0*4+3]+r0_3+sm_br[3];
                    float inv_n = 1.0f / fmaxf(sqrtf(q0*q0+q1*q1+q2*q2+q3*q3), 1e-12f);
                    out_r[gr0*4+0]=q0*inv_n; out_r[gr0*4+1]=q1*inv_n; out_r[gr0*4+2]=q2*inv_n; out_r[gr0*4+3]=q3*inv_n;
                    rot_inv_norm[gr0]=inv_n; out_o[gr0]=1.0f/(1.0f+expf(-opa_b[gr0]));
                }
                if (gr1 < N) {
                    float q0=rot_b[gr1*4+0]+r1_0+sm_br[0], q1=rot_b[gr1*4+1]+r1_1+sm_br[1], q2=rot_b[gr1*4+2]+r1_2+sm_br[2], q3=rot_b[gr1*4+3]+r1_3+sm_br[3];
                    float inv_n = 1.0f / fmaxf(sqrtf(q0*q0+q1*q1+q2*q2+q3*q3), 1e-12f);
                    out_r[gr1*4+0]=q0*inv_n; out_r[gr1*4+1]=q1*inv_n; out_r[gr1*4+2]=q2*inv_n; out_r[gr1*4+3]=q3*inv_n;
                    rot_inv_norm[gr1]=inv_n; out_o[gr1]=1.0f/(1.0f+expf(-opa_b[gr1]));
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 1)
fused_deform_mlp_heads_act_bwd_tc_kernel(
    const float* __restrict__ grid_feat,
    const float* __restrict__ h_relu,
    const float* __restrict__ gp,
    const float* __restrict__ gs,
    const float* __restrict__ gr,
    const float* __restrict__ go,
    const float* __restrict__ out_s,
    const float* __restrict__ out_r,
    const float* __restrict__ rot_inv_norm,
    const float* __restrict__ out_o,
    const float* __restrict__ W0,
    const float* __restrict__ W1p, const float* __restrict__ b1p,
    const float* __restrict__ W1s, const float* __restrict__ b1s,
    const float* __restrict__ W1r, const float* __restrict__ b1r,
    const float* __restrict__ Wp,
    const float* __restrict__ Ws,
    const float* __restrict__ Wr,
    float* __restrict__ d_grid,
    float* __restrict__ d_sca_b,
    float* __restrict__ d_rot_b,
    float* __restrict__ d_opa_b,
    float* __restrict__ dW0,  float* __restrict__ db0,
    float* __restrict__ dW1p, float* __restrict__ db1p,
    float* __restrict__ dW1s, float* __restrict__ db1s,
    float* __restrict__ dW1r, float* __restrict__ db1r,
    float* __restrict__ dWp,  float* __restrict__ dbp,
    float* __restrict__ dWs,  float* __restrict__ dbs,
    float* __restrict__ dWr,  float* __restrict__ dbr,
    int N
) {
    constexpr int BM = 128;
    extern __shared__ uint32_t smem_tc[];
    uint32_t* sm_W0  = smem_tc;
    uint32_t* sm_W1p = sm_W0  + 4096;
    uint32_t* sm_W1s = sm_W1p + 4096;
    uint32_t* sm_W1r = sm_W1s + 4096;
    uint32_t* sm_h0  = sm_W1r + 4096; // 8192
    uint32_t* sm_dh1 = sm_h0  + 8192; // 8192
    float* sm_b1p  = reinterpret_cast<float*>(sm_dh1 + 8192);
    float* sm_b1s  = sm_b1p  + 64;
    float* sm_b1r  = sm_b1s  + 64;
    float* sm_Wp   = sm_b1r  + 64;  // 192
    float* sm_Ws   = sm_Wp   + 192; // 192
    float* sm_Wr   = sm_Ws   + 192; // 256
    float* sm_gp   = sm_Wr   + 256; // 384
    float* sm_gs   = sm_gp   + 384; // 384
    float* sm_gr   = sm_gs   + 384; // 512
    float* sm_wacc = sm_gr   + 512; // 8 * 640 = 5120
    float* sm_db   = sm_wacc + 8 * 640; // 256

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int g_swz0 = ((g & 3) << 3) | (g & 4);

    for (int idx = tid; idx < 1024; idx += 256) {
        int row = idx >> 4;
        int c4  = (idx & 15) << 2;
        int dst = swz64_tc(row, c4);
        auto load4 = [&](const float* src, uint32_t* sm) {
            float4 v = reinterpret_cast<const float4*>(src)[idx];
            sm[dst+0]=f32_to_tf32_tc(v.x); sm[dst+1]=f32_to_tf32_tc(v.y);
            sm[dst+2]=f32_to_tf32_tc(v.z); sm[dst+3]=f32_to_tf32_tc(v.w);
        };
        load4(W0, sm_W0); load4(W1p, sm_W1p); load4(W1s, sm_W1s); load4(W1r, sm_W1r);
    }
    if (tid < 64) { sm_b1p[tid]=b1p[tid]; sm_b1s[tid]=b1s[tid]; sm_b1r[tid]=b1r[tid]; }
    if (tid < 192) { sm_Wp[tid]=Wp[tid]; sm_Ws[tid]=Ws[tid]; }
    sm_Wr[tid] = Wr[tid];
    sm_db[tid] = 0.0f;
    for (int i = tid; i < 8 * 640; i += 256) sm_wacc[i] = 0.0f;

    float* my_dWp = sm_wacc + warp_id * 640;
    float* my_dWs = my_dWp + 192;
    float* my_dWr = my_dWs + 192;

    const int m_base = (warp_id >> 1) * 16;
    const int n_base = (warp_id & 1) * 32;
    float acc_dW0[4][4]  = {};
    float acc_dW1p[4][4] = {};
    float acc_dW1s[4][4] = {};
    float acc_dW1r[4][4] = {};

    float reg_dbp0=0, reg_dbp1=0, reg_dbp2=0;
    float reg_dbs0=0, reg_dbs1=0, reg_dbs2=0;
    float reg_dbr0=0, reg_dbr1=0, reg_dbr2=0, reg_dbr3=0;

    __syncthreads();

    uint32_t* sm_h0_w  = sm_h0  + warp_id * 1024;
    uint32_t* sm_dh1_w = sm_dh1 + warp_id * 1024;
    const int total_tiles = (N + BM - 1) / BM;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        int tile_row0 = tile * BM;
        int warp_row0 = tile_row0 + warp_id * 16;

        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            int f4_idx = s * 32 + lane;
            int r = f4_idx >> 4;
            int c4 = (f4_idx & 15) << 2;
            int gr_row = warp_row0 + r;
            float4 v = (gr_row < N) ? reinterpret_cast<const float4*>(h_relu + (size_t)gr_row * 64)[c4 >> 2] : make_float4(0,0,0,0);
            int dst = swz64_tc(r, c4);
            sm_h0_w[dst+0]=f32_to_tf32_tc(v.x); sm_h0_w[dst+1]=f32_to_tf32_tc(v.y);
            sm_h0_w[dst+2]=f32_to_tf32_tc(v.z); sm_h0_w[dst+3]=f32_to_tf32_tc(v.w);
        }
        if (tid < 128) {
            int gr_row = tile_row0 + tid;
            if (gr_row < N) {
                float p0 = gp[gr_row*3+0], p1 = gp[gr_row*3+1], p2 = gp[gr_row*3+2];
                sm_gp[tid*3+0] = p0; sm_gp[tid*3+1] = p1; sm_gp[tid*3+2] = p2;
                float s0 = gs[gr_row*3+0] * out_s[gr_row*3+0];
                float s1 = gs[gr_row*3+1] * out_s[gr_row*3+1];
                float s2 = gs[gr_row*3+2] * out_s[gr_row*3+2];
                sm_gs[tid*3+0] = s0; sm_gs[tid*3+1] = s1; sm_gs[tid*3+2] = s2;
                d_sca_b[gr_row*3+0] = s0; d_sca_b[gr_row*3+1] = s1; d_sca_b[gr_row*3+2] = s2;

                float r0 = out_r[gr_row*4+0], r1 = out_r[gr_row*4+1], r2 = out_r[gr_row*4+2], r3 = out_r[gr_row*4+3];
                float g0 = gr[gr_row*4+0],    g1 = gr[gr_row*4+1],    g2 = gr[gr_row*4+2],    g3 = gr[gr_row*4+3];
                float dot = g0*r0 + g1*r1 + g2*r2 + g3*r3;
                float inv_n = rot_inv_norm[gr_row];
                float dr0 = (g0 - dot*r0)*inv_n, dr1 = (g1 - dot*r1)*inv_n, dr2 = (g2 - dot*r2)*inv_n, dr3 = (g3 - dot*r3)*inv_n;
                sm_gr[tid*4+0] = dr0; sm_gr[tid*4+1] = dr1; sm_gr[tid*4+2] = dr2; sm_gr[tid*4+3] = dr3;
                d_rot_b[gr_row*4+0] = dr0; d_rot_b[gr_row*4+1] = dr1; d_rot_b[gr_row*4+2] = dr2; d_rot_b[gr_row*4+3] = dr3;

                float oo = out_o[gr_row];
                d_opa_b[gr_row] = go[gr_row] * oo * (1.0f - oo);

                reg_dbp0 += p0; reg_dbp1 += p1; reg_dbp2 += p2;
                reg_dbs0 += s0; reg_dbs1 += s1; reg_dbs2 += s2;
                reg_dbr0 += dr0; reg_dbr1 += dr1; reg_dbr2 += dr2; reg_dbr3 += dr3;
            } else {
                sm_gp[tid*3+0]=0; sm_gp[tid*3+1]=0; sm_gp[tid*3+2]=0;
                sm_gs[tid*3+0]=0; sm_gs[tid*3+1]=0; sm_gs[tid*3+2]=0;
                sm_gr[tid*4+0]=0; sm_gr[tid*4+1]=0; sm_gr[tid*4+2]=0; sm_gr[tid*4+3]=0;
            }
        }
        __syncthreads();

        float d_h_relu[8][4] = {};
        int r0_local = warp_id * 16 + g;
        int r1_local = r0_local + 8;
        auto red_g = [](float v) {
            v += __shfl_xor_sync(0xffffffff, v, 4);
            v += __shfl_xor_sync(0xffffffff, v, 8);
            v += __shfl_xor_sync(0xffffffff, v, 16);
            return v;
        };

        auto process_head3 = [&](const uint32_t* sm_W1, const float* sm_b1, const float* sm_Wh,
                                 const float* sm_gh, float* my_dWh, float* sm_db1, float acc_dW1[4][4]) {
            float h1[8][4];
            gemm_16x64x64_nt_bias_tc<4>(sm_h0_w, sm_W1, sm_b1, h1, g, t);
            float g0_0 = sm_gh[r0_local*3+0], g0_1 = sm_gh[r0_local*3+1], g0_2 = sm_gh[r0_local*3+2];
            float g1_0 = sm_gh[r1_local*3+0], g1_1 = sm_gh[r1_local*3+1], g1_2 = sm_gh[r1_local*3+2];
            #pragma unroll
            for (int nb = 0; nb < 8; ++nb) {
                int c0 = nb * 8 + 2 * t;
                int c1 = c0 + 1;
                float a0 = fmaxf(0.0f, h1[nb][0]), a1 = fmaxf(0.0f, h1[nb][1]);
                float a2 = fmaxf(0.0f, h1[nb][2]), a3 = fmaxf(0.0f, h1[nb][3]);
                float dw00 = red_g(g0_0*a0 + g1_0*a2), dw01 = red_g(g0_0*a1 + g1_0*a3);
                float dw10 = red_g(g0_1*a0 + g1_1*a2), dw11 = red_g(g0_1*a1 + g1_1*a3);
                float dw20 = red_g(g0_2*a0 + g1_2*a2), dw21 = red_g(g0_2*a1 + g1_2*a3);

                float w00 = sm_Wh[0*64+c0], w10 = sm_Wh[1*64+c0], w20 = sm_Wh[2*64+c0];
                float w01 = sm_Wh[0*64+c1], w11 = sm_Wh[1*64+c1], w21 = sm_Wh[2*64+c1];
                float d0 = (h1[nb][0] > 0.0f) ? (g0_0*w00 + g0_1*w10 + g0_2*w20) : 0.0f;
                float d1 = (h1[nb][1] > 0.0f) ? (g0_0*w01 + g0_1*w11 + g0_2*w21) : 0.0f;
                float d2 = (h1[nb][2] > 0.0f) ? (g1_0*w00 + g1_1*w10 + g1_2*w20) : 0.0f;
                float d3 = (h1[nb][3] > 0.0f) ? (g1_0*w01 + g1_1*w11 + g1_2*w21) : 0.0f;

                float db_ev = red_g(d0 + d2);
                float db_od = red_g(d1 + d3);
                if (g == 0) {
                    my_dWh[0*64+c0] += dw00; my_dWh[0*64+c1] += dw01;
                    my_dWh[1*64+c0] += dw10; my_dWh[1*64+c1] += dw11;
                    my_dWh[2*64+c0] += dw20; my_dWh[2*64+c1] += dw21;
                    atomicAdd(&sm_db1[c0], db_ev); atomicAdd(&sm_db1[c1], db_od);
                }
                int cs_ev = c0 ^ g_swz0;
                int cs_od = c1 ^ g_swz0;
                sm_dh1_w[(g << 6) | cs_ev]       = f32_to_tf32_tc(d0);
                sm_dh1_w[(g << 6) | cs_od]       = f32_to_tf32_tc(d1);
                sm_dh1_w[((g + 8) << 6) | cs_ev] = f32_to_tf32_tc(d2);
                sm_dh1_w[((g + 8) << 6) | cs_od] = f32_to_tf32_tc(d3);
            }
            __syncthreads();
            gemm_16x64x64_nn_accum_tc<4>(sm_dh1_w, sm_W1, d_h_relu, g, t);
            gemm_dw_16x32x128_accum_tc<4>(sm_dh1, sm_h0, m_base, n_base, acc_dW1, g, t);
            __syncthreads();
        };

        process_head3(sm_W1p, sm_b1p, sm_Wp, sm_gp, my_dWp, sm_db + 64,  acc_dW1p);
        process_head3(sm_W1s, sm_b1s, sm_Ws, sm_gs, my_dWs, sm_db + 128, acc_dW1s);

        // Rot head
        {
            float h1[8][4];
            gemm_16x64x64_nt_bias_tc<4>(sm_h0_w, sm_W1r, sm_b1r, h1, g, t);
            float g0_0=sm_gr[r0_local*4+0], g0_1=sm_gr[r0_local*4+1], g0_2=sm_gr[r0_local*4+2], g0_3=sm_gr[r0_local*4+3];
            float g1_0=sm_gr[r1_local*4+0], g1_1=sm_gr[r1_local*4+1], g1_2=sm_gr[r1_local*4+2], g1_3=sm_gr[r1_local*4+3];
            #pragma unroll
            for (int nb = 0; nb < 8; ++nb) {
                int c0 = nb * 8 + 2 * t;
                int c1 = c0 + 1;
                float a0 = fmaxf(0.0f, h1[nb][0]), a1 = fmaxf(0.0f, h1[nb][1]);
                float a2 = fmaxf(0.0f, h1[nb][2]), a3 = fmaxf(0.0f, h1[nb][3]);
                float dw00=red_g(g0_0*a0+g1_0*a2), dw01=red_g(g0_0*a1+g1_0*a3);
                float dw10=red_g(g0_1*a0+g1_1*a2), dw11=red_g(g0_1*a1+g1_1*a3);
                float dw20=red_g(g0_2*a0+g1_2*a2), dw21=red_g(g0_2*a1+g1_2*a3);
                float dw30=red_g(g0_3*a0+g1_3*a2), dw31=red_g(g0_3*a1+g1_3*a3);

                float w00=sm_Wr[0*64+c0], w10=sm_Wr[1*64+c0], w20=sm_Wr[2*64+c0], w30=sm_Wr[3*64+c0];
                float w01=sm_Wr[0*64+c1], w11=sm_Wr[1*64+c1], w21=sm_Wr[2*64+c1], w31=sm_Wr[3*64+c1];
                float d0 = (h1[nb][0] > 0.0f) ? (g0_0*w00 + g0_1*w10 + g0_2*w20 + g0_3*w30) : 0.0f;
                float d1 = (h1[nb][1] > 0.0f) ? (g0_0*w01 + g0_1*w11 + g0_2*w21 + g0_3*w31) : 0.0f;
                float d2 = (h1[nb][2] > 0.0f) ? (g1_0*w00 + g1_1*w10 + g1_2*w20 + g1_3*w30) : 0.0f;
                float d3 = (h1[nb][3] > 0.0f) ? (g1_0*w01 + g1_1*w11 + g1_2*w21 + g1_3*w31) : 0.0f;

                float db_ev = red_g(d0 + d2);
                float db_od = red_g(d1 + d3);
                if (g == 0) {
                    my_dWr[0*64+c0] += dw00; my_dWr[0*64+c1] += dw01;
                    my_dWr[1*64+c0] += dw10; my_dWr[1*64+c1] += dw11;
                    my_dWr[2*64+c0] += dw20; my_dWr[2*64+c1] += dw21;
                    my_dWr[3*64+c0] += dw30; my_dWr[3*64+c1] += dw31;
                    atomicAdd(&sm_db[192+c0], db_ev); atomicAdd(&sm_db[192+c1], db_od);
                }
                int cs_ev = c0 ^ g_swz0;
                int cs_od = c1 ^ g_swz0;
                sm_dh1_w[(g << 6) | cs_ev]       = f32_to_tf32_tc(d0);
                sm_dh1_w[(g << 6) | cs_od]       = f32_to_tf32_tc(d1);
                sm_dh1_w[((g + 8) << 6) | cs_ev] = f32_to_tf32_tc(d2);
                sm_dh1_w[((g + 8) << 6) | cs_od] = f32_to_tf32_tc(d3);
            }
            __syncthreads();
            gemm_16x64x64_nn_accum_tc<4>(sm_dh1_w, sm_W1r, d_h_relu, g, t);
            gemm_dw_16x32x128_accum_tc<4>(sm_dh1, sm_h0, m_base, n_base, acc_dW1r, g, t);
            __syncthreads();
        }

        // Layer 0 ReLU backward + db0 + d_grid + dW0
        {
            #pragma unroll
            for (int nb = 0; nb < 8; ++nb) {
                int c0 = nb * 8 + 2 * t;
                int c1 = c0 + 1;
                int cs_ev = c0 ^ g_swz0;
                int cs_od = c1 ^ g_swz0;
                float h00 = __uint_as_float(sm_h0_w[(g << 6) | cs_ev]);
                float h01 = __uint_as_float(sm_h0_w[(g << 6) | cs_od]);
                float h10 = __uint_as_float(sm_h0_w[((g + 8) << 6) | cs_ev]);
                float h11 = __uint_as_float(sm_h0_w[((g + 8) << 6) | cs_od]);
                float gi0 = (h00 > 0.0f) ? d_h_relu[nb][0] : 0.0f;
                float gi1 = (h01 > 0.0f) ? d_h_relu[nb][1] : 0.0f;
                float gi2 = (h10 > 0.0f) ? d_h_relu[nb][2] : 0.0f;
                float gi3 = (h11 > 0.0f) ? d_h_relu[nb][3] : 0.0f;
                float db_ev = red_g(gi0 + gi2);
                float db_od = red_g(gi1 + gi3);
                if (g == 0) {
                    atomicAdd(&sm_db[c0], db_ev);
                    atomicAdd(&sm_db[c1], db_od);
                }
                sm_dh1_w[(g << 6) | cs_ev]       = f32_to_tf32_tc(gi0);
                sm_dh1_w[(g << 6) | cs_od]       = f32_to_tf32_tc(gi1);
                sm_dh1_w[((g + 8) << 6) | cs_ev] = f32_to_tf32_tc(gi2);
                sm_dh1_w[((g + 8) << 6) | cs_od] = f32_to_tf32_tc(gi3);
            }
            __syncwarp();
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                int f4_idx = s * 32 + lane;
                int r = f4_idx >> 4;
                int c4 = (f4_idx & 15) << 2;
                int gr_row = warp_row0 + r;
                float4 v = (gr_row < N) ? reinterpret_cast<const float4*>(grid_feat + (size_t)gr_row * 64)[c4 >> 2] : make_float4(0,0,0,0);
                int dst = swz64_tc(r, c4);
                sm_h0_w[dst+0]=f32_to_tf32_tc(v.x); sm_h0_w[dst+1]=f32_to_tf32_tc(v.y);
                sm_h0_w[dst+2]=f32_to_tf32_tc(v.z); sm_h0_w[dst+3]=f32_to_tf32_tc(v.w);
            }
            __syncthreads();

            float dg[8][4] = {};
            gemm_16x64x64_nn_accum_tc<4>(sm_dh1_w, sm_W0, dg, g, t);
            int gr0 = warp_row0 + g;
            int gr1 = warp_row0 + g + 8;
            #pragma unroll
            for (int nb = 0; nb < 8; ++nb) {
                if (gr0 < N) reinterpret_cast<float2*>(d_grid + (size_t)gr0 * 64)[nb * 4 + t] = make_float2(dg[nb][0], dg[nb][1]);
                if (gr1 < N) reinterpret_cast<float2*>(d_grid + (size_t)gr1 * 64)[nb * 4 + t] = make_float2(dg[nb][2], dg[nb][3]);
            }
            gemm_dw_16x32x128_accum_tc<4>(sm_dh1, sm_h0, m_base, n_base, acc_dW0, g, t);
            __syncthreads();
        }
    }

    auto flush_dw = [&](float acc[4][4], float* dst) {
        int r0 = m_base + g, r1 = r0 + 8;
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            int c0 = n_base + nb * 8 + 2 * t;
            atomicAdd(&dst[r0 * 64 + c0 + 0], acc[nb][0]);
            atomicAdd(&dst[r0 * 64 + c0 + 1], acc[nb][1]);
            atomicAdd(&dst[r1 * 64 + c0 + 0], acc[nb][2]);
            atomicAdd(&dst[r1 * 64 + c0 + 1], acc[nb][3]);
        }
    };
    flush_dw(acc_dW0, dW0); flush_dw(acc_dW1p, dW1p); flush_dw(acc_dW1s, dW1s); flush_dw(acc_dW1r, dW1r);

    for (int i = tid; i < 192; i += 256) {
        float sp = 0, ss = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { sp += sm_wacc[w*640 + i]; ss += sm_wacc[w*640 + 192 + i]; }
        atomicAdd(&dWp[i], sp); atomicAdd(&dWs[i], ss);
    }
    {
        float sr = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sr += sm_wacc[w*640 + 384 + tid];
        atomicAdd(&dWr[tid], sr);
    }
    if (tid < 64) {
        atomicAdd(&db0[tid],  sm_db[tid]);
        atomicAdd(&db1p[tid], sm_db[64 + tid]);
        atomicAdd(&db1s[tid], sm_db[128 + tid]);
        atomicAdd(&db1r[tid], sm_db[192 + tid]);
    }
    if (tid < 128) {
        auto wr = [](float v) {
            for (int o = 16; o >= 1; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
            return v;
        };
        reg_dbp0=wr(reg_dbp0); reg_dbp1=wr(reg_dbp1); reg_dbp2=wr(reg_dbp2);
        reg_dbs0=wr(reg_dbs0); reg_dbs1=wr(reg_dbs1); reg_dbs2=wr(reg_dbs2);
        reg_dbr0=wr(reg_dbr0); reg_dbr1=wr(reg_dbr1); reg_dbr2=wr(reg_dbr2); reg_dbr3=wr(reg_dbr3);
        if (lane == 0) {
            atomicAdd(&dbp[0], reg_dbp0); atomicAdd(&dbp[1], reg_dbp1); atomicAdd(&dbp[2], reg_dbp2);
            atomicAdd(&dbs[0], reg_dbs0); atomicAdd(&dbs[1], reg_dbs1); atomicAdd(&dbs[2], reg_dbs2);
            atomicAdd(&dbr[0], reg_dbr0); atomicAdd(&dbr[1], reg_dbr1); atomicAdd(&dbr[2], reg_dbr2); atomicAdd(&dbr[3], reg_dbr3);
        }
    }
}

struct FusedHexPlaneDeformActDirectTCCppFn : public torch::autograd::Function<FusedHexPlaneDeformActDirectTCCppFn> {
    static torch::autograd::variable_list forward(
        torch::autograd::AutogradContext* ctx,
        const torch::Tensor& graph_anchor,
        const TensorVecPack& base_pack,   // [pts, sca, rot, opa, aabb]
        const TensorVecPack& mlp_pack,    // [W0, b0, W1p, b1p, W1s, b1s, W1r, b1r, Wp, bp, Ws, bs, Wr, br]
        const TensorVecPack& grids_pack,  // [12 grids]
        double t_scalar,
        const std::vector<int64_t>& dims_flat,
        bool use_v4_768
    ) {
        (void)graph_anchor;
        const auto& pts_c  = base_pack.vec[0];
        const auto& sca_b  = base_pack.vec[1];
        const auto& rot_b  = base_pack.vec[2];
        const auto& opa_b  = base_pack.vec[3];
        const auto& aabb_c = base_pack.vec[4];
        const auto& W0  = mlp_pack.vec[0];  const auto& b0  = mlp_pack.vec[1];
        const auto& W1p = mlp_pack.vec[2];  const auto& b1p = mlp_pack.vec[3];
        const auto& W1s = mlp_pack.vec[4];  const auto& b1s = mlp_pack.vec[5];
        const auto& W1r = mlp_pack.vec[6];  const auto& b1r = mlp_pack.vec[7];
        const auto& Wp  = mlp_pack.vec[8];  const auto& bp  = mlp_pack.vec[9];
        const auto& Ws  = mlp_pack.vec[10]; const auto& bs  = mlp_pack.vec[11];
        const auto& Wr  = mlp_pack.vec[12]; const auto& br  = mlp_pack.vec[13];

        auto hp_res = fused_hexplane_forward_v3(pts_c, aabb_c, t_scalar, grids_pack.vec);
        auto grid_feature = hp_res[0];
        auto saved_buf = hp_res[1];

        int N = (int)pts_c.size(0);
        auto opts = pts_c.options();
        auto stream = at::cuda::getCurrentCUDAStream();

        auto h_relu       = torch::empty({N, 64}, opts);
        auto out_p        = torch::empty({N, 3}, opts);
        auto out_s        = torch::empty({N, 3}, opts);
        auto out_r        = torch::empty({N, 4}, opts);
        auto rot_inv_norm = torch::empty({N}, opts);
        auto out_o        = torch::empty({N, 1}, opts);

        if (N > 0) {
            constexpr size_t fwd_smem = (16384 + 128 * 64 + 256 + 640 + 16) * sizeof(uint32_t);
            static bool fwd_attr_set = false;
            if (!fwd_attr_set) {
                cudaFuncSetAttribute(fused_deform_mlp_heads_act_fwd_tc_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fwd_smem);
                fwd_attr_set = true;
            }
            fused_deform_mlp_heads_act_fwd_tc_kernel<<<108, 256, fwd_smem, stream>>>(
                grid_feature.data_ptr<float>(),
                pts_c.data_ptr<float>(), sca_b.data_ptr<float>(), rot_b.data_ptr<float>(), opa_b.data_ptr<float>(),
                W0.data_ptr<float>(),  b0.data_ptr<float>(),
                W1p.data_ptr<float>(), b1p.data_ptr<float>(),
                W1s.data_ptr<float>(), b1s.data_ptr<float>(),
                W1r.data_ptr<float>(), b1r.data_ptr<float>(),
                Wp.data_ptr<float>(),  bp.data_ptr<float>(),
                Ws.data_ptr<float>(),  bs.data_ptr<float>(),
                Wr.data_ptr<float>(),  br.data_ptr<float>(),
                h_relu.data_ptr<float>(),
                out_p.data_ptr<float>(), out_s.data_ptr<float>(), out_r.data_ptr<float>(),
                rot_inv_norm.data_ptr<float>(), out_o.data_ptr<float>(),
                N
            );
        }

        ctx->saved_data["t_scalar"] = t_scalar;
        ctx->saved_data["dims_flat"] = dims_flat;
        ctx->saved_data["use_v4_768"] = use_v4_768;
        ctx->saved_data["n_grids"] = (int64_t)grids_pack.vec.size();

        torch::autograd::variable_list to_save;
        to_save.reserve(26 + grids_pack.vec.size());
        for (const auto& t : base_pack.vec) to_save.push_back(t);  // 0..4
        for (const auto& t : mlp_pack.vec)  to_save.push_back(t);  // 5..18
        to_save.push_back(saved_buf);     // 19
        to_save.push_back(grid_feature);  // 20
        to_save.push_back(h_relu);        // 21
        to_save.push_back(out_s);         // 22
        to_save.push_back(out_r);         // 23
        to_save.push_back(rot_inv_norm);  // 24
        to_save.push_back(out_o);         // 25
        for (const auto& g : grids_pack.vec) to_save.push_back(g); // 26..
        ctx->save_for_backward(to_save);

        return {out_p, out_s, out_r, out_o};
    }

    static torch::autograd::variable_list backward(
        torch::autograd::AutogradContext* ctx,
        torch::autograd::variable_list grad_outputs
    ) {
        auto saved = ctx->get_saved_variables();
        const auto& pts_c  = saved[0];
        const auto& sca_b  = saved[1];
        const auto& rot_b  = saved[2];
        const auto& opa_b  = saved[3];
        const auto& aabb_c = saved[4];

        const auto& W0  = saved[5];  const auto& b0  = saved[6];
        const auto& W1p = saved[7];  const auto& b1p = saved[8];
        const auto& W1s = saved[9];  const auto& b1s = saved[10];
        const auto& W1r = saved[11]; const auto& b1r = saved[12];
        const auto& Wp  = saved[13]; const auto& bp  = saved[14];
        const auto& Ws  = saved[15]; const auto& bs  = saved[16];
        const auto& Wr  = saved[17]; const auto& br  = saved[18];

        const auto& saved_buf    = saved[19];
        const auto& grid_feature = saved[20];
        const auto& h_relu       = saved[21];
        const auto& out_s        = saved[22];
        const auto& out_r        = saved[23];
        const auto& rot_inv_norm = saved[24];
        const auto& out_o        = saved[25];

        int64_t n_grids = ctx->saved_data["n_grids"].toInt();
        std::vector<torch::Tensor> grids_flat(saved.begin() + 26, saved.begin() + 26 + n_grids);

        const auto& gp = grad_outputs[0].is_contiguous() ? grad_outputs[0] : grad_outputs[0].contiguous();
        const auto& gs = grad_outputs[1].is_contiguous() ? grad_outputs[1] : grad_outputs[1].contiguous();
        const auto& gr = grad_outputs[2].is_contiguous() ? grad_outputs[2] : grad_outputs[2].contiguous();
        const auto& go = grad_outputs[3].is_contiguous() ? grad_outputs[3] : grad_outputs[3].contiguous();

        int N = (int)pts_c.size(0);
        auto opts = pts_c.options();
        auto stream = at::cuda::getCurrentCUDAStream();

        auto d_grid  = torch::empty({N, 64}, opts);
        auto d_sca_b = torch::empty({N, 3}, opts);
        auto d_rot_b = torch::empty({N, 4}, opts);
        auto d_opa_b = torch::empty({N, 1}, opts);

        constexpr int64_t PACKED_W_FLOATS = 17290;
        auto wg_pack = torch::empty({PACKED_W_FLOATS}, opts);
        cudaMemsetAsync(wg_pack.data_ptr<float>(), 0, PACKED_W_FLOATS * sizeof(float), stream);

        float* wp = wg_pack.data_ptr<float>();
        if (N > 0) {
            constexpr size_t bwd_smem = (32768 + 192 + 640 + 1280 + 8 * 640 + 256) * sizeof(uint32_t);
            static bool bwd_attr_set = false;
            if (!bwd_attr_set) {
                cudaFuncSetAttribute(fused_deform_mlp_heads_act_bwd_tc_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bwd_smem);
                bwd_attr_set = true;
            }
            fused_deform_mlp_heads_act_bwd_tc_kernel<<<108, 256, bwd_smem, stream>>>(
                grid_feature.data_ptr<float>(), h_relu.data_ptr<float>(),
                gp.data_ptr<float>(), gs.data_ptr<float>(), gr.data_ptr<float>(), go.data_ptr<float>(),
                out_s.data_ptr<float>(), out_r.data_ptr<float>(), rot_inv_norm.data_ptr<float>(), out_o.data_ptr<float>(),
                W0.data_ptr<float>(),
                W1p.data_ptr<float>(), b1p.data_ptr<float>(),
                W1s.data_ptr<float>(), b1s.data_ptr<float>(),
                W1r.data_ptr<float>(), b1r.data_ptr<float>(),
                Wp.data_ptr<float>(), Ws.data_ptr<float>(), Wr.data_ptr<float>(),
                d_grid.data_ptr<float>(), d_sca_b.data_ptr<float>(), d_rot_b.data_ptr<float>(), d_opa_b.data_ptr<float>(),
                wp + 0,     wp + 16384, // dW0,  db0
                wp + 4096,  wp + 16448, // dW1p, db1p
                wp + 8192,  wp + 16512, // dW1s, db1s
                wp + 12288, wp + 16576, // dW1r, db1r
                wp + 16640, wp + 17280, // dWp,  dbp
                wp + 16832, wp + 17283, // dWs,  dbs
                wp + 17024, wp + 17286, // dWr,  dbr
                N
            );
        }

        double t_scalar = ctx->saved_data["t_scalar"].toDouble();
        auto dims_flat = ctx->saved_data["dims_flat"].toIntVector();
        bool use_v4_768 = ctx->saved_data["use_v4_768"].toBool();

        auto d_pts = fused_hexplane_backward_v4_direct(
            d_grid, pts_c, aabb_c, t_scalar, dims_flat, saved_buf, grids_flat, use_v4_768
        );
        d_pts.add_(gp);

        accum_leaf_grad(pts_c, d_pts);
        accum_leaf_grad(sca_b, d_sca_b);
        accum_leaf_grad(rot_b, d_rot_b);
        accum_leaf_grad(opa_b, d_opa_b);
        accum_leaf_grad(W0,  wg_pack.narrow(0, 0,     4096).view({64, 64}));
        accum_leaf_grad(b0,  wg_pack.narrow(0, 16384, 64));
        accum_leaf_grad(W1p, wg_pack.narrow(0, 4096,  4096).view({64, 64}));
        accum_leaf_grad(b1p, wg_pack.narrow(0, 16448, 64));
        accum_leaf_grad(W1s, wg_pack.narrow(0, 8192,  4096).view({64, 64}));
        accum_leaf_grad(b1s, wg_pack.narrow(0, 16512, 64));
        accum_leaf_grad(W1r, wg_pack.narrow(0, 12288, 4096).view({64, 64}));
        accum_leaf_grad(b1r, wg_pack.narrow(0, 16576, 64));
        accum_leaf_grad(Wp,  wg_pack.narrow(0, 16640, 192).view({3, 64}));
        accum_leaf_grad(bp,  wg_pack.narrow(0, 17280, 3));
        accum_leaf_grad(Ws,  wg_pack.narrow(0, 16832, 192).view({3, 64}));
        accum_leaf_grad(bs,  wg_pack.narrow(0, 17283, 3));
        accum_leaf_grad(Wr,  wg_pack.narrow(0, 17024, 256).view({4, 64}));
        accum_leaf_grad(br,  wg_pack.narrow(0, 17286, 4));

        torch::Tensor undef;
        return {undef, undef, undef, undef, undef, undef, undef};
    }
};


// =========================================================================
// Part 8: Generalized W=128, IN_DIM=48 Persistent TF32 Tensor-Core MLP
// + 3 Heads + Gaussian Activations (Forward & Backward, Zero Weight Reload,
//   Zero-Add Multi-View Direct-Grad Accumulation, BM=128 Fwd Reuse)
// + Batch-2 Fused L1 Loss & Densification Stats
// =========================================================================

__device__ __forceinline__ int swz128_tc(int row, int col) {
    return (row << 7) | (col ^ (((row & 3) << 3) | (row & 4)));
}

// Kernel F1: Layer 0 [N, 48] @ W0[128, 48]^T + b0 -> ReLU -> h_relu[N, 128]
__global__ void __launch_bounds__(256, 2)
fused_deform_l0_w128_in48_fwd_tc_kernel(
    const float* __restrict__ grid_feat, // [N, 48]
    const float* __restrict__ W0,        // [128, 48]
    const float* __restrict__ b0,        // [128]
    float* __restrict__ h_relu_out,      // [N, 128]
    int N
) {
    constexpr int BM = 64;
    extern __shared__ uint32_t smem_f1[];
    uint32_t* sm_W0 = smem_f1;              // [128, 64] = 8192 u32 (32 KB)
    uint32_t* sm_A  = sm_W0 + 8192;         // [64, 64]  = 4096 u32 (16 KB)
    float* sm_b0    = reinterpret_cast<float*>(sm_A + 4096); // 128 floats

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int strip_id = warp_id >> 1;
    const int col_half = warp_id & 1;
    const int g_swz0 = ((g & 3) << 3) | (g & 4);

    for (int idx = tid; idx < 1536; idx += 256) {
        int row = idx / 12;
        int c4  = (idx - row * 12) << 2;
        float4 v = reinterpret_cast<const float4*>(W0)[idx];
        int dst = swz64_tc(row, c4);
        sm_W0[dst+0] = f32_to_tf32_tc(v.x);
        sm_W0[dst+1] = f32_to_tf32_tc(v.y);
        sm_W0[dst+2] = f32_to_tf32_tc(v.z);
        sm_W0[dst+3] = f32_to_tf32_tc(v.w);
    }
    if (tid < 128) sm_b0[tid] = b0[tid];
    __syncthreads();

    uint32_t* sm_A_strip = sm_A + strip_id * 1024;
    const int n_off = col_half * 64;
    const int total_tiles = (N + BM - 1) / BM;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        int tile_row0 = tile * BM;
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            int idx = s * 256 + tid;
            int r = idx / 12;
            int c4 = (idx - r * 12) << 2;
            int gr = tile_row0 + r;
            float4 v = (gr < N) ? reinterpret_cast<const float4*>(grid_feat + (size_t)gr * 48)[c4 >> 2] : make_float4(0,0,0,0);
            int dst = swz64_tc(r, c4);
            sm_A[dst+0] = f32_to_tf32_tc(v.x);
            sm_A[dst+1] = f32_to_tf32_tc(v.y);
            sm_A[dst+2] = f32_to_tf32_tc(v.z);
            sm_A[dst+3] = f32_to_tf32_tc(v.w);
        }
        __syncthreads();

        float c[8][4];
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            float b_ev = sm_b0[n_off + nb * 8 + 2 * t + 0];
            float b_od = sm_b0[n_off + nb * 8 + 2 * t + 1];
            c[nb][0] = b_ev; c[nb][1] = b_od;
            c[nb][2] = b_ev; c[nb][3] = b_od;
        }
        #pragma unroll 6
        for (int kb = 0; kb < 6; ++kb) {
            int k0 = kb * 8 + t;
            int k1 = k0 + 4;
            int k0s = k0 ^ g_swz0;
            int k1s = k1 ^ g_swz0;
            uint32_t a0 = sm_A_strip[(g << 6) | k0s];
            uint32_t a1 = sm_A_strip[((g + 8) << 6) | k0s];
            uint32_t a2 = sm_A_strip[(g << 6) | k1s];
            uint32_t a3 = sm_A_strip[((g + 8) << 6) | k1s];
            #pragma unroll
            for (int nb = 0; nb < 8; ++nb) {
                int n_row = n_off + nb * 8 + g;
                uint32_t b0_v = sm_W0[(n_row << 6) | k0s];
                uint32_t b1_v = sm_W0[(n_row << 6) | k1s];
                mma_m16n8k8_tf32_tc(
                    c[nb][0], c[nb][1], c[nb][2], c[nb][3],
                    a0, a1, a2, a3, b0_v, b1_v,
                    c[nb][0], c[nb][1], c[nb][2], c[nb][3]
                );
            }
        }

        int gr0 = tile_row0 + strip_id * 16 + g;
        int gr1 = gr0 + 8;
        int f2_base = col_half * 32;
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            float v0 = fmaxf(0.0f, c[nb][0]), v1 = fmaxf(0.0f, c[nb][1]);
            float v2 = fmaxf(0.0f, c[nb][2]), v3 = fmaxf(0.0f, c[nb][3]);
            if (gr0 < N) reinterpret_cast<float2*>(h_relu_out + (size_t)gr0 * 128)[f2_base + nb * 4 + t] = make_float2(v0, v1);
            if (gr1 < N) reinterpret_cast<float2*>(h_relu_out + (size_t)gr1 * 128)[f2_base + nb * 4 + t] = make_float2(v2, v3);
        }
        __syncthreads();
    }
}

// Kernel F2: 3 Independent Heads + Gaussian Activations, grid = (36, 3), BM = 128 (2x sm_W1 reuse!)
__global__ void __launch_bounds__(256, 1)
fused_deform_heads_act_w128_fwd_tc_kernel(
    const float* __restrict__ h_relu,
    const float* __restrict__ pts,
    const float* __restrict__ sca_b,
    const float* __restrict__ rot_b,
    const float* __restrict__ opa_b,
    const float* __restrict__ W1p, const float* __restrict__ b1p,
    const float* __restrict__ W1s, const float* __restrict__ b1s,
    const float* __restrict__ W1r, const float* __restrict__ b1r,
    const float* __restrict__ Wp,  const float* __restrict__ bp,
    const float* __restrict__ Ws,  const float* __restrict__ bs,
    const float* __restrict__ Wr,  const float* __restrict__ br,
    float* __restrict__ out_p,
    float* __restrict__ out_s,
    float* __restrict__ out_r,
    float* __restrict__ rot_inv_norm,
    float* __restrict__ out_o,
    int N
) {
    constexpr int BM = 128;
    extern __shared__ uint32_t smem_f2[];
    uint32_t* sm_W1 = smem_f2;              // [128, 128] = 16384 u32 (64 KB)
    uint32_t* sm_h0 = sm_W1 + 16384;        // [128, 128] = 16384 u32 (64 KB)
    float* sm_b1    = reinterpret_cast<float*>(sm_h0 + 16384); // 128 floats
    float* sm_W2    = sm_b1 + 128;          // 512 floats
    float* sm_b2    = sm_W2 + 512;          // 4 floats
    float* sm_half  = sm_b2 + 4;            // [128, 4] = 512 floats

    const int head = blockIdx.y;
    const float* W1_g = (head == 0) ? W1p : ((head == 1) ? W1s : W1r);
    const float* b1_g = (head == 0) ? b1p : ((head == 1) ? b1s : b1r);
    const float* W2_g = (head == 0) ? Wp  : ((head == 1) ? Ws  : Wr);
    const float* b2_g = (head == 0) ? bp  : ((head == 1) ? bs  : br);
    const int out_c = (head == 2) ? 4 : 3;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int strip_id = warp_id >> 1; // 0..3 (each strip covers 32 rows = 2 M-tiles of 16!)
    const int col_half = warp_id & 1;  // 0..1
    const int g_swz0 = ((g & 3) << 3) | (g & 4);
    const int n_off = col_half * 64;

    for (int idx = tid; idx < 4096; idx += 256) {
        int row = idx >> 5;
        int c4  = (idx & 31) << 2;
        float4 v = reinterpret_cast<const float4*>(W1_g)[idx];
        int dst = swz128_tc(row, c4);
        sm_W1[dst+0] = f32_to_tf32_tc(v.x);
        sm_W1[dst+1] = f32_to_tf32_tc(v.y);
        sm_W1[dst+2] = f32_to_tf32_tc(v.z);
        sm_W1[dst+3] = f32_to_tf32_tc(v.w);
    }
    if (tid < 128) sm_b1[tid] = b1_g[tid];
    for (int i = tid; i < out_c * 128; i += 256) sm_W2[i] = W2_g[i];
    if (tid < out_c) sm_b2[tid] = b2_g[tid];
    __syncthreads();

    uint32_t* sm_h0_m0 = sm_h0 + (strip_id * 2) * 2048;
    uint32_t* sm_h0_m1 = sm_h0_m0 + 2048;
    const int total_tiles = (N + BM - 1) / BM;

    auto red4 = [](float v) {
        v += __shfl_xor_sync(0xffffffff, v, 1);
        v += __shfl_xor_sync(0xffffffff, v, 2);
        return v;
    };

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        int tile_row0 = tile * BM;
        // Load h_relu [128, 128] = 4096 float4s -> 16 iters per 256 threads
        #pragma unroll
        for (int s = 0; s < 16; ++s) {
            int idx = s * 256 + tid;
            int r = idx >> 5;
            int c4 = (idx & 31) << 2;
            int gr = tile_row0 + r;
            float4 v = (gr < N) ? reinterpret_cast<const float4*>(h_relu + (size_t)gr * 128)[c4 >> 2] : make_float4(0,0,0,0);
            int dst = swz128_tc(r, c4);
            sm_h0[dst+0] = f32_to_tf32_tc(v.x);
            sm_h0[dst+1] = f32_to_tf32_tc(v.y);
            sm_h0[dst+2] = f32_to_tf32_tc(v.z);
            sm_h0[dst+3] = f32_to_tf32_tc(v.w);
        }
        __syncthreads();

        // 2 M-tiles (32 rows) per warp, sharing sm_W1 loads across both M-tiles!
        float c0_m[8][4], c1_m[8][4];
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            float b_ev = sm_b1[n_off + nb * 8 + 2 * t + 0];
            float b_od = sm_b1[n_off + nb * 8 + 2 * t + 1];
            c0_m[nb][0] = b_ev; c0_m[nb][1] = b_od; c0_m[nb][2] = b_ev; c0_m[nb][3] = b_od;
            c1_m[nb][0] = b_ev; c1_m[nb][1] = b_od; c1_m[nb][2] = b_ev; c1_m[nb][3] = b_od;
        }
        #pragma unroll 4
        for (int kb = 0; kb < 16; ++kb) {
            int k0 = kb * 8 + t;
            int k1 = k0 + 4;
            int k0s = k0 ^ g_swz0;
            int k1s = k1 ^ g_swz0;
            uint32_t a0_0 = sm_h0_m0[(g << 7) | k0s];
            uint32_t a1_0 = sm_h0_m0[((g + 8) << 7) | k0s];
            uint32_t a2_0 = sm_h0_m0[(g << 7) | k1s];
            uint32_t a3_0 = sm_h0_m0[((g + 8) << 7) | k1s];
            uint32_t a0_1 = sm_h0_m1[(g << 7) | k0s];
            uint32_t a1_1 = sm_h0_m1[((g + 8) << 7) | k0s];
            uint32_t a2_1 = sm_h0_m1[(g << 7) | k1s];
            uint32_t a3_1 = sm_h0_m1[((g + 8) << 7) | k1s];
            #pragma unroll
            for (int nb = 0; nb < 8; ++nb) {
                int n_row = n_off + nb * 8 + g;
                uint32_t b0_v = sm_W1[(n_row << 7) | k0s];
                uint32_t b1_v = sm_W1[(n_row << 7) | k1s];
                mma_m16n8k8_tf32_tc(
                    c0_m[nb][0], c0_m[nb][1], c0_m[nb][2], c0_m[nb][3],
                    a0_0, a1_0, a2_0, a3_0, b0_v, b1_v,
                    c0_m[nb][0], c0_m[nb][1], c0_m[nb][2], c0_m[nb][3]
                );
                mma_m16n8k8_tf32_tc(
                    c1_m[nb][0], c1_m[nb][1], c1_m[nb][2], c1_m[nb][3],
                    a0_1, a1_1, a2_1, a3_1, b0_v, b1_v,
                    c1_m[nb][0], c1_m[nb][1], c1_m[nb][2], c1_m[nb][3]
                );
            }
        }

        auto epilogue_m = [&](float c[8][4], int base_loc) {
            int r0_loc = base_loc + g;
            int r1_loc = r0_loc + 8;
            int gr0 = tile_row0 + r0_loc;
            int gr1 = tile_row0 + r1_loc;
            if (head < 2) {
                float y0_0=0,y0_1=0,y0_2=0, y1_0=0,y1_1=0,y1_2=0;
                #pragma unroll
                for (int nb = 0; nb < 8; ++nb) {
                    float a0=fmaxf(0.f,c[nb][0]), a1=fmaxf(0.f,c[nb][1]), a2=fmaxf(0.f,c[nb][2]), a3=fmaxf(0.f,c[nb][3]);
                    int c0 = n_off + nb * 8 + 2 * t, c1 = c0 + 1;
                    y0_0 = fmaf(a0, sm_W2[0*128+c0], fmaf(a1, sm_W2[0*128+c1], y0_0));
                    y0_1 = fmaf(a0, sm_W2[1*128+c0], fmaf(a1, sm_W2[1*128+c1], y0_1));
                    y0_2 = fmaf(a0, sm_W2[2*128+c0], fmaf(a1, sm_W2[2*128+c1], y0_2));
                    y1_0 = fmaf(a2, sm_W2[0*128+c0], fmaf(a3, sm_W2[0*128+c1], y1_0));
                    y1_1 = fmaf(a2, sm_W2[1*128+c0], fmaf(a3, sm_W2[1*128+c1], y1_1));
                    y1_2 = fmaf(a2, sm_W2[2*128+c0], fmaf(a3, sm_W2[2*128+c1], y1_2));
                }
                y0_0=red4(y0_0); y0_1=red4(y0_1); y0_2=red4(y0_2);
                y1_0=red4(y1_0); y1_1=red4(y1_1); y1_2=red4(y1_2);
                if (col_half == 1 && t == 0) {
                    sm_half[r0_loc*4+0]=y0_0; sm_half[r0_loc*4+1]=y0_1; sm_half[r0_loc*4+2]=y0_2;
                    sm_half[r1_loc*4+0]=y1_0; sm_half[r1_loc*4+1]=y1_1; sm_half[r1_loc*4+2]=y1_2;
                }
                __syncthreads();
                if (col_half == 0 && t == 0) {
                    y0_0 += sm_half[r0_loc*4+0] + sm_b2[0];
                    y0_1 += sm_half[r0_loc*4+1] + sm_b2[1];
                    y0_2 += sm_half[r0_loc*4+2] + sm_b2[2];
                    y1_0 += sm_half[r1_loc*4+0] + sm_b2[0];
                    y1_1 += sm_half[r1_loc*4+1] + sm_b2[1];
                    y1_2 += sm_half[r1_loc*4+2] + sm_b2[2];
                    if (head == 0) {
                        if (gr0 < N) { out_p[gr0*3+0]=pts[gr0*3+0]+y0_0; out_p[gr0*3+1]=pts[gr0*3+1]+y0_1; out_p[gr0*3+2]=pts[gr0*3+2]+y0_2; }
                        if (gr1 < N) { out_p[gr1*3+0]=pts[gr1*3+0]+y1_0; out_p[gr1*3+1]=pts[gr1*3+1]+y1_1; out_p[gr1*3+2]=pts[gr1*3+2]+y1_2; }
                    } else {
                        if (gr0 < N) { out_s[gr0*3+0]=expf(sca_b[gr0*3+0]+y0_0); out_s[gr0*3+1]=expf(sca_b[gr0*3+1]+y0_1); out_s[gr0*3+2]=expf(sca_b[gr0*3+2]+y0_2); }
                        if (gr1 < N) { out_s[gr1*3+0]=expf(sca_b[gr1*3+0]+y1_0); out_s[gr1*3+1]=expf(sca_b[gr1*3+1]+y1_1); out_s[gr1*3+2]=expf(sca_b[gr1*3+2]+y1_2); }
                    }
                }
            } else {
                float y0_0=0,y0_1=0,y0_2=0,y0_3=0, y1_0=0,y1_1=0,y1_2=0,y1_3=0;
                #pragma unroll
                for (int nb = 0; nb < 8; ++nb) {
                    float a0=fmaxf(0.f,c[nb][0]), a1=fmaxf(0.f,c[nb][1]), a2=fmaxf(0.f,c[nb][2]), a3=fmaxf(0.f,c[nb][3]);
                    int c0 = n_off + nb * 8 + 2 * t, c1 = c0 + 1;
                    y0_0 = fmaf(a0, sm_W2[0*128+c0], fmaf(a1, sm_W2[0*128+c1], y0_0));
                    y0_1 = fmaf(a0, sm_W2[1*128+c0], fmaf(a1, sm_W2[1*128+c1], y0_1));
                    y0_2 = fmaf(a0, sm_W2[2*128+c0], fmaf(a1, sm_W2[2*128+c1], y0_2));
                    y0_3 = fmaf(a0, sm_W2[3*128+c0], fmaf(a1, sm_W2[3*128+c1], y0_3));
                    y1_0 = fmaf(a2, sm_W2[0*128+c0], fmaf(a3, sm_W2[0*128+c1], y1_0));
                    y1_1 = fmaf(a2, sm_W2[1*128+c0], fmaf(a3, sm_W2[1*128+c1], y1_1));
                    y1_2 = fmaf(a2, sm_W2[2*128+c0], fmaf(a3, sm_W2[2*128+c1], y1_2));
                    y1_3 = fmaf(a2, sm_W2[3*128+c0], fmaf(a3, sm_W2[3*128+c1], y1_3));
                }
                y0_0=red4(y0_0); y0_1=red4(y0_1); y0_2=red4(y0_2); y0_3=red4(y0_3);
                y1_0=red4(y1_0); y1_1=red4(y1_1); y1_2=red4(y1_2); y1_3=red4(y1_3);
                if (col_half == 1 && t == 0) {
                    sm_half[r0_loc*4+0]=y0_0; sm_half[r0_loc*4+1]=y0_1; sm_half[r0_loc*4+2]=y0_2; sm_half[r0_loc*4+3]=y0_3;
                    sm_half[r1_loc*4+0]=y1_0; sm_half[r1_loc*4+1]=y1_1; sm_half[r1_loc*4+2]=y1_2; sm_half[r1_loc*4+3]=y1_3;
                }
                __syncthreads();
                if (col_half == 0 && t == 0) {
                    if (gr0 < N) {
                        float q0=rot_b[gr0*4+0]+y0_0+sm_half[r0_loc*4+0]+sm_b2[0];
                        float q1=rot_b[gr0*4+1]+y0_1+sm_half[r0_loc*4+1]+sm_b2[1];
                        float q2=rot_b[gr0*4+2]+y0_2+sm_half[r0_loc*4+2]+sm_b2[2];
                        float q3=rot_b[gr0*4+3]+y0_3+sm_half[r0_loc*4+3]+sm_b2[3];
                        float inv_n = 1.0f / fmaxf(sqrtf(q0*q0+q1*q1+q2*q2+q3*q3), 1e-12f);
                        out_r[gr0*4+0]=q0*inv_n; out_r[gr0*4+1]=q1*inv_n; out_r[gr0*4+2]=q2*inv_n; out_r[gr0*4+3]=q3*inv_n;
                        rot_inv_norm[gr0]=inv_n; out_o[gr0]=1.0f/(1.0f+expf(-opa_b[gr0]));
                    }
                    if (gr1 < N) {
                        float q0=rot_b[gr1*4+0]+y1_0+sm_half[r1_loc*4+0]+sm_b2[0];
                        float q1=rot_b[gr1*4+1]+y1_1+sm_half[r1_loc*4+1]+sm_b2[1];
                        float q2=rot_b[gr1*4+2]+y1_2+sm_half[r1_loc*4+2]+sm_b2[2];
                        float q3=rot_b[gr1*4+3]+y1_3+sm_half[r1_loc*4+3]+sm_b2[3];
                        float inv_n = 1.0f / fmaxf(sqrtf(q0*q0+q1*q1+q2*q2+q3*q3), 1e-12f);
                        out_r[gr1*4+0]=q0*inv_n; out_r[gr1*4+1]=q1*inv_n; out_r[gr1*4+2]=q2*inv_n; out_r[gr1*4+3]=q3*inv_n;
                        rot_inv_norm[gr1]=inv_n; out_o[gr1]=1.0f/(1.0f+expf(-opa_b[gr1]));
                    }
                }
            }
        };
        epilogue_m(c0_m, strip_id * 32);
        epilogue_m(c1_m, strip_id * 32 + 16);
        __syncthreads();
    }
}

// Kernel B1: 3 Independent Heads + Act Backward, grid = (36, 3), ZERO W1 reload!
// ACCUM_BASE=true writes += directly into d_sca_b/d_rot_b/d_opa_b (zero extra add_ kernels on batch_size=2!)
template <bool ACCUM_BASE>
__global__ void __launch_bounds__(256, 1)
fused_deform_heads_act_w128_bwd_tc_kernel(
    const float* __restrict__ h_relu,
    const float* __restrict__ gp,
    const float* __restrict__ gs,
    const float* __restrict__ gr,
    const float* __restrict__ go,
    const float* __restrict__ out_s,
    const float* __restrict__ out_r,
    const float* __restrict__ rot_inv_norm,
    const float* __restrict__ out_o,
    const float* __restrict__ W1p, const float* __restrict__ b1p,
    const float* __restrict__ W1s, const float* __restrict__ b1s,
    const float* __restrict__ W1r, const float* __restrict__ b1r,
    const float* __restrict__ Wp,
    const float* __restrict__ Ws,
    const float* __restrict__ Wr,
    float* __restrict__ d_h_relu_3,
    float* __restrict__ d_sca_b,
    float* __restrict__ d_rot_b,
    float* __restrict__ d_opa_b,
    float* __restrict__ dW1p, float* __restrict__ db1p,
    float* __restrict__ dW1s, float* __restrict__ db1s,
    float* __restrict__ dW1r, float* __restrict__ db1r,
    float* __restrict__ dWp,  float* __restrict__ dbp,
    float* __restrict__ dWs,  float* __restrict__ dbs,
    float* __restrict__ dWr,  float* __restrict__ dbr,
    int N
) {
    constexpr int BM = 64;
    extern __shared__ uint32_t smem_b1[];
    uint32_t* sm_W1  = smem_b1;
    uint32_t* sm_h0  = sm_W1  + 16384;
    uint32_t* sm_dh1 = sm_h0  + 8192;
    float* sm_b1     = reinterpret_cast<float*>(sm_dh1 + 8192);
    float* sm_W2     = sm_b1  + 128;
    float* sm_gh     = sm_W2  + 512;
    float* sm_wacc   = sm_gh  + 256;
    float* sm_db1    = sm_wacc + 2048;

    const int head = blockIdx.y;
    const float* W1_g = (head == 0) ? W1p : ((head == 1) ? W1s : W1r);
    const float* b1_g = (head == 0) ? b1p : ((head == 1) ? b1s : b1r);
    const float* W2_g = (head == 0) ? Wp  : ((head == 1) ? Ws  : Wr);
    float* dW1_g      = (head == 0) ? dW1p : ((head == 1) ? dW1s : dW1r);
    float* db1_g      = (head == 0) ? db1p : ((head == 1) ? db1s : db1r);
    float* dW2_g      = (head == 0) ? dWp  : ((head == 1) ? dWs  : dWr);
    float* db2_g      = (head == 0) ? dbp  : ((head == 1) ? dbs  : dbr);
    float* dh_out     = d_h_relu_3 + (size_t)head * N * 128;
    const int out_c   = (head == 2) ? 4 : 3;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int strip_id = warp_id >> 1;
    const int col_half = warp_id & 1;
    const int g_swz0 = ((g & 3) << 3) | (g & 4);
    const int t_swz0 = (t & 3) << 3;
    const int t_swz1 = ((t & 3) << 3) | 4;
    const int n_off  = col_half * 64;

    for (int idx = tid; idx < 4096; idx += 256) {
        int row = idx >> 5;
        int c4  = (idx & 31) << 2;
        float4 v = reinterpret_cast<const float4*>(W1_g)[idx];
        int dst = swz128_tc(row, c4);
        sm_W1[dst+0] = f32_to_tf32_tc(v.x);
        sm_W1[dst+1] = f32_to_tf32_tc(v.y);
        sm_W1[dst+2] = f32_to_tf32_tc(v.z);
        sm_W1[dst+3] = f32_to_tf32_tc(v.w);
    }
    if (tid < 128) { sm_b1[tid] = b1_g[tid]; sm_db1[tid] = 0.0f; }
    for (int i = tid; i < out_c * 128; i += 256) sm_W2[i] = W2_g[i];
    for (int i = tid; i < 2048; i += 256) sm_wacc[i] = 0.0f;
    __syncthreads();

    float* my_dW2 = sm_wacc + strip_id * 512;
    const int dw_m_base = strip_id * 32;
    const int dw_n_base = col_half * 64;
    float acc_dW1[2][8][4] = {};
    float reg_db2_0 = 0.0f, reg_db2_1 = 0.0f, reg_db2_2 = 0.0f, reg_db2_3 = 0.0f;

    uint32_t* sm_h0_strip  = sm_h0  + strip_id * 2048;
    uint32_t* sm_dh1_strip = sm_dh1 + strip_id * 2048;
    const int total_tiles  = (N + BM - 1) / BM;

    auto red_g = [](float v) {
        v += __shfl_xor_sync(0xffffffff, v, 4);
        v += __shfl_xor_sync(0xffffffff, v, 8);
        v += __shfl_xor_sync(0xffffffff, v, 16);
        return v;
    };

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        int tile_row0 = tile * BM;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            int idx = s * 256 + tid;
            int r = idx >> 5;
            int c4 = (idx & 31) << 2;
            int gr_row = tile_row0 + r;
            float4 v = (gr_row < N) ? reinterpret_cast<const float4*>(h_relu + (size_t)gr_row * 128)[c4 >> 2] : make_float4(0,0,0,0);
            int dst = swz128_tc(r, c4);
            sm_h0[dst+0] = f32_to_tf32_tc(v.x);
            sm_h0[dst+1] = f32_to_tf32_tc(v.y);
            sm_h0[dst+2] = f32_to_tf32_tc(v.z);
            sm_h0[dst+3] = f32_to_tf32_tc(v.w);
        }
        if (tid < 64) {
            int gr_row = tile_row0 + tid;
            if (gr_row < N) {
                if (head == 0) {
                    float p0 = gp[gr_row*3+0], p1 = gp[gr_row*3+1], p2 = gp[gr_row*3+2];
                    sm_gh[tid*4+0] = p0; sm_gh[tid*4+1] = p1; sm_gh[tid*4+2] = p2;
                    reg_db2_0 += p0; reg_db2_1 += p1; reg_db2_2 += p2;
                } else if (head == 1) {
                    float s0 = gs[gr_row*3+0] * out_s[gr_row*3+0];
                    float s1 = gs[gr_row*3+1] * out_s[gr_row*3+1];
                    float s2 = gs[gr_row*3+2] * out_s[gr_row*3+2];
                    sm_gh[tid*4+0] = s0; sm_gh[tid*4+1] = s1; sm_gh[tid*4+2] = s2;
                    if constexpr (ACCUM_BASE) {
                        d_sca_b[gr_row*3+0] += s0; d_sca_b[gr_row*3+1] += s1; d_sca_b[gr_row*3+2] += s2;
                    } else {
                        d_sca_b[gr_row*3+0] = s0; d_sca_b[gr_row*3+1] = s1; d_sca_b[gr_row*3+2] = s2;
                    }
                    reg_db2_0 += s0; reg_db2_1 += s1; reg_db2_2 += s2;
                } else {
                    float r0 = out_r[gr_row*4+0], r1 = out_r[gr_row*4+1], r2 = out_r[gr_row*4+2], r3 = out_r[gr_row*4+3];
                    float g0 = gr[gr_row*4+0],    g1 = gr[gr_row*4+1],    g2 = gr[gr_row*4+2],    g3 = gr[gr_row*4+3];
                    float dot = g0*r0 + g1*r1 + g2*r2 + g3*r3;
                    float inv_n = rot_inv_norm[gr_row];
                    float dr0 = (g0 - dot*r0)*inv_n, dr1 = (g1 - dot*r1)*inv_n, dr2 = (g2 - dot*r2)*inv_n, dr3 = (g3 - dot*r3)*inv_n;
                    sm_gh[tid*4+0] = dr0; sm_gh[tid*4+1] = dr1; sm_gh[tid*4+2] = dr2; sm_gh[tid*4+3] = dr3;
                    float oo = out_o[gr_row];
                    float dop = go[gr_row] * oo * (1.0f - oo);
                    if constexpr (ACCUM_BASE) {
                        d_rot_b[gr_row*4+0] += dr0; d_rot_b[gr_row*4+1] += dr1; d_rot_b[gr_row*4+2] += dr2; d_rot_b[gr_row*4+3] += dr3;
                        d_opa_b[gr_row] += dop;
                    } else {
                        d_rot_b[gr_row*4+0] = dr0; d_rot_b[gr_row*4+1] = dr1; d_rot_b[gr_row*4+2] = dr2; d_rot_b[gr_row*4+3] = dr3;
                        d_opa_b[gr_row] = dop;
                    }
                    reg_db2_0 += dr0; reg_db2_1 += dr1; reg_db2_2 += dr2; reg_db2_3 += dr3;
                }
            } else {
                sm_gh[tid*4+0]=0; sm_gh[tid*4+1]=0; sm_gh[tid*4+2]=0; sm_gh[tid*4+3]=0;
            }
        }
        __syncthreads();

        // 1. Recompute h1 = h0 @ W1^T + b1
        float h1[8][4];
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            float b_ev = sm_b1[n_off + nb * 8 + 2 * t + 0];
            float b_od = sm_b1[n_off + nb * 8 + 2 * t + 1];
            h1[nb][0] = b_ev; h1[nb][1] = b_od;
            h1[nb][2] = b_ev; h1[nb][3] = b_od;
        }
        #pragma unroll 4
        for (int kb = 0; kb < 16; ++kb) {
            int k0 = kb * 8 + t;
            int k1 = k0 + 4;
            int k0s = k0 ^ g_swz0;
            int k1s = k1 ^ g_swz0;
            uint32_t a0 = sm_h0_strip[(g << 7) | k0s];
            uint32_t a1 = sm_h0_strip[((g + 8) << 7) | k0s];
            uint32_t a2 = sm_h0_strip[(g << 7) | k1s];
            uint32_t a3 = sm_h0_strip[((g + 8) << 7) | k1s];
            #pragma unroll
            for (int nb = 0; nb < 8; ++nb) {
                int n_row = n_off + nb * 8 + g;
                uint32_t b0_v = sm_W1[(n_row << 7) | k0s];
                uint32_t b1_v = sm_W1[(n_row << 7) | k1s];
                mma_m16n8k8_tf32_tc(
                    h1[nb][0], h1[nb][1], h1[nb][2], h1[nb][3],
                    a0, a1, a2, a3, b0_v, b1_v,
                    h1[nb][0], h1[nb][1], h1[nb][2], h1[nb][3]
                );
            }
        }

        // 2. dW2, db1, dh1 -> sm_dh1
        int r0_loc = strip_id * 16 + g;
        int r1_loc = r0_loc + 8;
        float g0_0=sm_gh[r0_loc*4+0], g0_1=sm_gh[r0_loc*4+1], g0_2=sm_gh[r0_loc*4+2], g0_3=sm_gh[r0_loc*4+3];
        float g1_0=sm_gh[r1_loc*4+0], g1_1=sm_gh[r1_loc*4+1], g1_2=sm_gh[r1_loc*4+2], g1_3=sm_gh[r1_loc*4+3];

        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            int c0 = n_off + nb * 8 + 2 * t;
            int c1 = c0 + 1;
            float a0 = fmaxf(0.0f, h1[nb][0]), a1 = fmaxf(0.0f, h1[nb][1]);
            float a2 = fmaxf(0.0f, h1[nb][2]), a3 = fmaxf(0.0f, h1[nb][3]);
            float dw00 = red_g(g0_0*a0 + g1_0*a2), dw01 = red_g(g0_0*a1 + g1_0*a3);
            float dw10 = red_g(g0_1*a0 + g1_1*a2), dw11 = red_g(g0_1*a1 + g1_1*a3);
            float dw20 = red_g(g0_2*a0 + g1_2*a2), dw21 = red_g(g0_2*a1 + g1_2*a3);
            float dw30 = (head == 2) ? red_g(g0_3*a0 + g1_3*a2) : 0.0f;
            float dw31 = (head == 2) ? red_g(g0_3*a1 + g1_3*a3) : 0.0f;

            float w00=sm_W2[0*128+c0], w10=sm_W2[1*128+c0], w20=sm_W2[2*128+c0];
            float w01=sm_W2[0*128+c1], w11=sm_W2[1*128+c1], w21=sm_W2[2*128+c1];
            float d0, d1, d2, d3;
            if (head < 2) {
                d0 = (h1[nb][0] > 0.0f) ? (g0_0*w00 + g0_1*w10 + g0_2*w20) : 0.0f;
                d1 = (h1[nb][1] > 0.0f) ? (g0_0*w01 + g0_1*w11 + g0_2*w21) : 0.0f;
                d2 = (h1[nb][2] > 0.0f) ? (g1_0*w00 + g1_1*w10 + g1_2*w20) : 0.0f;
                d3 = (h1[nb][3] > 0.0f) ? (g1_0*w01 + g1_1*w11 + g1_2*w21) : 0.0f;
            } else {
                float w30=sm_W2[3*128+c0], w31=sm_W2[3*128+c1];
                d0 = (h1[nb][0] > 0.0f) ? (g0_0*w00 + g0_1*w10 + g0_2*w20 + g0_3*w30) : 0.0f;
                d1 = (h1[nb][1] > 0.0f) ? (g0_0*w01 + g0_1*w11 + g0_2*w21 + g0_3*w31) : 0.0f;
                d2 = (h1[nb][2] > 0.0f) ? (g1_0*w00 + g1_1*w10 + g1_2*w20 + g1_3*w30) : 0.0f;
                d3 = (h1[nb][3] > 0.0f) ? (g1_0*w01 + g1_1*w11 + g1_2*w21 + g1_3*w31) : 0.0f;
            }

            float db_ev = red_g(d0 + d2);
            float db_od = red_g(d1 + d3);
            if (g == 0) {
                my_dW2[0*128+c0] += dw00; my_dW2[0*128+c1] += dw01;
                my_dW2[1*128+c0] += dw10; my_dW2[1*128+c1] += dw11;
                my_dW2[2*128+c0] += dw20; my_dW2[2*128+c1] += dw21;
                if (head == 2) { my_dW2[3*128+c0] += dw30; my_dW2[3*128+c1] += dw31; }
                atomicAdd(&sm_db1[c0], db_ev);
                atomicAdd(&sm_db1[c1], db_od);
            }
            int cs_ev = c0 ^ g_swz0;
            int cs_od = c1 ^ g_swz0;
            sm_dh1_strip[(g << 7) | cs_ev]       = f32_to_tf32_tc(d0);
            sm_dh1_strip[(g << 7) | cs_od]       = f32_to_tf32_tc(d1);
            sm_dh1_strip[((g + 8) << 7) | cs_ev] = f32_to_tf32_tc(d2);
            sm_dh1_strip[((g + 8) << 7) | cs_od] = f32_to_tf32_tc(d3);
        }
        __syncthreads();

        // 3. d_h_relu_head = sm_dh1 @ sm_W1
        {
            float dh[8][4] = {};
            #pragma unroll 4
            for (int kb = 0; kb < 16; ++kb) {
                int k0 = kb * 8 + t;
                int k1 = k0 + 4;
                int k0s = k0 ^ g_swz0;
                int k1s = k1 ^ g_swz0;
                uint32_t a0 = sm_dh1_strip[(g << 7) | k0s];
                uint32_t a1 = sm_dh1_strip[((g + 8) << 7) | k0s];
                uint32_t a2 = sm_dh1_strip[(g << 7) | k1s];
                uint32_t a3 = sm_dh1_strip[((g + 8) << 7) | k1s];
                #pragma unroll
                for (int nb = 0; nb < 8; ++nb) {
                    int n_col = n_off + nb * 8 + g;
                    uint32_t b0_v = sm_W1[(k0 << 7) | (n_col ^ t_swz0)];
                    uint32_t b1_v = sm_W1[(k1 << 7) | (n_col ^ t_swz1)];
                    mma_m16n8k8_tf32_tc(
                        dh[nb][0], dh[nb][1], dh[nb][2], dh[nb][3],
                        a0, a1, a2, a3, b0_v, b1_v,
                        dh[nb][0], dh[nb][1], dh[nb][2], dh[nb][3]
                    );
                }
            }
            int gr0 = tile_row0 + r0_loc;
            int gr1 = tile_row0 + r1_loc;
            int f2_base = col_half * 32;
            #pragma unroll
            for (int nb = 0; nb < 8; ++nb) {
                if (gr0 < N) reinterpret_cast<float2*>(dh_out + (size_t)gr0 * 128)[f2_base + nb * 4 + t] = make_float2(dh[nb][0], dh[nb][1]);
                if (gr1 < N) reinterpret_cast<float2*>(dh_out + (size_t)gr1 * 128)[f2_base + nb * 4 + t] = make_float2(dh[nb][2], dh[nb][3]);
            }
        }

        // 4. acc_dW1 += sm_dh1^T @ sm_h0 — reuse b0_v/b1_v across mt=0,1 (2x fewer sm_h0 loads!)
        {
            int m0_0 = dw_m_base + g,      m1_0 = m0_0 + 8;
            int m0_1 = dw_m_base + 16 + g, m1_1 = m0_1 + 8;
            #pragma unroll 4
            for (int kb = 0; kb < 8; ++kb) {
                int k0 = kb * 8 + t;
                int k1 = k0 + 4;
                uint32_t a0_0 = sm_dh1[(k0 << 7) | (m0_0 ^ t_swz0)];
                uint32_t a1_0 = sm_dh1[(k0 << 7) | (m1_0 ^ t_swz0)];
                uint32_t a2_0 = sm_dh1[(k1 << 7) | (m0_0 ^ t_swz1)];
                uint32_t a3_0 = sm_dh1[(k1 << 7) | (m1_0 ^ t_swz1)];
                uint32_t a0_1 = sm_dh1[(k0 << 7) | (m0_1 ^ t_swz0)];
                uint32_t a1_1 = sm_dh1[(k0 << 7) | (m1_1 ^ t_swz0)];
                uint32_t a2_1 = sm_dh1[(k1 << 7) | (m0_1 ^ t_swz1)];
                uint32_t a3_1 = sm_dh1[(k1 << 7) | (m1_1 ^ t_swz1)];
                #pragma unroll
                for (int nb = 0; nb < 8; ++nb) {
                    int nc = dw_n_base + nb * 8 + g;
                    uint32_t b0_v = sm_h0[(k0 << 7) | (nc ^ t_swz0)];
                    uint32_t b1_v = sm_h0[(k1 << 7) | (nc ^ t_swz1)];
                    mma_m16n8k8_tf32_tc(
                        acc_dW1[0][nb][0], acc_dW1[0][nb][1], acc_dW1[0][nb][2], acc_dW1[0][nb][3],
                        a0_0, a1_0, a2_0, a3_0, b0_v, b1_v,
                        acc_dW1[0][nb][0], acc_dW1[0][nb][1], acc_dW1[0][nb][2], acc_dW1[0][nb][3]
                    );
                    mma_m16n8k8_tf32_tc(
                        acc_dW1[1][nb][0], acc_dW1[1][nb][1], acc_dW1[1][nb][2], acc_dW1[1][nb][3],
                        a0_1, a1_1, a2_1, a3_1, b0_v, b1_v,
                        acc_dW1[1][nb][0], acc_dW1[1][nb][1], acc_dW1[1][nb][2], acc_dW1[1][nb][3]
                    );
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        int r0 = dw_m_base + mt * 16 + g;
        int r1 = r0 + 8;
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            int c0 = dw_n_base + nb * 8 + 2 * t;
            atomicAdd(&dW1_g[r0 * 128 + c0 + 0], acc_dW1[mt][nb][0]);
            atomicAdd(&dW1_g[r0 * 128 + c0 + 1], acc_dW1[mt][nb][1]);
            atomicAdd(&dW1_g[r1 * 128 + c0 + 0], acc_dW1[mt][nb][2]);
            atomicAdd(&dW1_g[r1 * 128 + c0 + 1], acc_dW1[mt][nb][3]);
        }
    }
    for (int i = tid; i < out_c * 128; i += 256) {
        float s = sm_wacc[0*512 + i] + sm_wacc[1*512 + i] + sm_wacc[2*512 + i] + sm_wacc[3*512 + i];
        atomicAdd(&dW2_g[i], s);
    }
    if (tid < 128) atomicAdd(&db1_g[tid], sm_db1[tid]);
    if (tid < 64) {
        auto wr = [](float v) {
            for (int o = 16; o >= 1; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
            return v;
        };
        reg_db2_0 = wr(reg_db2_0); reg_db2_1 = wr(reg_db2_1); reg_db2_2 = wr(reg_db2_2);
        if (head == 2) reg_db2_3 = wr(reg_db2_3);
        if (lane == 0) {
            atomicAdd(&db2_g[0], reg_db2_0);
            atomicAdd(&db2_g[1], reg_db2_1);
            atomicAdd(&db2_g[2], reg_db2_2);
            if (head == 2) atomicAdd(&db2_g[3], reg_db2_3);
        }
    }
}

// Kernel B2: Reduce 3-head d_h_relu_3 + ReLU bwd + db0 + d_grid[N,48] + dW0[128,48]
__global__ void __launch_bounds__(256, 2)
fused_deform_l0_w128_in48_bwd_tc_kernel(
    const float* __restrict__ grid_feat,
    const float* __restrict__ h_relu,
    const float* __restrict__ d_h_relu_3,
    const float* __restrict__ W0,
    float* __restrict__ d_grid,
    float* __restrict__ dW0,
    float* __restrict__ db0,
    int N
) {
    constexpr int BM = 64;
    extern __shared__ uint32_t smem_b2[];
    uint32_t* sm_W0  = smem_b2;
    uint32_t* sm_gi0 = sm_W0  + 8192;
    uint32_t* sm_x   = sm_gi0 + 8192;
    float* sm_db0    = reinterpret_cast<float*>(sm_x + 4096);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int strip_id = warp_id >> 1;
    const int col_half = warp_id & 1;
    const int g_swz0 = ((g & 3) << 3) | (g & 4);
    const int t_swz0 = (t & 3) << 3;
    const int t_swz1 = ((t & 3) << 3) | 4;

    for (int idx = tid; idx < 1536; idx += 256) {
        int row = idx / 12;
        int c4  = (idx - row * 12) << 2;
        float4 v = reinterpret_cast<const float4*>(W0)[idx];
        int dst = swz64_tc(row, c4);
        sm_W0[dst+0] = f32_to_tf32_tc(v.x);
        sm_W0[dst+1] = f32_to_tf32_tc(v.y);
        sm_W0[dst+2] = f32_to_tf32_tc(v.z);
        sm_W0[dst+3] = f32_to_tf32_tc(v.w);
    }
    if (tid < 128) sm_db0[tid] = 0.0f;
    __syncthreads();

    const int dw_m_base = warp_id * 16;
    float acc_dW0[6][4] = {};
    float loc_db0_x = 0, loc_db0_y = 0, loc_db0_z = 0, loc_db0_w = 0;
    const int c4_f = (tid & 31) << 2;
    const int r_base_f = tid >> 5;

    const float* dh0_ptr = d_h_relu_3;
    const float* dh1_ptr = d_h_relu_3 + (size_t)N * 128;
    const float* dh2_ptr = d_h_relu_3 + (size_t)2 * N * 128;
    uint32_t* sm_gi0_strip = sm_gi0 + strip_id * 2048;
    const int total_tiles = (N + BM - 1) / BM;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        int tile_row0 = tile * BM;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            int r = s * 8 + r_base_f;
            int gr_row = tile_row0 + r;
            float4 gi = make_float4(0, 0, 0, 0);
            if (gr_row < N) {
                size_t off = ((size_t)gr_row * 128 + c4_f) >> 2;
                float4 h  = reinterpret_cast<const float4*>(h_relu)[off];
                float4 d0 = reinterpret_cast<const float4*>(dh0_ptr)[off];
                float4 d1 = reinterpret_cast<const float4*>(dh1_ptr)[off];
                float4 d2 = reinterpret_cast<const float4*>(dh2_ptr)[off];
                gi.x = (h.x > 0.0f) ? (d0.x + d1.x + d2.x) : 0.0f;
                gi.y = (h.y > 0.0f) ? (d0.y + d1.y + d2.y) : 0.0f;
                gi.z = (h.z > 0.0f) ? (d0.z + d1.z + d2.z) : 0.0f;
                gi.w = (h.w > 0.0f) ? (d0.w + d1.w + d2.w) : 0.0f;
                loc_db0_x += gi.x; loc_db0_y += gi.y; loc_db0_z += gi.z; loc_db0_w += gi.w;
            }
            int dst = swz128_tc(r, c4_f);
            sm_gi0[dst+0] = f32_to_tf32_tc(gi.x);
            sm_gi0[dst+1] = f32_to_tf32_tc(gi.y);
            sm_gi0[dst+2] = f32_to_tf32_tc(gi.z);
            sm_gi0[dst+3] = f32_to_tf32_tc(gi.w);
        }

        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            int idx = s * 256 + tid;
            int r = idx / 12;
            int c4 = (idx - r * 12) << 2;
            int gr_row = tile_row0 + r;
            float4 v = (gr_row < N) ? reinterpret_cast<const float4*>(grid_feat + (size_t)gr_row * 48)[c4 >> 2] : make_float4(0,0,0,0);
            int dst = swz64_tc(r, c4);
            sm_x[dst+0] = f32_to_tf32_tc(v.x);
            sm_x[dst+1] = f32_to_tf32_tc(v.y);
            sm_x[dst+2] = f32_to_tf32_tc(v.z);
            sm_x[dst+3] = f32_to_tf32_tc(v.w);
        }
        __syncthreads();

        {
            float dg[3][4] = {};
            const int dg_n_off = col_half * 24;
            #pragma unroll 4
            for (int kb = 0; kb < 16; ++kb) {
                int k0 = kb * 8 + t;
                int k1 = k0 + 4;
                int k0s = k0 ^ g_swz0;
                int k1s = k1 ^ g_swz0;
                uint32_t a0 = sm_gi0_strip[(g << 7) | k0s];
                uint32_t a1 = sm_gi0_strip[((g + 8) << 7) | k0s];
                uint32_t a2 = sm_gi0_strip[(g << 7) | k1s];
                uint32_t a3 = sm_gi0_strip[((g + 8) << 7) | k1s];
                #pragma unroll
                for (int nb = 0; nb < 3; ++nb) {
                    int n_col = dg_n_off + nb * 8 + g;
                    uint32_t b0_v = sm_W0[(k0 << 6) | (n_col ^ t_swz0)];
                    uint32_t b1_v = sm_W0[(k1 << 6) | (n_col ^ t_swz1)];
                    mma_m16n8k8_tf32_tc(
                        dg[nb][0], dg[nb][1], dg[nb][2], dg[nb][3],
                        a0, a1, a2, a3, b0_v, b1_v,
                        dg[nb][0], dg[nb][1], dg[nb][2], dg[nb][3]
                    );
                }
            }
            int gr0 = tile_row0 + strip_id * 16 + g;
            int gr1 = gr0 + 8;
            int f2_base = col_half * 12;
            #pragma unroll
            for (int nb = 0; nb < 3; ++nb) {
                if (gr0 < N) reinterpret_cast<float2*>(d_grid + (size_t)gr0 * 48)[f2_base + nb * 4 + t] = make_float2(dg[nb][0], dg[nb][1]);
                if (gr1 < N) reinterpret_cast<float2*>(d_grid + (size_t)gr1 * 48)[f2_base + nb * 4 + t] = make_float2(dg[nb][2], dg[nb][3]);
            }
        }

        {
            int m0 = dw_m_base + g;
            int m1 = m0 + 8;
            #pragma unroll 4
            for (int kb = 0; kb < 8; ++kb) {
                int k0 = kb * 8 + t;
                int k1 = k0 + 4;
                uint32_t a0 = sm_gi0[(k0 << 7) | (m0 ^ t_swz0)];
                uint32_t a1 = sm_gi0[(k0 << 7) | (m1 ^ t_swz0)];
                uint32_t a2 = sm_gi0[(k1 << 7) | (m0 ^ t_swz1)];
                uint32_t a3 = sm_gi0[(k1 << 7) | (m1 ^ t_swz1)];
                #pragma unroll
                for (int nb = 0; nb < 6; ++nb) {
                    int nc = nb * 8 + g;
                    uint32_t b0_v = sm_x[(k0 << 6) | (nc ^ t_swz0)];
                    uint32_t b1_v = sm_x[(k1 << 6) | (nc ^ t_swz1)];
                    mma_m16n8k8_tf32_tc(
                        acc_dW0[nb][0], acc_dW0[nb][1], acc_dW0[nb][2], acc_dW0[nb][3],
                        a0, a1, a2, a3, b0_v, b1_v,
                        acc_dW0[nb][0], acc_dW0[nb][1], acc_dW0[nb][2], acc_dW0[nb][3]
                    );
                }
            }
        }
        __syncthreads();
    }

    atomicAdd(&sm_db0[c4_f + 0], loc_db0_x);
    atomicAdd(&sm_db0[c4_f + 1], loc_db0_y);
    atomicAdd(&sm_db0[c4_f + 2], loc_db0_z);
    atomicAdd(&sm_db0[c4_f + 3], loc_db0_w);
    __syncthreads();

    int r0 = dw_m_base + g, r1 = r0 + 8;
    #pragma unroll
    for (int nb = 0; nb < 6; ++nb) {
        int c0 = nb * 8 + 2 * t;
        atomicAdd(&dW0[r0 * 48 + c0 + 0], acc_dW0[nb][0]);
        atomicAdd(&dW0[r0 * 48 + c0 + 1], acc_dW0[nb][1]);
        atomicAdd(&dW0[r1 * 48 + c0 + 0], acc_dW0[nb][2]);
        atomicAdd(&dW0[r1 * 48 + c0 + 1], acc_dW0[nb][3]);
    }
    if (tid < 128) atomicAdd(&db0[tid], sm_db0[tid]);
}

std::vector<torch::Tensor> fused_deform_mlp_w128_fwd_tc(
    const torch::Tensor& grid_feat,
    const torch::Tensor& pts_c, const torch::Tensor& sca_b,
    const torch::Tensor& rot_b, const torch::Tensor& opa_b,
    const torch::Tensor& W0,  const torch::Tensor& b0,
    const torch::Tensor& W1p, const torch::Tensor& b1p,
    const torch::Tensor& W1s, const torch::Tensor& b1s,
    const torch::Tensor& W1r, const torch::Tensor& b1r,
    const torch::Tensor& Wp,  const torch::Tensor& bp,
    const torch::Tensor& Ws,  const torch::Tensor& bs,
    const torch::Tensor& Wr,  const torch::Tensor& br
) {
    int N = (int)grid_feat.size(0);
    auto opts = grid_feat.options();
    auto stream = at::cuda::getCurrentCUDAStream();

    auto h_relu       = torch::empty({N, 128}, opts);
    auto out_p        = torch::empty({N, 3}, opts);
    auto out_s        = torch::empty({N, 3}, opts);
    auto out_r        = torch::empty({N, 4}, opts);
    auto rot_inv_norm = torch::empty({N}, opts);
    auto out_o        = torch::empty({N, 1}, opts);

    if (N > 0) {
        constexpr size_t f1_smem = (8192 + 4096 + 128) * sizeof(uint32_t);
        constexpr size_t f2_smem = (16384 + 16384 + 128 + 512 + 4 + 512) * sizeof(uint32_t);
        static bool attr_set = false;
        if (!attr_set) {
            cudaFuncSetAttribute(fused_deform_l0_w128_in48_fwd_tc_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)f1_smem);
            cudaFuncSetAttribute(fused_deform_heads_act_w128_fwd_tc_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)f2_smem);
            attr_set = true;
        }
        int f1_blocks = std::min((N + 63) / 64, 216);
        fused_deform_l0_w128_in48_fwd_tc_kernel<<<f1_blocks, 256, f1_smem, stream>>>(
            grid_feat.data_ptr<float>(), W0.data_ptr<float>(), b0.data_ptr<float>(),
            h_relu.data_ptr<float>(), N
        );
        dim3 f2_grid(std::min((N + 127) / 128, 36), 3);
        fused_deform_heads_act_w128_fwd_tc_kernel<<<f2_grid, 256, f2_smem, stream>>>(
            h_relu.data_ptr<float>(),
            pts_c.data_ptr<float>(), sca_b.data_ptr<float>(), rot_b.data_ptr<float>(), opa_b.data_ptr<float>(),
            W1p.data_ptr<float>(), b1p.data_ptr<float>(),
            W1s.data_ptr<float>(), b1s.data_ptr<float>(),
            W1r.data_ptr<float>(), b1r.data_ptr<float>(),
            Wp.data_ptr<float>(),  bp.data_ptr<float>(),
            Ws.data_ptr<float>(),  bs.data_ptr<float>(),
            Wr.data_ptr<float>(),  br.data_ptr<float>(),
            out_p.data_ptr<float>(), out_s.data_ptr<float>(), out_r.data_ptr<float>(),
            rot_inv_norm.data_ptr<float>(), out_o.data_ptr<float>(),
            N
        );
    }
    return {h_relu, out_p, out_s, out_r, rot_inv_norm, out_o};
}

std::vector<torch::Tensor> fused_deform_mlp_w128_bwd_tc(
    const torch::Tensor& grid_feat, const torch::Tensor& h_relu,
    const torch::Tensor& gp, const torch::Tensor& gs,
    const torch::Tensor& gr, const torch::Tensor& go,
    const torch::Tensor& out_s, const torch::Tensor& out_r,
    const torch::Tensor& rot_inv_norm, const torch::Tensor& out_o,
    const torch::Tensor& W0,
    const torch::Tensor& W1p, const torch::Tensor& b1p,
    const torch::Tensor& W1s, const torch::Tensor& b1s,
    const torch::Tensor& W1r, const torch::Tensor& b1r,
    const torch::Tensor& Wp, const torch::Tensor& Ws, const torch::Tensor& Wr
) {
    int N = (int)grid_feat.size(0);
    auto opts = grid_feat.options();
    auto stream = at::cuda::getCurrentCUDAStream();

    auto d_grid  = torch::empty({N, 48}, opts);
    auto d_sca_b = torch::empty({N, 3}, opts);
    auto d_rot_b = torch::empty({N, 4}, opts);
    auto d_opa_b = torch::empty({N, 1}, opts);

    constexpr int64_t PACKED_W128 = 57098;
    auto wg_pack = torch::empty({PACKED_W128}, opts);
    cudaMemsetAsync(wg_pack.data_ptr<float>(), 0, PACKED_W128 * sizeof(float), stream);

    if (N > 0) {
        static torch::Tensor dh3_ws;
        int64_t need = (int64_t)3 * N * 128;
        if (!dh3_ws.defined() || dh3_ws.numel() < need || dh3_ws.device() != grid_feat.device()) {
            dh3_ws = torch::empty({need}, opts);
        }

        constexpr size_t b1_smem = (16384 + 8192 + 8192 + 128 + 512 + 256 + 2048 + 128) * sizeof(uint32_t);
        constexpr size_t b2_smem = (8192 + 8192 + 4096 + 128) * sizeof(uint32_t);
        static bool bwd_attr_set = false;
        if (!bwd_attr_set) {
            cudaFuncSetAttribute(fused_deform_heads_act_w128_bwd_tc_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)b1_smem);
            cudaFuncSetAttribute(fused_deform_heads_act_w128_bwd_tc_kernel<true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, (int)b1_smem);
            cudaFuncSetAttribute(fused_deform_l0_w128_in48_bwd_tc_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)b2_smem);
            bwd_attr_set = true;
        }
        float* wp = wg_pack.data_ptr<float>();
        dim3 b1_grid(std::min((N + 63) / 64, 36), 3);
        fused_deform_heads_act_w128_bwd_tc_kernel<false><<<b1_grid, 256, b1_smem, stream>>>(
            h_relu.data_ptr<float>(),
            gp.data_ptr<float>(), gs.data_ptr<float>(), gr.data_ptr<float>(), go.data_ptr<float>(),
            out_s.data_ptr<float>(), out_r.data_ptr<float>(), rot_inv_norm.data_ptr<float>(), out_o.data_ptr<float>(),
            W1p.data_ptr<float>(), b1p.data_ptr<float>(),
            W1s.data_ptr<float>(), b1s.data_ptr<float>(),
            W1r.data_ptr<float>(), b1r.data_ptr<float>(),
            Wp.data_ptr<float>(), Ws.data_ptr<float>(), Wr.data_ptr<float>(),
            dh3_ws.data_ptr<float>(),
            d_sca_b.data_ptr<float>(), d_rot_b.data_ptr<float>(), d_opa_b.data_ptr<float>(),
            wp + 6144,  wp + 55424,
            wp + 22528, wp + 55552,
            wp + 38912, wp + 55680,
            wp + 55808, wp + 57088,
            wp + 56192, wp + 57091,
            wp + 56576, wp + 57094,
            N
        );
        int b2_blocks = std::min((N + 63) / 64, 108);
        fused_deform_l0_w128_in48_bwd_tc_kernel<<<b2_blocks, 256, b2_smem, stream>>>(
            grid_feat.data_ptr<float>(), h_relu.data_ptr<float>(),
            dh3_ws.data_ptr<float>(), W0.data_ptr<float>(),
            d_grid.data_ptr<float>(), wp + 0, wp + 55296,
            N
        );
    }
    return {
        d_grid, d_sca_b, d_rot_b, d_opa_b,
        wg_pack.narrow(0, 0,     6144).view({128, 48}),
        wg_pack.narrow(0, 55296, 128),
        wg_pack.narrow(0, 6144,  16384).view({128, 128}),
        wg_pack.narrow(0, 55424, 128),
        wg_pack.narrow(0, 22528, 16384).view({128, 128}),
        wg_pack.narrow(0, 55552, 128),
        wg_pack.narrow(0, 38912, 16384).view({128, 128}),
        wg_pack.narrow(0, 55680, 128),
        wg_pack.narrow(0, 55808, 384).view({3, 128}),
        wg_pack.narrow(0, 57088, 3),
        wg_pack.narrow(0, 56192, 384).view({3, 128}),
        wg_pack.narrow(0, 57091, 3),
        wg_pack.narrow(0, 56576, 512).view({4, 128}),
        wg_pack.narrow(0, 57094, 4)
    };
}

struct FusedHexPlaneDeformActDirectTCW128CppFn : public torch::autograd::Function<FusedHexPlaneDeformActDirectTCW128CppFn> {
    static torch::autograd::variable_list forward(
        torch::autograd::AutogradContext* ctx,
        const torch::Tensor& graph_anchor,
        const TensorVecPack& base_pack,
        const TensorVecPack& mlp_pack,
        const TensorVecPack& grids_pack,
        double t_scalar,
        const std::vector<int64_t>& dims_flat
    ) {
        (void)graph_anchor;
        const auto& pts_c  = base_pack.vec[0];
        const auto& sca_b  = base_pack.vec[1];
        const auto& rot_b  = base_pack.vec[2];
        const auto& opa_b  = base_pack.vec[3];
        const auto& aabb_c = base_pack.vec[4];
        const auto& W0  = mlp_pack.vec[0];  const auto& b0  = mlp_pack.vec[1];
        const auto& W1p = mlp_pack.vec[2];  const auto& b1p = mlp_pack.vec[3];
        const auto& W1s = mlp_pack.vec[4];  const auto& b1s = mlp_pack.vec[5];
        const auto& W1r = mlp_pack.vec[6];  const auto& b1r = mlp_pack.vec[7];
        const auto& Wp  = mlp_pack.vec[8];  const auto& bp  = mlp_pack.vec[9];
        const auto& Ws  = mlp_pack.vec[10]; const auto& bs  = mlp_pack.vec[11];
        const auto& Wr  = mlp_pack.vec[12]; const auto& br  = mlp_pack.vec[13];

        auto hp_res = fused_hexplane_forward_v3(pts_c, aabb_c, t_scalar, grids_pack.vec);
        auto grid_feature = hp_res[0];
        auto saved_buf    = hp_res[1];

        auto mlp_res = fused_deform_mlp_w128_fwd_tc(
            grid_feature, pts_c, sca_b, rot_b, opa_b,
            W0, b0, W1p, b1p, W1s, b1s, W1r, b1r,
            Wp, bp, Ws, bs, Wr, br
        );
        const auto& h_relu       = mlp_res[0];
        const auto& out_p        = mlp_res[1];
        const auto& out_s        = mlp_res[2];
        const auto& out_r        = mlp_res[3];
        const auto& rot_inv_norm = mlp_res[4];
        const auto& out_o        = mlp_res[5];

        ctx->saved_data["t_scalar"]  = t_scalar;
        ctx->saved_data["dims_flat"] = dims_flat;
        ctx->saved_data["n_grids"]   = (int64_t)grids_pack.vec.size();

        torch::autograd::variable_list to_save;
        to_save.reserve(26 + grids_pack.vec.size());
        for (const auto& t : base_pack.vec) to_save.push_back(t);
        for (const auto& t : mlp_pack.vec)  to_save.push_back(t);
        to_save.push_back(saved_buf);
        to_save.push_back(grid_feature);
        to_save.push_back(h_relu);
        to_save.push_back(out_s);
        to_save.push_back(out_r);
        to_save.push_back(rot_inv_norm);
        to_save.push_back(out_o);
        for (const auto& g : grids_pack.vec) to_save.push_back(g);
        ctx->save_for_backward(to_save);

        return {out_p, out_s, out_r, out_o};
    }

    static torch::autograd::variable_list backward(
        torch::autograd::AutogradContext* ctx,
        torch::autograd::variable_list grad_outputs
    ) {
        auto saved = ctx->get_saved_variables();
        const auto& pts_c  = saved[0];
        const auto& sca_b  = saved[1];
        const auto& rot_b  = saved[2];
        const auto& opa_b  = saved[3];
        const auto& aabb_c = saved[4];

        const auto& W0  = saved[5];  const auto& b0  = saved[6];
        const auto& W1p = saved[7];  const auto& b1p = saved[8];
        const auto& W1s = saved[9];  const auto& b1s = saved[10];
        const auto& W1r = saved[11]; const auto& b1r = saved[12];
        const auto& Wp  = saved[13]; const auto& bp  = saved[14];
        const auto& Ws  = saved[15]; const auto& bs  = saved[16];
        const auto& Wr  = saved[17]; const auto& br  = saved[18];

        const auto& saved_buf    = saved[19];
        const auto& grid_feature = saved[20];
        const auto& h_relu       = saved[21];
        const auto& out_s        = saved[22];
        const auto& out_r        = saved[23];
        const auto& rot_inv_norm = saved[24];
        const auto& out_o        = saved[25];

        int64_t n_grids = ctx->saved_data["n_grids"].toInt();
        std::vector<torch::Tensor> grids_flat(saved.begin() + 26, saved.begin() + 26 + n_grids);

        const auto& gp = grad_outputs[0].is_contiguous() ? grad_outputs[0] : grad_outputs[0].contiguous();
        const auto& gs = grad_outputs[1].is_contiguous() ? grad_outputs[1] : grad_outputs[1].contiguous();
        const auto& gr = grad_outputs[2].is_contiguous() ? grad_outputs[2] : grad_outputs[2].contiguous();
        const auto& go = grad_outputs[3].is_contiguous() ? grad_outputs[3] : grad_outputs[3].contiguous();

        int N = (int)pts_c.size(0);
        auto opts = pts_c.options();
        auto stream = at::cuda::getCurrentCUDAStream();

        // Check if ALL 14 MLP params + 3 base params already have contiguous grads (2nd view in batch_size=2!)
        auto has_ok_grad = [](const torch::Tensor& t) -> bool {
            return t.requires_grad() && t.grad().defined() && t.grad().is_contiguous() && t.grad().sizes() == t.sizes();
        };
        bool direct_accum_all = (N > 0)
            && has_ok_grad(sca_b) && has_ok_grad(rot_b) && has_ok_grad(opa_b)
            && has_ok_grad(W0)  && has_ok_grad(b0)
            && has_ok_grad(W1p) && has_ok_grad(b1p)
            && has_ok_grad(W1s) && has_ok_grad(b1s)
            && has_ok_grad(W1r) && has_ok_grad(b1r)
            && has_ok_grad(Wp)  && has_ok_grad(bp)
            && has_ok_grad(Ws)  && has_ok_grad(bs)
            && has_ok_grad(Wr)  && has_ok_grad(br);

        torch::Tensor d_grid;
        if (direct_accum_all) {
            d_grid = torch::empty({N, 48}, opts);
            static torch::Tensor dh3_ws_d;
            int64_t need = (int64_t)3 * N * 128;
            if (!dh3_ws_d.defined() || dh3_ws_d.numel() < need || dh3_ws_d.device() != pts_c.device()) {
                dh3_ws_d = torch::empty({need}, opts);
            }
            constexpr size_t b1_smem = (16384 + 8192 + 8192 + 128 + 512 + 256 + 2048 + 128) * sizeof(uint32_t);
            constexpr size_t b2_smem = (8192 + 8192 + 4096 + 128) * sizeof(uint32_t);
            static bool bwd_d_attr_set = false;
            if (!bwd_d_attr_set) {
                cudaFuncSetAttribute(fused_deform_heads_act_w128_bwd_tc_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)b1_smem);
                cudaFuncSetAttribute(fused_deform_l0_w128_in48_bwd_tc_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)b2_smem);
                bwd_d_attr_set = true;
            }
            dim3 b1_grid(std::min((N + 63) / 64, 36), 3);
            fused_deform_heads_act_w128_bwd_tc_kernel<true><<<b1_grid, 256, b1_smem, stream>>>(
                h_relu.data_ptr<float>(),
                gp.data_ptr<float>(), gs.data_ptr<float>(), gr.data_ptr<float>(), go.data_ptr<float>(),
                out_s.data_ptr<float>(), out_r.data_ptr<float>(), rot_inv_norm.data_ptr<float>(), out_o.data_ptr<float>(),
                W1p.data_ptr<float>(), b1p.data_ptr<float>(),
                W1s.data_ptr<float>(), b1s.data_ptr<float>(),
                W1r.data_ptr<float>(), b1r.data_ptr<float>(),
                Wp.data_ptr<float>(), Ws.data_ptr<float>(), Wr.data_ptr<float>(),
                dh3_ws_d.data_ptr<float>(),
                sca_b.grad().data_ptr<float>(), rot_b.grad().data_ptr<float>(), opa_b.grad().data_ptr<float>(),
                W1p.grad().data_ptr<float>(), b1p.grad().data_ptr<float>(),
                W1s.grad().data_ptr<float>(), b1s.grad().data_ptr<float>(),
                W1r.grad().data_ptr<float>(), b1r.grad().data_ptr<float>(),
                Wp.grad().data_ptr<float>(),  bp.grad().data_ptr<float>(),
                Ws.grad().data_ptr<float>(),  bs.grad().data_ptr<float>(),
                Wr.grad().data_ptr<float>(),  br.grad().data_ptr<float>(),
                N
            );
            int b2_blocks = std::min((N + 63) / 64, 108);
            fused_deform_l0_w128_in48_bwd_tc_kernel<<<b2_blocks, 256, b2_smem, stream>>>(
                grid_feature.data_ptr<float>(), h_relu.data_ptr<float>(),
                dh3_ws_d.data_ptr<float>(), W0.data_ptr<float>(),
                d_grid.data_ptr<float>(), W0.grad().data_ptr<float>(), b0.grad().data_ptr<float>(),
                N
            );
        } else {
            auto mb = fused_deform_mlp_w128_bwd_tc(
                grid_feature, h_relu, gp, gs, gr, go,
                out_s, out_r, rot_inv_norm, out_o,
                W0, W1p, b1p, W1s, b1s, W1r, b1r, Wp, Ws, Wr
            );
            d_grid = mb[0];
            accum_leaf_grad(sca_b, mb[1]);
            accum_leaf_grad(rot_b, mb[2]);
            accum_leaf_grad(opa_b, mb[3]);
            accum_leaf_grad(W0,  mb[4]);  accum_leaf_grad(b0,  mb[5]);
            accum_leaf_grad(W1p, mb[6]);  accum_leaf_grad(b1p, mb[7]);
            accum_leaf_grad(W1s, mb[8]);  accum_leaf_grad(b1s, mb[9]);
            accum_leaf_grad(W1r, mb[10]); accum_leaf_grad(b1r, mb[11]);
            accum_leaf_grad(Wp,  mb[12]); accum_leaf_grad(bp,  mb[13]);
            accum_leaf_grad(Ws,  mb[14]); accum_leaf_grad(bs,  mb[15]);
            accum_leaf_grad(Wr,  mb[16]); accum_leaf_grad(br,  mb[17]);
        }

        double t_scalar = ctx->saved_data["t_scalar"].toDouble();
        auto dims_flat  = ctx->saved_data["dims_flat"].toIntVector();
        auto d_pts = fused_hexplane_backward_v4_direct(
            d_grid, pts_c, aabb_c, t_scalar, dims_flat, saved_buf, grids_flat, true
        );
        d_pts.add_(gp);
        accum_leaf_grad(pts_c, d_pts);

        torch::Tensor undef;
        return {undef, undef, undef, undef, undef, undef};
    }
};

std::vector<torch::Tensor> fused_hexplane_deform_act_w128_eval(
    const torch::Tensor& pts_base, const torch::Tensor& sca_base,
    const torch::Tensor& rot_base, const torch::Tensor& opa_base,
    const torch::Tensor& aabb,
    const torch::Tensor& W0,  const torch::Tensor& b0,
    const torch::Tensor& W1p, const torch::Tensor& b1p,
    const torch::Tensor& W1s, const torch::Tensor& b1s,
    const torch::Tensor& W1r, const torch::Tensor& b1r,
    const torch::Tensor& Wp,  const torch::Tensor& bp,
    const torch::Tensor& Ws,  const torch::Tensor& bs,
    const torch::Tensor& Wr,  const torch::Tensor& br,
    const std::vector<torch::Tensor>& grids_flat,
    double t_scalar
) {
    auto pts_c = pts_base.is_contiguous() ? pts_base : pts_base.contiguous();
    auto aabb_c = aabb.is_contiguous() ? aabb : aabb.contiguous();
    auto hp_res = fused_hexplane_forward_v3(pts_c, aabb_c, t_scalar, grids_flat);
    auto mlp_res = fused_deform_mlp_w128_fwd_tc(
        hp_res[0], pts_c,
        sca_base.is_contiguous() ? sca_base : sca_base.contiguous(),
        rot_base.is_contiguous() ? rot_base : rot_base.contiguous(),
        opa_base.is_contiguous() ? opa_base : opa_base.contiguous(),
        W0.contiguous(), b0.contiguous(),
        W1p.contiguous(), b1p.contiguous(),
        W1s.contiguous(), b1s.contiguous(),
        W1r.contiguous(), b1r.contiguous(),
        Wp.contiguous(), bp.contiguous(),
        Ws.contiguous(), bs.contiguous(),
        Wr.contiguous(), br.contiguous()
    );
    return {mlp_res[1], mlp_res[2], mlp_res[3], mlp_res[5]};
}

// --- Batch-2 Fused L1 Loss (eliminates torch.cat of 2 images & 2 GTs!) ---
__global__ void fused_l1_loss_b2_fwd_kernel(
    const float* __restrict__ p0, const float* __restrict__ t0,
    const float* __restrict__ p1, const float* __restrict__ t1,
    float* __restrict__ out, int64_t n
) {
    __shared__ float smem[8];
    int64_t n4 = n >> 2;
    const float4* p0_4 = reinterpret_cast<const float4*>(p0);
    const float4* t0_4 = reinterpret_cast<const float4*>(t0);
    const float4* p1_4 = reinterpret_cast<const float4*>(p1);
    const float4* t1_4 = reinterpret_cast<const float4*>(t1);
    float acc = 0.0f;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        float4 a0 = p0_4[i], b0 = t0_4[i];
        float4 a1 = p1_4[i], b1 = t1_4[i];
        acc += fabsf(a0.x - b0.x) + fabsf(a0.y - b0.y) + fabsf(a0.z - b0.z) + fabsf(a0.w - b0.w)
             + fabsf(a1.x - b1.x) + fabsf(a1.y - b1.y) + fabsf(a1.z - b1.z) + fabsf(a1.w - b1.w);
    }
    if (blockIdx.x == 0 && threadIdx.x < (n & 3)) {
        int64_t idx = (n4 << 2) + threadIdx.x;
        acc += fabsf(p0[idx] - t0[idx]) + fabsf(p1[idx] - t1[idx]);
    }
    float wsum = warp_reduce_sum(acc);
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = wsum;
    __syncthreads();
    if (wid == 0) {
        float val = (lane < 8) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) atomicAdd(out, val / (float)(2 * n));
    }
}

__global__ void fused_l1_loss_b2_bwd_kernel(
    const float* __restrict__ go,
    const float* __restrict__ p0, const float* __restrict__ t0,
    const float* __restrict__ p1, const float* __restrict__ t1,
    float* __restrict__ g0, float* __restrict__ g1, int64_t n
) {
    float s = go[0] / (float)(2 * n);
    int64_t n4 = n >> 2;
    const float4* p0_4 = reinterpret_cast<const float4*>(p0);
    const float4* t0_4 = reinterpret_cast<const float4*>(t0);
    const float4* p1_4 = reinterpret_cast<const float4*>(p1);
    const float4* t1_4 = reinterpret_cast<const float4*>(t1);
    float4* g0_4 = reinterpret_cast<float4*>(g0);
    float4* g1_4 = reinterpret_cast<float4*>(g1);
    auto sgn = [&](float d) -> float { return (d > 0.0f) ? s : ((d < 0.0f) ? -s : 0.0f); };
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        float4 a0 = p0_4[i], b0 = t0_4[i];
        float4 a1 = p1_4[i], b1 = t1_4[i];
        g0_4[i] = make_float4(sgn(a0.x-b0.x), sgn(a0.y-b0.y), sgn(a0.z-b0.z), sgn(a0.w-b0.w));
        g1_4[i] = make_float4(sgn(a1.x-b1.x), sgn(a1.y-b1.y), sgn(a1.z-b1.z), sgn(a1.w-b1.w));
    }
    if (blockIdx.x == 0 && threadIdx.x < (n & 3)) {
        int64_t idx = (n4 << 2) + threadIdx.x;
        g0[idx] = sgn(p0[idx] - t0[idx]);
        g1[idx] = sgn(p1[idx] - t1[idx]);
    }
}

struct FusedL1LossB2CppFn : public torch::autograd::Function<FusedL1LossB2CppFn> {
    static torch::Tensor forward(
        torch::autograd::AutogradContext* ctx,
        const torch::Tensor& p0, const torch::Tensor& t0,
        const torch::Tensor& p1, const torch::Tensor& t1
    ) {
        auto p0c = p0.is_contiguous() ? p0 : p0.contiguous();
        auto t0c = t0.is_contiguous() ? t0 : t0.contiguous();
        auto p1c = p1.is_contiguous() ? p1 : p1.contiguous();
        auto t1c = t1.is_contiguous() ? t1 : t1.contiguous();
        int64_t n = p0c.numel();
        auto out = torch::empty({}, p0c.options());
        auto stream = at::cuda::getCurrentCUDAStream();
        cudaMemsetAsync(out.data_ptr<float>(), 0, sizeof(float), stream);
        int blocks = std::min((int)((n / 4 + 255) / 256), 108 * 4);
        fused_l1_loss_b2_fwd_kernel<<<std::max(blocks, 1), 256, 0, stream>>>(
            p0c.data_ptr<float>(), t0c.data_ptr<float>(),
            p1c.data_ptr<float>(), t1c.data_ptr<float>(),
            out.data_ptr<float>(), n
        );
        ctx->save_for_backward({p0c, t0c, p1c, t1c});
        return out;
    }
    static torch::autograd::variable_list backward(
        torch::autograd::AutogradContext* ctx,
        torch::autograd::variable_list grad_outputs
    ) {
        auto saved = ctx->get_saved_variables();
        auto go = grad_outputs[0].is_contiguous() ? grad_outputs[0] : grad_outputs[0].contiguous();
        int64_t n = saved[0].numel();
        auto g0 = torch::empty_like(saved[0]);
        auto g1 = torch::empty_like(saved[2]);
        auto stream = at::cuda::getCurrentCUDAStream();
        int blocks = std::min((int)((n / 4 + 255) / 256), 108 * 4);
        fused_l1_loss_b2_bwd_kernel<<<std::max(blocks, 1), 256, 0, stream>>>(
            go.data_ptr<float>(),
            saved[0].data_ptr<float>(), saved[1].data_ptr<float>(),
            saved[2].data_ptr<float>(), saved[3].data_ptr<float>(),
            g0.data_ptr<float>(), g1.data_ptr<float>(), n
        );
        torch::Tensor undef;
        return {g0, undef, g1, undef};
    }
};

torch::Tensor fused_l1_loss_b2_autograd(
    const torch::Tensor& p0, const torch::Tensor& t0,
    const torch::Tensor& p1, const torch::Tensor& t1
) {
    return FusedL1LossB2CppFn::apply(p0, t0, p1, t1);
}

// --- Batch-2 Fused Densification Stats (replaces 11 kernels with 1!) ---
__global__ void fused_densification_stats_b2_kernel(
    float* __restrict__ max_radii2D,
    const int* __restrict__ radii0,
    const int* __restrict__ radii1,
    const float* __restrict__ g0,
    const float* __restrict__ g1,
    float* __restrict__ xyz_grad_accum,
    float* __restrict__ denom,
    int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    int r0 = radii0[i], r1 = radii1[i];
    int rmax = (r0 > r1) ? r0 : r1;
    if (rmax > 0) {
        float rf = (float)rmax;
        float mr = max_radii2D[i];
        if (rf > mr) max_radii2D[i] = rf;
        float gx = g0[i * 3 + 0] + g1[i * 3 + 0];
        float gy = g0[i * 3 + 1] + g1[i * 3 + 1];
        xyz_grad_accum[i] += sqrtf(gx * gx + gy * gy);
        denom[i] += 1.0f;
    }
}

void fused_densification_stats_b2(
    torch::Tensor max_radii2D,
    const torch::Tensor& radii0,
    const torch::Tensor& radii1,
    const torch::Tensor& vs_grad0,
    const torch::Tensor& vs_grad1,
    torch::Tensor xyz_grad_accum,
    torch::Tensor denom
) {
    int N = (int)max_radii2D.size(0);
    if (N <= 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    int blocks = (N + 255) / 256;
    fused_densification_stats_b2_kernel<<<blocks, 256, 0, stream>>>(
        max_radii2D.data_ptr<float>(),
        radii0.data_ptr<int>(),
        radii1.data_ptr<int>(),
        vs_grad0.data_ptr<float>(),
        vs_grad1.data_ptr<float>(),
        xyz_grad_accum.data_ptr<float>(),
        denom.data_ptr<float>(),
        N
    );
}

std::vector<torch::Tensor> DeformMlpPlan::forward_direct(
    const torch::Tensor& pts_base,
    const torch::Tensor& sca_base,
    const torch::Tensor& rot_base,
    const torch::Tensor& opa_base,
    double t_scalar
) const {
    TensorVecPack base_pack{{
        pts_base.is_contiguous() ? pts_base : pts_base.contiguous(),
        sca_base.is_contiguous() ? sca_base : sca_base.contiguous(),
        rot_base.is_contiguous() ? rot_base : rot_base.contiguous(),
        opa_base.is_contiguous() ? opa_base : opa_base.contiguous(),
        aabb
    }};
    TensorVecPack mlp_pack{mlp};
    TensorVecPack grids_pack{grids};
    if (use_tc && use_tf32
        && mlp[0].size(0) == 64 && mlp[0].size(1) == 64
        && mlp[8].size(0) == 3 && mlp[10].size(0) == 3 && mlp[12].size(0) == 4) {
        return FusedHexPlaneDeformActDirectTCCppFn::apply(
            pts_base, base_pack, mlp_pack, grids_pack, t_scalar, dims_flat, use_v4_768
        );
    }
    if (use_tc && use_tf32
        && mlp[0].size(0) == 128 && mlp[0].size(1) == 48
        && mlp[8].size(0) == 3 && mlp[10].size(0) == 3 && mlp[12].size(0) == 4) {
        return FusedHexPlaneDeformActDirectTCW128CppFn::apply(
            pts_base, base_pack, mlp_pack, grids_pack, t_scalar, dims_flat
        );
    }
    return FusedHexPlaneDeformActDirectCppFn::apply(
        pts_base, base_pack, mlp_pack, grids_pack, t_scalar, dims_flat, use_tf32, use_v4_768
    );
}

struct MegaAdamPlan {
    std::vector<torch::Tensor> params;
    std::vector<torch::Tensor> exp_avgs;
    std::vector<torch::Tensor> exp_avg_sqs;
    std::vector<torch::Tensor> step_tensors;
    std::vector<torch::Tensor> all_params;
    std::vector<int> group_indices;
    std::vector<double> beta1s;
    std::vector<double> beta2s;
    std::vector<double> epss;

    MegaAdamPlan(
        std::vector<torch::Tensor> p,
        std::vector<torch::Tensor> m,
        std::vector<torch::Tensor> v,
        std::vector<torch::Tensor> st,
        std::vector<torch::Tensor> all_p,
        std::vector<int> gi,
        std::vector<double> b1,
        std::vector<double> b2,
        std::vector<double> eps
    ) : params(std::move(p)), exp_avgs(std::move(m)), exp_avg_sqs(std::move(v)),
        step_tensors(std::move(st)), all_params(std::move(all_p)),
        group_indices(std::move(gi)), beta1s(std::move(b1)), beta2s(std::move(b2)), epss(std::move(eps)) {}

    void step(const std::vector<double>& group_lrs) {
        int n = (int)params.size();
        MegaAdamDesc desc{};
        std::vector<torch::Tensor> keep_grads;
        keep_grads.reserve(n);
        int active = 0, offset = 0;
        for (int i = 0; i < n; ++i) {
            const auto& g_ref = params[i].grad();
            if (!g_ref.defined()) continue;
            auto g = g_ref.is_contiguous() ? g_ref : g_ref.contiguous();
            double next_step = 1.0;
            const auto& st = step_tensors[i];
            if (!st.is_cuda() && st.scalar_type() == torch::kFloat32) {
                float* sp = st.data_ptr<float>();
                *sp += 1.0f;
                next_step = (double)(*sp);
            } else if (!st.is_cuda() && st.scalar_type() == torch::kFloat64) {
                double* sp = st.data_ptr<double>();
                *sp += 1.0;
                next_step = *sp;
            } else {
                st.add_(1.0);
                next_step = st.item<double>();
            }
            double b1 = beta1s[i], b2 = beta2s[i];
            double bc1 = 1.0 - std::pow(b1, next_step);
            double bc2 = 1.0 - std::pow(b2, next_step);
            double lr = group_lrs[group_indices[i]];
            int64_t numel = params[i].numel();
            desc.p_ptrs[active] = params[i].data_ptr<float>();
            desc.g_ptrs[active] = g.data_ptr<float>();
            desc.m_ptrs[active] = exp_avgs[i].data_ptr<float>();
            desc.v_ptrs[active] = exp_avg_sqs[i].data_ptr<float>();
            desc.numels[active] = numel;
            desc.step_sizes[active] = (float)(lr / bc1);
            desc.inv_sqrt_bc2[active] = (float)(1.0 / std::sqrt(bc2));
            desc.beta1[active] = (float)b1;
            desc.beta2[active] = (float)b2;
            desc.eps[active] = (float)epss[i];
            desc.chunk_offsets[active] = offset;
            offset += (int)((numel + ADAM_CHUNK_ELEMS - 1) / ADAM_CHUNK_ELEMS);
            keep_grads.push_back(std::move(g));
            ++active;
        }
        if (active == 0 || offset == 0) return;
        desc.chunk_offsets[active] = offset;
        desc.num_params = active;
        desc.total_chunks = offset;
        auto stream = at::cuda::getCurrentCUDAStream();
        int blocks = std::min(offset, 108 * 8);
        mega_adam_step_kernel<<<blocks, 256, 0, stream>>>(desc);
    }

    void zero_grad() {
        for (const auto& p : all_params) {
            const_cast<torch::Tensor&>(p).mutable_grad().reset();
        }
    }
};

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_regulation_forward", &fused_regulation_forward, "Fused multi-plane HexPlane regulation forward");
    m.def("fused_regulation_backward", &fused_regulation_backward, "Fused multi-plane HexPlane regulation backward");
    m.def("fused_regulation_forward_v2", &fused_regulation_forward_v2, "Fused multi-plane HexPlane regulation forward v2 (108-SM, memset)");
    m.def("fused_regulation_backward_v2", &fused_regulation_backward_v2, "Fused multi-plane HexPlane regulation backward v2 (108-SM)");
    m.def("fused_regulation_forward_v3", &fused_regulation_forward_v3, "Fused multi-plane HexPlane regulation forward v3 (float4 element-parallel)");
    m.def("fused_regulation_backward_v3", &fused_regulation_backward_v3, "Fused multi-plane HexPlane regulation backward v3 (float4 element-parallel, single alloc)");
    m.def("fused_hexplane_forward", &fused_hexplane_forward, "Fused HexPlane forward (C=32, uniform time)");
    m.def("fused_hexplane_backward", &fused_hexplane_backward, "Fused HexPlane backward (C=32, uniform time)");
    m.def("fused_hexplane_forward_v2", &fused_hexplane_forward_v2, "Fused HexPlane forward v2 (single prep + 2-scale fwd)");
    m.def("fused_hexplane_backward_v2", &fused_hexplane_backward_v2, "Fused HexPlane backward v2 (512t bwd + single finish + memset)");
    m.def("fused_hexplane_forward_v3", &fused_hexplane_forward_v3, "Fused HexPlane forward v3 (32x32 tiled coalesced prep + 2-scale fwd)");
    m.def("fused_hexplane_backward_v3", &fused_hexplane_backward_v3, "Fused HexPlane backward v3 (512t bwd + 32x32 tiled coalesced finish + packed alloc)");
    m.def("fused_hexplane_backward_v4", &fused_hexplane_backward_v4, "Fused HexPlane backward v4 (768t low-reg __ldg bwd + 32x32 tiled coalesced finish + packed alloc)");
    m.def("mega_adam_step", &mega_adam_step, "Single-launch multi-group vectorized Adam step");
    m.def("mega_adam_step_fast", &mega_adam_step_fast, "Fast C++ MegaAdam step (in-C++ grad fetch + CPU step increment)");
    m.def("fast_zero_grad", &fast_zero_grad, "Fast C++ zero_grad(set_to_none=True)");
    m.def("fused_bias_relu_fwd", &fused_bias_relu_fwd, "Fused bias + ReLU forward (W=64)");
    m.def("fused_relu_bwd_db", &fused_relu_bwd_db, "Fused ReLU backward + bias grad sum (W=64)");
    m.def("fused_relu_bwd_db_v2", &fused_relu_bwd_db_v2, "Fused ReLU backward + bias grad sum v2 (memset)");
    m.def("pack_w1_b1", &pack_w1_b1, "Pack 3x [64,64] weights & [64] biases via cudaMemcpyAsync");
    m.def("fused_deform_heads_fwd", &fused_deform_heads_fwd, "Fused ReLU + 3 deform output heads + residual add forward (W=64)");
    m.def("fused_deform_heads_bwd", &fused_deform_heads_bwd, "Fused 3 deform output heads + ReLU backward + dW/db/db1 (W=64)");
    m.def("fused_deform_heads_act_fwd", &fused_deform_heads_act_fwd, "Fused deform heads + exp/normalize/sigmoid forward");
    m.def("fused_deform_heads_act_bwd", &fused_deform_heads_act_bwd, "Fused deform heads + exp/normalize/sigmoid backward (single memset)");
    m.def("fused_gaussian_act_fwd", &fused_gaussian_act_fwd, "Fused Gaussian activations forward (exp, normalize, sigmoid)");
    m.def("fused_gaussian_act_bwd", &fused_gaussian_act_bwd, "Fused Gaussian activations backward");
    m.def("fused_l1_loss_fwd", &fused_l1_loss_fwd, "Fused L1 loss forward (float4 + double acc)");
    m.def("fused_l1_loss_bwd", &fused_l1_loss_bwd, "Fused L1 loss backward (float4)");
    m.def("fused_densification_stats", &fused_densification_stats, "Fused max_radii2D + xyz_gradient_accum + denom update");
    m.def("fused_l1_loss_autograd", &fused_l1_loss_autograd, "C++ autograd fused L1 loss (zero Python GIL)");
    m.def("fused_regulation_autograd", &fused_regulation_autograd, "C++ autograd fused regulation (zero Python GIL)");
    m.def("fused_hexplane_deform_act_autograd", &fused_hexplane_deform_act_autograd, "C++ autograd fused HexPlane + DeformMLP + activations (zero Python GIL)");
    m.def("fused_hexplane_deform_act_autograd_v4", &fused_hexplane_deform_act_autograd_v4, "C++ autograd fused HexPlane v4 (768t __ldg) + DeformMLP + activations");

    py::class_<HexPlaneRegPlan>(m, "HexPlaneRegPlan")
        .def(py::init<std::vector<torch::Tensor>, std::vector<double>, std::vector<double>>())
        .def("forward_direct", &HexPlaneRegPlan::forward_direct);

    m.def("fused_deform_mlp_w128_fwd_tc", &fused_deform_mlp_w128_fwd_tc, "Persistent TF32 TC MLP W=128 in=48 fwd");
    m.def("fused_deform_mlp_w128_bwd_tc", &fused_deform_mlp_w128_bwd_tc, "Persistent TF32 TC MLP W=128 in=48 bwd");
    m.def("fused_hexplane_deform_act_w128_eval", &fused_hexplane_deform_act_w128_eval, "Eval fused HexPlane C=16 + TC MLP W=128");
    m.def("fused_l1_loss_b2_autograd", &fused_l1_loss_b2_autograd, "Fused batch-2 L1 loss C++ autograd");
    m.def("fused_densification_stats_b2", &fused_densification_stats_b2, "Fused batch-2 densification stats");
    py::class_<DeformMlpPlan>(m, "DeformMlpPlan")
        .def(py::init<torch::Tensor, std::vector<torch::Tensor>, std::vector<torch::Tensor>, std::vector<int64_t>, bool, bool, bool>(),
             py::arg("aabb"), py::arg("mlp"), py::arg("grids"), py::arg("dims_flat"),
             py::arg("use_tf32"), py::arg("use_v4_768"), py::arg("use_tc") = false)
        .def("forward_direct", &DeformMlpPlan::forward_direct);

    py::class_<MegaAdamPlan>(m, "MegaAdamPlan")
        .def(py::init<std::vector<torch::Tensor>, std::vector<torch::Tensor>, std::vector<torch::Tensor>, std::vector<torch::Tensor>, std::vector<torch::Tensor>, std::vector<int>, std::vector<double>, std::vector<double>, std::vector<double>>())
        .def("step", &MegaAdamPlan::step)
        .def("zero_grad", &MegaAdamPlan::zero_grad);
}
