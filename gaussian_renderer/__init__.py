#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
import math
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from scene.gaussian_model import GaussianModel
from utils.sh_utils import eval_sh
from utils.opt_flags import (
    OPT_GPU_CAMERAS, OPT_CLEAN_DEFORM, OPT_FUSED_HEXPLANE,
    OPT_FAST_RASTER, OPT_DEFORM_MLP, OPT_FUSED_TAIL, OPT_ZERO_COPY_SH,
    OPT_FAST_RASTER_V2, OPT_RASTER_FAST_EXP, OPT_FAST_RASTER_V3, OPT_FUSED_PIPELINE,
    OPT_CPP_AUTOGRAD, OPT_FAST_RASTER_V4, OPT_DIRECT_GRAD, OPT_FAST_RASTER_V5,
)
from time import time as get_time

try:
    from scene import _fast_rasterizer as _fast_rasterizer_ext
except ImportError:
    _fast_rasterizer_ext = None

try:
    from scene import _fused_hexplane as _fused_hexplane_ext
except ImportError:
    _fused_hexplane_ext = None


class _FusedGaussianActFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scales, rotations, opacity):
        s_c = scales if scales.is_contiguous() else scales.contiguous()
        r_c = rotations if rotations.is_contiguous() else rotations.contiguous()
        o_c = opacity if opacity.is_contiguous() else opacity.contiguous()
        out_s, out_r, rot_inv_norm, out_o = _fused_hexplane_ext.fused_gaussian_act_fwd(s_c, r_c, o_c)
        ctx.save_for_backward(out_s, out_r, rot_inv_norm, out_o)
        return out_s, out_r, out_o

    @staticmethod
    def backward(ctx, gs, gr, go):
        out_s, out_r, rot_inv_norm, out_o = ctx.saved_tensors
        ds, dr, do = _fused_hexplane_ext.fused_gaussian_act_bwd(
            gs, gr, go, out_s, out_r, rot_inv_norm, out_o
        )
        return ds, dr, do


class _FastRasterizeSplitSH(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        means3D,
        means2D,
        sh_dc,
        sh_rest,
        colors_precomp,
        opacities,
        scales,
        rotations,
        cov3Ds_precomp,
        raster_settings,
    ):
        ctx.set_materialize_grads(False)
        empty = means3D.new_empty(0)
        m3_t = means3D if means3D.is_contiguous() else means3D.contiguous()
        dc_t = (sh_dc if sh_dc.is_contiguous() else sh_dc.contiguous()) if (sh_dc is not None and sh_dc.numel() > 0) else empty
        rs_t = (sh_rest if sh_rest.is_contiguous() else sh_rest.contiguous()) if (sh_rest is not None and sh_rest.numel() > 0) else empty
        col_t = (colors_precomp if colors_precomp.is_contiguous() else colors_precomp.contiguous()) if (colors_precomp is not None and colors_precomp.numel() > 0) else empty
        opa_t = opacities if opacities.is_contiguous() else opacities.contiguous()
        sc_t = (scales if scales.is_contiguous() else scales.contiguous()) if (scales is not None and scales.numel() > 0) else empty
        rot_t = (rotations if rotations.is_contiguous() else rotations.contiguous()) if (rotations is not None and rotations.numel() > 0) else empty
        cov_t = (cov3Ds_precomp if cov3Ds_precomp.is_contiguous() else cov3Ds_precomp.contiguous()) if (cov3Ds_precomp is not None and cov3Ds_precomp.numel() > 0) else empty

        if OPT_FAST_RASTER_V5 or OPT_FAST_RASTER_V4 or OPT_FAST_RASTER_V3:
            _fwd_fn = (
                _fast_rasterizer_ext.forward_v5 if OPT_FAST_RASTER_V5
                else (_fast_rasterizer_ext.forward_v4 if OPT_FAST_RASTER_V4 else _fast_rasterizer_ext.forward_v3)
            )
            res = _fwd_fn(
                raster_settings.bg.contiguous(),
                m3_t,
                col_t,
                opa_t,
                sc_t,
                rot_t,
                float(raster_settings.scale_modifier),
                cov_t,
                raster_settings.viewmatrix.contiguous(),
                raster_settings.projmatrix.contiguous(),
                float(raster_settings.tanfovx),
                float(raster_settings.tanfovy),
                int(raster_settings.image_height),
                int(raster_settings.image_width),
                dc_t,
                rs_t,
                int(raster_settings.sh_degree),
                raster_settings.campos.contiguous(),
                OPT_RASTER_FAST_EXP,
            )
        elif OPT_FAST_RASTER_V2:
            res = _fast_rasterizer_ext.forward_v2(
                raster_settings.bg.contiguous(),
                m3_t,
                col_t,
                opa_t,
                sc_t,
                rot_t,
                float(raster_settings.scale_modifier),
                cov_t,
                raster_settings.viewmatrix.contiguous(),
                raster_settings.projmatrix.contiguous(),
                float(raster_settings.tanfovx),
                float(raster_settings.tanfovy),
                int(raster_settings.image_height),
                int(raster_settings.image_width),
                dc_t,
                rs_t,
                int(raster_settings.sh_degree),
                raster_settings.campos.contiguous(),
                OPT_RASTER_FAST_EXP,
            )
        else:
            res = _fast_rasterizer_ext.forward_split_sh(
                raster_settings.bg.contiguous(),
                m3_t,
                col_t,
                opa_t,
                sc_t,
                rot_t,
                float(raster_settings.scale_modifier),
                cov_t,
                raster_settings.viewmatrix.contiguous(),
                raster_settings.projmatrix.contiguous(),
                float(raster_settings.tanfovx),
                float(raster_settings.tanfovy),
                int(raster_settings.image_height),
                int(raster_settings.image_width),
                dc_t,
                rs_t,
                int(raster_settings.sh_degree),
                raster_settings.campos.contiguous(),
            )
        color, radii, depth = res[0], res[1], res[2]
        ctx.raster_settings = raster_settings
        ctx.has_dc = (sh_dc is not None and sh_dc.numel() > 0)
        ctx.has_rest = (sh_rest is not None and sh_rest.numel() > 0)
        ctx.has_col = (colors_precomp is not None and colors_precomp.numel() > 0)
        ctx.has_sc = (scales is not None and scales.numel() > 0)
        ctx.has_rot = (rotations is not None and rotations.numel() > 0)
        ctx.has_cov = (cov3Ds_precomp is not None and cov3Ds_precomp.numel() > 0)
        ctx.save_for_backward(col_t, m3_t, sc_t, rot_t, cov_t, radii, dc_t, rs_t, *res[3:])
        return color, radii, depth

    @staticmethod
    def backward(ctx, grad_out_color, grad_radii, grad_depth):
        saved = ctx.saved_tensors
        col_t, m3_t, sc_t, rot_t, cov_t, radii, dc_t, rs_t = saved[:8]
        aux = saved[8:]
        rs = ctx.raster_settings
        empty = m3_t.new_empty(0)
        g_col = grad_out_color if grad_out_color is not None else torch.zeros(
            (3, int(rs.image_height), int(rs.image_width)), device=m3_t.device, dtype=m3_t.dtype
        )
        g_dep = grad_depth if (grad_depth is not None and grad_depth.numel() > 0) else empty

        if OPT_FAST_RASTER_V5 or OPT_FAST_RASTER_V4 or OPT_FAST_RASTER_V3:
            _bwd_fn = (
                _fast_rasterizer_ext.backward_v5 if OPT_FAST_RASTER_V5
                else (_fast_rasterizer_ext.backward_v4 if OPT_FAST_RASTER_V4 else _fast_rasterizer_ext.backward_v3)
            )
            bwd = _bwd_fn(
                rs.bg.contiguous(),
                m3_t,
                radii,
                col_t,
                sc_t,
                rot_t,
                float(rs.scale_modifier),
                cov_t,
                rs.viewmatrix.contiguous(),
                rs.projmatrix.contiguous(),
                float(rs.tanfovx),
                float(rs.tanfovy),
                g_col,
                g_dep,
                dc_t,
                rs_t,
                int(rs.sh_degree),
                rs.campos.contiguous(),
                OPT_RASTER_FAST_EXP,
                *aux,
            )
        elif OPT_FAST_RASTER_V2:
            bwd = _fast_rasterizer_ext.backward_v2(
                rs.bg.contiguous(),
                m3_t,
                radii,
                col_t,
                sc_t,
                rot_t,
                float(rs.scale_modifier),
                cov_t,
                rs.viewmatrix.contiguous(),
                rs.projmatrix.contiguous(),
                float(rs.tanfovx),
                float(rs.tanfovy),
                g_col,
                g_dep,
                dc_t,
                rs_t,
                int(rs.sh_degree),
                rs.campos.contiguous(),
                OPT_RASTER_FAST_EXP,
                *aux,
            )
        else:
            bwd = _fast_rasterizer_ext.backward_split_sh(
                rs.bg.contiguous(),
                m3_t,
                radii,
                col_t,
                sc_t,
                rot_t,
                float(rs.scale_modifier),
                cov_t,
                rs.viewmatrix.contiguous(),
                rs.projmatrix.contiguous(),
                float(rs.tanfovx),
                float(rs.tanfovy),
                g_col,
                g_dep,
                dc_t,
                rs_t,
                int(rs.sh_degree),
                rs.campos.contiguous(),
                *aux,
            )
        (
            grad_means2D, grad_colors_precomp, grad_opacities,
            grad_means3D, grad_cov3Ds_precomp, grad_sh_dc, grad_sh_rest,
            grad_scales, grad_rotations
        ) = bwd
        return (
            grad_means3D,
            grad_means2D,
            grad_sh_dc if ctx.has_dc else None,
            grad_sh_rest if ctx.has_rest else None,
            grad_colors_precomp if ctx.has_col else None,
            grad_opacities,
            grad_scales if ctx.has_sc else None,
            grad_rotations if ctx.has_rot else None,
            grad_cov3Ds_precomp if ctx.has_cov else None,
            None,
        )


class _FastRasterizeGaussians(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        means3D,
        means2D,
        sh,
        colors_precomp,
        opacities,
        scales,
        rotations,
        cov3Ds_precomp,
        raster_settings,
    ):
        ctx.set_materialize_grads(False)
        empty = means3D.new_empty(0)
        sh_t = sh.contiguous() if sh is not None and sh.numel() > 0 else empty
        col_t = colors_precomp.contiguous() if colors_precomp is not None and colors_precomp.numel() > 0 else empty
        sc_t = scales.contiguous() if scales is not None and scales.numel() > 0 else empty
        rot_t = rotations.contiguous() if rotations is not None and rotations.numel() > 0 else empty
        cov_t = cov3Ds_precomp.contiguous() if cov3Ds_precomp is not None and cov3Ds_precomp.numel() > 0 else empty

        res = _fast_rasterizer_ext.forward(
            raster_settings.bg.contiguous(),
            means3D.contiguous(),
            col_t,
            opacities.contiguous(),
            sc_t,
            rot_t,
            float(raster_settings.scale_modifier),
            cov_t,
            raster_settings.viewmatrix.contiguous(),
            raster_settings.projmatrix.contiguous(),
            float(raster_settings.tanfovx),
            float(raster_settings.tanfovy),
            int(raster_settings.image_height),
            int(raster_settings.image_width),
            sh_t,
            int(raster_settings.sh_degree),
            raster_settings.campos.contiguous(),
        )
        color, radii, depth = res[0], res[1], res[2]
        ctx.raster_settings = raster_settings
        ctx.has_sh = (sh is not None and sh.numel() > 0)
        ctx.has_col = (colors_precomp is not None and colors_precomp.numel() > 0)
        ctx.has_sc = (scales is not None and scales.numel() > 0)
        ctx.has_rot = (rotations is not None and rotations.numel() > 0)
        ctx.has_cov = (cov3Ds_precomp is not None and cov3Ds_precomp.numel() > 0)
        ctx.save_for_backward(
            col_t, means3D.contiguous(), sc_t, rot_t, cov_t, radii, sh_t, *res[3:]
        )
        return color, radii, depth

    @staticmethod
    def backward(ctx, grad_out_color, grad_radii, grad_depth):
        saved = ctx.saved_tensors
        col_t, means3D, sc_t, rot_t, cov_t, radii, sh_t = saved[:7]
        aux = saved[7:]
        rs = ctx.raster_settings
        empty = means3D.new_empty(0)
        g_col = grad_out_color if grad_out_color is not None else torch.zeros(
            (3, int(rs.image_height), int(rs.image_width)), device=means3D.device, dtype=means3D.dtype
        )
        g_dep = grad_depth if (grad_depth is not None and grad_depth.numel() > 0) else empty

        bwd = _fast_rasterizer_ext.backward(
            rs.bg.contiguous(),
            means3D,
            radii,
            col_t,
            sc_t,
            rot_t,
            float(rs.scale_modifier),
            cov_t,
            rs.viewmatrix.contiguous(),
            rs.projmatrix.contiguous(),
            float(rs.tanfovx),
            float(rs.tanfovy),
            g_col,
            g_dep,
            sh_t,
            int(rs.sh_degree),
            rs.campos.contiguous(),
            *aux,
        )
        grad_means2D, grad_colors_precomp, grad_opacities, grad_means3D, grad_cov3Ds_precomp, grad_sh, grad_scales, grad_rotations = bwd
        return (
            grad_means3D,
            grad_means2D,
            grad_sh if ctx.has_sh else None,
            grad_colors_precomp if ctx.has_col else None,
            grad_opacities,
            grad_scales if ctx.has_sc else None,
            grad_rotations if ctx.has_rot else None,
            grad_cov3Ds_precomp if ctx.has_cov else None,
            None,
        )
_EMPTY_CUDA_F32_CACHE = {}

def _get_empty_f32(device):
    t = _EMPTY_CUDA_F32_CACHE.get(device)
    if t is None:
        t = torch.empty(0, dtype=torch.float32, device=device)
        _EMPTY_CUDA_F32_CACHE[device] = t
    return t


def render(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, override_color = None, stage="fine", cam_type=None):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
    if (
        OPT_CPP_AUTOGRAD
        and OPT_FAST_RASTER_V3
        and OPT_ZERO_COPY_SH
        and OPT_FUSED_TAIL
        and OPT_DEFORM_MLP
        and OPT_FUSED_PIPELINE
        and OPT_FUSED_HEXPLANE
        and OPT_GPU_CAMERAS
        and OPT_CLEAN_DEFORM
        and _fast_rasterizer_ext is not None
        and _fused_hexplane_ext is not None
        and cam_type != "PanopticSports"
        and not pipe.debug
        and override_color is None
        and not pipe.convert_SHs_python
        and not pipe.compute_cov3D_python
        and "fine" in stage
    ):
        means3D = pc._xyz
        if (
            means3D.is_cuda
            and means3D.dtype == torch.float32
            and pc.scaling_activation is torch.exp
            and pc.rotation_activation is torch.nn.functional.normalize
            and pc.opacity_activation is torch.sigmoid
        ):
            def_res = pc._deformation.deformation_net.forward_dynamic_with_act_cpp(
                means3D, pc._scaling, pc._rotation, pc._opacity, float(viewpoint_camera.time)
            )
            if def_res is not None:
                means3D_final, scales_final, rotations_final, opacity = def_res
                screenspace_points = torch.empty_like(means3D, requires_grad=True)
                empty_t = _get_empty_f32(means3D.device)
                tanfovx = getattr(viewpoint_camera, "tanfovx", None)
                if tanfovx is None:
                    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
                tanfovy = getattr(viewpoint_camera, "tanfovy", None)
                if tanfovy is None:
                    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
                wvt = viewpoint_camera.world_view_transform
                fpt = viewpoint_camera.full_proj_transform
                cc = viewpoint_camera.camera_center
                if OPT_DIRECT_GRAD and (OPT_FAST_RASTER_V5 or OPT_FAST_RASTER_V4):
                    _direct_rast_fn = (
                        _fast_rasterizer_ext.rasterize_split_sh_v5_direct_autograd
                        if OPT_FAST_RASTER_V5
                        else _fast_rasterizer_ext.rasterize_split_sh_v4_direct_autograd
                    )
                    rendered_image, radii, depth, vis_filter = _direct_rast_fn(
                        means3D_final,
                        screenspace_points,
                        pc._features_dc,
                        pc._features_rest,
                        opacity,
                        scales_final,
                        rotations_final,
                        bg_color,
                        wvt if wvt.is_cuda else wvt.cuda(),
                        fpt if fpt.is_cuda else fpt.cuda(),
                        cc if cc.is_cuda else cc.cuda(),
                        float(scaling_modifier),
                        float(tanfovx),
                        float(tanfovy),
                        int(viewpoint_camera.image_height),
                        int(viewpoint_camera.image_width),
                        int(pc.active_sh_degree),
                        OPT_RASTER_FAST_EXP,
                    )
                else:
                    _rast_fn = (
                        _fast_rasterizer_ext.rasterize_split_sh_v5_autograd
                        if OPT_FAST_RASTER_V5
                        else (
                            _fast_rasterizer_ext.rasterize_split_sh_v4_autograd
                            if OPT_FAST_RASTER_V4
                            else _fast_rasterizer_ext.rasterize_split_sh_v3_autograd
                        )
                    )
                    rendered_image, radii, depth, vis_filter = _rast_fn(
                        means3D_final,
                        screenspace_points,
                        pc._features_dc,
                        pc._features_rest,
                        empty_t,
                        opacity,
                        scales_final,
                        rotations_final,
                        empty_t,
                        bg_color,
                        wvt if wvt.is_cuda else wvt.cuda(),
                        fpt if fpt.is_cuda else fpt.cuda(),
                        cc if cc.is_cuda else cc.cuda(),
                        float(scaling_modifier),
                        float(tanfovx),
                        float(tanfovy),
                        int(viewpoint_camera.image_height),
                        int(viewpoint_camera.image_width),
                        int(pc.active_sh_degree),
                        OPT_RASTER_FAST_EXP,
                    )
                return {
                    "render": rendered_image,
                    "viewspace_points": screenspace_points,
                    "visibility_filter": vis_filter,
                    "radii": radii,
                    "depth": depth,
                }
 
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    if OPT_FUSED_TAIL and OPT_FAST_RASTER and _fast_rasterizer_ext is not None and not pipe.debug:
        screenspace_points = torch.empty_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda")
    elif OPT_CLEAN_DEFORM:
        screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda")
    else:
        screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
        try:
            screenspace_points.retain_grad()
        except:
            pass

    # Set up rasterization configuration
    
    means3D = pc.get_xyz
    _can_skip_time_fill = (
        OPT_FUSED_TAIL
        and OPT_FUSED_HEXPLANE
        and _fused_hexplane_ext is not None
        and "fine" in stage
        and not pc._deformation.deformation_net.no_grid
        and pc._deformation.deformation_net.grid.concat_features
        and pc._deformation.deformation_net.grid.grid_config[0]["grid_dimensions"] == 2
        and means3D.is_cuda
        and means3D.dtype == torch.float32
    )
    if cam_type != "PanopticSports":
        if OPT_GPU_CAMERAS:
            tanfovx = getattr(viewpoint_camera, "tanfovx", None)
            if tanfovx is None:
                tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
            tanfovy = getattr(viewpoint_camera, "tanfovy", None)
            if tanfovy is None:
                tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
            wvt = viewpoint_camera.world_view_transform
            fpt = viewpoint_camera.full_proj_transform
            cc = viewpoint_camera.camera_center
            raster_settings = GaussianRasterizationSettings(
                image_height=int(viewpoint_camera.image_height),
                image_width=int(viewpoint_camera.image_width),
                tanfovx=tanfovx,
                tanfovy=tanfovy,
                bg=bg_color,
                scale_modifier=scaling_modifier,
                viewmatrix=wvt if wvt.is_cuda else wvt.cuda(),
                projmatrix=fpt if fpt.is_cuda else fpt.cuda(),
                sh_degree=pc.active_sh_degree,
                campos=cc if cc.is_cuda else cc.cuda(),
                prefiltered=False,
                debug=pipe.debug
            )
            if _can_skip_time_fill:
                time = torch.empty((1, 1), dtype=means3D.dtype, device=means3D.device)
                time._uniform_scalar = float(viewpoint_camera.time)
            else:
                time = torch.full((means3D.shape[0], 1), float(viewpoint_camera.time), dtype=means3D.dtype, device=means3D.device)
                if OPT_FUSED_HEXPLANE:
                    time._uniform_scalar = float(viewpoint_camera.time)
        else:
            tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
            tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
            raster_settings = GaussianRasterizationSettings(
                image_height=int(viewpoint_camera.image_height),
                image_width=int(viewpoint_camera.image_width),
                tanfovx=tanfovx,
                tanfovy=tanfovy,
                bg=bg_color,
                scale_modifier=scaling_modifier,
                viewmatrix=viewpoint_camera.world_view_transform.cuda(),
                projmatrix=viewpoint_camera.full_proj_transform.cuda(),
                sh_degree=pc.active_sh_degree,
                campos=viewpoint_camera.camera_center.cuda(),
                prefiltered=False,
                debug=pipe.debug
            )
            time = torch.tensor(viewpoint_camera.time).to(means3D.device).repeat(means3D.shape[0],1)
            if OPT_FUSED_HEXPLANE:
                time._uniform_scalar = float(viewpoint_camera.time)
    else:
        raster_settings = viewpoint_camera['camera']
        if OPT_GPU_CAMERAS:
            time = torch.full((means3D.shape[0], 1), float(viewpoint_camera['time']), dtype=means3D.dtype, device=means3D.device)
        else:
            time=torch.tensor(viewpoint_camera['time']).to(means3D.device).repeat(means3D.shape[0],1)
        if OPT_FUSED_HEXPLANE:
            time._uniform_scalar = float(viewpoint_camera['time'])

    # means3D = pc.get_xyz
    # add deformation to each points
    # deformation = pc.get_deformation

    
    means2D = screenspace_points
    opacity = pc._opacity
    use_split_sh = (
        OPT_ZERO_COPY_SH
        and OPT_FAST_RASTER
        and _fast_rasterizer_ext is not None
        and not pipe.debug
        and override_color is None
        and not pipe.convert_SHs_python
        and means3D.is_cuda
        and means3D.dtype == torch.float32
        and ("fine" not in stage or pc._deformation.deformation_net.args.no_dshs)
    )
    shs = None if use_split_sh else pc.get_features

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        scales = pc._scaling
        rotations = pc._rotation
    std_act = (
        pc.scaling_activation is torch.exp
        and pc.rotation_activation is torch.nn.functional.normalize
        and pc.opacity_activation is torch.sigmoid
    )
    act_applied = False
    deformation_point = pc._deformation_table
    if "coarse" in stage:
        means3D_final, scales_final, rotations_final, opacity_final, shs_final = means3D, scales, rotations, opacity, shs
    elif "fine" in stage:
        if OPT_FUSED_TAIL and OPT_DEFORM_MLP and std_act and scales is not None and rotations is not None:
            means3D_final, scales_final, rotations_final, opacity, shs_final, act_applied = pc._deformation.forward_dynamic_with_act(
                means3D, scales, rotations, opacity, shs, time
            )
            opacity_final = opacity
        else:
            means3D_final, scales_final, rotations_final, opacity_final, shs_final = pc._deformation(
                means3D, scales, rotations, opacity, shs, time
            )
    else:
        raise NotImplementedError

    if not act_applied:
        if (
            OPT_FUSED_TAIL
            and _fused_hexplane_ext is not None
            and std_act
            and scales_final is not None
            and rotations_final is not None
            and scales_final.is_cuda
            and scales_final.dtype == torch.float32
        ):
            scales_final, rotations_final, opacity = _FusedGaussianActFn.apply(
                scales_final, rotations_final, opacity_final
            )
        else:
            scales_final = pc.scaling_activation(scales_final)
            rotations_final = pc.rotation_activation(rotations_final)
            opacity = pc.opacity_activation(opacity_final)
    # print(opacity.max())
    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    # shs = None
    colors_precomp = None
    if override_color is None:
        if pipe.convert_SHs_python:
            shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree+1)**2)
            dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.cuda().repeat(pc.get_features.shape[0], 1))
            dir_pp_normalized = dir_pp/dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        else:
            pass
            # shs = 
    else:
        colors_precomp = override_color

    # Rasterize visible Gaussians to image, obtain their radii (on screen). 
    # time3 = get_time()
    if use_split_sh:
        rendered_image, radii, depth = _FastRasterizeSplitSH.apply(
            means3D_final,
            means2D,
            pc._features_dc,
            pc._features_rest,
            colors_precomp,
            opacity,
            scales_final,
            rotations_final,
            cov3D_precomp,
            raster_settings,
        )
    elif OPT_FAST_RASTER and _fast_rasterizer_ext is not None and not pipe.debug and means3D_final.is_cuda and means3D_final.dtype == torch.float32:
        rendered_image, radii, depth = _FastRasterizeGaussians.apply(
            means3D_final,
            means2D,
            shs_final,
            colors_precomp,
            opacity,
            scales_final,
            rotations_final,
            cov3D_precomp,
            raster_settings,
        )
    else:
        rasterizer = GaussianRasterizer(raster_settings=raster_settings)
        rendered_image, radii, depth = rasterizer(
            means3D = means3D_final,
            means2D = means2D,
            shs = shs_final,
            colors_precomp = colors_precomp,
            opacities = opacity,
            scales = scales_final,
            rotations = rotations_final,
            cov3D_precomp = cov3D_precomp)
    # time4 = get_time()
    # print("rasterization:",time4-time3)
    # breakpoint()
    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    return {"render": rendered_image,
            "viewspace_points": screenspace_points,
            "visibility_filter" : radii > 0,
            "radii": radii,
            "depth":depth}

