import functools
import math
import os
import time
from tkinter import W

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
from utils.graphics_utils import apply_rotation, batch_quaternion_multiply
from utils.opt_flags import OPT_CLEAN_DEFORM, OPT_FUSED_HEXPLANE, OPT_DEFORM_MLP, OPT_MLP_TF32, OPT_FUSED_TAIL, OPT_FUSED_PIPELINE, OPT_FUSED_HEXPLANE_V3, OPT_CPP_AUTOGRAD, OPT_HEXPLANE_BWD_V4, OPT_DIRECT_GRAD, OPT_FUSED_MLP_TC
from scene.hexplane import HexPlaneField
from scene.grid import DenseGrid

try:
    from scene import _fused_hexplane as _fused_hexplane_ext
except ImportError:
    _fused_hexplane_ext = None


class _FusedDeformMlpActW64Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, grid_feature, W0, b0,
        W1p, b1p, W1s, b1s, W1r, b1r,
        pts_base, sca_base, rot_base, opa_base,
        Wp, bp, Ws, bs, Wr, br, use_tf32
    ):
        W1, b1 = _fused_hexplane_ext.pack_w1_b1(
            W1p.contiguous(), W1s.contiguous(), W1r.contiguous(),
            b1p.contiguous(), b1s.contiguous(), b1r.contiguous(),
        )
        if use_tf32:
            prev = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = True
            try:
                pre0 = torch.mm(grid_feature, W0.t())
                h_relu = _fused_hexplane_ext.fused_bias_relu_fwd(pre0, b0.contiguous())
                h1_pre = torch.addmm(b1, h_relu, W1.t())
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev
        else:
            pre0 = torch.mm(grid_feature, W0.t())
            h_relu = _fused_hexplane_ext.fused_bias_relu_fwd(pre0, b0.contiguous())
            h1_pre = torch.addmm(b1, h_relu, W1.t())

        out_p, out_s, out_r, rot_inv_norm, out_o = _fused_hexplane_ext.fused_deform_heads_act_fwd(
            h1_pre, pts_base.contiguous(), sca_base.contiguous(),
            rot_base.contiguous(), opa_base.contiguous(),
            Wp.contiguous(), bp.contiguous(),
            Ws.contiguous(), bs.contiguous(),
            Wr.contiguous(), br.contiguous(),
        )
        ctx.use_tf32 = use_tf32
        ctx.save_for_backward(
            grid_feature, W0, W1, h_relu, h1_pre,
            out_s, out_r, rot_inv_norm, out_o, Wp, Ws, Wr
        )
        return out_p, out_s, out_r, out_o

    @staticmethod
    def backward(ctx, gp, gs, gr, go):
        (
            grid_feature, W0, W1, h_relu, h1_pre,
            out_s, out_r, rot_inv_norm, out_o, Wp, Ws, Wr
        ) = ctx.saved_tensors
        (
            d_h1, d_sca_b, d_rot_b, d_opa_b,
            dWp, dbp, dWs, dbs, dWr, dbr, db1
        ) = _fused_hexplane_ext.fused_deform_heads_act_bwd(
            h1_pre, gp, gs, gr, go, out_s, out_r, rot_inv_norm, out_o, Wp, Ws, Wr
        )
        if ctx.use_tf32:
            prev = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = True
            try:
                d_h_relu = torch.mm(d_h1, W1)
                d_W1 = torch.mm(d_h1.t(), h_relu)
                gi0, db0 = _fused_hexplane_ext.fused_relu_bwd_db_v2(d_h_relu, h_relu)
                d_grid = torch.mm(gi0, W0)
                d_W0 = torch.mm(gi0.t(), grid_feature)
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev
        else:
            d_h_relu = torch.mm(d_h1, W1)
            d_W1 = torch.mm(d_h1.t(), h_relu)
            gi0, db0 = _fused_hexplane_ext.fused_relu_bwd_db_v2(d_h_relu, h_relu)
            d_grid = torch.mm(gi0, W0)
            d_W0 = torch.mm(gi0.t(), grid_feature)

        return (
            d_grid, d_W0, db0,
            d_W1.narrow(0, 0, 64), db1.narrow(0, 0, 64),
            d_W1.narrow(0, 64, 64), db1.narrow(0, 64, 64),
            d_W1.narrow(0, 128, 64), db1.narrow(0, 128, 64),
            gp, d_sca_b, d_rot_b, d_opa_b,
            dWp, dbp, dWs, dbs, dWr, dbr, None
        )


class _FusedHexPlaneDeformActFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, pts_base, sca_base, rot_base, opa_base,
        aabb, t_scalar, dims_flat, use_tf32,
        W0, b0, W1p, b1p, W1s, b1s, W1r, b1r,
        Wp, bp, Ws, bs, Wr, br,
        *grids_flat
    ):
        pts_c = pts_base if pts_base.is_contiguous() else pts_base.contiguous()
        aabb_c = aabb if aabb.is_contiguous() else aabb.contiguous()
        grids_list = [g if g.is_contiguous() else g.contiguous() for g in grids_flat]
        if OPT_FUSED_HEXPLANE_V3:
            hp_res = _fused_hexplane_ext.fused_hexplane_forward_v3(pts_c, aabb_c, float(t_scalar), grids_list)
        else:
            hp_res = _fused_hexplane_ext.fused_hexplane_forward_v2(pts_c, aabb_c, float(t_scalar), grids_list)
        grid_feature, saved_buf = hp_res[0], hp_res[1]

        W1, b1 = _fused_hexplane_ext.pack_w1_b1(
            W1p.contiguous(), W1s.contiguous(), W1r.contiguous(),
            b1p.contiguous(), b1s.contiguous(), b1r.contiguous(),
        )
        if use_tf32:
            prev = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = True
            try:
                pre0 = torch.mm(grid_feature, W0.t())
                h_relu = _fused_hexplane_ext.fused_bias_relu_fwd(pre0, b0.contiguous())
                h1_pre = torch.addmm(b1, h_relu, W1.t())
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev
        else:
            pre0 = torch.mm(grid_feature, W0.t())
            h_relu = _fused_hexplane_ext.fused_bias_relu_fwd(pre0, b0.contiguous())
            h1_pre = torch.addmm(b1, h_relu, W1.t())

        out_p, out_s, out_r, rot_inv_norm, out_o = _fused_hexplane_ext.fused_deform_heads_act_fwd(
            h1_pre, pts_c, sca_base.contiguous(),
            rot_base.contiguous(), opa_base.contiguous(),
            Wp.contiguous(), bp.contiguous(),
            Ws.contiguous(), bs.contiguous(),
            Wr.contiguous(), br.contiguous(),
        )
        ctx.t_scalar = float(t_scalar)
        ctx.dims_flat = dims_flat
        ctx.use_tf32 = use_tf32
        ctx.save_for_backward(
            pts_c, aabb_c, saved_buf,
            grid_feature, W0, W1, h_relu, h1_pre,
            out_s, out_r, rot_inv_norm, out_o, Wp, Ws, Wr
        )
        return out_p, out_s, out_r, out_o

    @staticmethod
    def backward(ctx, gp, gs, gr, go):
        (
            pts_c, aabb_c, saved_buf,
            grid_feature, W0, W1, h_relu, h1_pre,
            out_s, out_r, rot_inv_norm, out_o, Wp, Ws, Wr
        ) = ctx.saved_tensors
        (
            d_h1, d_sca_b, d_rot_b, d_opa_b,
            dWp, dbp, dWs, dbs, dWr, dbr, db1
        ) = _fused_hexplane_ext.fused_deform_heads_act_bwd(
            h1_pre, gp, gs, gr, go, out_s, out_r, rot_inv_norm, out_o, Wp, Ws, Wr
        )
        if ctx.use_tf32:
            prev = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = True
            try:
                d_h_relu = torch.mm(d_h1, W1)
                d_W1 = torch.mm(d_h1.t(), h_relu)
                gi0, db0 = _fused_hexplane_ext.fused_relu_bwd_db_v2(d_h_relu, h_relu)
                d_grid = torch.mm(gi0, W0)
                d_W0 = torch.mm(gi0.t(), grid_feature)
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev
        else:
            d_h_relu = torch.mm(d_h1, W1)
            d_W1 = torch.mm(d_h1.t(), h_relu)
            gi0, db0 = _fused_hexplane_ext.fused_relu_bwd_db_v2(d_h_relu, h_relu)
            d_grid = torch.mm(gi0, W0)
            d_W0 = torch.mm(gi0.t(), grid_feature)

        if OPT_FUSED_HEXPLANE_V3:
            hp_bwd = _fused_hexplane_ext.fused_hexplane_backward_v3(
                d_grid, pts_c, aabb_c, ctx.t_scalar, ctx.dims_flat, saved_buf
            )
        else:
            hp_bwd = _fused_hexplane_ext.fused_hexplane_backward_v2(
                d_grid, pts_c, aabb_c, ctx.t_scalar, ctx.dims_flat, saved_buf
            )
        d_pts_total = hp_bwd[0].add_(gp)
        return (
            d_pts_total, d_sca_b, d_rot_b, d_opa_b,
            None, None, None, None,
            d_W0, db0,
            d_W1.narrow(0, 0, 64), db1.narrow(0, 0, 64),
            d_W1.narrow(0, 64, 64), db1.narrow(0, 64, 64),
            d_W1.narrow(0, 128, 64), db1.narrow(0, 128, 64),
            dWp, dbp, dWs, dbs, dWr, dbr,
            *hp_bwd[1:]
        )


class _FusedLinearReluW64Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, use_tf32):
        if use_tf32:
            prev = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = True
            try:
                pre = torch.mm(x, weight.t())
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev
        else:
            pre = torch.mm(x, weight.t())
        y = _fused_hexplane_ext.fused_bias_relu_fwd(pre, bias.contiguous())
        ctx.use_tf32 = use_tf32
        ctx.save_for_backward(x, weight, y)
        return y

    @staticmethod
    def backward(ctx, grad_out):
        x, weight, y = ctx.saved_tensors
        gi, gb = _fused_hexplane_ext.fused_relu_bwd_db(grad_out, y)
        if ctx.use_tf32:
            prev = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = True
            try:
                gx = torch.mm(gi, weight)
                gw = torch.mm(gi.t(), x)
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev
        else:
            gx = torch.mm(gi, weight)
            gw = torch.mm(gi.t(), x)
        return gx, gw, gb, None


class _FusedDeformHeadsW64Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h_relu, w1, b1, pts_base, sca_base, rot_base, Wp, bp, Ws, bs, Wr, br, use_tf32):
        if use_tf32:
            prev = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = True
            try:
                h1_pre = torch.addmm(b1, h_relu, w1.t())
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev
        else:
            h1_pre = torch.addmm(b1, h_relu, w1.t())
        out_p, out_s, out_r = _fused_hexplane_ext.fused_deform_heads_fwd(
            h1_pre, pts_base.contiguous(), sca_base.contiguous(), rot_base.contiguous(),
            Wp.contiguous(), bp.contiguous(), Ws.contiguous(), bs.contiguous(),
            Wr.contiguous(), br.contiguous()
        )
        ctx.use_tf32 = use_tf32
        ctx.save_for_backward(h_relu, w1, h1_pre, Wp, Ws, Wr)
        return out_p, out_s, out_r

    @staticmethod
    def backward(ctx, gp, gs, gr):
        h_relu, w1, h1_pre, Wp, Ws, Wr = ctx.saved_tensors
        d_h1, dWp, dbp, dWs, dbs, dWr, dbr, db1 = _fused_hexplane_ext.fused_deform_heads_bwd(
            h1_pre, gp, gs, gr, Wp, Ws, Wr
        )
        if ctx.use_tf32:
            prev = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = True
            try:
                d_h_relu = torch.mm(d_h1, w1)
                d_w1 = torch.mm(d_h1.t(), h_relu)
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev
        else:
            d_h_relu = torch.mm(d_h1, w1)
            d_w1 = torch.mm(d_h1.t(), h_relu)
        return d_h_relu, d_w1, db1, gp, gs, gr, dWp, dbp, dWs, dbs, dWr, dbr, None
# from scene.grid import HashHexPlane
class Deformation(nn.Module):
    def __init__(self, D=8, W=256, input_ch=27, input_ch_time=9, grid_pe=0, skips=[], args=None):
        super(Deformation, self).__init__()
        self.D = D
        self.W = W
        self.input_ch = input_ch
        self.input_ch_time = input_ch_time
        self.skips = skips
        self.grid_pe = grid_pe
        self.no_grid = args.no_grid
        self.grid = HexPlaneField(args.bounds, args.kplanes_config, args.multires)
        # breakpoint()
        self.args = args
        # self.args.empty_voxel=True
        if self.args.empty_voxel:
            self.empty_voxel = DenseGrid(channels=1, world_size=[64,64,64])
        if self.args.static_mlp:
            self.static_mlp = nn.Sequential(nn.ReLU(),nn.Linear(self.W,self.W),nn.ReLU(),nn.Linear(self.W, 1))
        
        self.ratio=0
        self.create_net()
    @property
    def get_aabb(self):
        return self.grid.get_aabb
    def set_aabb(self, xyz_max, xyz_min):
        print("Deformation Net Set aabb",xyz_max, xyz_min)
        self.grid.set_aabb(xyz_max, xyz_min)
        if self.args.empty_voxel:
            self.empty_voxel.set_aabb(xyz_max, xyz_min)
    def create_net(self):
        mlp_out_dim = 0
        if self.grid_pe !=0:
            
            grid_out_dim = self.grid.feat_dim+(self.grid.feat_dim)*2 
        else:
            grid_out_dim = self.grid.feat_dim
        if self.no_grid:
            self.feature_out = [nn.Linear(4,self.W)]
        else:
            self.feature_out = [nn.Linear(mlp_out_dim + grid_out_dim ,self.W)]
        
        for i in range(self.D-1):
            self.feature_out.append(nn.ReLU())
            self.feature_out.append(nn.Linear(self.W,self.W))
        self.feature_out = nn.Sequential(*self.feature_out)
        self.pos_deform = nn.Sequential(nn.ReLU(),nn.Linear(self.W,self.W),nn.ReLU(),nn.Linear(self.W, 3))
        self.scales_deform = nn.Sequential(nn.ReLU(),nn.Linear(self.W,self.W),nn.ReLU(),nn.Linear(self.W, 3))
        self.rotations_deform = nn.Sequential(nn.ReLU(),nn.Linear(self.W,self.W),nn.ReLU(),nn.Linear(self.W, 4))
        self.opacity_deform = nn.Sequential(nn.ReLU(),nn.Linear(self.W,self.W),nn.ReLU(),nn.Linear(self.W, 1))
        self.shs_deform = nn.Sequential(nn.ReLU(),nn.Linear(self.W,self.W),nn.ReLU(),nn.Linear(self.W, 16*3))

    def query_time(self, rays_pts_emb, scales_emb, rotations_emb, time_feature, time_emb):

        if self.no_grid:
            h = torch.cat([rays_pts_emb[:,:3],time_emb[:,:1]],-1)
        else:
            if OPT_CLEAN_DEFORM:
                pts_in = rays_pts_emb if rays_pts_emb.shape[-1] == 3 else rays_pts_emb[:, :3]
                time_in = time_emb if time_emb.shape[-1] == 1 else time_emb[:, :1]
                grid_feature = self.grid(pts_in, time_in)
                if self.grid_pe > 1:
                    grid_feature = poc_fre(grid_feature, self.grid_pe)
                hidden = grid_feature
            else:
                time_in = time_emb if (OPT_FUSED_HEXPLANE and time_emb.shape[-1] == 1) else time_emb[:,:1]
                grid_feature = self.grid(rays_pts_emb[:,:3], time_in)
                # breakpoint()
                if self.grid_pe > 1:
                    grid_feature = poc_fre(grid_feature,self.grid_pe)
                hidden = torch.cat([grid_feature],-1) 
        
        
        hidden = self.feature_out(hidden)   
 

        return hidden
    @property
    def get_empty_ratio(self):
        return self.ratio
    def forward(self, rays_pts_emb, scales_emb=None, rotations_emb=None, opacity = None,shs_emb=None, time_feature=None, time_emb=None):
        if time_emb is None:
            return self.forward_static(rays_pts_emb[:,:3])
        else:
            return self.forward_dynamic(rays_pts_emb, scales_emb, rotations_emb, opacity, shs_emb, time_feature, time_emb)

    def forward_static(self, rays_pts_emb):
        grid_feature = self.grid(rays_pts_emb[:,:3])
        dx = self.static_mlp(grid_feature)
        return rays_pts_emb[:, :3] + dx
    def forward_dynamic_with_act_cpp(self, pts_base, scales_base, rot_base, opa_base, t_scalar):
        if _fused_hexplane_ext is None:
            return None
        cache = getattr(self, "_cpp_hp_deform_cache", None)
        if cache is not None:
            if cache is False:
                return None
            (
                aabb, W0, b0, W1p, b1p, W1s, b1s, W1r, b1r,
                Wp, bp, Ws, bs, Wr, br, grids_list, dims_flat, deform_plan
            ) = cache
            if self.grid.grids[0][0] is grids_list[0] and self.feature_out[0].weight is W0:
                if deform_plan is not None and pts_base.requires_grad and torch.is_grad_enabled():
                    return deform_plan.forward_direct(pts_base, scales_base, rot_base, opa_base, t_scalar)
                if self.W == 128:
                    if not torch.is_grad_enabled():
                        return _fused_hexplane_ext.fused_hexplane_deform_act_w128_eval(
                            pts_base, scales_base, rot_base, opa_base, aabb,
                            W0, b0, W1p, b1p, W1s, b1s, W1r, b1r,
                            Wp, bp, Ws, bs, Wr, br,
                            grids_list, t_scalar
                        )
                    return None
                if OPT_HEXPLANE_BWD_V4:
                    return _fused_hexplane_ext.fused_hexplane_deform_act_autograd_v4(
                        pts_base, scales_base, rot_base, opa_base, aabb,
                        W0, b0, W1p, b1p, W1s, b1s, W1r, b1r,
                        Wp, bp, Ws, bs, Wr, br,
                        grids_list, t_scalar, dims_flat, OPT_MLP_TF32
                    )
                return _fused_hexplane_ext.fused_hexplane_deform_act_autograd(
                    pts_base, scales_base, rot_base, opa_base, aabb,
                    W0, b0, W1p, b1p, W1s, b1s, W1r, b1r,
                    Wp, bp, Ws, bs, Wr, br,
                    grids_list, t_scalar, dims_flat, OPT_MLP_TF32, OPT_FUSED_HEXPLANE_V3
                )
        is_w64 = (self.W == 64)
        is_w128_tc = (self.W == 128 and OPT_FUSED_MLP_TC and OPT_MLP_TF32 and OPT_DIRECT_GRAD and OPT_FUSED_HEXPLANE_V3 and self.grid.feat_dim == 48)
        ok = (
            not self.no_grid
            and self.grid_pe <= 1
            and (is_w64 or is_w128_tc)
            and len(self.feature_out) == 1
            and not self.args.static_mlp
            and not self.args.empty_voxel
            and not self.args.no_dx
            and not self.args.no_ds
            and not self.args.no_dr
            and not self.args.apply_rotation
            and self.args.no_do
            and self.args.no_dshs
            and self.grid.concat_features
            and self.grid.grid_config[0]["grid_dimensions"] == 2
        )
        if not ok:
            self._cpp_hp_deform_cache = False
            return None
        grids_list = []
        dims_flat = []
        expect_c = 16 if is_w128_tc else 32
        for sc in self.grid.grids:
            if len(sc) != 6 or int(sc[0].shape[1]) != expect_c:
                self._cpp_hp_deform_cache = False
                return None
            Rx, Ry, Rz, Tv = int(sc[0].shape[3]), int(sc[0].shape[2]), int(sc[1].shape[2]), int(sc[2].shape[2])
            if (Rx + Ry + Rz) * expect_c * 4 > 98304:
                self._cpp_hp_deform_cache = False
                return None
            if expect_c == 16 and ((Rx & 31) != 0 or (Ry & 31) != 0 or (Rz & 31) != 0):
                self._cpp_hp_deform_cache = False
                return None
            dims_flat.extend((Rx, Ry, Rz, Tv))
            for g in sc:
                grids_list.append(g)
        if not grids_list:
            self._cpp_hp_deform_cache = False
            return None
        lin0 = self.feature_out[0]
        aabb = self.grid.aabb
        W0, b0 = lin0.weight, lin0.bias
        W1p, b1p = self.pos_deform[1].weight, self.pos_deform[1].bias
        W1s, b1s = self.scales_deform[1].weight, self.scales_deform[1].bias
        W1r, b1r = self.rotations_deform[1].weight, self.rotations_deform[1].bias
        Wp, bp = self.pos_deform[3].weight, self.pos_deform[3].bias
        Ws, bs = self.scales_deform[3].weight, self.scales_deform[3].bias
        Wr, br = self.rotations_deform[3].weight, self.rotations_deform[3].bias
        deform_plan = (
            _fused_hexplane_ext.DeformMlpPlan(
                aabb,
                [W0, b0, W1p, b1p, W1s, b1s, W1r, b1r, Wp, bp, Ws, bs, Wr, br],
                grids_list,
                dims_flat,
                OPT_MLP_TF32,
                OPT_HEXPLANE_BWD_V4,
                OPT_FUSED_MLP_TC,
            )
            if (OPT_DIRECT_GRAD and OPT_FUSED_HEXPLANE_V3)
            else None
        )
        self._cpp_hp_deform_cache = (
            aabb, W0, b0, W1p, b1p, W1s, b1s, W1r, b1r,
            Wp, bp, Ws, bs, Wr, br, grids_list, dims_flat, deform_plan
        )
        if deform_plan is not None and pts_base.requires_grad and torch.is_grad_enabled():
            return deform_plan.forward_direct(pts_base, scales_base, rot_base, opa_base, t_scalar)
        if self.W == 128:
            if not torch.is_grad_enabled():
                return _fused_hexplane_ext.fused_hexplane_deform_act_w128_eval(
                    pts_base, scales_base, rot_base, opa_base, aabb,
                    W0, b0, W1p, b1p, W1s, b1s, W1r, b1r,
                    Wp, bp, Ws, bs, Wr, br,
                    grids_list, t_scalar
                )
            return None
        if OPT_HEXPLANE_BWD_V4:
            return _fused_hexplane_ext.fused_hexplane_deform_act_autograd_v4(
                pts_base, scales_base, rot_base, opa_base, aabb,
                W0, b0, W1p, b1p, W1s, b1s, W1r, b1r,
                Wp, bp, Ws, bs, Wr, br,
                grids_list, t_scalar, dims_flat, OPT_MLP_TF32
            )
        return _fused_hexplane_ext.fused_hexplane_deform_act_autograd(
            pts_base, scales_base, rot_base, opa_base, aabb,
            W0, b0, W1p, b1p, W1s, b1s, W1r, b1r,
            Wp, bp, Ws, bs, Wr, br,
            grids_list, t_scalar, dims_flat, OPT_MLP_TF32, OPT_FUSED_HEXPLANE_V3
        )

    def forward_dynamic_with_act(self, rays_pts_emb, scales_emb, rotations_emb, opacity_emb, shs_emb, time_emb):
        if (
            OPT_FUSED_TAIL
            and OPT_DEFORM_MLP
            and _fused_hexplane_ext is not None
            and not self.no_grid
            and self.grid_pe <= 1
            and self.W == 64
            and len(self.feature_out) == 1
            and not self.args.static_mlp
            and not self.args.empty_voxel
            and not self.args.no_dx
            and not self.args.no_ds
            and not self.args.no_dr
            and not self.args.apply_rotation
            and self.args.no_do
            and self.args.no_dshs
            and rays_pts_emb.is_cuda
            and rays_pts_emb.dtype == torch.float32
        ):
            pts_base = rays_pts_emb if rays_pts_emb.shape[-1] == 3 else rays_pts_emb[:, :3]
            scales_base = scales_emb if scales_emb.shape[-1] == 3 else scales_emb[:, :3]
            rot_base = rotations_emb if rotations_emb.shape[-1] == 4 else rotations_emb[:, :4]
            opa_base = opacity_emb if opacity_emb.shape[-1] == 1 else opacity_emb[:, :1]
            time_in = time_emb if time_emb.shape[-1] == 1 else time_emb[:, :1]

            if OPT_FUSED_PIPELINE and OPT_FUSED_HEXPLANE and time_in is not None and not time_in.requires_grad:
                t_scalar = getattr(time_in, "_uniform_scalar", None)
                if t_scalar is not None and self.grid.concat_features and self.grid.grid_config[0]["grid_dimensions"] == 2:
                    cache = getattr(self.grid, "_hp_v2_cache", None)
                    if cache is None:
                        grids_flat = []
                        dims_flat = []
                        ok = True
                        for sc in self.grid.grids:
                            if len(sc) != 6 or sc[0].shape[1] != 32:
                                ok = False
                                break
                            Rx, Ry, Rz, Tv = int(sc[0].shape[3]), int(sc[0].shape[2]), int(sc[1].shape[2]), int(sc[2].shape[2])
                            if (Rx + Ry + Rz) * 32 * 4 > 98304:
                                ok = False
                                break
                            dims_flat.extend((Rx, Ry, Rz, Tv))
                            for g in sc:
                                grids_flat.append(g)
                        cache = (ok and len(grids_flat) > 0, dims_flat, tuple(grids_flat))
                        self.grid._hp_v2_cache = cache
                    ok_c, dims_flat, grids_tuple = cache
                    if ok_c:
                        lin0 = self.feature_out[0]
                        pts, scales, rotations, opacity = _FusedHexPlaneDeformActFn.apply(
                            pts_base, scales_base, rot_base, opa_base,
                            self.grid.aabb, t_scalar, dims_flat, OPT_MLP_TF32,
                            lin0.weight, lin0.bias,
                            self.pos_deform[1].weight, self.pos_deform[1].bias,
                            self.scales_deform[1].weight, self.scales_deform[1].bias,
                            self.rotations_deform[1].weight, self.rotations_deform[1].bias,
                            self.pos_deform[3].weight, self.pos_deform[3].bias,
                            self.scales_deform[3].weight, self.scales_deform[3].bias,
                            self.rotations_deform[3].weight, self.rotations_deform[3].bias,
                            *grids_tuple
                        )
                        return pts, scales, rotations, opacity, shs_emb, True

            grid_feature = self.grid(pts_base, time_in)
            lin0 = self.feature_out[0]
            pts, scales, rotations, opacity = _FusedDeformMlpActW64Fn.apply(
                grid_feature, lin0.weight, lin0.bias,
                self.pos_deform[1].weight, self.pos_deform[1].bias,
                self.scales_deform[1].weight, self.scales_deform[1].bias,
                self.rotations_deform[1].weight, self.rotations_deform[1].bias,
                pts_base, scales_base, rot_base, opa_base,
                self.pos_deform[3].weight, self.pos_deform[3].bias,
                self.scales_deform[3].weight, self.scales_deform[3].bias,
                self.rotations_deform[3].weight, self.rotations_deform[3].bias,
                OPT_MLP_TF32,
            )
            return pts, scales, rotations, opacity, shs_emb, True
        pts, scales, rotations, opacity, shs = self.forward_dynamic(
            rays_pts_emb, scales_emb, rotations_emb, opacity_emb, shs_emb, None, time_emb
        )
        return pts, scales, rotations, opacity, shs, False

    def forward_dynamic(self,rays_pts_emb, scales_emb, rotations_emb, opacity_emb, shs_emb, time_feature, time_emb):
        if (
            OPT_DEFORM_MLP
            and _fused_hexplane_ext is not None
            and not self.no_grid
            and self.grid_pe <= 1
            and self.W == 64
            and len(self.feature_out) == 1
            and not self.args.static_mlp
            and not self.args.empty_voxel
            and not self.args.no_dx
            and not self.args.no_ds
            and not self.args.no_dr
            and not self.args.apply_rotation
            and self.args.no_do
            and self.args.no_dshs
            and rays_pts_emb.is_cuda
            and rays_pts_emb.dtype == torch.float32
        ):
            pts_base = rays_pts_emb if rays_pts_emb.shape[-1] == 3 else rays_pts_emb[:, :3]
            scales_base = scales_emb if scales_emb.shape[-1] == 3 else scales_emb[:, :3]
            rot_base = rotations_emb if rotations_emb.shape[-1] == 4 else rotations_emb[:, :4]
            opa_base = opacity_emb if opacity_emb.shape[-1] == 1 else opacity_emb[:, :1]
            time_in = time_emb if time_emb.shape[-1] == 1 else time_emb[:, :1]

            grid_feature = self.grid(pts_base, time_in)
            lin0 = self.feature_out[0]
            h_relu = _FusedLinearReluW64Fn.apply(grid_feature, lin0.weight, lin0.bias, OPT_MLP_TF32)
            w1 = torch.cat((self.pos_deform[1].weight, self.scales_deform[1].weight, self.rotations_deform[1].weight), dim=0)
            b1 = torch.cat((self.pos_deform[1].bias, self.scales_deform[1].bias, self.rotations_deform[1].bias), dim=0)
            pts, scales, rotations = _FusedDeformHeadsW64Fn.apply(
                h_relu, w1, b1, pts_base, scales_base, rot_base,
                self.pos_deform[3].weight, self.pos_deform[3].bias,
                self.scales_deform[3].weight, self.scales_deform[3].bias,
                self.rotations_deform[3].weight, self.rotations_deform[3].bias,
                OPT_MLP_TF32,
            )
            return pts, scales, rotations, opa_base, shs_emb

        hidden = self.query_time(rays_pts_emb, scales_emb, rotations_emb, time_feature, time_emb)
        if OPT_CLEAN_DEFORM:
            pts_base = rays_pts_emb if rays_pts_emb.shape[-1] == 3 else rays_pts_emb[:, :3]
            scales_base = scales_emb if scales_emb.shape[-1] == 3 else scales_emb[:, :3]
            rot_base = rotations_emb if rotations_emb.shape[-1] == 4 else rotations_emb[:, :4]
            opa_base = opacity_emb if opacity_emb.shape[-1] == 1 else opacity_emb[:, :1]
            if self.args.static_mlp:
                mask = self.static_mlp(hidden)
            elif self.args.empty_voxel:
                mask = self.empty_voxel(pts_base)
            else:
                mask = None

            h_relu = F.relu(hidden)

            if self.args.no_dx:
                pts = pts_base
            else:
                dx = self.pos_deform[1:](h_relu)
                pts = (pts_base * mask + dx) if mask is not None else (pts_base + dx)

            if self.args.no_ds:
                scales = scales_base
            else:
                ds = self.scales_deform[1:](h_relu)
                scales = (scales_base * mask + ds) if mask is not None else (scales_base + ds)

            if self.args.no_dr:
                rotations = rot_base
            else:
                dr = self.rotations_deform[1:](h_relu)
                if self.args.apply_rotation:
                    rotations = batch_quaternion_multiply(rotations_emb, dr)
                else:
                    rotations = rot_base + dr

            if self.args.no_do:
                opacity = opa_base
            else:
                do = self.opacity_deform[1:](h_relu)
                opacity = (opa_base * mask + do) if mask is not None else (opa_base + do)

            if self.args.no_dshs:
                shs = shs_emb
            else:
                dshs = self.shs_deform[1:](h_relu).reshape([shs_emb.shape[0], 16, 3])
                shs = (shs_emb * mask.unsqueeze(-1) + dshs) if mask is not None else (shs_emb + dshs)

            return pts, scales, rotations, opacity, shs

        if self.args.static_mlp:
            mask = self.static_mlp(hidden)
        elif self.args.empty_voxel:
            mask = self.empty_voxel(rays_pts_emb[:,:3])
        else:
            mask = torch.ones_like(opacity_emb[:,0]).unsqueeze(-1)
        # breakpoint()
        if self.args.no_dx:
            pts = rays_pts_emb[:,:3]
        else:
            dx = self.pos_deform(hidden)
            pts = torch.zeros_like(rays_pts_emb[:,:3])
            pts = rays_pts_emb[:,:3]*mask + dx
        if self.args.no_ds :
            
            scales = scales_emb[:,:3]
        else:
            ds = self.scales_deform(hidden)

            scales = torch.zeros_like(scales_emb[:,:3])
            scales = scales_emb[:,:3]*mask + ds
            
        if self.args.no_dr :
            rotations = rotations_emb[:,:4]
        else:
            dr = self.rotations_deform(hidden)

            rotations = torch.zeros_like(rotations_emb[:,:4])
            if self.args.apply_rotation:
                rotations = batch_quaternion_multiply(rotations_emb, dr)
            else:
                rotations = rotations_emb[:,:4] + dr

        if self.args.no_do :
            opacity = opacity_emb[:,:1] 
        else:
            do = self.opacity_deform(hidden) 
          
            opacity = torch.zeros_like(opacity_emb[:,:1])
            opacity = opacity_emb[:,:1]*mask + do
        if self.args.no_dshs:
            shs = shs_emb
        else:
            dshs = self.shs_deform(hidden).reshape([shs_emb.shape[0],16,3])

            shs = torch.zeros_like(shs_emb)
            # breakpoint()
            shs = shs_emb*mask.unsqueeze(-1) + dshs

        return pts, scales, rotations, opacity, shs
    def get_mlp_parameters(self):
        parameter_list = []
        for name, param in self.named_parameters():
            if  "grid" not in name:
                parameter_list.append(param)
        return parameter_list
    def get_grid_parameters(self):
        parameter_list = []
        for name, param in self.named_parameters():
            if  "grid" in name:
                parameter_list.append(param)
        return parameter_list
class deform_network(nn.Module):
    def __init__(self, args) :
        super(deform_network, self).__init__()
        net_width = args.net_width
        timebase_pe = args.timebase_pe
        defor_depth= args.defor_depth
        posbase_pe= args.posebase_pe
        scale_rotation_pe = args.scale_rotation_pe
        opacity_pe = args.opacity_pe
        timenet_width = args.timenet_width
        timenet_output = args.timenet_output
        grid_pe = args.grid_pe
        times_ch = 2*timebase_pe+1
        self.timenet = nn.Sequential(
        nn.Linear(times_ch, timenet_width), nn.ReLU(),
        nn.Linear(timenet_width, timenet_output))
        self.deformation_net = Deformation(W=net_width, D=defor_depth, input_ch=(3)+(3*(posbase_pe))*2, grid_pe=grid_pe, input_ch_time=timenet_output, args=args)
        self.register_buffer('time_poc', torch.FloatTensor([(2**i) for i in range(timebase_pe)]))
        self.register_buffer('pos_poc', torch.FloatTensor([(2**i) for i in range(posbase_pe)]))
        self.register_buffer('rotation_scaling_poc', torch.FloatTensor([(2**i) for i in range(scale_rotation_pe)]))
        self.register_buffer('opacity_poc', torch.FloatTensor([(2**i) for i in range(opacity_pe)]))
        self.apply(initialize_weights)
        # print(self)

    def forward(self, point, scales=None, rotations=None, opacity=None, shs=None, times_sel=None):
        return self.forward_dynamic(point, scales, rotations, opacity, shs, times_sel)
    @property
    def get_aabb(self):
        
        return self.deformation_net.get_aabb
    @property
    def get_empty_ratio(self):
        return self.deformation_net.get_empty_ratio
        
    def forward_static(self, points):
        points = self.deformation_net(points)
        return points
    def forward_dynamic_with_act(self, point, scales=None, rotations=None, opacity=None, shs=None, times_sel=None):
        if OPT_FUSED_TAIL and OPT_CLEAN_DEFORM and not self.deformation_net.args.apply_rotation:
            return self.deformation_net.forward_dynamic_with_act(point, scales, rotations, opacity, shs, times_sel)
        pts, sca, rot, opa, shs_out = self.forward_dynamic(point, scales, rotations, opacity, shs, times_sel)
        return pts, sca, rot, opa, shs_out, False

    def forward_dynamic(self, point, scales=None, rotations=None, opacity=None, shs=None, times_sel=None):
        if OPT_CLEAN_DEFORM and not self.deformation_net.args.apply_rotation:
            return self.deformation_net(point, scales, rotations, opacity, shs, None, times_sel)
        # times_emb = poc_fre(times_sel, self.time_poc)
        point_emb = poc_fre(point,self.pos_poc)
        scales_emb = poc_fre(scales,self.rotation_scaling_poc)
        rotations_emb = poc_fre(rotations,self.rotation_scaling_poc)
        # time_emb = poc_fre(times_sel, self.time_poc)
        # times_feature = self.timenet(time_emb)
        means3D, scales, rotations, opacity, shs = self.deformation_net( point_emb,
                                                  scales_emb,
                                                rotations_emb,
                                                opacity,
                                                shs,
                                                None,
                                                times_sel)
        return means3D, scales, rotations, opacity, shs
    def get_mlp_parameters(self):
        return self.deformation_net.get_mlp_parameters() + list(self.timenet.parameters())
    def get_grid_parameters(self):
        return self.deformation_net.get_grid_parameters()

def initialize_weights(m):
    if isinstance(m, nn.Linear):
        # init.constant_(m.weight, 0)
        init.xavier_uniform_(m.weight,gain=1)
        if m.bias is not None:
            init.xavier_uniform_(m.weight,gain=1)
            # init.constant_(m.bias, 0)
def poc_fre(input_data,poc_buf):

    input_data_emb = (input_data.unsqueeze(-1) * poc_buf).flatten(-2)
    input_data_sin = input_data_emb.sin()
    input_data_cos = input_data_emb.cos()
    input_data_emb = torch.cat([input_data, input_data_sin,input_data_cos], -1)
    return input_data_emb