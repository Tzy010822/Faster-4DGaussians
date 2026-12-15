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

import math
import torch
import numpy as np
from utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation
from torch import nn
import os
import open3d as o3d
from utils.system_utils import mkdir_p
from plyfile import PlyData, PlyElement
from random import randint
from utils.sh_utils import RGB2SH
from simple_knn._C import distCUDA2
from utils.graphics_utils import BasicPointCloud
from utils.general_utils import strip_symmetric, build_scaling_rotation
from scene.deformation import deform_network
from scene.regulation import compute_plane_smoothness
from utils.opt_flags import OPT_NO_SYNC_LOOP, OPT_FUSED_ADAM, OPT_FUSED_REGULATION, OPT_MEGA_ADAM, OPT_FUSED_TAIL, OPT_FUSED_HEXPLANE_V3, OPT_CPP_AUTOGRAD, OPT_DIRECT_GRAD

try:
    from scene import _fused_hexplane as _fused_hexplane_ext
except ImportError:
    _fused_hexplane_ext = None


class MegaAdam(torch.optim.Adam):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._fast_cache = None
        self._all_params_cache = None
        if OPT_CPP_AUTOGRAD and OPT_FUSED_TAIL and _fused_hexplane_ext is not None:
            self._orig_step = self.step
            self.step = self._fast_step_entry

    def load_state_dict(self, state_dict):
        self._fast_cache = None
        self._all_params_cache = None
        return super().load_state_dict(state_dict)

    def _fast_step_entry(self, closure=None):
        if closure is not None or self._optimizer_step_pre_hooks or self._optimizer_step_post_hooks:
            return self._orig_step(closure)
        if self._step_fast():
            return None
        return self._orig_step(closure)

    def zero_grad(self, set_to_none: bool = True):
        if OPT_CPP_AUTOGRAD and set_to_none and _fused_hexplane_ext is not None:
            groups = self.param_groups
            if OPT_DIRECT_GRAD:
                fc = self._fast_cache
                if fc is not None and fc[14] is not None:
                    ng, g_lens, g_p0s = fc[0], fc[1], fc[2]
                    if len(groups) == ng:
                        valid = True
                        for gi in range(ng):
                            gp = groups[gi]["params"]
                            if len(gp) != g_lens[gi] or (g_lens[gi] > 0 and gp[0] is not g_p0s[gi]):
                                valid = False
                                break
                        if valid:
                            fc[14].zero_grad()
                            return
            ac = self._all_params_cache
            if ac is not None:
                ng, g_lens, g_p0s, all_params = ac
                valid = (len(groups) == ng)
                if valid:
                    for gi in range(ng):
                        gp = groups[gi]["params"]
                        if len(gp) != g_lens[gi] or (g_lens[gi] > 0 and gp[0] is not g_p0s[gi]):
                            valid = False
                            break
                if valid:
                    _fused_hexplane_ext.fast_zero_grad(all_params)
                    return
            g_lens, g_p0s, all_params = [], [], []
            for g in groups:
                gp = g["params"]
                g_lens.append(len(gp))
                g_p0s.append(gp[0] if len(gp) > 0 else None)
                all_params.extend(gp)
            self._all_params_cache = (len(groups), g_lens, g_p0s, all_params)
            _fused_hexplane_ext.fast_zero_grad(all_params)
            return
        return super().zero_grad(set_to_none=set_to_none)

    def _step_fast(self):
        cache = getattr(self, "_fast_cache", None)
        groups = self.param_groups
        if cache is not None:
            ng, g_lens, g_p0s, g_st0s, g_m0s, skipped, params, ms, vs, steps, g_indices, b1s, b2s, epss, plan = cache
            valid = (len(groups) == ng)
            if valid:
                for gi in range(ng):
                    gp = groups[gi]["params"]
                    if len(gp) != g_lens[gi]:
                        valid = False
                        break
                    if g_lens[gi] > 0:
                        p0 = gp[0]
                        if p0 is not g_p0s[gi]:
                            valid = False
                            break
                        if g_st0s[gi] is not None:
                            st0 = self.state.get(p0, None)
                            if st0 is not g_st0s[gi] or st0.get("exp_avg", None) is not g_m0s[gi]:
                                valid = False
                                break
                if valid and skipped:
                    for sp in skipped:
                        if sp.grad is not None:
                            valid = False
                            break
            if valid:
                if plan is not None:
                    plan.step([float(g["lr"]) for g in groups])
                    return True
                lrs = [float(groups[gi]["lr"]) for gi in g_indices]
                _fused_hexplane_ext.mega_adam_step_fast(
                    params, ms, vs, steps, lrs, b1s, b2s, epss
                )
                return True
            self._fast_cache = None

        # Build fast cache
        params, ms, vs, steps, g_indices, b1s, b2s, epss, all_params = [], [], [], [], [], [], [], [], []
        g_lens, g_p0s, g_st0s, g_m0s, skipped = [], [], [], [], []
        for gi, group in enumerate(groups):
            if (
                group.get("weight_decay", 0.0) != 0.0
                or group.get("amsgrad", False)
                or group.get("maximize", False)
            ):
                return False
            b1, b2 = group["betas"]
            eps = float(group["eps"])
            gp = group["params"]
            g_lens.append(len(gp))
            g_p0s.append(gp[0] if len(gp) > 0 else None)
            all_params.extend(gp)
            first_st = None
            first_m = None
            for pi, p in enumerate(gp):
                state = self.state[p]
                if len(state) == 0:
                    if p.grad is None:
                        skipped.append(p)
                        continue
                    state["step"] = torch.tensor(0.0)
                    state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                if not (p.is_cuda and p.dtype == torch.float32 and p.is_contiguous()):
                    return False
                st_step = state["step"]
                if st_step.is_cuda:
                    st_step = st_step.cpu()
                    state["step"] = st_step
                m = state["exp_avg"]
                v = state["exp_avg_sq"]
                if not (m.is_cuda and v.is_cuda and m.is_contiguous() and v.is_contiguous()):
                    return False
                if pi == 0:
                    first_st = state
                    first_m = m
                params.append(p)
                ms.append(m)
                vs.append(v)
                steps.append(st_step)
                g_indices.append(gi)
                b1s.append(float(b1))
                b2s.append(float(b2))
                epss.append(eps)
            g_st0s.append(first_st)
            g_m0s.append(first_m)

        if len(params) == 0 or len(params) > 64:
            return len(params) == 0

        plan = (
            _fused_hexplane_ext.MegaAdamPlan(params, ms, vs, steps, all_params, g_indices, b1s, b2s, epss)
            if OPT_DIRECT_GRAD
            else None
        )
        self._fast_cache = (
            len(groups), g_lens, g_p0s, g_st0s, g_m0s, skipped,
            params, ms, vs, steps, g_indices, b1s, b2s, epss, plan
        )
        if plan is not None:
            plan.step([float(g["lr"]) for g in groups])
            return True
        lrs = [float(groups[gi]["lr"]) for gi in g_indices]
        _fused_hexplane_ext.mega_adam_step_fast(
            params, ms, vs, steps, lrs, b1s, b2s, epss
        )
        return True

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None or _fused_hexplane_ext is None:
            return super().step(closure)
        if OPT_FUSED_TAIL:
            if self._step_fast():
                return None
            return super().step(closure)

        params, grads, exp_avgs, exp_avg_sqs = [], [], [], []
        step_sizes, inv_sqrt_bc2s, beta1s, beta2s, epss = [], [], [], [], []
        pending_steps = []

        for group in self.param_groups:
            if (
                group.get("weight_decay", 0.0) != 0.0
                or group.get("amsgrad", False)
                or group.get("maximize", False)
            ):
                return super().step(closure)
            b1, b2 = group["betas"]
            lr = float(group["lr"])
            eps = float(group["eps"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                if not (p.is_cuda and p.dtype == torch.float32 and p.is_contiguous()):
                    return super().step(closure)
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = torch.tensor(0.0)
                    state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                st_step = state["step"]
                if st_step.is_cuda:
                    st_step = st_step.cpu()
                    state["step"] = st_step
                m = state["exp_avg"]
                v = state["exp_avg_sq"]
                if not (m.is_cuda and v.is_cuda and m.is_contiguous() and v.is_contiguous()):
                    return super().step(closure)
                g = p.grad if p.grad.is_contiguous() else p.grad.contiguous()
                next_step = float(st_step.item()) + 1.0
                bc1 = 1.0 - (b1 ** next_step)
                bc2 = 1.0 - (b2 ** next_step)
                params.append(p)
                grads.append(g)
                exp_avgs.append(m)
                exp_avg_sqs.append(v)
                step_sizes.append(lr / bc1)
                inv_sqrt_bc2s.append(1.0 / math.sqrt(bc2))
                beta1s.append(float(b1))
                beta2s.append(float(b2))
                epss.append(eps)
                pending_steps.append(st_step)

        if len(params) == 0:
            return None
        if len(params) > 64:
            return super().step(closure)

        for st_step in pending_steps:
            st_step.add_(1.0)
        _fused_hexplane_ext.mega_adam_step(
            params, grads, exp_avgs, exp_avg_sqs,
            step_sizes, inv_sqrt_bc2s, beta1s, beta2s, epss
        )
        return None


class _FusedRegulationFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w_smooth, w_l1, *planes):
        planes_c = [p if p.is_contiguous() else p.contiguous() for p in planes]
        if OPT_FUSED_HEXPLANE_V3:
            out = _fused_hexplane_ext.fused_regulation_forward_v3(planes_c, w_smooth, w_l1)
        elif OPT_FUSED_TAIL:
            out = _fused_hexplane_ext.fused_regulation_forward_v2(planes_c, w_smooth, w_l1)
        else:
            out = _fused_hexplane_ext.fused_regulation_forward(planes_c, w_smooth, w_l1)
        ctx.w_smooth = w_smooth
        ctx.w_l1 = w_l1
        ctx.save_for_backward(*planes_c)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        planes_c = list(ctx.saved_tensors)
        go = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        if OPT_FUSED_HEXPLANE_V3:
            grads = _fused_hexplane_ext.fused_regulation_backward_v3(go, planes_c, ctx.w_smooth, ctx.w_l1)
        elif OPT_FUSED_TAIL:
            grads = _fused_hexplane_ext.fused_regulation_backward_v2(go, planes_c, ctx.w_smooth, ctx.w_l1)
        else:
            grads = _fused_hexplane_ext.fused_regulation_backward(go, planes_c, ctx.w_smooth, ctx.w_l1)
        return (None, None, *grads)
class GaussianModel:

    def setup_functions(self):
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L @ L.transpose(1, 2)
            symm = strip_symmetric(actual_covariance)
            return symm
        
        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log

        self.covariance_activation = build_covariance_from_scaling_rotation

        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid

        self.rotation_activation = torch.nn.functional.normalize


    def __init__(self, sh_degree : int, args):
        self.active_sh_degree = 0
        self.max_sh_degree = sh_degree  
        self._xyz = torch.empty(0)
        self._deformation = deform_network(args)
        self._features_dc = torch.empty(0)
        self._features_rest = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)
        self.max_radii2D = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
        self.denom = torch.empty(0)
        self.optimizer = None
        self.percent_dense = 0
        self.spatial_lr_scale = 0
        self._deformation_table = torch.empty(0)
        self.setup_functions()

    def capture(self):
        return (
            self.active_sh_degree,
            self._xyz,
            self._deformation.state_dict(),
            self._deformation_table,
            # self.grid,
            self._features_dc,
            self._features_rest,
            self._scaling,
            self._rotation,
            self._opacity,
            self.max_radii2D,
            self.xyz_gradient_accum,
            self.denom,
            self.optimizer.state_dict(),
            self.spatial_lr_scale,
        )
    
    def restore(self, model_args, training_args):
        (self.active_sh_degree, 
        self._xyz, 
        deform_state,
        self._deformation_table,
        
        # self.grid,
        self._features_dc, 
        self._features_rest,
        self._scaling, 
        self._rotation, 
        self._opacity,
        self.max_radii2D, 
        xyz_gradient_accum, 
        denom,
        opt_dict, 
        self.spatial_lr_scale) = model_args
        self._deformation.load_state_dict(deform_state)
        self.training_setup(training_args)
        self.xyz_gradient_accum = xyz_gradient_accum
        self.denom = denom
        self.optimizer.load_state_dict(opt_dict)
        if OPT_MEGA_ADAM:
            for g in self.optimizer.param_groups:
                g["fused"] = False
            for st in self.optimizer.state.values():
                if "step" in st and torch.is_tensor(st["step"]) and st["step"].is_cuda:
                    st["step"] = st["step"].cpu()
        elif OPT_FUSED_ADAM:
            for g in self.optimizer.param_groups:
                g["fused"] = True
                g["foreach"] = None
            for st in self.optimizer.state.values():
                if "step" in st and torch.is_tensor(st["step"]) and not st["step"].is_cuda:
                    st["step"] = st["step"].cuda()

    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling)
    
    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)
    
    @property
    def get_xyz(self):
        return self._xyz

    @property
    def get_features(self):
        features_dc = self._features_dc
        features_rest = self._features_rest
        return torch.cat((features_dc, features_rest), dim=1)
    
    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)
    
    def get_covariance(self, scaling_modifier = 1):
        return self.covariance_activation(self.get_scaling, scaling_modifier, self._rotation)

    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    def create_from_pcd(self, pcd : BasicPointCloud, spatial_lr_scale : float, time_line: int):
        self.spatial_lr_scale = spatial_lr_scale
        # breakpoint()
        fused_point_cloud = torch.tensor(np.asarray(pcd.points)).float().cuda()
        fused_color = RGB2SH(torch.tensor(np.asarray(pcd.colors)).float().cuda())
        features = torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
        features[:, :3, 0 ] = fused_color
        features[:, 3:, 1:] = 0.0

        print("Number of points at initialisation : ", fused_point_cloud.shape[0])

        dist2 = torch.clamp_min(distCUDA2(torch.from_numpy(np.asarray(pcd.points)).float().cuda()), 0.0000001)
        scales = torch.log(torch.sqrt(dist2))[...,None].repeat(1, 3)
        rots = torch.zeros((fused_point_cloud.shape[0], 4), device="cuda")
        rots[:, 0] = 1

        opacities = inverse_sigmoid(0.1 * torch.ones((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"))

        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._deformation = self._deformation.to("cuda") 
        # self.grid = self.grid.to("cuda")
        self._features_dc = nn.Parameter(features[:,:,0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(features[:,:,1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")
        self._deformation_table = torch.gt(torch.ones((self.get_xyz.shape[0]),device="cuda"),0)
    def training_setup(self, training_args):
        self.percent_dense = training_args.percent_dense
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self._deformation_accum = torch.zeros((self.get_xyz.shape[0],3),device="cuda")
        

        l = [
            {'params': [self._xyz], 'lr': training_args.position_lr_init * self.spatial_lr_scale, "name": "xyz"},
            {'params': list(self._deformation.get_mlp_parameters()), 'lr': training_args.deformation_lr_init * self.spatial_lr_scale, "name": "deformation"},
            {'params': list(self._deformation.get_grid_parameters()), 'lr': training_args.grid_lr_init * self.spatial_lr_scale, "name": "grid"},
            {'params': [self._features_dc], 'lr': training_args.feature_lr, "name": "f_dc"},
            {'params': [self._features_rest], 'lr': training_args.feature_lr / 20.0, "name": "f_rest"},
            {'params': [self._opacity], 'lr': training_args.opacity_lr, "name": "opacity"},
            {'params': [self._scaling], 'lr': training_args.scaling_lr, "name": "scaling"},
            {'params': [self._rotation], 'lr': training_args.rotation_lr, "name": "rotation"}
            
        ]

        if OPT_MEGA_ADAM:
            self.optimizer = MegaAdam(l, lr=0.0, eps=1e-15)
        elif OPT_FUSED_ADAM:
            self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15, fused=True)
        else:
            self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        self.xyz_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init*self.spatial_lr_scale,
                                                    lr_final=training_args.position_lr_final*self.spatial_lr_scale,
                                                    lr_delay_mult=training_args.position_lr_delay_mult,
                                                    max_steps=training_args.position_lr_max_steps)
        self.deformation_scheduler_args = get_expon_lr_func(lr_init=training_args.deformation_lr_init*self.spatial_lr_scale,
                                                    lr_final=training_args.deformation_lr_final*self.spatial_lr_scale,
                                                    lr_delay_mult=training_args.deformation_lr_delay_mult,
                                                    max_steps=training_args.position_lr_max_steps)    
        self.grid_scheduler_args = get_expon_lr_func(lr_init=training_args.grid_lr_init*self.spatial_lr_scale,
                                                    lr_final=training_args.grid_lr_final*self.spatial_lr_scale,
                                                    lr_delay_mult=training_args.deformation_lr_delay_mult,
                                                    max_steps=training_args.position_lr_max_steps)    

    def update_learning_rate(self, iteration):
        ''' Learning rate scheduling per step '''
        if OPT_CPP_AUTOGRAD:
            groups = self.optimizer.param_groups
            cache = getattr(self, "_lr_group_cache", None)
            if cache is None or cache[0] is not groups or cache[1] != len(groups):
                xyz_g, grid_g, deform_g = [], [], []
                for pg in groups:
                    name = pg["name"]
                    if name == "xyz":
                        xyz_g.append(pg)
                    if "grid" in name:
                        grid_g.append(pg)
                    elif name == "deformation":
                        deform_g.append(pg)
                cache = (groups, len(groups), xyz_g, grid_g, deform_g)
                self._lr_group_cache = cache
            _, _, xyz_g, grid_g, deform_g = cache
            if xyz_g:
                lr = self.xyz_scheduler_args(iteration)
                for pg in xyz_g:
                    pg['lr'] = lr
            if grid_g:
                lr = self.grid_scheduler_args(iteration)
                for pg in grid_g:
                    pg['lr'] = lr
            if deform_g:
                lr = self.deformation_scheduler_args(iteration)
                for pg in deform_g:
                    pg['lr'] = lr
            return
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                lr = self.xyz_scheduler_args(iteration)
                param_group['lr'] = lr
                # return lr
            if  "grid" in param_group["name"]:
                lr = self.grid_scheduler_args(iteration)
                param_group['lr'] = lr
                # return lr
            elif param_group["name"] == "deformation":
                lr = self.deformation_scheduler_args(iteration)
                param_group['lr'] = lr
                # return lr

    def construct_list_of_attributes(self):
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        # All channels except the 3 DC
        for i in range(self._features_dc.shape[1]*self._features_dc.shape[2]):
            l.append('f_dc_{}'.format(i))
        for i in range(self._features_rest.shape[1]*self._features_rest.shape[2]):
            l.append('f_rest_{}'.format(i))
        l.append('opacity')
        for i in range(self._scaling.shape[1]):
            l.append('scale_{}'.format(i))
        for i in range(self._rotation.shape[1]):
            l.append('rot_{}'.format(i))
        return l
    def compute_deformation(self,time):
        
        deform = self._deformation[:,:,:time].sum(dim=-1)
        xyz = self._xyz + deform
        return xyz

    def load_model(self, path):
        print("loading model from exists{}".format(path))
        weight_dict = torch.load(os.path.join(path,"deformation.pth"),map_location="cuda",weights_only=False)
        self._deformation.load_state_dict(weight_dict)
        self._deformation = self._deformation.to("cuda")
        self._deformation_table = torch.gt(torch.ones((self.get_xyz.shape[0]),device="cuda"),0)
        self._deformation_accum = torch.zeros((self.get_xyz.shape[0],3),device="cuda")
        if os.path.exists(os.path.join(path, "deformation_table.pth")):
            self._deformation_table = torch.load(os.path.join(path, "deformation_table.pth"),map_location="cuda",weights_only=False)
        if os.path.exists(os.path.join(path, "deformation_accum.pth")):
            self._deformation_accum = torch.load(os.path.join(path, "deformation_accum.pth"),map_location="cuda",weights_only=False)
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")
        # print(self._deformation.deformation_net.grid.)
    def save_deformation(self, path):
        torch.save(self._deformation.state_dict(),os.path.join(path, "deformation.pth"))
        torch.save(self._deformation_table,os.path.join(path, "deformation_table.pth"))
        torch.save(self._deformation_accum,os.path.join(path, "deformation_accum.pth"))
    def save_ply(self, path):
        mkdir_p(os.path.dirname(path))

        xyz = self._xyz.detach().cpu().numpy()
        normals = np.zeros_like(xyz)
        f_dc = self._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        f_rest = self._features_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        opacities = self._opacity.detach().cpu().numpy()
        scale = self._scaling.detach().cpu().numpy()
        rotation = self._rotation.detach().cpu().numpy()
        
        dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes()]

        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        attributes = np.concatenate((xyz, normals, f_dc, f_rest, opacities, scale, rotation), axis=1)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(path)
        
    def reset_opacity(self):
        opacities_new = inverse_sigmoid(torch.min(self.get_opacity, torch.ones_like(self.get_opacity)*0.01))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]

    def load_ply(self, path):
        plydata = PlyData.read(path)

        xyz = np.stack((np.asarray(plydata.elements[0]["x"]),
                        np.asarray(plydata.elements[0]["y"]),
                        np.asarray(plydata.elements[0]["z"])),  axis=1)
        opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]

        features_dc = np.zeros((xyz.shape[0], 3, 1))
        features_dc[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
        features_dc[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_1"])
        features_dc[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_2"])

        extra_f_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_rest_")]
        extra_f_names = sorted(extra_f_names, key = lambda x: int(x.split('_')[-1]))
        assert len(extra_f_names)==3*(self.max_sh_degree + 1) ** 2 - 3
        features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
        for idx, attr_name in enumerate(extra_f_names):
            features_extra[:, idx] = np.asarray(plydata.elements[0][attr_name])
        # Reshape (P,F*SH_coeffs) to (P, F, SH_coeffs except DC)
        features_extra = features_extra.reshape((features_extra.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1))

        scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
        scale_names = sorted(scale_names, key = lambda x: int(x.split('_')[-1]))
        scales = np.zeros((xyz.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(plydata.elements[0][attr_name])

        rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot")]
        rot_names = sorted(rot_names, key = lambda x: int(x.split('_')[-1]))
        rots = np.zeros((xyz.shape[0], len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(plydata.elements[0][attr_name])

        self._xyz = nn.Parameter(torch.tensor(xyz, dtype=torch.float, device="cuda").requires_grad_(True))
        self._features_dc = nn.Parameter(torch.tensor(features_dc, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(torch.tensor(features_extra, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._opacity = nn.Parameter(torch.tensor(opacities, dtype=torch.float, device="cuda").requires_grad_(True))
        self._scaling = nn.Parameter(torch.tensor(scales, dtype=torch.float, device="cuda").requires_grad_(True))
        self._rotation = nn.Parameter(torch.tensor(rots, dtype=torch.float, device="cuda").requires_grad_(True))
        self.active_sh_degree = self.max_sh_degree

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group['params'][0], None)
                stored_state["exp_avg"] = torch.zeros_like(tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def _prune_optimizer(self, mask):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if len(group["params"]) > 1:
                continue
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter((group["params"][0][mask].requires_grad_(True)))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_points(self, mask):
        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask)

        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]
        self._deformation_accum = self._deformation_accum[valid_points_mask]
        self.xyz_gradient_accum = self.xyz_gradient_accum[valid_points_mask]
        self._deformation_table = self._deformation_table[valid_points_mask]
        self.denom = self.denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if len(group["params"])>1:continue
            assert len(group["params"]) == 1
            extension_tensor = tensors_dict[group["name"]]
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:

                stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0)
                stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=0)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def densification_postfix(self, new_xyz, new_features_dc, new_features_rest, new_opacities, new_scaling, new_rotation, new_deformation_table):
        d = {"xyz": new_xyz,
        "f_dc": new_features_dc,
        "f_rest": new_features_rest,
        "opacity": new_opacities,
        "scaling" : new_scaling,
        "rotation" : new_rotation,
        # "deformation": new_deformation
       }

        optimizable_tensors = self.cat_tensors_to_optimizer(d)
        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]
        # self._deformation = optimizable_tensors["deformation"]
        
        self._deformation_table = torch.cat([self._deformation_table,new_deformation_table],-1)
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self._deformation_accum = torch.zeros((self.get_xyz.shape[0], 3), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

    def densify_and_split(self, grads, grad_threshold, scene_extent, N=2):
        n_init_points = self.get_xyz.shape[0]
        # Extract points that satisfy the gradient condition
        padded_grad = torch.zeros((n_init_points), device="cuda")
        padded_grad[:grads.shape[0]] = grads.squeeze()
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)

        # breakpoint()
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.get_scaling, dim=1).values > self.percent_dense*scene_extent)
        if not selected_pts_mask.any():
            return
        stds = self.get_scaling[selected_pts_mask].repeat(N,1)
        means =torch.zeros((stds.size(0), 3),device="cuda")
        samples = torch.normal(mean=means, std=stds)
        rots = build_rotation(self._rotation[selected_pts_mask]).repeat(N,1,1)
        new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.get_xyz[selected_pts_mask].repeat(N, 1)
        new_scaling = self.scaling_inverse_activation(self.get_scaling[selected_pts_mask].repeat(N,1) / (0.8*N))
        new_rotation = self._rotation[selected_pts_mask].repeat(N,1)
        new_features_dc = self._features_dc[selected_pts_mask].repeat(N,1,1)
        new_features_rest = self._features_rest[selected_pts_mask].repeat(N,1,1)
        new_opacity = self._opacity[selected_pts_mask].repeat(N,1)
        new_deformation_table = self._deformation_table[selected_pts_mask].repeat(N)
        self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacity, new_scaling, new_rotation, new_deformation_table)

        prune_filter = torch.cat((selected_pts_mask, torch.zeros(N * selected_pts_mask.sum(), device="cuda", dtype=bool)))
        self.prune_points(prune_filter)

    def densify_and_clone(self, grads, grad_threshold, scene_extent, density_threshold=20, displacement_scale=20, model_path=None, iteration=None, stage=None):
        grads_accum_mask = torch.where(torch.norm(grads, dim=-1) >= grad_threshold, True, False)
        

        selected_pts_mask = torch.logical_and(grads_accum_mask,
                                              torch.max(self.get_scaling, dim=1).values <= self.percent_dense*scene_extent)
        new_xyz = self._xyz[selected_pts_mask] 
        new_features_dc = self._features_dc[selected_pts_mask]
        new_features_rest = self._features_rest[selected_pts_mask]
        new_opacities = self._opacity[selected_pts_mask]
        new_scaling = self._scaling[selected_pts_mask]
        new_rotation = self._rotation[selected_pts_mask]
        new_deformation_table = self._deformation_table[selected_pts_mask]
        self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacities, new_scaling, new_rotation, new_deformation_table)

    @property
    def get_aabb(self):
        return self._deformation.get_aabb
    def get_displayment(self,selected_point, point, perturb):
        xyz_max, xyz_min = self.get_aabb
        displacements = torch.randn(selected_point.shape[0], 3).to(selected_point) * perturb
        final_point = selected_point + displacements

        mask_a = final_point<xyz_max 
        mask_b = final_point>xyz_min
        mask_c = mask_a & mask_b
        mask_d = mask_c.all(dim=1)
        final_point = final_point[mask_d]
    

        return final_point, mask_d    
    def add_point_by_mask(self, selected_pts_mask, perturb=0):
        selected_xyz = self._xyz[selected_pts_mask] 
        new_xyz, mask = self.get_displayment(selected_xyz, self.get_xyz.detach(),perturb)

        new_features_dc = self._features_dc[selected_pts_mask][mask]
        new_features_rest = self._features_rest[selected_pts_mask][mask]
        new_opacities = self._opacity[selected_pts_mask][mask]
        
        new_scaling = self._scaling[selected_pts_mask][mask]
        new_rotation = self._rotation[selected_pts_mask][mask]
        new_deformation_table = self._deformation_table[selected_pts_mask][mask]

        self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacities, new_scaling, new_rotation, new_deformation_table)
        return selected_xyz, new_xyz

    def prune(self, max_grad, min_opacity, extent, max_screen_size):
        prune_mask = (self.get_opacity < min_opacity).squeeze()

        if max_screen_size:
            big_points_vs = self.max_radii2D > max_screen_size
            big_points_ws = self.get_scaling.max(dim=1).values > 0.1 * extent
            prune_mask = torch.logical_or(prune_mask, big_points_vs)

            prune_mask = torch.logical_or(torch.logical_or(prune_mask, big_points_vs), big_points_ws)
        self.prune_points(prune_mask)

        torch.cuda.empty_cache()
    def densify(self, max_grad, min_opacity, extent, max_screen_size, density_threshold, displacement_scale, model_path=None, iteration=None, stage=None):
        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0

        self.densify_and_clone(grads, max_grad, extent, density_threshold, displacement_scale, model_path, iteration, stage)
        self.densify_and_split(grads, max_grad, extent)
    def standard_constaint(self):
        
        means3D = self._xyz.detach()
        scales = self._scaling.detach()
        rotations = self._rotation.detach()
        opacity = self._opacity.detach()
        time =  torch.tensor(0).to("cuda").repeat(means3D.shape[0],1)
        means3D_deform, scales_deform, rotations_deform, _ = self._deformation(means3D, scales, rotations, opacity, time)
        position_error = (means3D_deform - means3D)**2
        rotation_error = (rotations_deform - rotations)**2 
        scaling_erorr = (scales_deform - scales)**2
        return position_error.mean() + rotation_error.mean() + scaling_erorr.mean()


    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        if OPT_NO_SYNC_LOOP:
            mask_col = update_filter.unsqueeze(-1)
            grad_norm = torch.norm(viewspace_point_tensor[:, :2], dim=-1, keepdim=True)
            self.xyz_gradient_accum.add_(torch.where(mask_col, grad_norm, 0.0))
            self.denom.add_(mask_col.to(self.denom.dtype))
        else:
            self.xyz_gradient_accum[update_filter] += torch.norm(viewspace_point_tensor[update_filter,:2], dim=-1, keepdim=True)
            self.denom[update_filter] += 1
    @torch.no_grad()
    def update_deformation_table(self,threshold):
        # print("origin deformation point nums:",self._deformation_table.sum())
        self._deformation_table = torch.gt(self._deformation_accum.max(dim=-1).values/100,threshold)
    def print_deformation_weight_grad(self):
        for name, weight in self._deformation.named_parameters():
            if weight.requires_grad:
                if weight.grad is None:
                    
                    print(name," :",weight.grad)
                else:
                    if weight.grad.mean() != 0:
                        print(name," :",weight.grad.mean(), weight.grad.min(), weight.grad.max())
        print("-"*50)
    def _plane_regulation(self):
        multi_res_grids = self._deformation.deformation_net.grid.grids
        total = 0
        # model.grids is 6 x [1, rank * F_dim, reso, reso]
        for grids in multi_res_grids:
            if len(grids) == 3:
                time_grids = []
            else:
                time_grids =  [0,1,3]
            for grid_id in time_grids:
                total += compute_plane_smoothness(grids[grid_id])
        return total
    def _time_regulation(self):
        multi_res_grids = self._deformation.deformation_net.grid.grids
        total = 0
        # model.grids is 6 x [1, rank * F_dim, reso, reso]
        for grids in multi_res_grids:
            if len(grids) == 3:
                time_grids = []
            else:
                time_grids =[2, 4, 5]
            for grid_id in time_grids:
                total += compute_plane_smoothness(grids[grid_id])
        return total
    def _l1_regulation(self):
                # model.grids is 6 x [1, rank * F_dim, reso, reso]
        multi_res_grids = self._deformation.deformation_net.grid.grids

        total = 0.0
        for grids in multi_res_grids:
            if len(grids) == 3:
                continue
            else:
                # These are the spatiotemporal grids
                spatiotemporal_grids = [2, 4, 5]
            for grid_id in spatiotemporal_grids:
                total += torch.abs(1 - grids[grid_id]).mean()
        return total
    def compute_regulation(self, time_smoothness_weight, l1_time_planes_weight, plane_tv_weight):
        if OPT_FUSED_REGULATION and _fused_hexplane_ext is not None:
            if OPT_CPP_AUTOGRAD:
                cache = getattr(self, "_reg_cpp_cache", None)
                p_w = float(plane_tv_weight)
                t_w = float(time_smoothness_weight)
                l1_w = float(l1_time_planes_weight)
                if cache is not None and cache[0] == p_w and cache[1] == t_w and cache[2] == l1_w:
                    planes, w_sm, w_l1, g0_ref, reg_plan = cache[3], cache[4], cache[5], cache[6], cache[7]
                    if self._deformation.deformation_net.grid.grids[0][0] is g0_ref:
                        if reg_plan is not None:
                            return reg_plan.forward_direct()
                        return _fused_hexplane_ext.fused_regulation_autograd(planes, w_sm, w_l1, OPT_FUSED_HEXPLANE_V3)
                multi_res_grids = self._deformation.deformation_net.grid.grids
                if len(multi_res_grids) > 0 and all(len(g) == 6 for g in multi_res_grids):
                    planes, w_sm, w_l1 = [], [], []
                    for grids in multi_res_grids:
                        for gid in (0, 1, 3):
                            planes.append(grids[gid])
                            w_sm.append(p_w)
                            w_l1.append(0.0)
                        for gid in (2, 4, 5):
                            planes.append(grids[gid])
                            w_sm.append(t_w)
                            w_l1.append(l1_w)
                    if len(planes) <= 32 and planes[0].is_cuda and planes[0].dtype == torch.float32:
                        reg_plan = (
                            _fused_hexplane_ext.HexPlaneRegPlan(planes, w_sm, w_l1)
                            if (OPT_DIRECT_GRAD and OPT_FUSED_HEXPLANE_V3)
                            else None
                        )
                        self._reg_cpp_cache = (p_w, t_w, l1_w, planes, w_sm, w_l1, multi_res_grids[0][0], reg_plan)
                        if reg_plan is not None:
                            return reg_plan.forward_direct()
                        return _fused_hexplane_ext.fused_regulation_autograd(planes, w_sm, w_l1, OPT_FUSED_HEXPLANE_V3)
            multi_res_grids = self._deformation.deformation_net.grid.grids
            if len(multi_res_grids) > 0 and all(len(g) == 6 for g in multi_res_grids):
                planes = []
                w_sm = []
                w_l1 = []
                p_w = float(plane_tv_weight)
                t_w = float(time_smoothness_weight)
                l1_w = float(l1_time_planes_weight)
                for grids in multi_res_grids:
                    for gid in (0, 1, 3):
                        planes.append(grids[gid])
                        w_sm.append(p_w)
                        w_l1.append(0.0)
                    for gid in (2, 4, 5):
                        planes.append(grids[gid])
                        w_sm.append(t_w)
                        w_l1.append(l1_w)
                if len(planes) <= 32 and planes[0].is_cuda and planes[0].dtype == torch.float32:
                    return _FusedRegulationFn.apply(w_sm, w_l1, *planes)
        return plane_tv_weight * self._plane_regulation() + time_smoothness_weight * self._time_regulation() + l1_time_planes_weight * self._l1_regulation()
