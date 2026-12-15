import itertools
import logging as log
from typing import Optional, Union, List, Dict, Sequence, Iterable, Collection, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.opt_flags import OPT_FUSED_HEXPLANE, OPT_FUSED_TAIL, OPT_FUSED_HEXPLANE_V3

try:
    from scene import _fused_hexplane as _fused_hexplane_ext
except ImportError:
    _fused_hexplane_ext = None


class _FusedHexPlaneV2Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pts, aabb, t_scalar, dims_flat, *grids_flat):
        pts_c = pts if pts.is_contiguous() else pts.contiguous()
        aabb_c = aabb if aabb.is_contiguous() else aabb.contiguous()
        grids_list = [g if g.is_contiguous() else g.contiguous() for g in grids_flat]
        if OPT_FUSED_HEXPLANE_V3:
            res = _fused_hexplane_ext.fused_hexplane_forward_v3(pts_c, aabb_c, float(t_scalar), grids_list)
        else:
            res = _fused_hexplane_ext.fused_hexplane_forward_v2(pts_c, aabb_c, float(t_scalar), grids_list)
        out, saved_buf = res[0], res[1]
        ctx.t_scalar = float(t_scalar)
        ctx.dims_flat = dims_flat
        ctx.save_for_backward(pts_c, aabb_c, saved_buf)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        pts_c, aabb_c, saved_buf = ctx.saved_tensors
        if OPT_FUSED_HEXPLANE_V3:
            bwd = _fused_hexplane_ext.fused_hexplane_backward_v3(
                grad_out, pts_c, aabb_c, ctx.t_scalar, ctx.dims_flat, saved_buf
            )
        else:
            bwd = _fused_hexplane_ext.fused_hexplane_backward_v2(
                grad_out, pts_c, aabb_c, ctx.t_scalar, ctx.dims_flat, saved_buf
            )
        return (bwd[0], None, None, None, *bwd[1:])


class _FusedHexPlaneFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pts, aabb, t_scalar, T_list, *grids_flat):
        pts_c = pts.contiguous()
        aabb_c = aabb.contiguous()
        grids_list = [g.contiguous() for g in grids_flat]
        res = _fused_hexplane_ext.fused_hexplane_forward(pts_c, aabb_c, float(t_scalar), grids_list)
        out = res[0]
        saved_planes = res[1:]
        ctx.t_scalar = float(t_scalar)
        ctx.T_list = T_list
        ctx.save_for_backward(pts_c, aabb_c, *saved_planes)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        saved = ctx.saved_tensors
        pts_c = saved[0]
        aabb_c = saved[1]
        saved_planes = list(saved[2:])
        bwd = _fused_hexplane_ext.fused_hexplane_backward(
            grad_out, pts_c, aabb_c, ctx.t_scalar, ctx.T_list, saved_planes
        )
        grad_pts = bwd[0]
        grad_grids = bwd[1:]
        return (grad_pts, None, None, None, *grad_grids)


def get_normalized_directions(directions):
    """SH encoding must be in the range [0, 1]

    Args:
        directions: batch of directions
    """
    return (directions + 1.0) / 2.0


def normalize_aabb(pts, aabb):
    return (pts - aabb[0]) * (2.0 / (aabb[1] - aabb[0])) - 1.0
def grid_sample_wrapper(grid: torch.Tensor, coords: torch.Tensor, align_corners: bool = True) -> torch.Tensor:
    grid_dim = coords.shape[-1]

    if grid.dim() == grid_dim + 1:
        # no batch dimension present, need to add it
        grid = grid.unsqueeze(0)
    if coords.dim() == 2:
        coords = coords.unsqueeze(0)

    if grid_dim == 2 or grid_dim == 3:
        grid_sampler = F.grid_sample
    else:
        raise NotImplementedError(f"Grid-sample was called with {grid_dim}D data but is only "
                                  f"implemented for 2 and 3D data.")

    coords = coords.view([coords.shape[0]] + [1] * (grid_dim - 1) + list(coords.shape[1:]))
    B, feature_dim = grid.shape[:2]
    n = coords.shape[-2]
    interp = grid_sampler(
        grid,  # [B, feature_dim, reso, ...]
        coords,  # [B, 1, ..., n, grid_dim]
        align_corners=align_corners,
        mode='bilinear', padding_mode='border')
    interp = interp.view(B, feature_dim, n).transpose(-1, -2)  # [B, n, feature_dim]
    interp = interp.squeeze()  # [B?, n, feature_dim?]
    return interp

def init_grid_param(
        grid_nd: int,
        in_dim: int,
        out_dim: int,
        reso: Sequence[int],
        a: float = 0.1,
        b: float = 0.5):
    assert in_dim == len(reso), "Resolution must have same number of elements as input-dimension"
    has_time_planes = in_dim == 4
    assert grid_nd <= in_dim
    coo_combs = list(itertools.combinations(range(in_dim), grid_nd))
    grid_coefs = nn.ParameterList()
    for ci, coo_comb in enumerate(coo_combs):
        new_grid_coef = nn.Parameter(torch.empty(
            [1, out_dim] + [reso[cc] for cc in coo_comb[::-1]]
        ))
        if has_time_planes and 3 in coo_comb:  # Initialize time planes to 1
            nn.init.ones_(new_grid_coef)
        else:
            nn.init.uniform_(new_grid_coef, a=a, b=b)
        grid_coefs.append(new_grid_coef)

    return grid_coefs


def interpolate_ms_features(pts: torch.Tensor,
                            ms_grids: Collection[Iterable[nn.Module]],
                            grid_dimensions: int,
                            concat_features: bool,
                            num_levels: Optional[int],
                            ) -> torch.Tensor:
    coo_combs = list(itertools.combinations(
        range(pts.shape[-1]), grid_dimensions)
    )
    if num_levels is None:
        num_levels = len(ms_grids)
    multi_scale_interp = [] if concat_features else 0.
    grid: nn.ParameterList
    for scale_id,  grid in enumerate(ms_grids[:num_levels]):
        interp_space = 1.
        for ci, coo_comb in enumerate(coo_combs):
            # interpolate in plane
            feature_dim = grid[ci].shape[1]  # shape of grid[ci]: 1, out_dim, *reso
            interp_out_plane = (
                grid_sample_wrapper(grid[ci], pts[..., coo_comb])
                .view(-1, feature_dim)
            )
            # compute product over planes
            interp_space = interp_space * interp_out_plane

        # combine over scales
        if concat_features:
            multi_scale_interp.append(interp_space)
        else:
            multi_scale_interp = multi_scale_interp + interp_space

    if concat_features:
        multi_scale_interp = torch.cat(multi_scale_interp, dim=-1)
    return multi_scale_interp


class HexPlaneField(nn.Module):
    def __init__(
        self,
        
        bounds,
        planeconfig,
        multires
    ) -> None:
        super().__init__()
        aabb = torch.tensor([[bounds,bounds,bounds],
                             [-bounds,-bounds,-bounds]])
        self.aabb = nn.Parameter(aabb, requires_grad=False)
        self.grid_config =  [planeconfig]
        self.multiscale_res_multipliers = multires
        self.concat_features = True

        # 1. Init planes
        self.grids = nn.ModuleList()
        self.feat_dim = 0
        for res in self.multiscale_res_multipliers:
            # initialize coordinate grid
            config = self.grid_config[0].copy()
            # Resolution fix: multi-res only on spatial planes
            config["resolution"] = [
                r * res for r in config["resolution"][:3]
            ] + config["resolution"][3:]
            gp = init_grid_param(
                grid_nd=config["grid_dimensions"],
                in_dim=config["input_coordinate_dim"],
                out_dim=config["output_coordinate_dim"],
                reso=config["resolution"],
            )
            # shape[1] is out-dim - Concatenate over feature len for each scale
            if self.concat_features:
                self.feat_dim += gp[-1].shape[1]
            else:
                self.feat_dim = gp[-1].shape[1]
            self.grids.append(gp)
        # print(f"Initialized model grids: {self.grids}")
        print("feature_dim:",self.feat_dim)
    @property
    def get_aabb(self):
        return self.aabb[0], self.aabb[1]
    def set_aabb(self,xyz_max, xyz_min):
        aabb = torch.tensor([
            xyz_max,
            xyz_min
        ],dtype=torch.float32)
        self.aabb = nn.Parameter(aabb,requires_grad=False)
        print("Voxel Plane: set aabb=",self.aabb)

    def get_density(self, pts: torch.Tensor, timestamps: Optional[torch.Tensor] = None):
        """Computes and returns the densities."""
        if (
            OPT_FUSED_HEXPLANE
            and _fused_hexplane_ext is not None
            and timestamps is not None
            and not timestamps.requires_grad
            and pts.is_cuda
            and pts.dtype == torch.float32
            and pts.dim() == 2
            and pts.shape[0] > 0
            and pts.shape[1] == 3
            and self.concat_features
            and self.grid_config[0]["grid_dimensions"] == 2
        ):
            t_scalar = getattr(timestamps, "_uniform_scalar", None)
            if t_scalar is not None:
                if OPT_FUSED_TAIL:
                    cache = getattr(self, "_hp_v2_cache", None)
                    if cache is None:
                        grids_flat = []
                        dims_flat = []
                        ok = True
                        c_ch = int(self.grids[0][0].shape[1]) if len(self.grids) > 0 and len(self.grids[0]) == 6 else 0
                        if c_ch not in (16, 32):
                            ok = False
                        for sc in self.grids:
                            if not ok:
                                break
                            if len(sc) != 6 or int(sc[0].shape[1]) != c_ch:
                                ok = False
                                break
                            Rx = int(sc[0].shape[3])
                            Ry = int(sc[0].shape[2])
                            Rz = int(sc[1].shape[2])
                            T_val = int(sc[2].shape[2])
                            if (Rx + Ry + Rz) * c_ch * 4 > 98304:
                                ok = False
                                break
                            if c_ch == 16 and ((Rx & 31) != 0 or (Ry & 31) != 0 or (Rz & 31) != 0):
                                ok = False
                                break
                            dims_flat.extend((Rx, Ry, Rz, T_val))
                            for g in sc:
                                grids_flat.append(g)
                        cache = (ok and len(grids_flat) > 0, dims_flat, tuple(grids_flat))
                        self._hp_v2_cache = cache
                    ok_c, dims_flat, grids_tuple = cache
                    if ok_c:
                        return _FusedHexPlaneV2Fn.apply(pts, self.aabb, t_scalar, dims_flat, *grids_tuple)
                grids_flat = []
                T_list = []
                ok = True
                for sc in self.grids:
                    if len(sc) != 6 or sc[0].shape[1] != 32:
                        ok = False
                        break
                    Rx = sc[0].shape[3]
                    Ry = sc[0].shape[2]
                    Rz = sc[1].shape[2]
                    if (Rx + Ry + Rz) * 32 * 4 > 98304:
                        ok = False
                        break
                    T_list.append(int(sc[2].shape[2]))
                    for g in sc:
                        grids_flat.append(g)
                if ok and len(grids_flat) > 0:
                    return _FusedHexPlaneFn.apply(pts, self.aabb, t_scalar, T_list, *grids_flat)
        # breakpoint()
        pts = normalize_aabb(pts, self.aabb)
        if timestamps is not None and timestamps.dim() == 2 and timestamps.shape[0] == 1 and pts.shape[0] != 1:
            t_sc = getattr(timestamps, "_uniform_scalar", None)
            if t_sc is not None:
                timestamps = torch.full((pts.shape[0], 1), float(t_sc), dtype=pts.dtype, device=pts.device)
            else:
                timestamps = timestamps.expand(pts.shape[0], -1)
        pts = torch.cat((pts, timestamps), dim=-1)  # [n_rays, n_samples, 4]

        pts = pts.reshape(-1, pts.shape[-1])
        features = interpolate_ms_features(
            pts, ms_grids=self.grids,  # noqa
            grid_dimensions=self.grid_config[0]["grid_dimensions"],
            concat_features=self.concat_features, num_levels=None)
        if len(features) < 1:
            features = torch.zeros((0, 1)).to(features.device)


        return features

    def forward(self,
                pts: torch.Tensor,
                timestamps: Optional[torch.Tensor] = None):

        features = self.get_density(pts, timestamps)

        return features
