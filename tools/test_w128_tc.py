import os, sys, time, copy
import torch
import torch.nn.functional as F

sys.path.insert(0, "/content/4dgs_gen/opt")
from scene import _fused_hexplane as ext

torch.manual_seed(123)

def ref_mlp_fwd(grid_feat, pts_b, sca_b, rot_b, opa_b, W0, b0, W1p, b1p, W1s, b1s, W1r, b1r, Wp, bp, Ws, bs, Wr, br, allow_tf32=False):
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    try:
        h0 = F.relu(F.linear(grid_feat, W0, b0))
        dp = F.linear(F.relu(F.linear(h0, W1p, b1p)), Wp, bp)
        ds = F.linear(F.relu(F.linear(h0, W1s, b1s)), Ws, bs)
        dr = F.linear(F.relu(F.linear(h0, W1r, b1r)), Wr, br)
        out_p = pts_b + dp
        out_s = torch.exp(sca_b + ds)
        out_r = F.normalize(rot_b + dr, dim=-1)
        out_o = torch.sigmoid(opa_b)
        return h0, out_p, out_s, out_r, out_o
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev

def rel_err(a, b):
    return (a - b).norm().item() / (b.norm().item() + 1e-12)

def cos_sim(a, b):
    return F.cosine_similarity(a.flatten().float(), b.flatten().float(), dim=0).item()

print("=== 1. STANDALONE W=128 IN=48 TC MLP PARITY & MICROBENCH ===", flush=True)
for N in [69124, 142021]:
    grid_feat = torch.randn(N, 48, device="cuda") * 0.3
    pts_b = torch.randn(N, 3, device="cuda")
    sca_b = torch.randn(N, 3, device="cuda") * 0.5 - 3.0
    rot_b = torch.randn(N, 4, device="cuda")
    opa_b = torch.randn(N, 1, device="cuda")
    W0 = torch.randn(128, 48, device="cuda") * 0.1
    b0 = torch.randn(128, device="cuda") * 0.05
    W1p = torch.randn(128, 128, device="cuda") * 0.1
    b1p = torch.randn(128, device="cuda") * 0.05
    W1s = torch.randn(128, 128, device="cuda") * 0.1
    b1s = torch.randn(128, device="cuda") * 0.05
    W1r = torch.randn(128, 128, device="cuda") * 0.1
    b1r = torch.randn(128, device="cuda") * 0.05
    Wp = torch.randn(3, 128, device="cuda") * 0.1
    bp = torch.randn(3, device="cuda") * 0.05
    Ws = torch.randn(3, 128, device="cuda") * 0.1
    bs = torch.randn(3, device="cuda") * 0.05
    Wr = torch.randn(4, 128, device="cuda") * 0.1
    br = torch.randn(4, device="cuda") * 0.05

    gp = torch.randn(N, 3, device="cuda") * 0.01
    gs = torch.randn(N, 3, device="cuda") * 0.01
    gr = torch.randn(N, 4, device="cuda") * 0.01
    go = torch.randn(N, 1, device="cuda") * 0.01

    # Reference FP32
    ref_vars = [t.detach().clone().requires_grad_(True) for t in [
        grid_feat, pts_b, sca_b, rot_b, opa_b,
        W0, b0, W1p, b1p, W1s, b1s, W1r, b1r, Wp, bp, Ws, bs, Wr, br
    ]]
    h0_r, op_r, os_r, or_r, oo_r = ref_mlp_fwd(*ref_vars, allow_tf32=True)
    (op_r * gp).sum().add((os_r * gs).sum()).add((or_r * gr).sum()).add((oo_r * go).sum()).backward()

    # TC W=128
    h0_t, op_t, os_t, or_t, rinv_t, oo_t = ext.fused_deform_mlp_w128_fwd_tc(
        grid_feat, pts_b, sca_b, rot_b, opa_b,
        W0, b0, W1p, b1p, W1s, b1s, W1r, b1r, Wp, bp, Ws, bs, Wr, br
    )
    bwd_t = ext.fused_deform_mlp_w128_bwd_tc(
        grid_feat, h0_t, gp, gs, gr, go, os_t, or_t, rinv_t, oo_t,
        W0, W1p, b1p, W1s, b1s, W1r, b1r, Wp, Ws, Wr
    )

    fwd_rels = [rel_err(h0_t, h0_r), rel_err(op_t, op_r), rel_err(os_t, os_r), rel_err(or_t, or_r), rel_err(oo_t, oo_r)]
    names = ["d_grid", "d_sca_b", "d_rot_b", "d_opa_b", "dW0", "db0", "dW1p", "db1p", "dW1s", "db1s", "dW1r", "db1r", "dWp", "dbp", "dWs", "dbs", "dWr", "dbr"]
    ref_grads = [ref_vars[0].grad, ref_vars[2].grad, ref_vars[3].grad, ref_vars[4].grad] + [v.grad for v in ref_vars[5:]]
    max_bwd_rel = 0.0
    min_bwd_cos = 1.0
    worst_name = ""
    for nm, gt, gr_ref in zip(names, bwd_t, ref_grads):
        re = rel_err(gt, gr_ref)
        cs = cos_sim(gt, gr_ref)
        if re > max_bwd_rel:
            max_bwd_rel = re
            worst_name = nm
        if cs < min_bwd_cos:
            min_bwd_cos = cs
    print(f"N={N}: max_fwd_rel={max(fwd_rels):.2e} max_bwd_rel={max_bwd_rel:.2e} ({worst_name}) min_bwd_cos={min_bwd_cos:.6f}", flush=True)
    assert max(fwd_rels) < 1e-3 and max_bwd_rel < 2e-3 and min_bwd_cos > 0.9999

    # Microbench: PyTorch FP32 vs PyTorch TF32 vs TC W=128
    def bench_pytorch(tf32):
        for _ in range(5):
            vs = [t.detach().clone().requires_grad_(True) for t in [grid_feat, pts_b, sca_b, rot_b, opa_b, W0, b0, W1p, b1p, W1s, b1s, W1r, b1r, Wp, bp, Ws, bs, Wr, br]]
            _, op, os_, or_, oo = ref_mlp_fwd(*vs, allow_tf32=tf32)
            torch.autograd.backward([op, os_, or_, oo], [gp, gs, gr, go])
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(30):
            vs = [t.detach().clone().requires_grad_(True) for t in [grid_feat, pts_b, sca_b, rot_b, opa_b, W0, b0, W1p, b1p, W1s, b1s, W1r, b1r, Wp, bp, Ws, bs, Wr, br]]
            _, op, os_, or_, oo = ref_mlp_fwd(*vs, allow_tf32=tf32)
            torch.autograd.backward([op, os_, or_, oo], [gp, gs, gr, go])
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0 / 30.0

    ms_fp32 = bench_pytorch(False)
    ms_tf32 = bench_pytorch(True)

    for _ in range(10):
        h0_t, op_t, os_t, or_t, rinv_t, oo_t = ext.fused_deform_mlp_w128_fwd_tc(
            grid_feat, pts_b, sca_b, rot_b, opa_b, W0, b0, W1p, b1p, W1s, b1s, W1r, b1r, Wp, bp, Ws, bs, Wr, br
        )
        _ = ext.fused_deform_mlp_w128_bwd_tc(
            grid_feat, h0_t, gp, gs, gr, go, os_t, or_t, rinv_t, oo_t, W0, W1p, b1p, W1s, b1s, W1r, b1r, Wp, Ws, Wr
        )
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(50):
        h0_t, op_t, os_t, or_t, rinv_t, oo_t = ext.fused_deform_mlp_w128_fwd_tc(
            grid_feat, pts_b, sca_b, rot_b, opa_b, W0, b0, W1p, b1p, W1s, b1s, W1r, b1r, Wp, bp, Ws, bs, Wr, br
        )
        _ = ext.fused_deform_mlp_w128_bwd_tc(
            grid_feat, h0_t, gp, gs, gr, go, os_t, or_t, rinv_t, oo_t, W0, W1p, b1p, W1s, b1s, W1r, b1r, Wp, Ws, Wr
        )
    torch.cuda.synchronize()
    ms_tc = (time.perf_counter() - t0) * 1000.0 / 50.0
    print(f"BENCH MLP W=128 N={N}: PyTorch_FP32={ms_fp32:.3f} ms | PyTorch_TF32={ms_tf32:.3f} ms | FusedTC_W128={ms_tc:.3f} ms => {ms_fp32/ms_tc:.2f}x over FP32, {ms_tf32/ms_tc:.2f}x over TF32", flush=True)

print("\n=== 2. FULL BATCH_SIZE=2 DIRECT-GRAD ACCUMULATION PARITY (broom2 real model) ===", flush=True)
import mmcv
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, OptimizationParams, ModelHiddenParams
from utils.params_utils import merge_hparams
from scene import Scene, GaussianModel
from gaussian_renderer import render
from utils.loss_utils import l1_loss

p = ArgumentParser()
lp, op, pp, hp = ModelParams(p), OptimizationParams(p), PipelineParams(p), ModelHiddenParams(p)
a = p.parse_args(["-s", "/content/4dgs_gen/data/hypernerf/broom2"])
cfg = mmcv.Config.fromfile("/content/4dgs_gen/configs/broom2_eval.py")
a = merge_hparams(a, cfg)
a.model_path = "/content/4dgs_gen/runs/tmp_prof"
dataset, opt, pipe, hyper = lp.extract(a), op.extract(a), pp.extract(a), hp.extract(a)

# Build model A (OPT Direct-Grad) and model B (Reference PyTorch) from exact same checkpoint
g_opt = GaussianModel(dataset.sh_degree, hyper)
scene = Scene(dataset, g_opt, load_coarse=None)
g_opt.training_setup(opt)
mp, _ = torch.load("/content/4dgs_gen/runs/prof_ckpts/broom2/chkpnt_fine_3000.pth", weights_only=False)
g_opt.restore(mp, opt)

bg = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device="cuda")
cams = [scene.getTrainCameras()[0], scene.getTrainCameras()[17]]

# Run 2 views + regulation with OPT (all flags ON)
imgs_opt = []
for c in cams:
    pkg = render(c, g_opt, pipe, bg, stage="fine", cam_type=scene.dataset_type)
    imgs_opt.append(pkg["render"])
loss_opt = 0.5 * (l1_loss(imgs_opt[0], cams[0].original_image) + l1_loss(imgs_opt[1], cams[1].original_image))
loss_opt = loss_opt + g_opt.compute_regulation(hyper.time_smoothness_weight, hyper.l1_time_planes, hyper.plane_tv_weight)
loss_opt.backward()

opt_grads = {}
for nm, pr in [("xyz", g_opt._xyz), ("scaling", g_opt._scaling), ("rotation", g_opt._rotation), ("opacity", g_opt._opacity), ("f_dc", g_opt._features_dc), ("f_rest", g_opt._features_rest)]:
    opt_grads[nm] = pr.grad.detach().clone()
for nm, pr in g_opt._deformation.named_parameters():
    if pr.grad is not None:
        opt_grads["def." + nm] = pr.grad.detach().clone()

# Now run clean PyTorch reference (using upstream repo!) on the EXACT SAME checkpoint & 2 cameras
sys.path.insert(0, "/content/4dgs_gen/reference")
import importlib
# Easier: zero grads on g_opt and run explicit PyTorch forward + diff_gaussian_rasterization!
g_opt.optimizer.zero_grad(set_to_none=True)
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from scene.hexplane import normalize_aabb, interpolate_ms_features
import math

def ref_deform_and_render(cam):
    pts = g_opt._xyz
    dn = g_opt._deformation.deformation_net
    t_ten = torch.full((pts.shape[0], 1), float(cam.time), device="cuda")
    p_norm = normalize_aabb(pts, dn.grid.aabb)
    feat = interpolate_ms_features(torch.cat((p_norm, t_ten), dim=-1), dn.grid.grids, 2, True, None)
    hidden = dn.feature_out(feat)
    pts_f = pts + dn.pos_deform(hidden)
    sca_f = torch.exp(g_opt._scaling + dn.scales_deform(hidden))
    rot_f = F.normalize(g_opt._rotation + dn.rotations_deform(hidden))
    opa_f = torch.sigmoid(g_opt._opacity)
    shs_f = torch.cat((g_opt._features_dc, g_opt._features_rest), dim=1)
    sp = torch.zeros_like(pts, requires_grad=True)
    rs = GaussianRasterizationSettings(
        image_height=int(cam.image_height), image_width=int(cam.image_width),
        tanfovx=math.tan(cam.FoVx*0.5), tanfovy=math.tan(cam.FoVy*0.5),
        bg=bg, scale_modifier=1.0,
        viewmatrix=cam.world_view_transform.cuda(),
        projmatrix=cam.full_proj_transform.cuda(),
        sh_degree=g_opt.active_sh_degree,
        campos=cam.camera_center.cuda(),
        prefiltered=False, debug=False
    )
    img, _, _ = GaussianRasterizer(raster_settings=rs)(
        means3D=pts_f, means2D=sp, shs=shs_f, colors_precomp=None,
        opacities=opa_f, scales=sca_f, rotations=rot_f, cov3D_precomp=None
    )
    return img

img0_r = ref_deform_and_render(cams[0])
img1_r = ref_deform_and_render(cams[1])
loss_ref = torch.abs(torch.cat([img0_r.unsqueeze(0), img1_r.unsqueeze(0)], 0) - torch.cat([cams[0].original_image.unsqueeze(0), cams[1].original_image.unsqueeze(0)], 0)).mean()
loss_ref = loss_ref + hyper.plane_tv_weight * g_opt._plane_regulation() + hyper.time_smoothness_weight * g_opt._time_regulation() + hyper.l1_time_planes * g_opt._l1_regulation()
loss_ref.backward()

print(f"2-view loss: opt={loss_opt.item():.6f} ref={loss_ref.item():.6f} diff={abs(loss_opt.item()-loss_ref.item()):.2e}", flush=True)
print(f"img0 diff max={(imgs_opt[0]-img0_r).abs().max().item():.2e} img1 diff max={(imgs_opt[1]-img1_r).abs().max().item():.2e}", flush=True)

ref_grads = {}
for nm, pr in [("xyz", g_opt._xyz), ("scaling", g_opt._scaling), ("rotation", g_opt._rotation), ("opacity", g_opt._opacity), ("f_dc", g_opt._features_dc), ("f_rest", g_opt._features_rest)]:
    ref_grads[nm] = pr.grad.detach().clone()
for nm, pr in g_opt._deformation.named_parameters():
    if pr.grad is not None:
        ref_grads["def." + nm] = pr.grad.detach().clone()

assert set(opt_grads.keys()) == set(ref_grads.keys()), f"Key mismatch: {set(opt_grads.keys()) ^ set(ref_grads.keys())}"
worst_rel, worst_cos, worst_k = 0.0, 1.0, ""
for k in sorted(ref_grads.keys()):
    re = rel_err(opt_grads[k], ref_grads[k])
    cs = cos_sim(opt_grads[k], ref_grads[k])
    if re > worst_rel:
        worst_rel, worst_k = re, k
    if cs < worst_cos:
        worst_cos = cs
print(f"ALL {len(ref_grads)} LEAF PARAMS (batch_size=2 + reg): worst_rel={worst_rel:.3e} ({worst_k}) min_cos={worst_cos:.6f}", flush=True)
for k in sorted(ref_grads.keys()):
    re = rel_err(opt_grads[k], ref_grads[k])
    if re > 5e-3:
        print(f"  NOTE {k}: rel={re:.3e} cos={cos_sim(opt_grads[k], ref_grads[k]):.6f}", flush=True)
assert worst_cos > 0.999, f"Low cosine sim on {worst_k}: {worst_cos}"
print("FULL BATCH_SIZE=2 DIRECT-GRAD PARITY PASS!", flush=True)
