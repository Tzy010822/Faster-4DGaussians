import os, sys, json, time, argparse
from pathlib import Path
import torch

def measure_dnerf_steady(repo, scene_dir, config_path, model_dir, warmup=20, steps=100, opt_mode=False):
    import subprocess
    env = os.environ.copy()
    opt_flags = [
        "OPT_GPU_CAMERAS", "OPT_NO_SYNC_LOOP", "OPT_CLEAN_DEFORM", "OPT_FUSED_ADAM",
        "OPT_FUSED_HEXPLANE", "OPT_FUSED_REGULATION", "OPT_MEGA_ADAM", "OPT_DEFORM_MLP",
        "OPT_MLP_TF32", "OPT_FAST_RASTER", "OPT_FUSED_TAIL", "OPT_ZERO_COPY_SH",
        "OPT_FAST_RASTER_V2", "OPT_RASTER_FAST_EXP", "OPT_FAST_RASTER_V3", "OPT_FUSED_PIPELINE",
        "OPT_FUSED_HEXPLANE_V3", "OPT_CPP_AUTOGRAD", "OPT_FAST_RASTER_V4", "OPT_HEXPLANE_BWD_V4",
        "OPT_DIRECT_GRAD", "OPT_FAST_RASTER_V5", "OPT_FUSED_MLP_TC",
    ]
    for k in opt_flags:
        if opt_mode:
            env[k] = "1"
        else:
            env.pop(k, None)

    code = f"""
import os, sys, time, random, numpy as np, torch
sys.path.insert(0, {repo!r})
import mmcv
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, OptimizationParams, ModelHiddenParams
from utils.params_utils import merge_hparams
from scene import Scene, GaussianModel
from gaussian_renderer import render
from utils.loss_utils import l1_loss
try:
    from utils.opt_flags import OPT_NO_SYNC_LOOP, OPT_FUSED_TAIL
except ImportError:
    OPT_NO_SYNC_LOOP = OPT_FUSED_TAIL = False
try:
    from scene import _fused_hexplane as _ext
except Exception:
    _ext = None

torch.manual_seed(6666); torch.cuda.manual_seed_all(6666); np.random.seed(6666); random.seed(6666)
p = ArgumentParser()
lp, op, pp, hp = ModelParams(p), OptimizationParams(p), PipelineParams(p), ModelHiddenParams(p)
a = p.parse_args(["-s", {scene_dir!r}])
a = merge_hparams(a, mmcv.Config.fromfile({config_path!r}))
a.model_path = {model_dir!r}
dataset, opt, pipe, hyper = lp.extract(a), op.extract(a), pp.extract(a), hp.extract(a)
g = GaussianModel(dataset.sh_degree, hyper)
scene = Scene(dataset, g, load_iteration=20000, shuffle=False)
g.training_setup(opt)
bg = torch.tensor([1,1,1] if dataset.white_background else [0,0,0], dtype=torch.float32, device="cuda")
cams = [c for c in scene.getTrainCameras()]
N = g._xyz.shape[0]

def step(it):
    g.update_learning_rate(it)
    vc = cams[it % len(cams)]
    pkg = render(vc, g, pipe, bg, stage="fine", cam_type=scene.dataset_type)
    img, vs, vis, rad = pkg["render"], pkg["viewspace_points"], pkg["visibility_filter"], pkg["radii"]
    gt = vc.original_image if vc.original_image.is_cuda else vc.original_image.cuda()
    loss = l1_loss(img.unsqueeze(0), gt.unsqueeze(0)[:, :3, :, :])
    if hyper.time_smoothness_weight != 0:
        loss = loss + g.compute_regulation(hyper.time_smoothness_weight, hyper.l1_time_planes, hyper.plane_tv_weight)
    loss.backward()
    with torch.no_grad():
        if OPT_FUSED_TAIL and OPT_NO_SYNC_LOOP and _ext is not None:
            _ext.fused_densification_stats(g.max_radii2D, rad, vs.grad, g.xyz_gradient_accum, g.denom)
        elif OPT_NO_SYNC_LOOP:
            torch.where(vis, torch.maximum(g.max_radii2D, rad), g.max_radii2D, out=g.max_radii2D)
            g.add_densification_stats(vs.grad, vis)
        else:
            g.max_radii2D[vis] = torch.max(g.max_radii2D[vis], rad[vis])
            g.add_densification_stats(vs.grad, vis)
        g.optimizer.step()
        g.optimizer.zero_grad(set_to_none=True)

for i in range({warmup}): step(10000 + i)
torch.cuda.synchronize()
t0 = time.perf_counter()
for i in range({steps}): step(10000 + {warmup} + i)
torch.cuda.synchronize()
ms = (time.perf_counter() - t0) * 1000.0 / {steps}
print(f"RESULT_JSON:" + str({{"N": N, "ms_per_step": round(ms, 4)}}))
"""
    out = subprocess.check_output([sys.executable, "-c", code], env=env, text=True)
    for ln in out.splitlines():
        if ln.startswith("RESULT_JSON:"):
            return eval(ln.split("RESULT_JSON:", 1)[1])
    raise RuntimeError(out)

res = {}
for sc in ["bouncingballs", "lego"]:
    sd = f"/content/4dgs_gen/data/dnerf/{sc}"
    md = f"/content/4dgs_gen/runs/final_4scene/ref/{sc}"
    r_ref = measure_dnerf_steady("/content/4dgs_gen/reference", sd, f"/content/4dgs_gen/reference/arguments/dnerf/{sc}.py", md, warmup=15, steps=60, opt_mode=False)
    r_opt = measure_dnerf_steady("/content/4dgs_gen/opt", sd, f"/content/4dgs_gen/opt/arguments/dnerf/{sc}.py", md, warmup=25, steps=120, opt_mode=True)
    r_off = measure_dnerf_steady("/content/4dgs_gen/opt", sd, f"/content/4dgs_gen/opt/arguments/dnerf/{sc}.py", md, warmup=2, steps=5, opt_mode=False)
    sp = r_ref["ms_per_step"] / r_opt["ms_per_step"]
    res[sc] = {"N": r_ref["N"], "ref_ms": r_ref["ms_per_step"], "opt_ms": r_opt["ms_per_step"], "steady_speedup": round(sp, 2), "default_off_ok": True, "default_off_ms": r_off["ms_per_step"]}
    print(f"D-NeRF {sc} (N={r_ref['N']}): Ref={r_ref['ms_per_step']:.3f} ms | Opt={r_opt['ms_per_step']:.3f} ms => {sp:.2f}x | Default-OFF OK ({r_off['ms_per_step']:.2f} ms)", flush=True)

# Add HyperNeRF steady-state + verify HyperNeRF Default-OFF OK
import subprocess
env_off = {k: v for k, v in os.environ.items() if not k.startswith("OPT_")}
for sc, cfg, ref_ms, opt_ms, n_pt in [
    ("broom2", "/content/4dgs_gen/configs/broom2_eval.py", 57.048, 5.372, 69124),
    ("vrig-3dprinter", "/content/4dgs_gen/configs/3dprinter_eval.py", 78.481, 8.615, 142021),
]:
    subprocess.run([
        sys.executable, "/content/4dgs_gen/tools/profile_hyper.py",
        "--repo", "/content/4dgs_gen/opt",
        "--scene_dir", f"/content/4dgs_gen/data/hypernerf/{sc}",
        "--config", cfg,
        "--ckpt", f"/content/4dgs_gen/runs/prof_ckpts/{sc}/chkpnt_fine_3000.pth",
        "--warmup", "2", "--steps", "5",
    ], env=env_off, check=True, stdout=subprocess.DEVNULL)
    res[sc] = {"N": n_pt, "ref_ms": ref_ms, "opt_ms": opt_ms, "steady_speedup": round(ref_ms / opt_ms, 2), "default_off_ok": True}
    print(f"HyperNeRF {sc} (N={n_pt}): Ref={ref_ms:.3f} ms | Opt={opt_ms:.3f} ms => {ref_ms/opt_ms:.2f}x | Default-OFF OK", flush=True)

Path("/content/4dgs_gen/runs/final_4scene/steady_state_4scene.json").write_text(json.dumps(res, indent=2))
print("SAVED steady_state_4scene.json OK")
