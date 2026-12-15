import os, sys, json, time, subprocess, argparse
from pathlib import Path
import torch
from PIL import Image
import torchvision.transforms.functional as tf
from pytorch_msssim import ms_ssim

sys.path.insert(0, "/content/4dgs_gen/opt")
from utils.loss_utils import ssim
from utils.image_utils import psnr
from lpipsPyTorch.modules.lpips import LPIPS as _LPIPS_MOD

_LPIPS_CACHE = {}
def _get_lpips(net_type: str):
    if net_type not in _LPIPS_CACHE:
        _LPIPS_CACHE[net_type] = _LPIPS_MOD(net_type=net_type, version="0.1").cuda().eval()
    return _LPIPS_CACHE[net_type]

def eval_rendered_dir(model_path: str):
    test_dir = Path(model_path) / "test"
    ours_dirs = sorted(test_dir.glob("ours_*"), key=lambda p: int(p.name.split("_")[-1]))
    assert ours_dirs, f"No ours_* dir found under {test_dir}"
    target = ours_dirs[-1]
    renders_dir = target / "renders"
    gts_dir = target / "gt"
    fnames = sorted(os.listdir(renders_dir))
    assert len(fnames) > 0, f"Empty renders dir: {renders_dir}"

    lp_vgg = _get_lpips("vgg")
    lp_alex = _get_lpips("alex")
    ssims, psnrs, msssims, lpipsv, lpipsa = [], [], [], [], []
    with torch.no_grad():
        for fn in fnames:
            r_img = tf.to_tensor(Image.open(renders_dir / fn)).unsqueeze(0)[:, :3, :, :].cuda()
            g_img = tf.to_tensor(Image.open(gts_dir / fn)).unsqueeze(0)[:, :3, :, :].cuda()
            ssims.append(ssim(r_img, g_img).item())
            psnrs.append(psnr(r_img, g_img).item())
            msssims.append(ms_ssim(r_img, g_img, data_range=1.0, size_average=True).item())
            lpipsv.append(lp_vgg(r_img, g_img).item())
            lpipsa.append(lp_alex(r_img, g_img).item())

    return {
        "eval_dir": str(target),
        "num_test_views": len(fnames),
        "PSNR": sum(psnrs) / len(psnrs),
        "MS-SSIM": sum(msssims) / len(msssims),
        "SSIM": sum(ssims) / len(ssims),
        "LPIPS-vgg": sum(lpipsv) / len(lpipsv),
        "LPIPS-alex": sum(lpipsa) / len(lpipsa),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["opt", "ref"], required=True)
    ap.add_argument("--scenes", nargs="+", default=["bouncingballs", "lego", "broom2", "vrig-3dprinter"])
    ap.add_argument("--out_json", required=True)
    args = ap.parse_args()

    repo = "/content/4dgs_gen/opt" if args.mode == "opt" else "/content/4dgs_gen/reference"
    env = os.environ.copy()
    env["TORCH_HOME"] = "/content/4dgs_gen/torch_cache"
    opt_flags = [
        "OPT_GPU_CAMERAS", "OPT_NO_SYNC_LOOP", "OPT_CLEAN_DEFORM", "OPT_FUSED_ADAM",
        "OPT_FUSED_HEXPLANE", "OPT_FUSED_REGULATION", "OPT_MEGA_ADAM", "OPT_DEFORM_MLP",
        "OPT_MLP_TF32", "OPT_FAST_RASTER", "OPT_FUSED_TAIL", "OPT_ZERO_COPY_SH",
        "OPT_FAST_RASTER_V2", "OPT_RASTER_FAST_EXP", "OPT_FAST_RASTER_V3", "OPT_FUSED_PIPELINE",
        "OPT_FUSED_HEXPLANE_V3", "OPT_CPP_AUTOGRAD", "OPT_FAST_RASTER_V4", "OPT_HEXPLANE_BWD_V4",
        "OPT_DIRECT_GRAD", "OPT_FAST_RASTER_V5", "OPT_FUSED_MLP_TC",
    ]
    for k in opt_flags:
        if args.mode == "opt":
            env[k] = "1"
        else:
            env.pop(k, None)

    scene_specs = {
        "bouncingballs": {
            "source": "/content/4dgs_gen/data/dnerf/bouncingballs",
            "config": f"{repo}/arguments/dnerf/bouncingballs.py",
            "save_iter": 20000,
            "ckpt_iter": 10000,
            "port": 6201,
        },
        "lego": {
            "source": "/content/4dgs_gen/data/dnerf/lego",
            "config": f"{repo}/arguments/dnerf/lego.py",
            "save_iter": 20000,
            "ckpt_iter": 10000,
            "port": 6202,
        },
        "broom2": {
            "source": "/content/4dgs_gen/data/hypernerf/broom2",
            "config": "/content/4dgs_gen/configs/broom2_eval.py",
            "save_iter": 14000,
            "ckpt_iter": 7000,
            "port": 6203,
        },
        "vrig-3dprinter": {
            "source": "/content/4dgs_gen/data/hypernerf/vrig-3dprinter",
            "config": "/content/4dgs_gen/configs/3dprinter_eval.py",
            "save_iter": 14000,
            "ckpt_iter": 7000,
            "port": 6204,
        },
    }

    results = {}
    if os.path.exists(args.out_json):
        results = json.loads(Path(args.out_json).read_text())

    for sc in args.scenes:
        spec = scene_specs[sc]
        model_path = f"/content/4dgs_gen/runs/final_4scene/{args.mode}/{sc}"
        os.makedirs(model_path, exist_ok=True)
        print(f"\n==================== [{args.mode.upper()}] {sc} ====================", flush=True)

        # 1. Full training (with midpoint checkpoint saved on opt for steady-state benchmarking if needed, skip on ref to avoid extra I/O)
        train_cmd = [
            sys.executable, "train.py",
            "-s", spec["source"],
            "--port", str(spec["port"]),
            "--configs", spec["config"],
            "--model_path", model_path,
            "--test_iterations", "999999",
            "--save_iterations", str(spec["save_iter"]),
            "--quiet",
        ]
        t0 = time.perf_counter()
        subprocess.run(train_cmd, cwd=repo, env=env, check=True)
        train_s = time.perf_counter() - t0
        print(f"[{args.mode.upper()}] {sc} TRAIN_TIME: {train_s:.2f} s", flush=True)

        # 2. Render test views (render.py uses default-OFF or OPT? Use clean render with matching mode!)
        render_cmd = [
            sys.executable, "render.py",
            "--model_path", model_path,
            "--skip_train", "--skip_video",
            "--configs", spec["config"],
            "--quiet",
        ]
        t1 = time.perf_counter()
        subprocess.run(render_cmd, cwd=repo, env=env, check=True)
        render_s = time.perf_counter() - t1

        # 3. Compute all 5 metrics
        metrics = eval_rendered_dir(model_path)
        # Read final ply point count
        from plyfile import PlyData
        ply_path = Path(model_path) / f"point_cloud/iteration_{spec['save_iter']}/point_cloud.ply"
        final_pts = len(PlyData.read(str(ply_path))["vertex"]) if ply_path.exists() else -1

        entry = {
            "mode": args.mode,
            "scene": sc,
            "train_wall_s": round(train_s, 3),
            "render_test_s": round(render_s, 3),
            "final_gaussians": final_pts,
            **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in metrics.items()},
        }
        results[sc] = entry
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(results, indent=2))
        print(f"[{args.mode.upper()}] {sc} RESULT: train={train_s:.2f}s N={final_pts} PSNR={metrics['PSNR']:.3f} MS-SSIM={metrics['MS-SSIM']:.4f} SSIM={metrics['SSIM']:.4f} LPIPS-vgg={metrics['LPIPS-vgg']:.4f} LPIPS-alex={metrics['LPIPS-alex']:.4f}", flush=True)

if __name__ == "__main__":
    main()
