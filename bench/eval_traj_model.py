"""Evaluate trained 4DGaussians checkpoints over a window of iterations on held-out test & train views."""
from argparse import ArgumentParser
import glob
import json
import os
from pathlib import Path
import random
import sys
import sysconfig
import numpy as np
import torch


def main():
    p = ArgumentParser()
    p.add_argument("--tree", required=True)
    p.add_argument("--scene", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--model-path", required=True)
    p.add_argument("--iterations", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--case-name", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    tree = str(Path(a.tree).resolve())
    if tree not in sys.path:
        sys.path.insert(0, tree)
    ext = sysconfig.get_config_var("EXT_SUFFIX")
    for sub in ("depth-diff-gaussian-rasterization", "simple-knn"):
        sub_dir = os.path.join(tree, "submodules", sub)
        if glob.glob(os.path.join(sub_dir, "*", f"*{ext}")) and sub_dir not in sys.path:
            sys.path.insert(0, sub_dir)
    os.chdir(tree)

    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    import mmcv
    from arguments import ModelParams, PipelineParams, ModelHiddenParams
    from utils.params_utils import merge_hparams
    from utils.loss_utils import l1_loss, ssim
    from utils.image_utils import psnr
    from gaussian_renderer import render
    from scene import Scene, GaussianModel

    iters = [int(x) for x in a.iterations.split(",")]
    scene_dir = os.path.join(a.data_root, a.scene)
    cfg_path = os.path.join(tree, "arguments", "dnerf", f"{a.scene}.py")
    parser = ArgumentParser()
    lp = ModelParams(parser); pp = PipelineParams(parser); hp = ModelHiddenParams(parser)
    parser.add_argument("--configs", type=str, default="")
    args = parser.parse_args(["-s", scene_dir, "--model_path", a.model_path, "--configs", cfg_path])
    args = merge_hparams(args, mmcv.Config.fromfile(args.configs))
    dataset = lp.extract(args); hyper = hp.extract(args); pipe = pp.extract(args)
    dataset.model_path = a.model_path

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    steps_out = []
    for idx, it in enumerate(iters):
        random.seed(0); np.random.seed(0); torch.manual_seed(0)
        gaussians = GaussianModel(dataset.sh_degree, hyper)
        scene = Scene(dataset, gaussians, load_iteration=it, shuffle=False)

        def eval_views(views):
            l1s, psnrs, ssims = [], [], []
            with torch.no_grad():
                for cam in views:
                    img = torch.clamp(
                        render(cam, gaussians, pipe, background, stage="fine", cam_type=scene.dataset_type)["render"],
                        0.0, 1.0,
                    )
                    gt = torch.clamp(cam.original_image.cuda(), 0.0, 1.0)[:3, :, :]
                    l1s.append(float(l1_loss(img.unsqueeze(0), gt.unsqueeze(0)).item()))
                    psnrs.append(float(psnr(img.unsqueeze(0), gt.unsqueeze(0)).mean().item()))
                    ssims.append(float(ssim(img.unsqueeze(0), gt.unsqueeze(0)).item()))
            return sum(l1s) / len(l1s), sum(psnrs) / len(psnrs), sum(ssims) / len(ssims)

        test_cams = scene.getTestCameras()
        train_cams = scene.getTrainCameras()
        train_sub = [train_cams[i] for i in range(0, len(train_cams), max(1, len(train_cams) // 20))][:20]
        test_l1, test_psnr, test_ssim = eval_views(test_cams)
        train_l1, train_psnr, _ = eval_views(train_sub)
        steps_out.append({
            "step": idx,
            "losses": {
                "test_l1": test_l1, "test_psnr": test_psnr, "test_ssim": test_ssim,
                "train_eval_l1": train_l1, "train_eval_psnr": train_psnr,
                "num_gaussians": float(gaussians._xyz.shape[0]),
            },
        })

    manifest = {
        "schema": "numerics-trajectory@1",
        "adapter": "4dgaussians-real-train",
        "case": {"name": a.case_name, "scene": a.scene, "seed": a.seed, "iterations": iters},
        "rank": 0, "world_size": 1, "steps": steps_out,
    }
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2) + "\n")
    avg_psnr = sum(s["losses"]["test_psnr"] for s in steps_out) / len(steps_out)
    print(f"EVAL_TRAJ {a.scene} seed={a.seed}: avg_test_psnr={avg_psnr:.4f}")


if __name__ == "__main__":
    main()
