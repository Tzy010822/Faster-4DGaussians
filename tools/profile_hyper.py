import os, sys, time, argparse, random, copy
import numpy as np
import torch

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--scene_dir", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--trace_out", type=str, default="")
    args = ap.parse_args()

    sys.path.insert(0, args.repo)
    import mmcv
    from argparse import ArgumentParser
    from arguments import ModelParams, PipelineParams, OptimizationParams, ModelHiddenParams
    from utils.params_utils import merge_hparams
    from scene import Scene, GaussianModel
    from gaussian_renderer import render
    from utils.loss_utils import l1_loss, ssim
    try:
        from utils.opt_flags import OPT_GPU_CAMERAS, OPT_NO_SYNC_LOOP, OPT_FUSED_TAIL
    except ImportError:
        OPT_GPU_CAMERAS = OPT_NO_SYNC_LOOP = OPT_FUSED_TAIL = False
    try:
        from scene import _fused_hexplane as _fused_hexplane_ext
    except Exception:
        _fused_hexplane_ext = None

    torch.manual_seed(6666)
    torch.cuda.manual_seed_all(6666)
    np.random.seed(6666)
    random.seed(6666)

    p = ArgumentParser()
    lp, op, pp, hp = ModelParams(p), OptimizationParams(p), PipelineParams(p), ModelHiddenParams(p)
    a = p.parse_args(["-s", args.scene_dir])
    cfg = mmcv.Config.fromfile(args.config)
    a = merge_hparams(a, cfg)
    a.model_path = "/content/4dgs_gen/runs/tmp_prof"
    os.makedirs(a.model_path, exist_ok=True)
    dataset, opt, pipe, hyper = lp.extract(a), op.extract(a), pp.extract(a), hp.extract(a)

    gaussians = GaussianModel(dataset.sh_degree, hyper)
    scene = Scene(dataset, gaussians, load_coarse=None)
    gaussians.training_setup(opt)
    model_params, first_iter = torch.load(args.ckpt, weights_only=False)
    gaussians.restore(model_params, opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    train_cams = [i for i in scene.getTrainCameras()]
    batch_size = opt.batch_size
    N = gaussians._xyz.shape[0]
    print(f"Loaded N={N} batch_size={batch_size} cams={len(train_cams)} first_iter={first_iter}")

    use_fast_b2 = (OPT_NO_SYNC_LOOP and OPT_FUSED_TAIL and _fused_hexplane_ext is not None and batch_size == 2 and opt.lambda_dssim == 0)
    def run_step(it):
        gaussians.update_learning_rate(it)
        cams = [train_cams[(it * batch_size + k) % len(train_cams)] for k in range(batch_size)]
        if use_fast_b2:
            vc0, vc1 = cams[0], cams[1]
            rp0 = render(vc0, gaussians, pipe, background, stage="fine", cam_type=scene.dataset_type)
            rp1 = render(vc1, gaussians, pipe, background, stage="fine", cam_type=scene.dataset_type)
            gt0 = vc0.original_image if vc0.original_image.is_cuda else vc0.original_image.cuda()
            gt1 = vc1.original_image if vc1.original_image.is_cuda else vc1.original_image.cuda()
            loss = _fused_hexplane_ext.fused_l1_loss_b2_autograd(rp0["render"], gt0[:3], rp1["render"], gt1[:3])
            if hyper.time_smoothness_weight != 0:
                loss = loss + gaussians.compute_regulation(hyper.time_smoothness_weight, hyper.l1_time_planes, hyper.plane_tv_weight)
            loss.backward()
            with torch.no_grad():
                _fused_hexplane_ext.fused_densification_stats_b2(
                    gaussians.max_radii2D, rp0["radii"], rp1["radii"],
                    rp0["viewspace_points"].grad, rp1["viewspace_points"].grad,
                    gaussians.xyz_gradient_accum, gaussians.denom
                )
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)
            return
        images, gt_images, radii_list, vis_list, vs_list = [], [], [], [], []
        for vc in cams:
            pkg = render(vc, gaussians, pipe, background, stage="fine", cam_type=scene.dataset_type)
            images.append(pkg["render"].unsqueeze(0))
            gt = vc.original_image
            if not gt.is_cuda:
                gt = gt.cuda()
            gt_images.append(gt.unsqueeze(0))
            radii_list.append(pkg["radii"].unsqueeze(0))
            vis_list.append(pkg["visibility_filter"].unsqueeze(0))
            vs_list.append(pkg["viewspace_points"])
        radii = torch.cat(radii_list, 0).max(dim=0).values
        vis = torch.cat(vis_list, 0).any(dim=0)
        image_tensor = torch.cat(images, 0)
        gt_tensor = torch.cat(gt_images, 0)
        loss = l1_loss(image_tensor, gt_tensor[:, :3, :, :])
        if hyper.time_smoothness_weight != 0:
            loss = loss + gaussians.compute_regulation(hyper.time_smoothness_weight, hyper.l1_time_planes, hyper.plane_tv_weight)
        if opt.lambda_dssim != 0:
            loss = loss + opt.lambda_dssim * (1.0 - ssim(image_tensor, gt_tensor))
        loss.backward()
        vs_grad = torch.zeros_like(vs_list[0])
        for v in vs_list:
            vs_grad = vs_grad + v.grad
        with torch.no_grad():
            if OPT_NO_SYNC_LOOP:
                torch.where(vis, torch.maximum(gaussians.max_radii2D, radii), gaussians.max_radii2D, out=gaussians.max_radii2D)
                gaussians.add_densification_stats(vs_grad, vis)
            else:
                gaussians.max_radii2D[vis] = torch.max(gaussians.max_radii2D[vis], radii[vis])
                gaussians.add_densification_stats(vs_grad, vis)
            gaussians.optimizer.step()
            gaussians.optimizer.zero_grad(set_to_none=True)

    for i in range(args.warmup):
        run_step(first_iter + 1 + i)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for i in range(args.steps):
        run_step(first_iter + 1 + args.warmup + i)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) * 1000.0 / args.steps
    print(f"STEADY_MS_PER_STEP: {dt:.3f} ms ({1000.0/dt:.2f} it/s) N={N}")

    if args.trace_out:
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False) as prof:
            for i in range(6):
                run_step(first_iter + 1 + args.warmup + args.steps + i)
            torch.cuda.synchronize()
        prof.export_chrome_trace(args.trace_out)
        print("WROTE TRACE:", args.trace_out)

if __name__ == "__main__":
    main()
