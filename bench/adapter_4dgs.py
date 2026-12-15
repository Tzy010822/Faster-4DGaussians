"""ResearchBoost-Agent numerics adapter for hustvl/4DGaussians (D-NeRF bouncingballs & lego)."""
from argparse import ArgumentParser
import glob
import os
from pathlib import Path
import random
import sys
import sysconfig
import torch
import torch.nn as nn

from numerics.adapter import Adapter, Objects


class _GaussianParamHolder(nn.Module):
    def __init__(self, gaussians):
        super().__init__()
        self._xyz = gaussians._xyz
        self._features_dc = gaussians._features_dc
        self._features_rest = gaussians._features_rest
        self._scaling = gaussians._scaling
        self._rotation = gaussians._rotation
        self._opacity = gaussians._opacity
        self.deformation = gaussians._deformation


class FourDGSAdapter(Adapter):
    name = "4dgaussians"

    def __init__(self, tree, data_root, ckpt_root):
        self.tree = str(Path(tree).resolve())
        self.data_root = str(Path(data_root).resolve())
        self.ckpt_root = str(Path(ckpt_root).resolve())
        self.case = None
        self.gaussians = None
        self.scene = None
        self.holder = None
        self.dataset = None
        self.opt = None
        self.hyper = None
        self.pipe = None
        self.background = None
        self.cameras = []
        self.stage = "fine"
        self.start_iter = 5001
        self.cur_iter = 5001
        self._modules_loaded = False

    def _ensure_imports(self):
        if self._modules_loaded:
            return
        if self.tree not in sys.path:
            sys.path.insert(0, self.tree)
        ext = sysconfig.get_config_var("EXT_SUFFIX")
        for sub in ("depth-diff-gaussian-rasterization", "simple-knn"):
            sub_dir = os.path.join(self.tree, "submodules", sub)
            if glob.glob(os.path.join(sub_dir, "*", f"*{ext}")) and sub_dir not in sys.path:
                sys.path.insert(0, sub_dir)
        import mmcv
        from arguments import ModelParams, PipelineParams, OptimizationParams, ModelHiddenParams
        from utils.params_utils import merge_hparams
        from utils.loss_utils import l1_loss, ssim
        from gaussian_renderer import render
        from scene import Scene, GaussianModel

        self._mmcv = mmcv
        self._ModelParams = ModelParams
        self._PipelineParams = PipelineParams
        self._OptimizationParams = OptimizationParams
        self._ModelHiddenParams = ModelHiddenParams
        self._merge_hparams = merge_hparams
        self._l1_loss = l1_loss
        self._ssim = ssim
        self._render = render
        self._Scene = Scene
        self._GaussianModel = GaussianModel
        self._modules_loaded = True

    def configure(self, case):
        self.case = dict(case)
        self.stage = case.get("stage", "fine")
        self.start_iter = int(case.get("start_iter", 5001 if self.stage == "fine" else 1))
        self.cur_iter = self.start_iter

    def build(self, seed, golden=False):
        self._ensure_imports()
        scene_name = self.case["scene"]
        scene_dir = os.path.join(self.data_root, scene_name)
        cfg_path = os.path.join(self.tree, "arguments", "dnerf", f"{scene_name}.py")

        parser = ArgumentParser()
        lp = self._ModelParams(parser)
        op = self._OptimizationParams(parser)
        pp = self._PipelineParams(parser)
        hp = self._ModelHiddenParams(parser)
        parser.add_argument("--configs", type=str, default="")
        args = parser.parse_args(["-s", scene_dir, "--configs", cfg_path])
        args = self._merge_hparams(args, self._mmcv.Config.fromfile(args.configs))

        self.dataset = lp.extract(args)
        self.hyper = hp.extract(args)
        self.opt = op.extract(args)
        self.pipe = pp.extract(args)
        self.dataset.model_path = "/tmp/4dgs_adapter_dummy"

        self.gaussians = self._GaussianModel(self.dataset.sh_degree, self.hyper)
        self.scene = self._Scene(self.dataset, self.gaussians, load_coarse=None)
        self.gaussians.training_setup(self.opt)

        if self.case.get("use_ckpt", True):
            ckpt_path = os.path.join(self.ckpt_root, scene_name, "chkpnt_fine_5000.pth")
            (model_params, _first_iter) = torch.load(ckpt_path, weights_only=False)
            self.gaussians.restore(model_params, self.opt)

        bg_color = [1, 1, 1] if self.dataset.white_background else [0, 0, 0]
        self.background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        train_cams = [c for c in self.scene.getTrainCameras()]
        rng = random.Random(int(seed) + 12345)
        idxs = list(range(len(train_cams)))
        rng.shuffle(idxs)
        self.cameras = [train_cams[i] for i in idxs]
        self.holder = _GaussianParamHolder(self.gaussians)

    def objects(self):
        return Objects(
            models={"gaussians": self.holder},
            optimizers={"main": self.gaussians.optimizer},
            sync={"gaussians": "replicated"},
            count_forwards=False,
        )

    def phases(self):
        return [self.stage]

    def set_phase(self, phase, step):
        self.stage = phase
        self.cur_iter = self.start_iter + step

    def batch(self, step, rank):
        return self.cameras[step % len(self.cameras)]

    def step(self, step, viewpoint_cam):
        iteration = self.cur_iter
        self.gaussians.update_learning_rate(iteration)
        if iteration % 1000 == 0:
            self.gaussians.oneupSHdegree()

        render_pkg = self._render(
            viewpoint_cam, self.gaussians, self.pipe, self.background,
            stage=self.stage, cam_type=self.scene.dataset_type,
        )
        image = render_pkg["render"].unsqueeze(0)
        gt_image = viewpoint_cam.original_image.cuda().unsqueeze(0)
        Ll1 = self._l1_loss(image, gt_image[:, :3, :, :])
        loss = Ll1
        tv_loss = torch.zeros((), device="cuda", dtype=Ll1.dtype)
        if self.stage == "fine" and self.hyper.time_smoothness_weight != 0:
            tv_loss = self.gaussians.compute_regulation(
                self.hyper.time_smoothness_weight,
                self.hyper.l1_time_planes,
                self.hyper.plane_tv_weight,
            )
            loss = loss + tv_loss
        if self.opt.lambda_dssim != 0:
            ssim_loss = self._ssim(image, gt_image)
            loss = loss + self.opt.lambda_dssim * (1.0 - ssim_loss)

        loss.backward()
        self.gaussians.optimizer.step()
        self.gaussians.optimizer.zero_grad(set_to_none=True)

        return {"l1": Ll1.detach(), "tv": tv_loss.detach(), "total": loss.detach()}

    def invariants(self):
        return {
            "iteration": int(self.cur_iter),
            "stage_is_fine": int(self.stage == "fine"),
            "num_gaussians": int(self.gaussians._xyz.shape[0]),
            "active_sh_degree": int(self.gaussians.active_sh_degree),
        }
