# Frozen Judge & Measurement Scope

## 1. Frozen Judge Contract & Re-Freeze Disclosure

Optimization was executed with [ResearchBoost-Agent](https://github.com/DAGroup-PKU/ResearchBoost-Agent) (`Antigravity agy` + `Gemini 4 Neon high`, 6-hour sandboxed `/goal` session, 13 rounds) against a frozen judge (`bench/` + `numerics/` + `task/`) hashed in [`judge.sha256`](../judge.sha256) (49/49 files committed verbatim and matching SHA-256).

- **Upstream reference**: [`hustvl/4DGaussians`](https://github.com/hustvl/4DGaussians) @ `843d5ac`
- **Workload**: Official D-NeRF fine-stage training on two scenes — **`bouncingballs`** (`N ≈ 23k–28k`) and **`lego`** (`N ≈ 76k–95k`), `batch_size=1`, `coarse_iterations=3000`, `iterations=20000`, FP32 baseline precision.
- **Hardware & environment**: 1 × NVIDIA A100-SXM4-80GB, CUDA 13.0, PyTorch `2.14.1+cu130`, Python `3.13.16`.
- **Precision tier (`N2`)**: Although PyTorch's `TorchDispatchMode` dtype trace reports `measured_tier: "N1"` (`dtype_changes = []`, `precision_mode_changes = []`), the custom CUDA kernels use TF32 (`mma.sync.aligned.m16n8k8` TF32 in the persistent deformation MLP) and fast-math SFU intrinsics (`__expf` / `__fdividef` in the rasterizer), which are invisible to PyTorch's dtype dispatch trace. Accordingly, this case is classified as **Tier `N2`**.
- **Judge re-freeze disclosure**: The original 13-round optimization ran against `evaluator_sha256 = 39b2208da5aad12a062932fe7a1b344f449009f01aee38df943b3f068e555b18` (`14.9307×` steady-state). On 2026-12-15, after optimization had already finished, `bench/bench.py` was updated solely to record `source_digest`, `correctness`, `task/formulation.json`, `task/traj_ref_*`, and `task/traj_loo.json` so `scripts/verify_case.py` could independently verify all 8 checks. No gate logic or Gate 3 σ criteria were loosened; the updated judge was re-frozen on the same hardware (`evaluator_sha256 = 55075248150458194c5926f5c3e43dee0073616b4772dc142f172fbb5780a8d2`, recorded identically in [`task/formulation.json`](../task/formulation.json) and [`results/final_check/check.json`](../results/final_check/check.json)) and re-executed cleanly on judged commit `fa5fcd8` (`14.7124×` steady-state).
- **Judged tree digest**: `source_digest = fb72ba4f52ff85c0bc1abd2a133b54f6997149a9f2e4ca9419f5e5bb8fc3b93a` (reproduced verbatim from judged commit `fa5fcd8`).

## 2. Final Check (`results/final_check/check.json`)

Executed with `final: true`, `quick: false`, `n1: false`, `skip_timing: false` on judged commit `fa5fcd8` with [`configs/r13.json`](../configs/r13.json):

| Gate | Verdict | Details |
|---|---|---|
| **Gate 0 (Structure & Loader)** | **PASS** | AST check on `prepare_output_and_logger`, `scene_reconstruction`, `setup_seed`, `training`, `training_report`; exact loader SHA-256 match on both `bouncingballs` (`fd4045a3…`) and `lego` (`3106ac38…`) |
| **Gate 1 (Benefit, A-B-A steady-state)** | **PASS** | Cold-cache `ref1 → cand → ref2` across 100 warmup (`5001–5100`) + 600 measured fine steps (`5101–5700`): `bouncingballs` **`15.5395×`** (`14.3616 → 0.9242 s`, `1.5403 ms/step`, `ref_drift = 0.37%`), `lego` **`13.9292×`** (`17.1079 → 1.2282 s`, `2.0470 ms/step`, `ref_drift = 0.11%`), **geomean `14.7124×` steady-state** (`min_benefit = 1.0454×`; full-run `3k+20k` E2E on A100 is **~9.4–11.0×**) |
| **Gate 2 (Short-Step Numerics)** | **PASS (Tier `N2` actual; dtype trace `N1`)** | `bitwise_identical = 303`, `bitwise_trusted = true`, `exact_failures = []`, `errors = []`, `dtype_changes = []`, `precision_mode_changes = []`, `loss_violations = []` (classified **N2** due to custom CUDA TF32 `mma` and `__expf`/`__fdividef`) |
| **Gate 3 (Paired 3σ Trajectory)** | **PASS (`equivalent`)** | Paired 600-step fine trajectories (`5000 → 5600`, evaluated at `5400/5500/5600`) across seeds `[0, 1]` vs 8 frozen reference seeds `[0..7]` at `k = 3.0σ`: all 5 endpoints (`test_psnr`, `test_ssim`, `test_l1`, `train_eval_l1`, `num_gaussians`) within bound on both scenes |
| **LOO Calibration (`task/traj_loo.json`)** | **PASS (`ok: true`)** | Leave-one-out over all 8 reference seeds (`k = 3.0σ`): legitimate variant (`configs/cal_variant.json`, seeds `[0, 1, 2]`) rejected in **`0 of 27`** judgments (`0.06–0.89σ`); perturbed-LR control (`1.25×` LR on reference, seeds `[0, 1, 2]`) passed in **`0 of 27`** judgments (`5.18–8.32σ`) |

### Gate 3 Endpoint Summary

| Scene | Endpoint | Mean Δ (Cand − Ref) | `σ_seed` (8 seeds) | `|Mean Δ| / σ` | `3σ` Bound | Status |
|---|---|---:|---:|---:|---:|:---:|
| `bouncingballs` | `test_psnr` | `+0.0640 dB` | `0.1651 dB` | `0.39σ` | `0.495 dB` | `within` |
| `bouncingballs` | `test_ssim` | `+0.000087` | `0.000225` | `0.38σ` | `0.000675` | `within` |
| `bouncingballs` | `test_l1` | `−0.000011` | `0.000039` | `0.28σ` | `0.000116` | `within` |
| `bouncingballs` | `train_eval_l1` | `−0.000002` | `0.000065` | `0.03σ` | `0.000196` | `within` |
| `bouncingballs` | `num_gaussians` | `+0.83` | `31.28` | `0.03σ` | `93.84` | `within` |
| `lego` | `test_psnr` | `−0.0193 dB` | `0.0420 dB` | `0.46σ` | `0.126 dB` | `within` |
| `lego` | `test_ssim` | `+0.000104` | `0.001132` | `0.09σ` | `0.003395` | `within` |
| `lego` | `test_l1` | `+0.000002` | `0.000170` | `0.01σ` | `0.000509` | `within` |
| `lego` | `train_eval_l1` | `−0.000166` | `0.000211` | `0.79σ` | `0.000634` | `within` |
| `lego` | `num_gaussians` | `+132.17` | `186.43` | `0.71σ` | `559.29` | `within` |

## 3. Kernel-Utilization Plateau Audit

- **D-NeRF (`R13`, [`results/r13_kernel_util_bouncingballs.json`](../results/r13_kernel_util_bouncingballs.json), [`results/r13_kernel_util_lego.json`](../results/r13_kernel_util_lego.json))**: Reduced from **797 → 33 kernels/step** (`1.540 ms` on `bouncingballs`, `2.047 ms` on `lego`), with `mega_adam_step_kernel` reaching `1,691 GB/s` (82.9% A100 HBM peak), `fused_l1_loss` reaching `1,620 GB/s` (79.4% peak), and `fast_render_v5` hitting 92.8–98.8% post-cull Gaussian utilization.
- **HyperNeRF (`HEAD`, outside frozen judge; [`results/hypernerf_gen/kernel_util_final_broom2.txt`](../results/hypernerf_gen/kernel_util_final_broom2.txt), [`results/hypernerf_gen/kernel_util_final_3dprinter.txt`](../results/hypernerf_gen/kernel_util_final_3dprinter.txt))**: Reduced from **770 → 67 kernels/step** (`33.5 kernels/view` at `batch_size=2`), raising GPU busy from `52.0% → 86.8%` on `broom2` and **`92.7%`** on `vrig-3dprinter` (`short` classes `0.2%`, `under-filled` classes `0.4%`).
