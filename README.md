# Faster-4DGaussians

Accelerated training for [`hustvl/4DGaussians`](https://github.com/hustvl/4DGaussians) (`@ 843d5ac`) produced with [ResearchBoost-Agent](https://github.com/DAGroup-PKU/ResearchBoost-Agent) (Antigravity `agy` + Gemini 4 Neon `high`), plus post-judge CUDA kernel generalization from D-NeRF (`C=32 / 2-scale / W=64 / bs=1`) to real-world HyperNeRF (`C=16 / 3-scale / W=128 / bs=2`, outside the frozen judge).

All optimizations live behind default-off `OPT_*` environment switches (`utils/opt_flags.py`); leaving them unset executes the unmodified upstream training path.

## Headline Results (1 × NVIDIA A100-SXM4-80GB)

### 1. Frozen-Judge Acceptance (D-NeRF, Judged Commit `fa5fcd8`, `configs/r13.json`)

| Metric | Result |
|---|---|
| **Frozen-judge steady-state speedup (`steps 5101–5700`)** | **14.71×** (`14.7124×` geomean: `bouncingballs` **15.54×** `23.94 → 1.540 ms/step`, `lego` **13.93×** `28.51 → 2.047 ms/step`) |
| **Full-run end-to-end speedup (A100, `3k+20k` wall time)** | **~9.4–11.0×** — `real-path.sh` + checkpoint resume: `bouncingballs` **10.56×** (`568.83 → 53.89 s`, PSNR `40.795 → 40.819 dB`), `lego` **10.98×** (`674.19 → 61.38 s`, PSNR `25.044 → 25.036 dB`); generalized `HEAD`: **9.37× / 10.25×** |
| **Precision tier** | **Tier `N2`** — PyTorch's dtype dispatch trace reports `measured_tier: N1` (`dtype_changes = []`), but the custom CUDA kernels use TF32 (`mma.sync.aligned.m16n8k8` TF32) in the deformation MLP and fast-math `__expf` / `__fdividef` in the rasterizer, which the dtype trace does not observe |
| **Judge verdict & re-freeze disclosure** | **`PASS` (`final: true`)** across Gates 0–3 (`source_digest = fb72ba4f…b93a`, `judge.sha256` 49/49 match). Original optimization ran against `evaluator_sha256 = 39b2208d…55b18` (`14.93×`); on 2026-12-15 `bench/bench.py` was updated only to record `source_digest`, `correctness`, `task/formulation.json`, `task/traj_ref_*`, and `task/traj_loo.json` for automated verification without loosening Gate 3 sigmas or altering gate logic, re-freezing `evaluator_sha256 = 55075248…a8d2` (`14.71×`) |
| **Kernel launch reduction** | **797 → 33 kernels/step** (24.2× fewer launches; 1 CUDA stream) |
| **Gate 3 (paired 3σ trajectory, 8 frozen seeds)** | `equivalent` on both scenes: `bouncingballs` `0.03–0.39σ` (`test_psnr` `+0.39σ`), `lego` `0.01–0.79σ` (`test_psnr` `−0.46σ`) |
| **LOO calibration (`task/traj_loo.json`)** | **`ok: true`** — legitimate variant rejected in `0 of 27` judgments (`0.06–0.89σ`), perturbed-LR control (`1.25×`) passed in `0 of 27` judgments (`5.18–8.32σ`) |

### 2. Generalized 4-Scene Benchmark (HEAD, D-NeRF + HyperNeRF vrig — HyperNeRF Outside Frozen Judge)

After generalizing the custom CUDA HexPlane kernel to `C=16 / 3-scale` (18 planes), the zero-weight-reload persistent TF32 Tensor-Core MLP to `W=128, in=48` (`grid=(36, 3)`), and adding `batch_size=2` zero-add Direct-Grad & fused batch-2 L1/densification (**note:** HyperNeRF runs are outside the frozen D-NeRF judge; `broom2` reports 3-run mean and per-run spread from [`results/hypernerf_gen/broom2_3run_results.json`](results/hypernerf_gen/broom2_3run_results.json)):

| Scene | Dataset / Config | Steady-State `ms/step` (Ref → Opt) | Steady Speedup | Full Training Wall Time (Ref → Opt) | E2E Speedup | PSNR ↑ (Ref → Opt, Δ) | MS-SSIM ↑ (Ref → Opt) | Default-OFF |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| **`bouncingballs`** | D-NeRF (`3k+20k`, `C=32/2s/W=64/bs=1`) | `24.582 → 1.444` | **17.02×** | `530.88 → 56.64 s` | **9.37×** | `40.633 → 40.805` (**+0.171**) | `0.9955 → 0.9955` | PASS |
| **`lego`** | D-NeRF (`3k+20k`, `C=32/2s/W=64/bs=1`) | `30.364 → 2.248` | **13.51×** | `656.35 → 64.02 s` | **10.25×** | `25.041 → 25.035` (`−0.006`) | `0.9534 → 0.9534` | PASS |
| **`broom2`** *(3-run mean)* | HyperNeRF (`3k+14k`, `C=16/3s/W=128/bs=2`, outside judge) | `57.194 → 5.166` | **11.08×** *(10.62 / 11.33 / 11.29×)* | `975.11 → 107.08 s` | **9.11×** *(9.22 / 9.17 / 8.93×)* | `22.043 → 21.939` (`−0.104`; *−0.094 / −0.026 / −0.191*) | `0.6897 → 0.6873` | PASS |
| **`vrig-3dprinter`** | HyperNeRF (`3k+14k`, `C=16/3s/W=128/bs=2`, outside judge) | `78.481 → 8.615` | **9.11×** | `1285.33 → 165.45 s` | **7.77×** | `22.013 → 22.032` (**+0.019**) | `0.8079 → 0.8084` | PASS |

## Key Optimizations

1. **Zero-Sync Loop & GPU-Resident Pipeline (`R1–R2`)**: GPU-resident camera tensors (`OPT_GPU_CAMERAS`), sync-free training loop eliminating per-step `.item()` / `nonzero` / host stalls (`OPT_NO_SYNC_LOOP`), dead deformation graph pruning (`OPT_CLEAN_DEFORM`), and fused Adam (`OPT_FUSED_ADAM`).
2. **Custom CUDA HexPlane & Multi-Plane Regularization (`R3, R6, R9, R10` + HyperNeRF `C=16/3-scale`)**: Cooperative warp (`C=32`) and half-warp (`C=16`, 16-lane coalesced 64B) CUDA kernels for multi-scale 4D HexPlane interpolation, SMEM time-slice accumulation, 32×32 SMEM-tiled prep/finish transposes, and vectorized `float4` TV/time-smoothness/L1 regularization (`OPT_FUSED_HEXPLANE_V3`, `OPT_HEXPLANE_BWD_V4`, `OPT_FUSED_REGULATION`).
3. **Zero-Weight-Reload Persistent TF32 Tensor-Core Deformation MLP (`R4, R12` + HyperNeRF `W=128`)**: Single persistent `mma.sync.aligned.m16n8k8` TF32 Tensor-Core forward & backward kernels fusing L0 + 3 deformation heads (pos/scale/rot) + activations (`exp`/`normalize`/`sigmoid`) with zero-bank-conflict SMEM swizzle and zero spills; generalized to `W=128, in=48` via `grid=(36, 3)` head-parallel dispatch (`OPT_FUSED_MLP_TC`, `OPT_MLP_TF32`).
4. **5-Generation Custom Fast Gaussian Rasterizer (`R5, R7, R8, R10, R11, R13`)**: Packed 48B `RenderGaussian`, tight 1/16px AABB + exact analytic ellipse-rect culling (92.8–98.8% post-cull hit rate), exact 39-bit 5-pass CUB radix sort (`depth27`), 128-thread half-tile L1 sharing, zero-SMEM warp-independent backward, coalesced SH/Cov2D backward, and SFU `__expf`/`__fdividef` (`OPT_FAST_RASTER_V5`, `OPT_RASTER_FAST_EXP`).
5. **Direct-Grad C++ Autograd, Single-Launch MegaAdam & Batch-2 Tail Fusion (`R4, R6, R9, R10` + HyperNeRF `bs=2`)**: Pure C++ `torch::autograd::Function` writing gradients directly into `.grad()` buffers (with in-place view-2 accumulation for `batch_size=2`, eliminating 17 `add_` kernels/step), single-launch vectorized `MegaAdam` saturating 82.9% of A100 HBM bandwidth, and fused batch-2 L1 loss & densification stats (`OPT_CPP_AUTOGRAD`, `OPT_DIRECT_GRAD`, `OPT_MEGA_ADAM`, `OPT_FUSED_TAIL`).

## Quick Start & Reproduction

### 1. Build Upstream Submodules and Custom CUDA Extensions

Clone upstream `hustvl/4DGaussians` submodules (`simple-knn`, `depth-diff-gaussian-rasterization`), then build **both** custom CUDA extensions inside `scene/`:

```bash
# Build custom HexPlane + Tensor-Core MLP + MegaAdam + L1/Densify extension
cd scene/fused_hexplane_ext
python3 setup.py build_ext --inplace
cp -f _fused_hexplane*.so ../

# Build custom Fast Rasterizer v5 extension
cd ../fast_rasterizer_ext
python3 setup.py build_ext --inplace
cp -f _fast_rasterizer*.so ../
cd ../..
```

### 2. Run Training (Baseline vs Optimized)

```bash
# Baseline (all OPT_* switches default OFF)
python3 train.py -s <path/to/dnerf/bouncingballs> --configs arguments/dnerf/bouncingballs.py --model_path output/ref_bb

# Optimized (enable all 23 switches from configs/r13.json)
eval "$(python3 -c 'import json; [print(f"export {k}={v}") for k,v in json.load(open("configs/r13.json"))["environment"].items()]')"
python3 train.py -s <path/to/dnerf/bouncingballs> --configs arguments/dnerf/bouncingballs.py --model_path output/opt_bb
```

### 3. Run the Frozen Judge

```bash
python3 bench/bench.py check --tree . --config configs/r13.json --out runs/repro_check
```

## Documentation & Records

- [`docs/measurement.md`](docs/measurement.md) — Frozen judge protocol, judge re-freeze disclosure, A-B-A timing, 4-gate audit, LOO calibration, and kernel-utilization plateau analysis
- [`docs/validation.md`](docs/validation.md) — Full D-NeRF (`3k+20k` + checkpoint resume) & HyperNeRF (`3k+14k`, `broom2` 3-run mean/spread + `vrig-3dprinter`, outside judge) end-to-end validation
- [`rba-trace/`](rba-trace/) — Sanitized optimization trace bundle (`WORK_LOG.md`, `SUPERVISOR.md`, `clawo_workflow.json` telemetry, `TRACE.md`, `trace.json`)
- [`WORK_LOG.md`](WORK_LOG.md) — Complete 13-round ResearchBoost-Agent optimization log and rejected/neutral directions
- [`results/final_check/check.json`](results/final_check/check.json) — Official harness `check --final` PASS record (`14.7124×` steady-state, dtype trace `N1` / actual **Tier `N2`**)
- [`results/hypernerf_gen/broom2_3run_results.json`](results/hypernerf_gen/broom2_3run_results.json) — Complete 3-run HyperNeRF `broom2` raw trials, mean, and sample standard deviation
- [`task/traj_loo.json`](task/traj_loo.json) — Leave-one-out trajectory calibration (`0/27` variant rejections, `0/27` control passes)
- [`UPSTREAM_README.md`](UPSTREAM_README.md) — Original `hustvl/4DGaussians` README (`LICENSE.md` preserved unchanged)
