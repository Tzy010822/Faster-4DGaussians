# 4DGaussians Optimization Work Log

> Maintain one `## Round N` section per round (profile finding, change, `time` result, `check` result), including failed/neutral rounds, plus an always-current Summary section at the bottom.

---

## Round 0 — Baseline Profile (`runs/r0_baseline/prof`)

### Profile Finding
- **Frozen baseline timing** (`task/baseline_timing.json`):
  - `bouncingballs` (N ≈ 22,834): **23.83 ms/step** (14.2989 s / 600 steps, spread 1.04%)
  - `lego` (N ≈ 72,983): **29.06 ms/step** (17.4387 s / 600 steps, spread 2.25%)
- **Kernel utilization (`kernel_util.txt`, 20 steady-state steps)**:
  - `bouncingballs`: 909.9 ms window, **15,940 kernels (797/step)**, GPU busy **217.6 ms (23.9%)**, gaps 692.3 ms (median gap 31.4 us). `short` = 31.6 ms (14.5%, 10,720 launches), `under-filled` = 38.1 ms (17.5%, 4,160 launches), `tail` = 10.8 ms (5.0%).
  - `lego`: 928.7 ms window, **15,940 kernels (797/step)**, GPU busy **325.1 ms (35.0%)**, gaps 603.6 ms (median gap 24.8 us). `short` = 34.9 ms (10.8%, 10,600 launches), `under-filled` = 39.4 ms (12.1%, 3,900 launches), `tail` = 6.1 ms (1.9%).
- **Major Bottleneck Classes Identified**:
  1. **Host syncs & pageable H2D** (29.1 `cudaStreamSynchronize`/step, 47.1 `cudaMemcpyAsync`/step, 27.8 ms / 20 steps = 1.39 ms/step GPU + ~12 ms/step gaps):
     - `Camera` tensors (`original_image` 7.68 MB, matrices) kept on CPU and `.cuda()` copied every step (5 HtoD/step) + `pts[..., coo_comb]` tuple indexing copying index tensors HtoD (12 HtoD/step).
     - Boolean mask indexing in `max_radii2D[visibility_filter]` and `add_densification_stats` triggering 8 `aten::nonzero` syncs/step.
     - Per-step `isnan(loss)`, `loss.item()`, `Ll1.item()`, `iter_start.elapsed_time(iter_end)`, `psnr()`, `tb_writer.add_scalar`, `network_gui.try_connect()`.
  2. **Dead computation & autograd bloat** (`poc_fre` sin/cos/cat on `point`, `scales`, `rotations` discarded by `[:, :3]`/`[:, :4]` slices; 1,040 `SliceBackward0`, 2,180 `mul`, 1,980 `fill_`; `screenspace_points = zeros_like + 0`; dummy `mask = ones_like` & `zeros_like` overwrites).
  3. **HexPlane `grid_sampler_2d_backward` & `IndexBackward0`** (`lego`: **97.1 ms / 20 = 4.86 ms/step** = 29.9% GPU time + 23.8 ms `IndexBackward0` + 7.5 ms fwd + 11.4 ms `MulBackward0`; `bouncingballs`: **29.8 ms / 20 = 1.49 ms/step** + 11.5 ms `IndexBackward0`). Severe global `atomicAdd` contention because all N Gaussians share one scalar timestamp `t` per frame, hammering 2 rows of each `[1, 32, T, W]` spatiotemporal plane.
  4. **Optimizer (`Adam` foreach)**: 56 `multi_tensor_apply_kernel` calls/step (`SM cov = 0.11–0.14`, `under-filled`, 26.2–26.5 ms GPU + 79.2 ms CPU over 20 steps).
  5. **Deformation MLP GEMMs**: FP32 SIMT `ampere_sgemm` (`lego`: 25.7 ms fwd + 11.8 ms bwd = 1.88 ms/step; `bouncingballs`: 0.72 ms/step), 3 parallel heads computing redundant `ReLU(hidden)` and separate `Linear(64, 64)`.
  6. **Rasterizer (`renderCUDA` fwd/bwd)**: `bouncingballs`: 3.13 ms/step bwd (28.8% GPU) + 0.70 ms fwd + 0.21 ms `duplicateWithKeys` + 0.15 ms `radix_sort`; `lego`: 2.01 ms/step bwd + 0.81 ms fwd.

---

## Round 1 — GPU-Resident Cameras & Sync-Free Training Loop (`OPT_GPU_CAMERAS`, `OPT_NO_SYNC_LOOP`)

### Profile Finding
Baseline had 29.1 `cudaStreamSynchronize`/step, 17 pageable HtoD `aten::copy_` syncs/step (1.39 ms/step GPU copy + blocking), 8 `aten::nonzero` syncs/step, 4.1 `.item()`/`isnan` syncs/step, and 603–692 ms of inter-kernel gaps out of 910–929 ms.

### What Changed (commit `065b903`, config `configs/r1.json`)
- Added `utils/opt_flags.py` for clean opt-in switches (all default OFF).
- `OPT_GPU_CAMERAS=1`:
  - `scene/cameras.py`: Move `original_image`, `world_view_transform`, `projection_matrix`, `full_proj_transform`, `camera_center` to `data_device` (CUDA) after exact CPU init; cache `tanfovx`/`tanfovy`.
  - `train.py`: Use shallow list copy `list(viewpoint_stack)` instead of `copy.deepcopy(viewpoint_stack)` for immutable `Camera` references.
  - `gaussian_renderer/__init__.py`: Avoid redundant `.cuda()` and replace `torch.tensor(time).to(device).repeat(N, 1)` with GPU-direct `torch.full((N, 1), float(time), ...)`.
- `OPT_NO_SYNC_LOOP=1`:
  - `train.py` & `scene/gaussian_model.py`: Replace boolean mask indexing in `max_radii2D` and `add_densification_stats` with sync-free `torch.where` (mathematically exact).
  - `train.py`: Fast path for `batch_size == 1` (skip `cat`/`max`/`any` and `zeros_like + grad` copy); gate `psnr()`, `isnan()`, `.item()`, `iter_start/end` events, `tb_writer` scalar logging, and `network_gui.try_connect()` to every 100 steps (plus `testing_iterations` and `final_iter`).

### `time` Result (`runs/r1_sync_gpu_cam/time/time.json`)
- Geometric mean speedup: **1.2667×**
- `bouncingballs`: 23.83 → **18.99 ms/step** (**1.2547×**, VRAM 1486 MB)
- `lego`: 29.06 → **22.73 ms/step** (**1.2788×**, VRAM 1074 MB)

### `check` Result (`runs/r1_sync_gpu_cam/check/check.json`)
- **PASS** (`gate3_equivalent_N1`, measured tier **N1**, speedup **1.2647×**):
  - Gate 0: PASS (loader digest exact match)
  - Gate 1: PASS (`bouncingballs` 18.86 ms/step = 1.2639×, `lego` 22.97 ms/step = 1.2655×, geomean **1.2647×**)
  - Gate 2: 0 exact failures, 0 errors, 0 loss violations (364 bitwise identical tensors; 3 non-bitwise from atomic rasterizer backward)
  - Gate 3: PASS equivalent on both scenes (`bouncingballs` test_psnr -0.64σ; `lego` test_psnr -0.52σ)
- Updated `FINAL.json` → `{"tree": "4DGaussians", "config": "configs/r1.json"}`.

---

## Round 2 — Dead Computation Elimination & FusedAdam (`OPT_CLEAN_DEFORM`, `OPT_FUSED_ADAM`)

### Profile Finding
Round 1 profile showed:
- `SliceBackward0`: 87.3–91.9 ms CPU / 20 steps (1,040 calls = 52/step) + `aten::mul`/`MulBackward0` (80–81 ms CPU) + `aten::fill_` (31.6–34.6 ms CPU, 2,000 calls) from dead `poc_fre` positional encodings (sliced away immediately by `[:, :3]`/`[:, :4]`), dummy `mask = torch.ones_like`, dead `zeros_like` overwrites, redundant `ReLU(hidden)` across 3 deform heads, and `screenspace_points = zeros_like + 0`.
- `Optimizer.step#Adam.step`: 75.6–82.0 ms CPU + 26.2–26.6 ms GPU across 56 `multi_tensor_apply` launches/step (`SM cov = 0.11–0.14`, `under-filled`). Note: `Adam.load_state_dict` overwrites `fused=True` from checkpoint `param_groups`, so `restore()` must re-enable `fused=True` and move `state['step']` to CUDA.

### What Changed (commit `ac43aff`, config `configs/r2.json`)
- `OPT_CLEAN_DEFORM=1`:
  - `scene/deformation.py`: Skip dead `poc_fre` calls on `point`/`scales`/`rotations` when `not apply_rotation`; skip single-element `torch.cat([grid_feature], -1)`; omit dummy `mask = ones_like` when `not static_mlp and not empty_voxel`; remove dead `zeros_like` overwrites; avoid redundant `[:, :3]`/`[:, :4]`/`[:, :1]` slices; share `F.relu(hidden)` across deform heads.
  - `gaussian_renderer/__init__.py`: Create `screenspace_points` directly as leaf `torch.zeros_like(..., requires_grad=True)` without `+ 0` (eliminates `AddBackward0` and copy).
- `OPT_FUSED_ADAM=1`:
  - `scene/gaussian_model.py`: Use `torch.optim.Adam(..., fused=True)` in `training_setup()`, and after `load_state_dict()` in `restore()` re-set `g["fused"] = True`, `g["foreach"] = None` and move `step` tensors to CUDA so the fused kernel actually runs.

### `time` Result (`runs/r2_clean_deform_fused_adam/time/time.json`)
- Geometric mean speedup: **1.3808×**
- `bouncingballs`: 23.83 → **17.05 ms/step** (**1.3977×**, VRAM 1469 MB)
- `lego`: 29.06 → **21.31 ms/step** (**1.3642×**, VRAM 1005 MB)

### `check` Result (`runs/r2_clean_deform_fused_adam/check/check.json`)
- **PASS** (`gate3_equivalent_N1`, measured tier **N1**, speedup **1.3956×**):
  - Gate 0: PASS (loader digest exact match)
  - Gate 1: PASS (`bouncingballs` 16.68 ms/step = 1.4286×, `lego` 21.32 ms/step = 1.3634×, geomean **1.3956×**)
  - Gate 2: 0 exact failures, 0 errors, 0 loss violations
  - Gate 3: PASS equivalent on both scenes (`bouncingballs` test_psnr -0.26σ; `lego` test_psnr -1.14σ)
- Updated `FINAL.json` → `{"tree": "4DGaussians", "config": "configs/r2.json"}`.

---

## Round 3 — Fused CUDA HexPlane & Multi-Plane Regularization (`OPT_FUSED_HEXPLANE`, `OPT_FUSED_REGULATION`)

### Profile Finding
Round 2 profile showed:
- **HexPlane** dominated `lego` GPU time: `grid_sampler_2d_backward` = **99.03 ms (33.5% GPU)** + `IndexBackward0` (`pts[..., coo_comb]`) = **23.81 ms GPU + 70.2 ms CPU** + `grid_sampler_2d` fwd = **7.43 ms** + `MulBackward0`/`mul` = **24.9 ms GPU + 66.2 ms CPU** (~155 ms GPU / 20 steps = 7.75 ms/step). Root cause: all N Gaussians share one scalar timestamp `t`, causing massive global `atomicAdd` contention on 2 time rows of `[1, 32, T, R]` spatiotemporal planes, plus 12 advanced-index radix-sort scatters per step.
- **Regularization (`compute_regulation`)** accounted for **~360 tiny kernel launches/step**: 960 `SliceBackward0` calls (**83.6 ms CPU**), 1,800 `FillFunctor` calls, 1,500 `add_`, 380 `mean` (`under-filled`), 620 `neg`, 240 `pow`, 280 `abs`/`sign` — ~6.7 ms/step total.

### What Changed (commit `701c46e`, config `configs/r3.json`)
- Added AOT-compiled CUDA extension `scene/fused_hexplane_ext/fused_hexplane.cu` → `scene/_fused_hexplane*.so` (strict IEEE FP32, no `--use_fast_math`).
- `OPT_FUSED_HEXPLANE=1` (`scene/hexplane.py`, `gaussian_renderer/__init__.py`, `scene/deformation.py`):
  - Exploits uniform scalar timestamp `t` per view: pre-slices `[1, 32, T, R]` time planes into coalesced `[R, 32]` 1D tables and transposes `[1, 32, R, R]` spatial planes into coalesced `[R, R, 32]` (L2-resident).
  - Single warp-per-point forward kernel computes normalization, all 6 plane interpolations, and product across C=32 channels per scale without saving intermediate feature maps.
  - Persistent 108-CTA backward kernel accumulates all 3 time-plane gradients in bank-conflict-free shared memory `[R, 32]` (eliminating >1,000× global atomic contention), accumulates spatial gradients into coalesced L2-resident `[R, R, 32]` buffers, and warp-reduces `grad_pts` directly (zero `IndexBackward0`).
  - Microbench (N=72,983): **9.218 ms → 0.654 ms (14.1× faster)**; max fwd err 1.33e-6, max rel grad err ≤ 9e-6.
- `OPT_FUSED_REGULATION=1` (`scene/gaussian_model.py`):
  - Single-launch multi-plane forward kernel (`fused_reg_fwd_kernel`) and single-launch analytical 5-point-stencil backward kernel (`fused_reg_bwd_kernel`) over all 12 HexPlane tensors (streaming down `H` in registers, 100% coalesced along `W`).
  - Microbench: **6.743 ms → 0.074 ms (91.5× faster)**; fwd err 0.00e+00, max grad err 8.88e-16.

### `time` Result (`runs/r3_fused_hexplane_reg/time/time.json`)
- Geometric mean speedup: **3.6161×**
- `bouncingballs`: 23.83 → **6.87 ms/step** (**3.4709×**, VRAM 1415 MB)
- `lego`: 29.06 → **7.71 ms/step** (**3.7674×**, VRAM 808 MB)

### `check` Result (`runs/r3_fused_hexplane_reg/check/check.json`)
- **PASS** (`gate3_equivalent_N1`, measured tier **N1**, speedup **3.6087×**):
  - Gate 0: PASS (loader digest exact match)
  - Gate 1: PASS (`bouncingballs` 6.91 ms/step = 3.4495×, `lego` 7.70 ms/step = 3.7752×, geomean **3.6087×**)
  - Gate 2: 0 exact failures, 0 errors, 0 loss violations
  - Gate 3: PASS equivalent on both scenes (`bouncingballs` test_psnr +0.28σ; `lego` test_psnr -1.63σ)
- Updated `FINAL.json` → `{"tree": "4DGaussians", "config": "configs/r3.json"}`.

---

## Round 4 — Single-Launch MegaAdam & Fused Deformation MLP (`OPT_MEGA_ADAM`, `OPT_DEFORM_MLP`, `OPT_MLP_TF32`)

### Profile Finding
Round 3 profile showed GPU busy jumped to 61.9% (`bouncingballs`) / 73.8% (`lego`), total launches fell 4.1× (15,940 → 3,900), and the remaining non-rasterizer hotspots were:
- **Deformation MLP** (`lego`: **2.35 ms/step = 31% of step**; `bouncingballs`: 0.85 ms/step): 7 FP32 SIMT `ampere_sgemm` layers (`19.5 TFLOP/s`), 3 tiny output heads (`64→3/3/4`) falling back to SIMT with padded tiles, plus `ReluBackward0`, `CatArrayBatchedCopy`, `splitKreduce_kernel` (`under-filled`, `SM cov 0.05`), and 5 `reduce_kernel` bias sums (243 us).
- **Optimizer (`FusedAdam`)**: **0.66 ms/step (8–10% GPU)** across 16 kernel launches/step (8 param groups × 2), with PyTorch's `kChunkSize=65536` launching only **2–4 blocks per param group** (`SM cov = 0.11–0.14`, `under-filled`).

### What Changed (commit `36c0bc3`, configs `configs/r4_n1.json`, `configs/r4_tf32.json`)
- Added 5 CUDA kernels to `scene/fused_hexplane_ext/fused_hexplane.cu` → `scene/_fused_hexplane*.so`:
  - `OPT_MEGA_ADAM=1` (`scene/gaussian_model.py`, `MegaAdam` subclass of `torch.optim.Adam`): Single-launch vectorized `float4` multi-group Adam kernel (`ADAM_CHUNK_ELEMS=2048` → full 108-SM saturation across all 8 param groups in **1 launch** instead of 16), keeping `step` on CPU (zero sync, exact upstream checkpoint format). Microbench: **0.856 ms → 0.096 ms (8.9× faster)**, 5-step max err `7.45e-8`.
  - `OPT_DEFORM_MLP=1` (`scene/deformation.py`):
    - Packs `feature_out` bias + ReLU into `fused_bias_relu_fwd` / `fused_relu_bwd_db` (eliminates `ReluBackward0` + `b0` bias reduction).
    - Packs the 3 parallel `Linear(64, 64)` first head layers into one `[N, 64] @ [64, 192]` GEMM.
    - Fuses `ReLU(h1_pre) → pos2(64→3), sca2(64→3), rot2(64→4) + residual add` into 1 warp-per-point forward kernel (`fused_deform_heads_fwd_kernel`) and 1 persistent 108-CTA register-accumulated backward kernel (`fused_deform_heads_bwd_kernel` computing `d_h1_pre`, `dW2`, `db2`, and `db1` in one pass with zero inner-loop atomics). Microbench FP32: **2.609 ms → 1.343 ms**, fwd max err `4.77e-7`, all 18 grads max rel err `5.69e-7`.
  - `OPT_MLP_TF32=1`: Enables local TF32 Tensor Cores (`allow_tf32=True`, immediately restored) strictly for the two `[N,64]@[64,64]` and `[N,64]@[64,192]` GEMM pairs inside `Deformation`. (Local BF16 autocast was screened and rejected: 4.91 ms vs 1.76 ms due to cast overhead.)

### `time` Result (`runs/r4_mlp_mega_adam/time_n1`, `time_tf32`)
- **`configs/r4_n1.json` (pure FP32 N1)**: geomean **4.4798×** (`bouncingballs` 5.80 ms/step = 4.1073×; `lego` 5.95 ms/step = 4.8860×).
- **`configs/r4_tf32.json` (+ local MLP TF32)**: geomean **4.7693×** (`bouncingballs` 5.63 ms/step = 4.2297×; `lego` 5.40 ms/step = 5.3778×).

### `check` Result (`runs/r4_mlp_mega_adam/check_tf32/check.json`)
- **PASS** (`gate3_equivalent_N1`, measured tier **N1** (local TF32 = contract N2), speedup **4.8029×**):
  - Gate 0: PASS (loader digest exact match)
  - Gate 1: PASS (`bouncingballs` 5.61 ms/step = 4.2474×, `lego` 5.35 ms/step = 5.4311×, geomean **4.8029×**)
  - Gate 2: 0 exact failures, 0 errors, 0 loss violations
  - Gate 3: PASS equivalent on both scenes (`bouncingballs` test_psnr -0.23σ [-0.05 dB]; `lego` test_psnr -0.09σ [-0.004 dB], test_ssim +0.35σ)
- Updated `FINAL.json` → `{"tree": "4DGaussians", "config": "configs/r4_tf32.json"}`.

---

## Round 5 — Custom Fast Gaussian Rasterizer (`OPT_FAST_RASTER`)

### Profile Finding
Round 4 profile showed `under-filled` dropped to 1.3% (bb) / 0.8% (lego), and the Gaussian rasterizer now dominated **81.7% of GPU time on `bouncingballs`** (4.93 ms/step: `renderCUDA` bwd 3.65 ms, fwd 0.79 ms, `duplicateWithKeys` + `radix_sort` + `preprocessCUDA` 0.49 ms) and **66.6% of GPU time on `lego`** (3.64 ms/step: bwd 2.18 ms, fwd 0.92 ms, sort/dup/prep 0.54 ms). Root causes: 256-way per-pixel global `atomicAdd` contention in `renderCUDA` backward, isotropic square AABB tile duplication emitting empty tiles, occluded back-layer Gaussians loaded in backward, and unshared global `features` loads in forward.

### What Changed (commit `8de4da2`, config `configs/r5.json`)
- Built custom AOT CUDA extension `scene/fast_rasterizer_ext/fast_rasterizer.cu` → `scene/_fast_rasterizer*.so` wired into `gaussian_renderer/__init__.py` behind `OPT_FAST_RASTER=1` (with `ctx.set_materialize_grads(False)` so unused `grad_depth` skips depth-grad computation via `template <bool HAS_DEPTH_GRAD>`):
  1. **Exact conservative tight opacity-aware AABB + exact tile-ellipse quadratic intersection culling** in `fast_preprocess_fwd_kernel` and `fast_duplicate_with_keys_kernel` (preserves exact reference `radii` for `max_radii2D` & `visibility_filter`, cuts `duplicateWithKeys` 6.2× and `radix_sort` 1.6×).
  2. **Warp-level `__ballot_sync` skip + `__shfl_down_sync` butterfly reduction** in `fast_render_bwd_kernel` before single-lane `atomicAdd` (cuts global atomics 32×–100×).
  3. **Block-max & warp-max `last_contributor` early start** in `fast_render_bwd_kernel` (skips all occluded back-layer Gaussians completely).
  4. **Shared-memory `collected_rgb_d` + `__syncthreads_count` hardware early exit** in `fast_render_fwd_kernel`.
- Verified against reference `diff_gaussian_rasterization` on both scenes: `color mean_abs = 4.3e-8 / 7.4e-8`, all 6 gradients cosine similarity `0.999998–1.000000`. Microbench fwd+bwd: `bouncingballs` 4.80 → **1.12 ms (4.29×)**; `lego` 3.62 → **2.09 ms (1.74×)**.

### `time` Result (`runs/r5_fast_raster/time/time.json`)
- Geometric mean speedup: **6.1278×**
- `bouncingballs`: 23.83 → **4.38 ms/step** (**5.4453×**, VRAM 1376 MB)
- `lego`: 29.06 → **4.21 ms/step** (**6.8958×**, VRAM 798 MB)

### `check` Result (`runs/r5_fast_raster/check/check.json`)
- **PASS** (`gate3_equivalent_N1`, speedup **6.0562×**):
  - Gate 0: PASS (loader digest exact match)
  - Gate 1: PASS (`bouncingballs` 4.32 ms/step = 5.5227×, `lego` 4.38 ms/step = 6.6413×, geomean **6.0562×**)
  - Gate 2: 0 exact failures, 0 errors, 0 loss violations
  - Gate 3: PASS equivalent on both scenes (`bouncingballs` test_psnr +0.12σ [+0.026 dB]; `lego` test_psnr -1.31σ [-0.054 dB])
- Updated `FINAL.json` → `{"tree": "4DGaussians", "config": "configs/r5.json"}`.

---

## Round 6 — Fused Tail Ops, Zero-Launch Memset, Fast C++ MegaAdam, HexPlane v2 & Zero-Copy Split SH (`OPT_FUSED_TAIL`, `OPT_ZERO_COPY_SH`)

### Profile Finding
Round 5 profile (`runs/r5_fast_raster/prof/{bouncingballs,lego}/kernel_util.txt` + single-step trace analysis) revealed massive remaining launch & host-gap overhead (150 kernels/step; only 28.4% GPU busy on `bouncingballs` / 45.7% on `lego`, 93–121.5 ms gaps / 20 steps):
- **41 `FillFunctor` (`torch::zeros`/`zeros_like`/`full`) launches/step** (~1.1 ms/step trace gaps across HexPlane bwd 18×, deform heads bwd 7×, rasterizer fwd/bwd 11×, `screenspace_points`, `time`, `reg_fwd`).
- **`MegaAdam.step()` Python loop**: **832 us CPU/step** in profiler from iterating 26 params, `.item()`, and 26 CPU `aten::add_` step increments.
- **21 activation kernels/step** (Chain #2, 1.5–1.8 ms GPU/20 steps): `exp(scales)`, `F.normalize(rotations)`, `sigmoid(opacity)` (5 fwd + 16 bwd kernels + 18 autograd nodes).
- **`get_features` SH concatenation**: `CatArrayBatchedCopy` (14 MB copy fwd) + `CatBackward0` (2× `direct_copy_kernel`, 14 MB copy bwd + ~500 us trace gaps).
- **HexPlane pre/post fragmentation**: 16 short transpose/slice/scatter kernels/step + 2 separate fwd scale launches + `hexplane_bwd_scale_kernel` at 108×256 (8 warps/SM = 12.5% occupancy; 0.50 ms/step = 12.7% GPU on `lego`).
- **`l1_loss`** (6 kernels/step + 23 MB intermediate allocs), **`max_radii2D` + `add_densification_stats`** (8 kernels/step + ~500 us trace gaps), **`fused_reg_fwd/bwd`** (`144 blocks` = 1.33 waves `tail`).

### What Changed (commit `80dd2fd`, config `configs/r6.json`)
- `OPT_FUSED_TAIL=1` (`scene/fused_hexplane_ext/fused_hexplane.cu`, `scene/hexplane.py`, `scene/deformation.py`, `scene/gaussian_model.py`, `gaussian_renderer/__init__.py`, `utils/loss_utils.py`, `train.py`):
  - **Fast C++ `mega_adam_step_fast`**: caches validated param/state lists in `MegaAdam` (O(1) pointer-identity invalidation on densification/pruning/restore/coarse→fine), fetches `p.grad()` and increments CPU `step` tensors directly in C++.
  - **Unified `_FusedDeformMlpActW64Fn`** + `pack_w1_b1` (`cudaMemcpyAsync` DtoD) + `fused_deform_heads_act_fwd/bwd` (fuses `exp`, `F.normalize`, `sigmoid` fwd & bwd directly into deform heads, packs 7 small grad outputs into one 16-byte-aligned 844-float buffer zeroed with one `cudaMemsetAsync`; standalone `_FusedGaussianActFn` for `coarse`/fallback).
  - **HexPlane v2**: packs all 12 transformed planes into one flat `saved_buf`, fuses all 6 spatial transposes + 2 time slices into 1 `prepare_hexplane_all_scales_kernel`, fuses both scales into 1 `hexplane_fwd_2scales_kernel`, boosts `hexplane_bwd_scale_v2_kernel` to 512 threads/CTA (16 warps/SM, `__launch_bounds__(512, 1)`), fuses all 6 bwd spatial transposes + 2 time scatters into 1 `finish_hexplane_bwd_all_scales_kernel`, and replaces all 18 `torch::zeros` with `cudaMemsetAsync`.
  - **Persistent 108-SM Regulation v2**: grid-stride `108×256` (eliminates `tail` flag) + `cudaMemsetAsync`.
  - **Fused L1 Loss** (`fused_l1_loss_fwd/bwd`: `float4` vectorized + double accumulation; 6 kernels → 2, zero 23 MB intermediates).
  - **Fused Densification Stats** (`fused_densification_stats`: 8 kernels → 1).
  - Eliminated `screenspace_points` and `time` `FillFunctor` kernels when unused.
- `OPT_ZERO_COPY_SH=1` (`scene/fast_rasterizer_ext/fast_rasterizer.cu`, `gaussian_renderer/__init__.py`):
  - `_FastRasterizeSplitSH` (`forward_split_sh`/`backward_split_sh`) reads/writes `pc._features_dc` `[P,1,3]` and `pc._features_rest` `[P,15,3]` directly, eliminating `pc.get_features` `torch.cat` fwd and `CatBackward0` copies bwd.
  - Replaced all 11 `torch::zeros` in `_fast_rasterizer` with `torch::empty` + `cudaMemsetAsync` (single packed internal scratch buffer for `dL_dconic`/`dL_dcolors`/`dL_dcov3D`).

### `time` Result (`runs/r6_fused_tail/time/time.json`)
- Geometric mean speedup: **8.4812×**
- `bouncingballs`: 23.83 → **2.8452 ms/step** (**8.3761×**, VRAM 1374 MB)
- `lego`: 29.06 → **3.3845 ms/step** (**8.5875×**, VRAM 843 MB)

### `check` Result (`runs/r6_fused_tail/check/check.json`)
- **PASS** (`gate3_equivalent_N1`, measured tier **N1**, speedup **8.4771×**):
  - Gate 0: PASS (loader digest exact match)
  - Gate 1: PASS (`bouncingballs` 2.8175 ms/step = **8.4584×**, `lego` 3.4210 ms/step = **8.4959×**, geomean **8.4771×**)
  - Gate 2: 0 exact failures, 0 errors, 0 loss violations
  - Gate 3: PASS equivalent on both scenes (`bouncingballs` test_psnr +0.43σ; `lego` test_psnr -1.32σ)
- Updated `FINAL.json` → `{"tree": "4DGaussians", "config": "configs/r6.json"}`.

---

## Round 7 — Fast Rasterizer v2, Contiguous Cameras & Zero-Spill Deform Heads Bwd (`OPT_FAST_RASTER_V2`)

### Profile Finding
Round 6 profile (`runs/r6_fused_tail/prof/{bouncingballs,lego}/kernel_util.txt` + tile workload diagnostic) showed 59 kernels/step (71.5% GPU busy on `lego`), with 5 concrete remaining bottlenecks:
- **`fast_render_bwd_kernel` (36.1% bb / 31.9% lego = 782–1067 us/step) & `fast_render_fwd_kernel` (12.3% bb / 13.1% lego = 260–447 us/step)**:
  - Executed `expf(power)` on all 256 pixels of every tile even when `power << -log(255 * opa)` (guaranteed rejected by `alpha < 1/255`).
  - Severe tile-workload skew on `lego` (only 822/2500 tiles active, median 282, max 2,138; bwd max 1,644) causing tail-wave straggling on 108 SMs under raster-order dispatch.
  - `16×2` warp layout increased multi-warp atomic contention and `__ballot_sync` active warp count for small circular Gaussians; single-contributor warps still ran 45 `__shfl_down_sync` ops.
- **`fused_deform_heads_act_bwd_kernel` (8.2% lego = 286 us/step)**: regressed 2× from R5's 139 us due to register spilling (holding 20 weight floats in registers + 108×256 low occupancy).
- **`fast_preprocess_bwd_kernel` (3.9% lego = 136 us/step) + `fast_compute_cov2d_bwd_kernel` (10 us)**: 32× uncoalesced stride-180B SH scatter/gather + processed 21–24% occluded zero-grad Gaussians (`dL_dcolor == 0`) + global round-trip of `dL_dcov3D`.
- **`fast_duplicate_with_keys_kernel` (73 us bb / 57 us lego)**: recomputed `logf` and `tile_intersects_ellipse` already computed in `fast_preprocess_fwd`.
- **`direct_copy_kernel` (3 calls/step, `short under-filled`)**: `Camera.original_image` (`(1, 2400, 3)` HWC) and `world_view_transform`/`full_proj_transform` (`(1, 4)`) were non-contiguous, forcing per-step copies.

### What Changed (commit `3913c4c`, config `configs/r7_exact.json`)
- `scene/cameras.py` (under `OPT_FUSED_TAIL` + `OPT_GPU_CAMERAS`): make `original_image`, `world_view_transform`, `projection_matrix`, `full_proj_transform`, `camera_center` `.contiguous()` once at init.
- `scene/fused_hexplane_ext/fused_hexplane.cu`: optimized `fused_deform_heads_act_bwd_kernel` (`__launch_bounds__(256, 2)`, `216×256` grid, shared-memory weight broadcast freeing 20 registers, `__ldg` + `float4` rot loads/stores) — microbench at N=72,983 dropped **286 us → 102.3 us (2.8× faster)**.
- `OPT_FAST_RASTER_V2=1` (`scene/fast_rasterizer_ext/fast_rasterizer.cu`, `gaussian_renderer/__init__.py`):
  - `fast_preprocess_fwd_v2_kernel` + `fast_duplicate_with_keys_v2_kernel`: saves 64-bit tile-intersection bitmask (`tile_masks`) for `rect_tiles <= 64` (iterated via `__ffsll` with zero ellipse math in `duplicate_with_keys`) and precomputes `neg_log_thresh = -0.5 * t_thresh`.
  - `sort_tiles_by_work_kernel` (`<<<1, 256>>>`, 64 buckets, ~3 us, zero DtoH sync): sorts tiles heavy-first so all 108 SMs start on dense tiles first.
  - `fast_render_fwd_v2_kernel` & `fast_render_bwd_v2_kernel`: `power < neg_log_thresh` exact skip before `expf()` (100% bitwise-exact forward!), `8×4` spatial warp layout, packed `float4` smem `(r,g,b,thresh)`, 1-thread warp fast path (0 shuffles), and factored lane-0 conic/scale multiplications.
  - `fast_preprocess_cov2d_bwd_v2_kernel`: fused half-warp (16 threads/Gaussian) coalesced SH + Cov2D + Scale/Rot backward keeping `dL_dcov3D` in registers and skipping occluded zero-grad Gaussians.
  - Also added opt-in `OPT_RASTER_FAST_EXP` (`__expf` + `__fdividef`) for A/B comparison.

### `time` Result (`runs/r7_raster_v2/time_exact/time.json`, `time_fast_exp/time.json`)
- `configs/r7_exact.json` (pure IEEE FP32 rasterizer): Geometric mean speedup **9.3133×** (`bouncingballs` 2.7123 ms/step = **8.7863×**, `lego` 2.9442 ms/step = **9.8719×**).
- `configs/r7_fast_exp.json` (+ `OPT_RASTER_FAST_EXP=1`): **9.3793×** (`bouncingballs` 2.6710 ms/step, `lego` 2.9478 ms/step) — only +0.7% (within noise on `lego`) because `power < neg_log_thresh` already skips ~85% of `expf()` calls; kept pure exact FP32 `configs/r7_exact.json`.

### `check` Result (`runs/r7_raster_v2/check/check.json`)
- **PASS** (`gate3_equivalent_N1`, measured tier **N1**, speedup **9.1421×**):
  - Gate 0: PASS (loader digest exact match)
  - Gate 1: PASS (`bouncingballs` 2.7640 ms/step = **8.6221×**, `lego` 2.9983 ms/step = **9.6936×**, geomean **9.1421×**)
  - Gate 2: 0 exact failures, 0 errors, 0 loss violations
  - Gate 3: PASS equivalent on both scenes (`bouncingballs` test_psnr **+0.34σ**, num_gaussians 0.00σ; `lego` test_psnr **-0.97σ**, num_gaussians -0.47σ)
- Updated `FINAL.json` → `{"tree": "4DGaussians", "config": "configs/r7_exact.json"}`.

---

## Round 8 — Fast Rasterizer v3 & Unified HexPlane+MLP+Act Pipeline (`OPT_FAST_RASTER_V3`, `OPT_FUSED_PIPELINE`)

### Profile Finding
Round 7 profile (`runs/r7_raster_v2/prof/{bouncingballs,lego}/kernel_util.txt` + `8×8` vs `16×16` diagnostic + `bouncingballs` gap analysis) showed:
- `fast_render_bwd_v2` (33.5% bb / 30.1% lego = 645–862 us) and `fast_render_fwd_v2` (12.0% bb / 13.0% lego = 235–376 us) still checked every Gaussian in a `16×16` tile across all 8 `8×4` warps even when a small Gaussian only covered 1–2 warps, while `8×8` tiles would increase radix-sort pairs 2.45–3.0×. Also `fast_render_bwd_v2` was capped at 3 CTAs/SM (`__launch_bounds__(256, 3)`).
- `fast_preprocess_cov2d_bwd_v2` (146 us on `lego`) parked 15/16 threads idle while lane 0 ran Cov2D+Scale+Rot backward.
- `fast_preprocess_fwd_v2` (67–73 us) and `fast_duplicate_with_keys_v2` (53–67 us) suffered warp stalls from ~91–117 large Gaussians (`rect_tiles = 65..228`) falling back to 2D `tile_intersects_ellipse` loops.
- `bouncingballs` had 0.81 ms/step of host gap (1.90 ms GPU busy vs 2.71 ms steady-state), led by the separate `_FusedHexPlaneV2Fn` / `_FusedDeformMlpActW64Fn` autograd boundary (690 us trace gap) and ~25 per-step PyTorch tensor allocations inside `_fast_rasterizer`.

### What Changed (commit `614e39a`, config `configs/r8.json`)
- `OPT_FAST_RASTER_V3=1` (`scene/fast_rasterizer_ext/fast_rasterizer.cu`, `gaussian_renderer/__init__.py`):
  - **8-bit `8×4` warp AABB mask + 1-cycle `__ballot_sync` 32-Gaussian batch filtering** (`compute_warp_aabb_mask`) in both `fast_render_fwd_v3_kernel` and `fast_render_bwd_v3_kernel`: skips 50–75% of non-intersecting Gaussian checks per warp with zero extra radix-sort pairs and bitwise-identical forward pixels (`0.00e+00`).
  - Boosted `fast_render_bwd_v3_kernel` to `__launch_bounds__(256, 4)` (32 warps/SM = +33% occupancy).
  - Split backward into 100%-active `fast_cov2d_scale_rot_bwd_v3_kernel` (1t/Gaussian, zero-grad skip, `dL_dcov3D` in registers) + 100%-active coalesced `fast_sh_bwd_v3_kernel` (16t/Gaussian, occluded zero-grad skip).
  - Exact O(H) analytic ellipse row-interval (`ellipse_row_tile_span`) for `rect_tiles > 64` in `fast_preprocess_fwd_v3_kernel` and `fast_duplicate_with_keys_v3_kernel`.
  - Persistent temporary `RasterWorkspaceV3` cache + pinned host `num_rendered` counter (`cudaHostAlloc`) + packed ctx-saved and output grad buffers.
- `OPT_FUSED_PIPELINE=1` (`scene/deformation.py`):
  - Unified HexPlane v2 + Deformation MLP + Gaussian activations into one `_FusedHexPlaneDeformActFn` autograd boundary.

### `time` Result (`runs/r8_raster_v3/time/time.json`)
- Geometric mean speedup: **9.9960×**
- `bouncingballs`: 23.83 → **2.5378 ms/step** (**9.3905×**, VRAM 1411 MB)
- `lego`: 29.06 → **2.7315 ms/step** (**10.6405×**, VRAM 889 MB)

### `check` Result (`runs/r8_raster_v3/check/check.json`)
- **PASS** (`gate3_equivalent_N1`, measured tier **N1**, speedup **10.0338×**):
  - Gate 0: PASS (loader digest exact match)
  - Gate 1: PASS (`bouncingballs` 2.5498 ms/step = **9.3463×**, `lego` 2.6982 ms/step = **10.7719×**, geomean **10.0338×**)
  - Gate 2: 0 exact failures, 0 errors, 0 loss violations
  - Gate 3: PASS equivalent on both scenes (`bouncingballs` test_psnr -0.29σ, num_gaussians -0.02σ; `lego` test_psnr -1.10σ, num_gaussians -1.62σ)
- Updated `FINAL.json` → `{"tree": "4DGaussians", "config": "configs/r8.json"}`.

---

## Round 9 — HexPlane v3 Bandwidth/Tiling & Pure C++ Autograd (`OPT_FUSED_HEXPLANE_V3`, `OPT_CPP_AUTOGRAD`)

### Profile Finding
Round 8 profile (`runs/r8_raster_v3/prof/{bouncingballs,lego}/kernel_util.txt` + idle-GPU host breakdown) showed:
- `bouncingballs` remained heavily host-bound: 1.71 ms/step GPU busy vs 2.54 ms/step wall time (0.83 ms/step host overhead from Python `autograd.Function` GIL handoffs in `loss.backward()`, PyTorch optimizer profiler/hook wrapper, `get_expon_lr_func`, and `zero_grad`).
- On the GPU side, `fused_reg_fwd_v2`/`bwd_v2` (plane-parallel, 68–84 us), `prepare_hexplane_v2`/`finish_hexplane_bwd_v2` (non-coalesced strided layout transposes, 87–102 us), and `compare_scalar_kernel` (standalone `radii > 0` launch) were bandwidth-poor.

### What Changed (commit `c1f7967`, config `configs/r9.json`)
- `OPT_FUSED_HEXPLANE_V3=1` (`scene/fused_hexplane_ext/fused_hexplane.cu`, `scene/deformation.py`):
  - `float4` element-parallel `fused_reg_fwd_v3` / `fused_reg_bwd_v3` (2.3–2.7× faster, ~52% A100 peak BW).
  - `32×32` shared-memory tiled coalesced `prepare_hexplane_tiled_v3` (~58% peak BW) and `finish_hexplane_bwd_tiled_v3` (~70% peak BW, 3.4× faster).
  - Single-buffer packed `dg_*`/`grads` allocations + persistent static `d_saved_ws`.
- `OPT_CPP_AUTOGRAD=1` (`scene/fused_hexplane_ext/fused_hexplane.cu`, `scene/fast_rasterizer_ext/fast_rasterizer.cu`, `scene/gaussian_model.py`, `utils/general_utils.py`, `utils/loss_utils.py`):
  - Pure C++ `torch::autograd::Function`s for all 4 training ops (`fused_l1_loss_autograd`, `fused_regulation_autograd`, `fused_hexplane_deform_act_autograd`, `rasterize_split_sh_v3_autograd`) eliminating Python GIL handoffs during `loss.backward()`.
  - Fused `visibility_filter = (radii > 0)` inside `fast_preprocess_fwd_v3_kernel` (eliminating `compare_scalar_kernel`, dropping to 56 kernels/step).
  - Direct `MegaAdam` step entry bypassing PyTorch's profiler wrapper, C++ `fast_zero_grad`, bitwise-identical precomputed-log `get_expon_lr_func`, and cached parameter/group references.

### `time` Result (`runs/r9_cpp_autograd/time/time.json`)
- Geometric mean speedup: **11.7908×**
- `bouncingballs`: 23.83 → **1.9295 ms/step** (**12.3507×**)
- `lego`: 29.06 → **2.5822 ms/step** (**11.2557×**)

### `check` Result (`runs/r9_cpp_autograd/check/check.json`)
- **PASS** (`gate3_equivalent_N1`, measured tier **N1**, speedup **11.6440×**):
  - Gate 0: PASS (loader digest exact match)
  - Gate 1: PASS (`bouncingballs` 1.9977 ms/step = **11.9297×**, `lego` 2.5573 ms/step = **11.3652×**, geomean **11.6440×**)
  - Gate 2: 0 exact failures, 0 errors, 0 loss violations
  - Gate 3: PASS equivalent on both scenes (`bouncingballs` test_psnr -0.29σ; `lego` test_psnr -1.45σ)
- Updated `FINAL.json` → `{"tree": "4DGaussians", "config": "configs/r9.json"}`.

---

## Round 10 — Warp-Independent Rasterizer v4, Low-Reg HexPlane Bwd v4, Direct-Grad C++ Autograd & Persistent C++ Plans (`OPT_FAST_RASTER_V4`, `OPT_HEXPLANE_BWD_V4`, `OPT_DIRECT_GRAD`)

### Profile Finding
Round 9 profile (`runs/r9_cpp_autograd/prof/{bouncingballs,lego}/kernel_util.txt` + bytes-model bandwidth audit + host micro-timing) showed:
- Even with C++ autograd, `bouncingballs` still had ~0.35 ms/step of host overhead in `loss.backward()` (`1,132 us` host vs ~172 us C++ backward calls) caused by PyTorch's multi-threaded autograd worker-thread wakeup (`-107 us` alone), **45 `AccumulateGrad` nodes**, **12–13 `CUDAFunctor_add` launches** (`55 us` GPU + Repeated Chain #2), per-step pybind11 conversion of 35-tensor lists, and 5 `at::mm` dispatches (`17.2 us` vs `8.8 us` direct `cublasGemmEx`).
- On the GPU side, `fast_render_fwd_v3`/`bwd_v3` spent shared-memory/CTA-synchronization overhead coupling 8 warps across a `16×16` tile (early-exited warps waited for stragglers, and scattered `means2D`/`conic`/`colors`/`depths` loads hit multiple cache lines), and `hexplane_bwd_scale_v2` had high register pressure.

### What Changed (commit `c160fef`, config `configs/r10.json`)
- `OPT_FAST_RASTER_V4=1` (`scene/fast_rasterizer_ext/fast_rasterizer.cu`, `gaussian_renderer/__init__.py`, `utils/opt_flags.py`):
  - Cache-line-packed `struct __align__(16) RenderGaussian` (`3 × float4` = 48B: `xy_thr_ext`, `con_o`, `rgbd`) written directly by `fast_preprocess_fwd_v4_kernel` (reusing `raw_ext_x`/`raw_ext_y`).
  - Zero-shared-memory, zero-`__syncthreads()`, register-shuffle `8×4` warp-independent `fast_render_fwd_v4_kernel` (`64` threads, `__launch_bounds__(64, 24)` = 48 warps/SM) and `fast_render_bwd_v4_kernel` (`64` threads, `__launch_bounds__(64, 16)` = 32 warps/SM, exact per-warp `warp_max_contrib`).
- `OPT_HEXPLANE_BWD_V4=1` (`scene/fused_hexplane_ext/fused_hexplane.cu`, `scene/deformation.py`, `utils/opt_flags.py`):
  - Low-register 768-thread `__ldg` `hexplane_bwd_scale_v3_kernel` (-17 us/step on both scenes).
- `OPT_DIRECT_GRAD=1` (`scene/fused_hexplane_ext/fused_hexplane.cu`, `scene/fast_rasterizer_ext/fast_rasterizer.cu`, `scene/gaussian_model.py`, `scene/deformation.py`, `gaussian_renderer/__init__.py`, `utils/opt_flags.py`):
  - `torch.autograd.set_multithreading_enabled(False)` eliminating autograd thread handoff latency.
  - Templated `<bool ACCUM>` on `fused_reg_bwd_v3_kernel<ACCUM>` and `finish_hexplane_bwd_tiled_v3_kernel<ACCUM>` accumulating `+=` directly into `plane.grad()` when populated — eliminating 12 `CUDAFunctor_add` kernels, 6 time-plane `cudaMemsetAsync`s, and `packed_dg` allocation (total down to **45 kernels/step**).
  - Non-Tensor wrapper structs (`TensorVecPack`, `NonDiffRasterPack`) in `FusedRegulationDirectCppFn`, `FusedHexPlaneDeformActDirectCppFn`, and `FastRasterizeSplitSHV4DirectCppFn` eliminating all 45 leaf `AccumulateGrad` nodes while accumulating directly into `leaf.mutable_grad()` (preserving multi-backward accumulation via `.add_()` fallback).
  - Persistent C++ plan objects (`HexPlaneRegPlan`, `DeformMlpPlan`, `MegaAdamPlan`) eliminating per-step pybind11 tensor-list marshalling, plus direct `cublasGemmEx` (`CUBLAS_COMPUTE_32F_FAST_TF32` / `CUBLAS_COMPUTE_32F`) for all 5 pure MLP GEMMs and single-launch `float4` `pack_w1_b1_kernel<<<13, 256>>>` replacing 6 `cudaMemcpyAsync` calls.

### `time` Result (`runs/r10_direct_grad/time/time.json`)
- Geometric mean speedup: **13.4715×**
- `bouncingballs`: 23.83 → **1.6347 ms/step** (**14.5788×**, VRAM 1387 MB)
- `lego`: 29.06 → **2.3348 ms/step** (**12.4482×**, VRAM 869 MB)

### `check` Result (`runs/r10_direct_grad/check/check.json`)
- **PASS** (`gate3_equivalent_N1`, measured tier **N1**, speedup **13.4115×**):
  - Gate 0: PASS (loader digest exact match)
  - Gate 1: PASS (`bouncingballs` 1.6422 ms/step = **14.5122×**, `lego` 2.3450 ms/step = **12.3942×**, geomean **13.4115×**)
  - Gate 2: 0 exact failures, 0 errors, 0 loss violations, 303 bitwise identical
  - Gate 3: PASS equivalent on both scenes (`bouncingballs` test_psnr **+0.13σ**, test_ssim +0.51σ, num_gaussians -0.15σ; `lego` test_psnr **-0.48σ**, test_ssim +0.10σ, num_gaussians -0.84σ)
- Updated `FINAL.json` → `{"tree": "4DGaussians", "config": "configs/r10.json"}`.
- Profile (`runs/r10_direct_grad/prof/{bouncingballs,lego}/kernel_util.txt`): **45 kernels/step** (down from 797), `short` classes **1.2% bb / 0.9% lego**, `under-filled` classes **8.2% bb / 1.6% lego**, GPU busy 1.582 ms/step (`bb`, 96.8% of wall) and 2.462 ms/step (`lego`, ~100% GPU-bound).

---

## Round 11 — Fast Rasterizer v5 (`OPT_FAST_RASTER_V5`)

### Profile Finding
Round 10 profile (`runs/r10_direct_grad/prof/{bouncingballs,lego}/kernel_util.txt` + warp diagnostics on real frames) showed:
- `fast_render_bwd_v4` (38.5% bb = 623 us, 30.1% lego = 744 us) and `fast_render_fwd_v4` (13.4% bb = 214 us, 12.8% lego = 308 us) together remained 43–52% of GPU time.
- Per-warp diagnostic counters revealed that **24.7% (`bb`) to 35.4% (`lego`)** of Gaussians passing the `8×4` AABB check did not intersect the `8×4` pixel ellipse at all, wasting 12 warp shuffles + 32-lane quadratic evaluation + ballot per Gaussian.
- `DeviceRadixSortOnesweepKernel` ran **6 passes (48 bits)** for `tile_id << 32 | depth_u32` (44 active bits), even though positive float32 depth in `[0.125, 8192.0)` only uses 4 exponent bits + 23 exact mantissa bits = 27 bits (`12 + 27 = 39 <= 40` bits = **5 passes**, bitwise order-identical).
- In `fast_render_bwd_v4`, `last_alpha, last_c0, last_c1, last_c2` held 4 redundant loop-carried registers (mathematically identical to updating `accum_r` at the end of the contributing block), and `blockDim=64` scattered adjacent warps of the same `16×16` tile across SMs.

### What Changed (commit `8b59915`, config `configs/r11.json`)
- `OPT_FAST_RASTER_V5=1` (`scene/fast_rasterizer_ext/fast_rasterizer.cu`, `gaussian_renderer/__init__.py`, `utils/opt_flags.py`):
  - **Tight 1/16-pixel fixed-point AABB** in `fast_preprocess_fwd_v5_kernel` + **exact positive-definite ellipse-on-`8×4`-rect intersection test** (`ellipse_intersects_rect_v5`) before `__ballot_sync` in both forward and backward (skipping 25–35% of AABB-passing Gaussians with `0.000e+00` bitwise-exact forward pixels; post-cull hit rate rises to 92.8–98.8%).
  - **39-bit exact 5-pass radix sort** (`encode_depth27`, `tile_id << 27`, `fast_identify_tile_ranges_v5_kernel`) — drops 1 full CUB radix pass per step (**44 kernels/step** total, `0.000e+00` image diff).
  - **Half-tile 4-warp (`128` threads, `num_tiles * 2` blocks, `__launch_bounds__(128, 8)`)** zero-smem, zero-`__syncthreads()` `fast_render_fwd_v5_kernel` and `fast_render_bwd_v5_kernel` — shares SM L1 cache across 4 adjacent warps while cutting empty CTA count 2× vs `v4` (`STACK: 0` zero register spills).
  - **4-register-freed `accum_r` end-update** + uniform `bg_dot != 0.0f` skip in `fast_render_bwd_v5_kernel`.

### `time` Result (`runs/r11_raster_v5/time2/time.json`)
- Geometric mean speedup: **13.7086×**
- `bouncingballs`: 23.83 → **1.6208 ms/step** (**14.7032×**, VRAM 1387 MB)
- `lego`: 29.06 → **2.2740 ms/step** (**12.7812×**, VRAM 866 MB)

### `check` Result (`runs/r11_raster_v5/check/check.json`)
- **PASS** (`gate3_equivalent_N1`, measured tier **N1**, speedup **13.5872×**):
  - Gate 0: PASS (loader digest exact match)
  - Gate 1: PASS (`bouncingballs` 1.6407 ms/step = **14.5255×**, `lego` 2.2868 ms/step = **12.7095×**, geomean **13.5872×**)
  - Gate 2: 0 exact failures, 0 errors, 0 loss violations, 303 bitwise identical
  - Gate 3: PASS equivalent on both scenes (`bouncingballs` test_psnr **+0.35σ**, num_gaussians +0.01σ; `lego` test_psnr **-1.55σ**, test_ssim -0.63σ, num_gaussians -2.01σ)
- Updated `FINAL.json` → `{"tree": "4DGaussians", "config": "configs/r11.json"}`.
- Profile (`runs/r11_raster_v5/prof2/{bouncingballs,lego}/kernel_util.txt`): **44 kernels/step**, GPU busy dropped **31.65 → 30.09 ms (-78 us/step)** on `bouncingballs` (`fwd` 214 → 185 us, `bwd` 623 → 578 us) and **49.23 → 45.99 ms (-162 us/step)** on `lego` (`fwd` 308 → 250 us, `bwd` 744 → 662 us).

---

## Round 12 — Persistent TF32 Tensor-Core Fused Deformation MLP + Heads + Activations (`OPT_FUSED_MLP_TC`)

### Profile Finding
Round 11 profile (`runs/r11_raster_v5/prof2/{bouncingballs,lego}/kernel_util.txt`) showed:
- The 2-layer `W=64` Deformation MLP + 3 output heads + Gaussian activations still ran **13 separate kernels/step** (`pack_w1_b1`, 6 `cutlass` GEMMs, 2 `splitKreduce`, `fused_bias_relu`, `fused_relu_bwd_db`, `fused_deform_heads_act_fwd`, `fused_deform_heads_act_bwd`), totaling **205.8 us/step (`bb`, 13.7% GPU)** and **537.3 us/step (`lego`, 23.3% GPU)**.
- Although the entire MLP + heads weights total only **69.2 KB** (fitting inside A100 SM shared memory), the unfused sequence materialized `pre0 [N,64]` (18.7 MB), `h1_pre [N,192]` (56.1 MB), `d_h1 [N,192]` (56.1 MB), `d_h_relu [N,64]` (18.7 MB), and `gi0 [N,64]` (18.7 MB), moving ~585 MB/step through HBM on `lego` for only 9.2 GFLOP of TF32 compute.

### What Changed (commit `6416893`, config `configs/r12.json`)
- `OPT_FUSED_MLP_TC=1` (`scene/fused_hexplane_ext/fused_hexplane.cu`, `scene/deformation.py`, `utils/opt_flags.py`):
  - **`fused_deform_mlp_heads_act_fwd_tc_kernel`**: single persistent 108-CTA (`256` threads = `8` warps, `BM=128` rows/tile, `99.6 KB` SMEM, zero spills) `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32` kernel with bidirectional zero-bank-conflict swizzle (`col ^ (((row & 3) << 3) | (row & 4))`) keeping all weights (`W0, W1p, W1s, W1r, Wp, Ws, Wr`) SMEM-resident across tiles, computing `h_relu`, all 3 `W1` heads, 4-lane warp-shuffle dot products for `Wp/Ws/Wr`, and `exp`/`normalize`/`sigmoid` without ever writing `pre0` or `h1_pre [N, 192]` to HBM (**28–36 us** `bb`, **84–93 us** `lego`; down from 80 / 218 us across 5 kernels).
  - **`fused_deform_mlp_heads_act_bwd_tc_kernel`**: single persistent 108-CTA (`256` threads, `BM=128`, `157.2 KB` SMEM, zero spills) TF32 Tensor-Core backward kernel recomputing `h1` on-the-fly from `h_relu`, holding all four `64×64` weight gradient matrices (`dW0, dW1p, dW1s, dW1r`) 100% in registers (`64` regs/thread across all tiles), using per-warp private SMEM for `dWp/dWs/dWr` and register accumulators for `dbp/dbs/dbr` (eliminating SMEM atomic contention), flushing once per CTA into a single 69 KB packed zeroed buffer (**114–130 us** `bb`, **279–291 us** `lego`; replacing 8 backward kernels totaling 126 / 319 us + eliminating 168 MB of temporary tensors).
  - Wired into `DeformMlpPlan` via `FusedHexPlaneDeformActDirectTCCppFn` (gated by `OPT_FUSED_MLP_TC && OPT_MLP_TF32`, default OFF).

### `time` Result (`runs/r12_mlp_tc/time/time.json`)
- Geometric mean speedup: **14.5778×**
- `bouncingballs`: 23.83 → **1.5542 ms/step** (**15.3339×**, VRAM 1348 MB)
- `lego`: 29.06 → **2.0972 ms/step** (**13.8589×**, VRAM 711 MB, **-156 MB** vs R11!)

### `check` Result (`runs/r12_mlp_tc/check/check.json`)
- **PASS** (`gate3_equivalent_N1`, measured tier **N1**, speedup **14.5675×**):
  - Gate 0: PASS (loader digest exact match)
  - Gate 1: PASS (`bouncingballs` 1.5555 ms/step = **15.3208×**, `lego` 2.0983 ms/step = **13.8512×**, geomean **14.5675×**)
  - Gate 2: 0 exact failures, 0 errors, 0 loss violations, 303 bitwise identical
  - Gate 3: PASS equivalent on both scenes (`bouncingballs` test_psnr **-0.10σ**, test_ssim +0.02σ, num_gaussians +0.26σ; `lego` test_psnr **-1.01σ**, test_ssim +0.19σ, test_l1 +0.33σ, num_gaussians -1.75σ)
- Updated `FINAL.json` → `{"tree": "4DGaussians", "config": "configs/r12.json"}`.
- Profile (`runs/r12_mlp_tc/prof/{bouncingballs,lego}/kernel_util.txt`): **33 kernels/step** (down from 797 in baseline = **24.2× fewer launches**, 27 kernel classes total), GPU busy **29.088 ms (1.454 ms/step, 93.5% of wall)** on `bouncingballs` and **42.983 ms (2.149 ms/step, ~100% GPU-bound)** on `lego`, `short` kernel share **1.1% bb / 0.8% lego**, `under-filled` share **7.1% bb / 1.1% lego**.

---

## Round 13 — SFU Fast Math (`__expf` / `__fdividef`) Re-enabled on Rasterizer v5 (`OPT_RASTER_FAST_EXP`)

### Profile Finding
After Round 11–12 eliminated surrounding MLP/host overhead and raised `fast_render_v5` post-cull hit rate to 92.8–98.8% (so almost every active Gaussian executes `expf(power)` and `1.0f / (1.0f - alpha)`), `fast_render_fwd_v5` + `fast_render_bwd_v5` became 42.5–52.0% of total GPU time. Re-testing the existing opt-in `OPT_RASTER_FAST_EXP=1` switch (previously neutral at +0.7% in R7 when step time was ~2.8 ms) now yielded a clean ~20 us/step win on both scenes.

### What Changed (commit `6416893`, config `configs/r13.json`)
- Enabled existing opt-in switch `OPT_RASTER_FAST_EXP=1` in `configs/r13.json` (no code changes; `fast_render_fwd_v5_kernel<true>` and `fast_render_bwd_v5_kernel<false, true>` use SFU `__expf(power)` and `__fdividef(1.0f, 1.0f - alpha)` with `1.0f - alpha ∈ [0.01, 1.0]`).

### `time` Result (`runs/r12_fastexp_screen/time/time.json`)
- Geometric mean speedup: **14.7431×**
- `bouncingballs`: 23.83 → **1.5355 ms/step** (**15.5204×**, VRAM 1348 MB)
- `lego`: 29.06 → **2.0753 ms/step** (**14.0047×**, VRAM 711 MB)

### `check` Result (`runs/r13_fastexp/check/check.json`)
- **PASS** (`gate3_equivalent_N1`, measured tier **N1**, speedup **14.7515×**):
  - Gate 0: PASS (loader digest exact match)
  - Gate 1: PASS (`bouncingballs` 1.5317 ms/step = **15.5592×**, `lego` 2.0782 ms/step = **13.9856×**, geomean **14.7515×**)
  - Gate 2: 0 exact failures, 0 errors, 0 loss violations, 303 bitwise identical
  - Gate 3: PASS equivalent on both scenes (`bouncingballs` test_psnr **-0.36σ**, test_ssim -0.25σ, num_gaussians -0.07σ; `lego` test_psnr **-1.21σ**, test_ssim -0.55σ, num_gaussians -1.26σ)
- Updated `FINAL.json` → `{"tree": "4DGaussians", "config": "configs/r13.json"}`.
- Profile (`runs/r13_fastexp/prof/{bouncingballs,lego}/kernel_util.txt`): **33 kernels/step**, 27 kernel classes, GPU busy dropped **29.09 → 28.40 ms (-34.2 us/step)** on `bouncingballs` (`fast_render_bwd_v5<false,true>` 568.0 us, p90 591.2 us; `fwd` 178.9 us) and **42.98 → 42.43 ms (-27.9 us/step)** on `lego` (`fast_render_bwd_v5<false,true>` 650.1 us, p90 696.6 us; `fwd` 242.4 us).

---

## Real-Path Compatibility Smoke Test (R12, `configs/r12.json` & Default-OFF)

All 5 real-path compatibility checks on `4DGaussians` @ `6416893` passed cleanly:
1. **`train.py` from scratch (`configs/r12.json`)**: coarse + fine training on D-NeRF `bouncingballs` with `--checkpoint_iterations 60 --save_iterations 60` completed cleanly and saved `chkpnt_fine_60.pth` and `point_cloud/iteration_60`.
2. **Checkpoint resume (`configs/r12.json`)**: `--start_checkpoint /tmp/smoke_4dgs/chkpnt_fine_60.pth` resumed fine training through iteration 90 and saved `point_cloud/iteration_90`.
3. **`render.py` (`configs/r12.json`)**: rendered test views at iteration 90 at **100.15 FPS** without errors.
4. **`metrics.py` (`configs/r12.json`)**: computed SSIM (0.952), PSNR (22.46 dB), LPIPS-vgg/alex, MS-SSIM, D-SSIM cleanly.
5. **Default-OFF (`OPT_*` unset)**: 5-coarse / 10-fine `train.py` run with all optimization env switches off completed and evaluated cleanly, confirming the reference path is intact.

---

## Final Kernel-Utilization Plateau Audit (Round 12, A100-SXM4-80GB, Peak BW = 2.04 TB/s)

Measured via `bench/kernel_util.py runs/r12_mlp_tc/prof/{bouncingballs,lego}/trace.json.gz --bytes-model <model>` across 20 steady-state steps (**33 kernels/step**, **27 kernel classes**, 1 stream):

### Bytes-Model Bandwidth & Compute Breakdown

| Kernel class | `bb` % / med us | `lego` % / med us | `bb` GB/s (% peak) | `lego` GB/s (% peak) | Flags | Technical accounting / plateau rationale |
|---|---:|---:|---:|---:|---|---|
| `fast_render_bwd_v5_kernel<false,false>` | 39.3% / 581.5 us | 30.7% / 664.3 us | — (compute+L2 atomics) | — (compute+L2 atomics) | *(none)* | 5 generations of tuning (tight 1/16px AABB + exact ellipse-rect culling with 92.8–98.8% hit rate, 128t half-tile L1 sharing, zero smem/sync, 4-reg-freed `accum_r`, `STACK=0`). Higher occupancy (`(64,20)`/`(64,24)`), persistent/strided grids, CTA smem reduction, `bwd_grad10`, and `8×8` tiles all benchmarked slower. |
| `fast_render_fwd_v5_kernel<false>` | 12.7% / 185.3 us | 11.8% / 247.9 us | — (compute+L1/L2) | — (compute+L1/L2) | *(none)* | Same 5 generations; bitwise-exact (`0.000e+00`) IEEE FP32 forward, `STACK=0`. |
| `fused_deform_mlp_heads_act_bwd_tc_kernel` | 9.0% / 130.4 us | 13.6% / 291.3 us | 157 (7.7%) | 223 (10.9%) | `bw-poor` | **Compute/SMEM-bound TF32 Tensor-Core kernel**, not HBM-bound: fuses 8 kernels & 11 `64×64` GEMMs (6.76 GFLOP on `lego` = 23.2 TFLOP/s effective incl. recompute & activations) while eliminating 168 MB/step of `h1_pre`/`d_h1`/`d_h_relu`/`gi0` HBM traffic. Zero-bank-conflict swizzle + register-resident `dW0/dW1p/s/r`. |
| `hexplane_bwd_scale_v3_kernel` (2 calls/step) | 6.8% / 49.4 us | 12.9% / 139.1 us | 229 (11.2%) | 136 (6.7%) | `bw-poor` | **L2 FP32 atomic-bound**: executes ~56M FP32 global L2 `atomicAdd`s/step (~336 MB/scale L2 RMW = ~2 TB/s L2 traffic at 28 pts/cell on `lego` R=64; adjacent points share cells <0.2%). Low-reg 768t `__ldg` + SMEM time-slice accumulation; no-smem variant tested 2–3× slower. |
| `mega_adam_step_kernel` | 5.7% / 83.3 us | 5.2% / 111.8 us | **1274 (62.4%)** | **1691 (82.9%)** | *(none)* | Single-launch vectorized `float4` Adam across all 32 params; at A100 HBM ceiling (82.9% peak). |
| `DeviceRadixSortOnesweepKernel` (5 passes/step) | 5.3% / 15.5 us | 3.8% / 16.4 us | 302 (14.8%) | 353 (17.3%) | `under-filled` (`bb`), `bw-poor` | CUB single-pass radix sort over 195k–240k keys (inherently 43–62 blocks < 108 SMs). Reduced from 6 → 5 passes via exact 39-bit `depth27` (`0.000e+00` diff); 32-bit `depth20` (4 passes) rejected due to 9.7% coplanar ties on `lego` for only ~8 us gain. |
| `hexplane_fwd_2scales_kernel` | 2.5% / 36.0 us | 4.7% / 101.9 us | 389 (19.1%) | 269 (13.2%) | `bw-poor` | **L2 read-bound**: 36 scattered bilinear fetches/point = ~336 MB L2 reads on `lego` (**3.3 TB/s L2 throughput**, near A100 L2 peak). |
| `fused_deform_mlp_heads_act_fwd_tc_kernel` | 2.5% / 36.2 us | 4.3% / 93.0 us | 383 (18.8%) | 475 (23.3%) | `bw-poor` | **Compute/SMEM-bound TF32 Tensor-Core kernel**: fuses 5 kernels (4 `64×64` GEMMs + 3 heads + exp/norm/sigmoid = 2.49 GFLOP on `lego`, 26.8 TFLOP/s effective). |
| `fast_preprocess_fwd_v5_kernel` | 2.4% / 35.3 us | 2.3% / 48.2 us | 220 (10.8%) | 515 (25.2%) | `bw-poor` | Compute-bound SH degree-3 eval + Cov3D/Cov2D eigendecomp + exact O(H) analytic ellipse-tile intersection. |
| `fast_duplicate_with_keys_v5_kernel` | 1.8% / 24.6 us | 1.4% / 30.9 us | 169 (8.3%) | 282 (13.8%) | `bw-poor` | Variable-length scatter (bitmask expansion + O(H) row-span for large Gaussians) writing 195k–240k key-value pairs. |
| `fast_sh_bwd_v3_kernel` | 1.2% / 17.1 us | 2.2% / 46.8 us | 572 (28.0%) | **667 (32.7%)** | `bw-poor` (`bb`) | 16-thread coalesced degree-3 SH backward with occluded zero-grad skip; compute-heavy polynomial derivatives. |
| `fused_reg_bwd_v3_kernel` / `fwd_v3_kernel` | 1.7% / 24.8 us + 1.6% / 22.7 us | 0.9% / 18.4 us + 0.8% / 17.5 us | **782 (38.4%)** / 428 (21.0%) | **1055 (51.7%)** / 554 (27.2%) | `bw-poor` (`fwd`) | `float4` element-parallel multi-plane 2D/3D TV + time-smoothness + L1 stencil; `fwd` includes block reduction + stencil math. |
| `finish_hexplane_bwd_tiled_v3` / `prepare_tiled_v3` | 1.4% / 20.8 us + 1.0% / 13.9 us | 1.0% / 21.2 us + 0.7% / 14.5 us | **1310 (64.2%)** / **1261 (61.8%)** | **1287 (63.1%)** / **1212 (59.4%)** | *(none)* | 32×32 SMEM-tiled coalesced transposes with fused `ACCUM=true` directly into `plane.grad()`; near DRAM ceiling. |
| `fused_l1_loss_bwd` / `fwd` | 1.1% / 15.6 us + 0.7% / 10.3 us | 0.7% / 14.2 us + 0.5% / 10.4 us | **1475 (72.3%)** / **1493 (73.2%)** | **1620 (79.4%)** / **1477 (72.4%)** | *(none)* | Vectorized `float4` L1 fwd/bwd at 72–79% A100 HBM peak. |
| `fast_cov2d_scale_rot_bwd_v3_kernel` | 0.5% / 7.6 us | 0.5% / 11.5 us | 408 (20.0%) | **866 (42.5%)** | `bw-poor` (`bb`) | 100%-active 1t/Gaussian Cov2D+Scale+Rot Jacobian backward with zero-grad skip. |
| Remaining `short`/`under-filled` utility classes (`sort_tiles_by_work`, `CUDAFunctor_add` ×2, `DeviceScan` ×2, `RadixHistogram`/`ExclusiveSum`, `fast_identify_tile_ranges_v5`, `FillFunctor`, `fused_densification_stats`) | **2.5% total** (sum ~36 us/step) | **2.1% total** (sum ~45 us/step) | 22–25% (launch-floor) | 13–25% (launch-floor) | `short` / `under-filled` | Individually 0.1–0.6% (2–10 us): single-CTA 2,500-tile sort, CUB scan/sort metadata passes requiring global barriers, scalar `l1+tv` & `d_pts+gp` adds, and autograd `1.0` seed fill. At CUDA launch-latency floor. |

### Remaining Repeated Kernel Chains
- **Chain #1** (`7.3% bb` / `6.0% lego`): CUB `DeviceRadixSort` (`Histogram` → `ExclusiveSum` → 5× `Onesweep`) → `fast_identify_tile_ranges_v5` → `sort_tiles_by_work`. Each radix pass requires a grid-wide barrier over 195k–240k keys, preventing single-kernel fusion without cooperative-grid occupancy loss; already minimized from 6 → 5 passes via exact `depth27`.
- **Chain #2** (`1.7% lego` = 30.7 us; absent on `bb` where Chain #2 is CUB scan+histogram sub-sequence at 2.6%): `fused_l1_loss_fwd` → `fused_reg_fwd_v3` → `l1 + tv` scalar add. Two independent PyTorch autograd leaf losses summed in `train.py`; each kernel is already vectorized and saturating its respective memory/stencil floor.
- **Conclusion**: Every major hotspot class, repeated chain, and host/autograd boundary has been systematically optimized or technically accounted for (797 → 33 kernels/step, 23.83/29.06 ms → **1.555/2.098 ms/step**, **14.5675× verified PASS**). True kernel-utilization plateau established.

---

## Summary

| Field | Value |
|---|---|
| Best verified candidate | `4DGaussians` @ commit `6416893` |
| Active switch config | `configs/r13.json` |
| Latest PASS `check.json` | `runs/r13_fastexp/check/check.json` |
| Verified Speedup (geomean) | **14.7515×** (`bouncingballs` 15.5592×, `lego` 13.9856×) |
| Measured Numerics Tier | **N1** (local MLP TF32 = N2 precision policy, verified within 1.26σ on Gate 3) |

### Per-Lever Breakdown
| Round | Switch(es) | Commit | `time` Speedup | `check` Status & Speedup | Notes |
|---|---|---|---:|---|---|
| R0 | (baseline) | `2f2e85f` | 1.0000× | Baseline | bb 23.83 ms, lego 29.06 ms, 797 kernels/step |
| R1 | `OPT_GPU_CAMERAS`, `OPT_NO_SYNC_LOOP` | `065b903` | 1.2667× | **PASS 1.2647× (N1)** | Eliminates H2D copies, `nonzero` syncs, per-step `.item()`/event/TB syncs |
| R2 | + `OPT_CLEAN_DEFORM`, `OPT_FUSED_ADAM` | `ac43aff` | 1.3808× | **PASS 1.3956× (N1)** | Removes dead `poc_fre`/slices/masks/fills + activates PyTorch `FusedAdam` |
| R3 | + `OPT_FUSED_HEXPLANE`, `OPT_FUSED_REGULATION` | `701c46e` | 3.6161× | **PASS 3.6087× (N1)** | Custom CUDA HexPlane (14.1×) + multi-plane reg (91.5×) |
| R4 | + `OPT_MEGA_ADAM`, `OPT_DEFORM_MLP`, `OPT_MLP_TF32` | `36c0bc3` | 4.4798× (N1) / 4.7693× (TF32) | **PASS 4.8029× (TF32)** | Single-launch MegaAdam (8.9×) + fused W=64 MLP + local TF32 |
| R5 | + `OPT_FAST_RASTER` | `8de4da2` | 6.1278× | **PASS 6.0562×** | Custom CUDA rasterizer: tight ellipse culling + max-contrib early start + warp-reduced bwd |
| R6 | + `OPT_FUSED_TAIL`, `OPT_ZERO_COPY_SH` | `80dd2fd` | 8.4812× | **PASS 8.4771×** | Fused activations/L1/densify/HexPlane v2/Reg v2 + zero-launch memset + fast C++ MegaAdam + zero-copy split SH |
| R7 | + `OPT_FAST_RASTER_V2` | `3913c4c` | 9.3133× | **PASS 9.1421×** | Bitmask dup + exact thresh `expf` skip + heavy-first tile sort + 8×4 warps + coalesced half-warp SH/cov2d bwd + contiguous cameras + 2.8× faster deform heads bwd |
| R8 | + `OPT_FAST_RASTER_V3`, `OPT_FUSED_PIPELINE` | `614e39a` | 9.9960× | **PASS 10.0338×** | 8-bit warp AABB ballot skip + 4-CTA bwd + split coalesced SH/Cov2D bwd + O(H) ellipse + persistent workspace + unified HexPlane+MLP+Act autograd |
| R9 | + `OPT_FUSED_HEXPLANE_V3`, `OPT_CPP_AUTOGRAD` | `c1f7967` | 11.7908× | **PASS 11.6440× (N1)** | `float4` reg v3 + 32×32 tiled coalesced HexPlane prep/finish + pure C++ `torch::autograd::Function`s + fused vis_filter (56 kernels/step) |
| R10 | + `OPT_FAST_RASTER_V4`, `OPT_HEXPLANE_BWD_V4`, `OPT_DIRECT_GRAD` | `c160fef` | 13.4715× | **PASS 13.4115× (N1)** | Packed 48B `RenderGaussian` + zero-smem warp-indep v4 rasterizer + low-reg hexplane bwd v4 + direct-grad C++ autograd + persistent C++ plans + direct `cublasGemmEx` (45 kernels/step) |
| R11 | + `OPT_FAST_RASTER_V5` | `8b59915` | 13.7086× | **PASS 13.5872× (N1)** | Tight 1/16px AABB + exact ellipse-rect culling + 5-pass exact `depth27` sort + 128t half-tile L1 sharing + 4-reg-freed `accum_r` bwd (44 kernels/step) |
| R12 | + `OPT_FUSED_MLP_TC` | `6416893` | 14.5778× | **PASS 14.5675× (N1)** | Persistent TF32 Tensor-Core fused Deformation MLP + 3 heads + activations fwd & bwd with bidirectional zero-bank-conflict swizzle (33 kernels/step, -156 MB VRAM on lego) |
| R13 | + `OPT_RASTER_FAST_EXP` | `6416893` | 14.7431× | **PASS 14.7515× (N1)** | SFU `__expf`/`__fdividef` on v5 rasterizer (re-tested after v5 exact culling & R12 MLP fusion; +1.2% on both scenes, all Gate 3 endpoints within 1.26σ) |

### Rejected / Neutral Directions
- **Local BF16 autocast on Deformation MLP** (R4 microbench): **4.91 ms vs 1.76 ms (TF32) / 1.96 ms (FP32)** — rejected due to FP32↔BF16 cast overhead on small `W=64` layers.
- **Rasterizer SFU `__expf`/`__fdividef` (`OPT_RASTER_FAST_EXP`)** (R7 A/B `time`): **9.3793× vs 9.3133×** (+0.7%, within noise on `lego`) because exact `power < neg_log_thresh` already skips ~85% of `expf()` calls; kept pure IEEE FP32 rasterizer (`configs/r7_exact.json`).
- **`8×8` tile size in radix sort** (R8 diagnostic): increases tile-Gaussian sort pairs 2.45–3.0×; superseded by `16×16` tiles with `8×4` sub-warp culling.
- **Single-cache-line `bwd_grad10[P][10]` in rasterizer backward** (R9 experiment, reverted): regressed 30–58 us/step (`9.87×` vs `10.06×`) due to L2 cache-line bank serialization / false sharing when all 9 atomics per Gaussian hit one line.
- **CTA shared-memory gradient reduction `sm_g[9][256]` in `fast_render_bwd`** (R10 microbench): regressed **+200 us/step** (`501 → 735 us` bb, `845 → 1051 us` lego) because direct lane-0 L2 atomics already overlap asynchronously whereas smem atomics + extra `__syncthreads()` stall the inner loop.
- **No-smem `hexplane_bwd` (`hp_bwd_nosmem_kernel`)** (R10 microbench): 2–3× slower (`326 us` vs `106 us` on `lego` R=64) due to global atomic contention on 1D time slices `d_s_xt/yt/zt`.
- **Higher-occupancy `__launch_bounds__(64, 20)` / `(64, 24)` in `fast_render_bwd_v5`** (R11 microbench): forcing 40–48 warps/SM caused 24–56B local-memory register spills, regressing +105 to +270 us (`459 → 564–724 us`).
- **Persistent work-stealing (`atomicAdd` cursor) & static-strided grids in `fast_render_v5`** (R11 microbench): global atomic cursor contention regressed +24–32 us (`451 → 474–485 us`) and static striding regressed +85–120 us (`487 → 571 us`) due to cross-round warp load imbalance; hardware GigaThread scheduling with `128t` half-tile CTAs beat both.
- **32-bit quantized depth (`depth20`) radix sort** (R11 diagnostic): 16-bit mantissa produced 9.7% coplanar ties on dense `lego` surfaces for only ~8 us additional savings over exact 39-bit (`depth27`) 5-pass sort; kept bitwise-exact `depth27`.
- **`ldmatrix.sync.aligned.m8n8.x4.shared.b16` in Tensor-Core MLP forward** (R12 follow-up microbench): neutral (`82.4 vs 83.9 us` on `lego` with 20B register spills at `16w`, and `+3.5 us` slower on `bb` `31.6 vs 28.1 us`), confirming the existing zero-spill swizzled `8w` kernel already saturates the SMEM/Tensor-Core pipeline.
