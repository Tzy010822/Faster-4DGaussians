# End-to-End Training & Quality Validation

## 1. D-NeRF Real-Path Validation (Frozen Harness `real-path.sh`, Judged Commit `fa5fcd8`)

Executed automatically by the harness after `check --final` (`3,000 coarse + 20,000 fine` full training via unmodified `train.py`, checkpoint save + `--start_checkpoint` resume, `render.py`, and `metrics.py`):

| Scene | Arm | Full Train Wall Time | Speedup | Resume OK | PSNR ↑ | MS-SSIM ↑ | SSIM ↑ | LPIPS-vgg ↓ | LPIPS-alex ↓ |
|---|---|---:|---:|:---:|---:|---:|---:|---:|---:|
| `bouncingballs` | Reference | `568.83 s` | `1.00×` | — | `40.795` | — | — | — | — |
| `bouncingballs` | Optimized (`r13.json`) | **`53.89 s`** | **`10.56×`** | ✅ | **`40.819`** (`+0.024`) | `0.9956` | `0.9945` | `0.0150` | `0.0055` |
| `lego` | Reference | `674.19 s` | `1.00×` | — | `25.044` | — | — | — | — |
| `lego` | Optimized (`r13.json`) | **`61.38 s`** | **`10.98×`** | ✅ | **`25.036`** (`−0.008`) | `0.9534` | `0.9376` | `0.0566` | `0.0384` |

## 2. Generalized 4-Scene Validation (HEAD: D-NeRF + HyperNeRF vrig)

Using the unified generalized codebase (`C ∈ {16, 32}`, `W ∈ {64, 128}`, `batch_size ∈ {1, 2}`) on 1 × NVIDIA A100-SXM4-80GB (PyTorch `2.14.1+cu130`, CUDA 13.0), full Ref vs Opt training, rendering, 5-metric evaluation, steady-state timing, and Default-OFF checks were executed across all 4 scenes (`results/hypernerf_gen/four_scene_summary.json`):

### Speed Summary

| Scene | Dataset / Config | Steady `N` | Ref Steady (`ms`) | Opt Steady (`ms`) | **Steady Speedup** | Ref Train (`s`) | Opt Train (`s`) | **E2E Speedup** | Default-OFF |
|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `bouncingballs` | D-NeRF (`3k+20k`, `bs=1`) | 28,099 | 24.582 | **1.444** | **17.02×** | 530.88 | **56.64** | **9.37×** | PASS |
| `lego` | D-NeRF (`3k+20k`, `bs=1`) | 95,348 | 30.364 | **2.248** | **13.51×** | 656.35 | **64.02** | **10.25×** | PASS |
| `broom2` | HyperNeRF (`3k+14k`, `bs=2`) | 67,972 | 57.901 | **5.110** | **11.33×** | 973.94 | **106.20** | **9.17×** | PASS |
| `vrig-3dprinter` | HyperNeRF (`3k+14k`, `bs=2`) | 142,021 | 78.481 | **8.615** | **9.11×** | 1285.33 | **165.45** | **7.77×** | PASS |

### Rendering Quality Summary (5 Metrics, Ref → Opt)

| Scene | Final Gaussians (Ref / Opt) | PSNR ↑ (Ref → Opt, Δ) | MS-SSIM ↑ (Ref → Opt) | SSIM ↑ (Ref → Opt) | LPIPS-vgg ↓ (Ref → Opt) | LPIPS-alex ↓ (Ref → Opt) |
|---|---:|---:|---:|---:|---:|---:|
| `bouncingballs` | 28,099 / 27,785 | `40.633 → 40.805` (**+0.171 dB**) | `0.9955 → 0.9955` | `0.9943 → 0.9945` | `0.0150 → 0.0146` | `0.0060 → 0.0054` |
| `lego` | 95,348 / 94,171 | `25.041 → 25.035` (`−0.006 dB`) | `0.9534 → 0.9534` | `0.9379 → 0.9381` | `0.0562 → 0.0562` | `0.0377 → 0.0380` |
| `broom2` | 94,222 / 90,488 | `22.045 → 22.019` (`−0.026 dB`) | `0.6903 → 0.6907` | `0.3677 → 0.3674` | `0.5548 → 0.5553` | `0.5448 → 0.5453` |
| `vrig-3dprinter` | 173,977 / 173,096 | `22.013 → 22.032` (**+0.019 dB**) | `0.8079 → 0.8084` | `0.7057 → 0.7060` | `0.3228 → 0.3227` | `0.2672 → 0.2665` |

- Cross-render sanity check (`broom2` checkpoint rendered by unmodified `reference/render.py` vs optimized `render.py`): `21.868629 dB` vs `21.868637 dB` (`8e-6 dB` difference).
