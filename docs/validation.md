# End-to-End Training & Quality Validation

## 1. D-NeRF Real-Path Validation (Frozen Harness `real-path.sh`, Judged Commit `fa5fcd8`)

Executed automatically by the harness after `check --final` (`3,000 coarse + 20,000 fine` full training via unmodified `train.py`, checkpoint save + `--start_checkpoint` resume, `render.py`, and `metrics.py`; full-run A100 E2E speedup **~9.4–11.0×** vs **14.71×** steady-state `steps 5101–5700`):

| Scene | Arm | Full Train Wall Time | E2E Speedup | Resume OK | PSNR ↑ | MS-SSIM ↑ | SSIM ↑ | LPIPS-vgg ↓ | LPIPS-alex ↓ |
|---|---|---:|---:|:---:|---:|---:|---:|---:|---:|
| `bouncingballs` | Reference | `568.83 s` | `1.00×` | — | `40.795` | — | — | — | — |
| `bouncingballs` | Optimized (`r13.json`) | **`53.89 s`** | **`10.56×`** | ✅ | **`40.819`** (`+0.024`) | `0.9956` | `0.9945` | `0.0150` | `0.0055` |
| `lego` | Reference | `674.19 s` | `1.00×` | — | `25.044` | — | — | — | — |
| `lego` | Optimized (`r13.json`) | **`61.38 s`** | **`10.98×`** | ✅ | **`25.036`** (`−0.008`) | `0.9534` | `0.9376` | `0.0566` | `0.0384` |

## 2. Generalized 4-Scene Validation (HEAD: D-NeRF + HyperNeRF vrig — HyperNeRF Outside Frozen Judge)

Using the unified generalized codebase (`C ∈ {16, 32}`, `W ∈ {64, 128}`, `batch_size ∈ {1, 2}`) on 1 × NVIDIA A100-SXM4-80GB (PyTorch `2.14.1+cu130`, CUDA 13.0), full Ref vs Opt training, rendering, 5-metric evaluation, steady-state timing, and Default-OFF checks were executed across all 4 scenes ([`results/hypernerf_gen/four_scene_summary.json`](../results/hypernerf_gen/four_scene_summary.json)). **Note:** HyperNeRF benchmarks are outside the frozen D-NeRF judge; `broom2` reports the **3-run mean and spread** across 3 independent Ref vs Opt runs ([`results/hypernerf_gen/broom2_3run_results.json`](../results/hypernerf_gen/broom2_3run_results.json)).

### Speed Summary

| Scene | Dataset / Config | Steady `N` | Ref Steady (`ms`) | Opt Steady (`ms`) | **Steady Speedup** | Ref Train (`s`) | Opt Train (`s`) | **E2E Speedup** | Default-OFF |
|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `bouncingballs` | D-NeRF (`3k+20k`, `bs=1`) | 28,099 | 24.582 | **1.444** | **17.02×** | 530.88 | **56.64** | **9.37×** | PASS |
| `lego` | D-NeRF (`3k+20k`, `bs=1`) | 95,348 | 30.364 | **2.248** | **13.51×** | 656.35 | **64.02** | **10.25×** | PASS |
| `broom2` *(3-run mean)* | HyperNeRF (`3k+14k`, `bs=2`, outside judge) | 68,356 | 57.194 | **5.166** | **11.08×** *(10.62 / 11.33 / 11.29×)* | 975.11 | **107.08** | **9.11×** *(9.22 / 9.17 / 8.93×)* | PASS |
| `vrig-3dprinter` | HyperNeRF (`3k+14k`, `bs=2`, outside judge) | 142,021 | 78.481 | **8.615** | **9.11×** | 1285.33 | **165.45** | **7.77×** | PASS |

### Rendering Quality Summary (5 Metrics, Ref → Opt)

| Scene | Final Gaussians (Ref / Opt) | PSNR ↑ (Ref → Opt, Δ) | MS-SSIM ↑ (Ref → Opt) | SSIM ↑ (Ref → Opt) | LPIPS-vgg ↓ (Ref → Opt) | LPIPS-alex ↓ (Ref → Opt) |
|---|---:|---:|---:|---:|---:|---:|
| `bouncingballs` | 28,099 / 27,785 | `40.633 → 40.805` (**+0.171 dB**) | `0.9955 → 0.9955` | `0.9943 → 0.9945` | `0.0150 → 0.0146` | `0.0060 → 0.0054` |
| `lego` | 95,348 / 94,171 | `25.041 → 25.035` (`−0.006 dB`) | `0.9534 → 0.9534` | `0.9379 → 0.9381` | `0.0562 → 0.0562` | `0.0377 → 0.0380` |
| `broom2` *(3-run mean)* | 93,905 / 94,511 | `22.043 → 21.939` (`−0.104 dB`; *−0.094 / −0.026 / −0.191*) | `0.6897 → 0.6873` | `0.3673 → 0.3662` | `0.5558 → 0.5569` | `0.5462 → 0.5489` |
| `vrig-3dprinter` | 173,977 / 173,096 | `22.013 → 22.032` (**+0.019 dB**) | `0.8079 → 0.8084` | `0.7057 → 0.7060` | `0.3228 → 0.3227` | `0.2672 → 0.2665` |

### HyperNeRF `broom2` Per-Trial Breakdown (`broom2_3run_results.json`)

| Trial | Ref Steady (`ms`) | Opt Steady (`ms`) | Steady Speedup | Ref Train (`s`) | Opt Train (`s`) | E2E Speedup | Ref PSNR | Opt PSNR | ΔPSNR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Trial 1 | `57.048` | `5.372` | `10.62×` | `981.88` | `106.50` | `9.22×` | `21.963` | `21.869` | `−0.094 dB` |
| Trial 2 | `57.901` | `5.110` | `11.33×` | `973.94` | `106.20` | `9.17×` | `22.045` | `22.019` | `−0.026 dB` |
| Trial 3 | `56.632` | `5.017` | `11.29×` | `969.51` | `108.54` | `8.93×` | `22.121` | `21.929` | `−0.191 dB` |
| **Mean ± SD** | `57.194 ± 0.647` | `5.166 ± 0.184` | **`11.08 ± 0.40×`** | `975.11 ± 6.26` | `107.08 ± 1.27` | **`9.11 ± 0.15×`** | `22.043` | `21.939` | **`−0.104 ± 0.083 dB`** |

- Cross-render sanity check (`broom2` checkpoint rendered by unmodified `reference/render.py` vs optimized `render.py`): `21.868629 dB` vs `21.868637 dB` (`8e-6 dB` difference).
