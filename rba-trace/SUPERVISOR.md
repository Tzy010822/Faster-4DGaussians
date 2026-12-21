# Supervisor Log: 4DGaussians (`wf-mxd04o6l-c3dd2c`)

- **Start (UTC)**: 2026-12-07 08:21 UTC
- **Node**: Colab `a100-80g` (NVIDIA A100-SXM4-80GB, 236 GB disk)
- **Engine / Model**: `agy` / `gemini-4-neon-high` (`effort=high`, `--native-goal`)
- **Budget**: `GOAL_TIMEOUT_MIN=360` (6h pure opt) + automatic `full-check` + `accept` (>=1.50x) + `real-path` (2-scene full 3k+20k train + resume + render + metrics)
- **Frozen Judge**: `bouncingballs` (`23.83 ms/step`, spread `1.04%`) + `lego` (`29.06 ms/step`, spread `2.25%`); Gate 2 1080 gates (`selftest ok`); Gate 3 8-seed 3-checkpoint window (`5400/5500/5600`) 3σ bounds.
- **Precision policy**: FP32 baseline; local TF32/BF16 (N2) allowed if passing Gate 2 + Gate 3 3σ across both scenes with no PSNR degradation.
- **Backup**: Every 30 min via WSL `<HOME>/projects/tzy_proj/rba_4dgs_backup/sync_backup.sh` (code + diff + WORK_LOG + check.json + trajectory).

## Timeline & Rule-Level Checks
- `08:21 UTC`: Launched `wf-mxd04o6l-c3dd2c`.
- `08:52 UTC`: Healthy (1800s, 396k tok, 0 resumes). R2 PASS **1.3956x** (N1, bb 1.4286x / lego 1.3634x, `ac43aff`). Disk 226G free, CU 98.89. WSL backup synced (34M).
- `09:22 UTC`: Healthy (3600s, 677k tok, 0 resumes). R3 PASS **3.6087x** (N1, custom CUDA HexPlane + Reg, `701c46e`); R4 PASS **4.8029x** (bb 4.2474x / lego 5.4311x, MegaAdam + fused W=64 MLP + local TF32, within 0.23σ on Gate 3, `36c0bc3`). Disk 226G free, CU 92.29. WSL backup synced (35M).
- `09:52 UTC`: Healthy (5400s, 1.19M tok, 0 resumes). R5 PASS **6.0562x** (bb 5.5227x / lego 6.6413x, custom CUDA rasterizer tight ellipse culling + max-contrib early start + warp-reduced bwd, within 1.31σ on Gate 3, `8de4da2`). R6 (`r6_fused_tail`) in progress. Disk 226G free, CU 85.67. WSL backup synced (36M).
- `10:22 UTC`: Healthy (7200s, 1.47M tok, 0 resumes). R6 PASS **8.4771x** (`80dd2fd`); R7 PASS **9.1421x** (bb 8.6221x / lego 9.6936x, within 0.97σ on Gate 3, pure IEEE FP32 rasterizer v2 + bitmask dup + heavy-first tile sort + 8x4 warps + coalesced half-warp bwd + fast deform heads, `3913c4c`). Disk 226G free. WSL backup synced (37M).
- `10:52 UTC`: Healthy (9000s, 1.93M tok, 0 resumes). R8 PASS **10.0338x** (bb 9.3463x / lego 10.7719x, within 1.10σ on Gate 3, 8-bit warp AABB ballot skip + 4-CTA bwd + split coalesced SH/Cov2D bwd + O(H) ellipse + persistent workspace + unified HexPlane+MLP+Act autograd, `614e39a`). R9 in progress. Disk 226G free, CU 72.54. WSL backup synced (38M).
- `11:22 UTC`: Healthy (10793s, 2.35M tok, 0 resumes). R9 (`r9_cpp_autograd`) PASS **11.644x**! FINAL.json -> configs/r9.json. Disk 226G free, CU 65.94. WSL backup synced (38M).
- `12:14 UTC`: Healthy (13861s, 3.47M tok, 0 resumes). R10 (`r10_direct_grad`, `c160fef`) PASS **13.4115x**! FINAL.json -> configs/r10.json. Disk 226G free, CU 53.89. WSL backup synced (40M).
- `12:14 UTC`: Sent rule-level steer reminder to log R9 & R10 in WORK_LOG.md.
- `12:44 UTC`: Healthy (15662s, 3.76M tok, 0 resumes). WORK_LOG updated with R9 & R10. Best PASS **13.4115x** (R10 `c160fef`). R11 (`r11_raster_v5`) running on GPU. Disk 226G free, CU 47.34. WSL backup synced (40M).
- `13:14 UTC`: Healthy (17462s, 4.07M tok, 0 resumes). R11 (`8b59915`, raster v5) + R12 (`6416893`, persistent TF32 Tensor-Core fused Deformation MLP + 3 heads + activations fwd & bwd) PASS **14.5675x**! FINAL.json -> configs/r12.json. Disk 226G free, CU 40.78. WSL backup synced (41M).
- `14:21 UTC`: Reached 6h00m wall-clock budget (agent completed R13 14.7515x + plateau audit before 7 consecutive internalServerError backoffs on 4.24M-token thread). Cancelled retry loop and running official contract.json 4-step verification.
- `14:32 UTC`: All 4 official `contract.json` checks PASSED:
  - `harness-unchanged`: 6/6 OK
  - `full-check` (`check --final`, `ref->cand->ref`): **PASS 14.9307x** (N1, `configs/r13.json`, `6416893`)
  - `accept.py 4dgs 1.5`: PASS (zero judge changes)
  - `real-path` (full 3k+20k train + resume + render + metrics): `bouncingballs` 53.89s (10.56x vs 568.83s, PSNR 40.819 vs 40.795); `lego` 61.38s (10.98x vs 674.19s, PSNR 25.036 vs 25.044); both `resume_ok=true`.
- `15:13 UTC`: Real-dataset OOD validation on **HyperNeRF `vrig/broom2`** (`3k+14k`, unmodified `6416893` with `OPT_FUSED_HEXPLANE=0` for `C=16/3-scale` fallback):
  - `Opt`: 464.96s (PSNR 22.079, MS-SSIM 0.6919, SSIM 0.3683, LPIPS-vgg 0.5540, LPIPS-alex 0.5435)
  - `Ref`: 992.99s (PSNR 22.048, MS-SSIM 0.6903, SSIM 0.3673, LPIPS-vgg 0.5555, LPIPS-alex 0.5451)
  - OOD end-to-end training speedup: **2.1356x** with all 6 quality metrics slightly better than Ref.
