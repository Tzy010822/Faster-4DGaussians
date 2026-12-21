# `4dgs` — ResearchBoost-Agent Optimization Trace

*Exported with `goal/export_case_trace.sh` (`schema: rba-trace@1`). Host paths, private IPs, and API tokens/credentials have been automatically stripped.*

## Run Summary

| Field | Value |
|---|---|
| **Task** | `4dgs` |
| **Agent engine(s)** | `agy` (Antigravity CLI via `clawo`) |
| **Model(s)** | `gemini-4-neon-high` (`effort=high`) |
| **Final check verdict** | `PASS` (`final=True`, dtype trace `N1` / actual **Tier `N2`**, speedup **14.7124×** steady-state) |
| **Frozen `evaluator_sha256`** | `55075248150458194c5926f5c3e43dee0073616b4772dc142f172fbb5780a8d2` |
| **Candidate `source_digest`** | `fb72ba4f52ff85c0bc1abd2a133b54f6997149a9f2e4ca9419f5e5bb8fc3b93a` |
| **Session files exported** | `0` *(2026-12-07 ephemeral Colab VM reclaimed before `export_case_trace.sh`; `clawo` thread `6420c15d-69e0-42e9-99fa-957d739a6976`)* |
| **Tokens used (`clawo_workflow.json`)** | `4,237,345` |
| **Session wall span (`clawo_workflow.json`)** | `312.1 min` (`18,728 s`, `7` resumes, `2026-12-07T08:21Z → 14:20Z`) |
| **Reported API cost (`clawo_workflow.json`)** | `$44.01` |

## Included Artifacts

- `work_log`: [`WORK_LOG.md`](WORK_LOG.md)
- `supervisor`: [`SUPERVISOR.md`](SUPERVISOR.md)
- `clawo_workflow`: [`clawo_workflow.json`](clawo_workflow.json)
- `final_check`: [`../results/final_check/check.json`](../results/final_check/check.json) *(kept at canonical path so `verify_case.py` resolves Gate 3 trajectories)*
- `judge_manifest`: [`../judge.sha256`](../judge.sha256) *(49/49 match at repo root)*
- `final_pointer`: [`FINAL.json`](FINAL.json)

## Round Timeline (`WORK_LOG.md`: 17 entries, 3 failed/reverted)

| # | Section | Outcome | Max Speedup Mentioned |
|---:|---|---|---:|
| 1 | Round 0 — Baseline Profile (`runs/r0_baseline/prof`) | `baseline` | — |
| 2 | Round 1 — GPU-Resident Cameras & Sync-Free Training Loop (`OPT_GPU_CAMERAS`, `OPT_NO_SYNC_LOOP`) | `pass` | — |
| 3 | Round 2 — Dead Computation Elimination & FusedAdam (`OPT_CLEAN_DEFORM`, `OPT_FUSED_ADAM`) | `pass` | — |
| 4 | Round 3 — Fused CUDA HexPlane & Multi-Plane Regularization (`OPT_FUSED_HEXPLANE`, `OPT_FUSED_REGULATION`) | `pass` | — |
| 5 | Round 4 — Single-Launch MegaAdam & Fused Deformation MLP (`OPT_MEGA_ADAM`, `OPT_DEFORM_MLP`, `OPT_MLP_TF32`) | `failed_or_reverted` | — |
| 6 | Round 5 — Custom Fast Gaussian Rasterizer (`OPT_FAST_RASTER`) | `pass` | — |
| 7 | Round 6 — Fused Tail Ops, Zero-Launch Memset, Fast C++ MegaAdam, HexPlane v2 & Zero-Copy Split SH (`OPT_FUSED_TAIL`, `OPT_ZERO_COPY_SH`) | `pass` | 108.00× |
| 8 | Round 7 — Fast Rasterizer v2, Contiguous Cameras & Zero-Spill Deform Heads Bwd (`OPT_FAST_RASTER_V2`) | `failed_or_reverted` | 216.00× |
| 9 | Round 8 — Fast Rasterizer v3 & Unified HexPlane+MLP+Act Pipeline (`OPT_FAST_RASTER_V3`, `OPT_FUSED_PIPELINE`) | `pass` | 16.00× |
| 10 | Round 9 — HexPlane v3 Bandwidth/Tiling & Pure C++ Autograd (`OPT_FUSED_HEXPLANE_V3`, `OPT_CPP_AUTOGRAD`) | `pass` | 32.00× |
| 11 | Round 10 — Warp-Independent Rasterizer v4, Low-Reg HexPlane Bwd v4, Direct-Grad C++ Autograd & Persistent C++ Plans (`OPT_FAST_RASTER_V4`, `OPT_HEXPLANE_BWD_V4`, `OPT_DIRECT_GRAD`) | `pass` | 16.00× |
| 12 | Round 11 — Fast Rasterizer v5 (`OPT_FAST_RASTER_V5`) | `pass` | 16.00× |
| 13 | Round 12 — Persistent TF32 Tensor-Core Fused Deformation MLP + Heads + Activations (`OPT_FUSED_MLP_TC`) | `pass` | 64.00× |
| 14 | Round 13 — SFU Fast Math (`__expf` / `__fdividef`) Re-enabled on Rasterizer v5 (`OPT_RASTER_FAST_EXP`) | `pass` | — |
| 15 | Real-Path Compatibility Smoke Test (R12, `configs/r12.json` & Default-OFF) | `pass` | — |
| 16 | Final Kernel-Utilization Plateau Audit (Round 12, A100-SXM4-80GB, Peak BW = 2.04 TB/s) | `failed_or_reverted` | 64.00× |
| 17 | Summary | `note` | 32.00× |

## Sanitization Audit

- **Redactions applied**: `{"path:exact": 1}`
- **Residual secret self-check**: `0 hits` (`PASS`)
