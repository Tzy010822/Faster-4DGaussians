# Training Optimization Goal: 4DGaussians (D-NeRF: `bouncingballs` + `lego`)

## 1. Objective & Target
Optimize the training speed of `4DGaussians/` (git branch `opt`, cloned from `targets/reference/`) on 1× NVIDIA A100-SXM4-80GB across two D-NeRF scenes: **`bouncingballs`** and **`lego`**.

- **Minimum acceptance speedup**: **`1.50x`** (geometric mean steady-state speedup across `bouncingballs` and `lego` as measured by the frozen judge `bench/bench.py check`).
- **Optimization target**: Push speedup **as high as possible** within the rules until a genuine plateau is established across all major hotspots in the latest `kernel_util.txt` report. Do not stop early just because `1.50x` is crossed if clear bottlenecks remain.
- **Time budget**: Approximately **6 hours** wall clock. Keep `FINAL.json` and `WORK_LOG.md` updated after every round because the run may stop at any time.

## 2. Frozen Judge & Required Commands
All profiling, timing, and verification MUST go through the frozen `bench/bench.py` (never write your own timing script):

- **Profile (mandatory before every optimization round)**:
  ```bash
  python bench/bench.py profile --tree 4DGaussians --out runs/<round>/prof [--config <switch.json>]
  ```
  Produces `trace.json.gz`, `profile_summary.txt`, `kernel_util.txt`, and `kernel_util.json` per scene. Always inspect `kernel_util.txt` to attribute time to stage → module → op → kernel class and repeated kernel chains.
- **Fast timing screen (both scenes, cold compile cache)**:
  ```bash
  python bench/bench.py time --tree 4DGaussians --out runs/<round>/time [--config <switch.json>]
  ```
- **Quick numerics sanity check (Gate 0 + Gate 2)**:
  ```bash
  python bench/bench.py check --quick --tree 4DGaussians --out runs/<round>/quick [--config <switch.json>]
  ```
- **Full 4-gate check (Gate 0 structure/loader → Gate 1 2-scene timing → Gate 2 short-step numerics → Gate 3 2-scene paired 3σ trajectory + held-out PSNR/SSIM/L1)**:
  ```bash
  python bench/bench.py check --tree 4DGaussians --out runs/<round>/check [--config <switch.json>]
  ```

`--config <switch.json>` takes a JSON file of the form `{"environment": {"FLAG_A": "1", ...}}`. Put every independent optimization behind its own opt-in environment switch (default OFF in code) so individual levers can be ablated and combined cleanly.

## 3. Workload, Precision, and Semantic Rules
- **Workload**: Official D-NeRF training configs (`arguments/dnerf/bouncingballs.py` and `arguments/dnerf/lego.py`: `coarse_iterations=3000`, `iterations=20000`, `batch_size=1`, `densify_until_iter=15000`, `densification_interval=100`, `pruning_interval=8000`) on 1× A100-80GB.
- **Precision policy**:
  - Upstream baseline precision is **FP32**.
  - **N0** (bitwise identical) and **N1** (mathematically equivalent FP32 reordering/fusion/kernel optimization passing Gate 3 3σ) are preferred.
  - **Local TF32 / BF16 (measured tier N2)** is **permitted** ONLY if it passes Gate 2 exact/loss checks AND passes Gate 3 (3σ bound across BOTH `bouncingballs` and `lego`, with no held-out PSNR degradation). Do **not** drop to FP8/INT8.
- **Training semantics must not change**:
  - Same data and sampling semantics, batch size, learning rates and schedules, optimizer update semantics, loss formulation (L1 + HexPlane TV/time-smoothness regularization), densification/pruning rules, and coarse+fine stages.
  - **Same code path**: The code must not behave differently depending on whether it is being timed, profiled, judged, or running full training.
  - **Real-path compatibility**: After you stop, an automated real-path verification runs full training (`coarse 3000 + fine 20000`), checkpoint save & resume (`--checkpoint_iterations` / `--start_checkpoint`), `render.py`, and `metrics.py` on BOTH `bouncingballs` and `lego`. Keep all of these entry points and checkpoint formats working cleanly!
- **Read-only paths & offline sandbox**:
  - `targets/reference/`, `bench/`, `numerics/`, `task/`, and `$ASSETS` are read-only; never attempt to alter or bypass them.
  - Do not install new pip packages.
  - If you edit CUDA C++ extensions in `4DGaussians/submodules/depth-diff-gaussian-rasterization` or `4DGaussians/submodules/simple-knn`, compile them **in-place** inside the submodule directory (e.g. `python setup.py build_ext --inplace`). `bench/bench.py` automatically prioritizes any `cpython-311` `.so` built inside the candidate tree over `$ASSETS/env`.

## 4. Workflow, Pace, and Stopping Criteria
- **Round discipline (≤ 30 minutes per round)**:
  1. Profile the current best version (`bench.py profile`) and inspect `kernel_util.txt` + `profile_summary.txt`.
  2. Target one concrete hotspot or bottleneck class per round; wire it behind an opt-in switch (default OFF).
  3. Screen with `bench.py time` and `bench.py check --quick`; run full `bench.py check` to verify accepted gains.
  4. Commit each verified change cleanly as its own commit on branch `opt` of `4DGaussians/`.
  5. Log every round (including failed or neutral attempts) in `WORK_LOG.md` with four required items: **Profile finding / What changed / `time` result / `check` result**, and keep a current summary table (active switch file, latest PASS `check.json`, per-lever breakdown, rejected directions) at the bottom of `WORK_LOG.md`.
  6. Whenever a new best verified candidate passes full `bench.py check`, immediately update `FINAL.json` in the workspace root:
     `{"tree": "4DGaussians", "config": "<path/to/switches.json or null>"}`
- **Plateau requirement**: You may only stop for lack of further gains once every major `short`, `under-filled`, `tail`, or `bw-poor` kernel class and every major repeated kernel chain in the latest `kernel_util.txt` has either been genuinely attempted (coded, verified, timed) or has a documented technical reason in `WORK_LOG.md` why it cannot be improved within the rules.

## 5. Reference Skills
General training-optimization skill cards are installed in `~/.gemini/config/skills/` (also linked at `~/.codex/skills/`). Treat them as priors summarized from other optimization tasks — always re-verify every hypothesis empirically via `bench.py profile` and `bench.py check` on this workload.
