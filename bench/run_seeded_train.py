"""Non-intrusive runner for <tree>/train.py used by bench.py for timing, profiling, and Gate 3 trajectories."""
import glob
import json
import os
from pathlib import Path
import random
import runpy
import sys
import sysconfig
import time
import numpy as np
import torch


def main():
    tree = str(Path(os.environ["BENCH_TREE"]).resolve())
    if tree not in sys.path:
        sys.path.insert(0, tree)
    ext = sysconfig.get_config_var("EXT_SUFFIX")
    for sub in ("depth-diff-gaussian-rasterization", "simple-knn"):
        sub_dir = os.path.join(tree, "submodules", sub)
        if glob.glob(os.path.join(sub_dir, "*", f"*{ext}")) and sub_dir not in sys.path:
            sys.path.insert(0, sub_dir)

    os.chdir(tree)

    seed_str = os.environ.get("BENCH_SEED")
    if seed_str is not None:
        seed = int(seed_str)
        import utils.general_utils as gu
        _orig_safe_state = gu.safe_state

        def _seeded_safe_state(silent):
            _orig_safe_state(silent)
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

        gu.safe_state = _seeded_safe_state

    timing_out = os.environ.get("BENCH_TIMING_OUT")
    warmup_iter = int(os.environ.get("BENCH_WARMUP_ITER", "-1"))
    expected_steps = int(os.environ.get("BENCH_EXPECTED_STEPS", "0"))
    profile_out = os.environ.get("BENCH_PROFILE_OUT")
    profile_start_iter = int(os.environ.get("BENCH_PROFILE_START_ITER", "-1"))
    profile_end_iter = int(os.environ.get("BENCH_PROFILE_END_ITER", "-1"))

    state = {
        "t_proc_start": time.perf_counter(),
        "t_steady_start": None,
        "steps_seen": 0,
        "prof": None,
        "prof_active": False,
    }

    if timing_out or profile_out:
        from scene.gaussian_model import GaussianModel
        _orig_update_lr = GaussianModel.update_learning_rate

        def _hooked_update_lr(self, iteration):
            state["steps_seen"] += 1
            if timing_out and iteration == warmup_iter and state["t_steady_start"] is None:
                torch.cuda.synchronize()
                state["t_steady_start"] = time.perf_counter()
            if profile_out:
                if iteration == profile_start_iter and not state["prof_active"]:
                    torch.cuda.synchronize()
                    prof = torch.profiler.profile(
                        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                        record_shapes=True,
                        profile_memory=True,
                    )
                    prof.__enter__()
                    state["prof"] = prof
                    state["prof_active"] = True
                elif iteration == profile_end_iter and state["prof_active"]:
                    torch.cuda.synchronize()
                    state["prof"].__exit__(None, None, None)
                    state["prof_active"] = False
            return _orig_update_lr(self, iteration)

        GaussianModel.update_learning_rate = _hooked_update_lr

    sys.argv = [os.path.join(tree, "train.py")] + sys.argv[1:]
    try:
        runpy.run_path(os.path.join(tree, "train.py"), run_name="__main__")
    finally:
        if state["prof_active"] and state["prof"] is not None:
            torch.cuda.synchronize()
            state["prof"].__exit__(None, None, None)
            state["prof_active"] = False

    torch.cuda.synchronize()
    t_proc_end = time.perf_counter()

    if timing_out:
        steady_sec = (t_proc_end - state["t_steady_start"]) if state["t_steady_start"] is not None else None
        rec = {
            "wall_sec": round(t_proc_end - state["t_proc_start"], 4),
            "steady_sec": round(steady_sec, 4) if steady_sec is not None else None,
            "steps_seen": state["steps_seen"],
            "expected_steps": expected_steps,
            "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1e6, 2),
        }
        Path(timing_out).parent.mkdir(parents=True, exist_ok=True)
        Path(timing_out).write_text(json.dumps(rec, indent=2) + "\n")

    if profile_out and state["prof"] is not None:
        out_dir = Path(profile_out)
        out_dir.mkdir(parents=True, exist_ok=True)
        state["prof"].export_chrome_trace(str(out_dir / "trace.json.gz"))
        table = state["prof"].key_averages().table(sort_by="cuda_time_total", row_limit=40)
        (out_dir / "profile_summary.txt").write_text(table + "\n")


if __name__ == "__main__":
    main()
