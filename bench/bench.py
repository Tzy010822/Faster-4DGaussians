"""Frozen benchmark & four-gate judge for hustvl/4DGaussians on D-NeRF (bouncingballs + lego)."""
import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

WS = Path(__file__).resolve().parent.parent
BENCH_DIR = Path(__file__).resolve().parent
TASK_DIR = WS / "task"
REF_TREE = WS / "targets" / "reference"
ASSETS = Path(os.environ.get("ASSETS", str(WS.parent / "assets")))
DATA_ROOT = ASSETS / "data" / "dnerf"
CKPT_ROOT = ASSETS / "checkpoints"

SCENES = ["bouncingballs", "lego"]
TIMING_START_ITER = 5000
TIMING_WARMUP_STEPS = 100
TIMING_MEASURED_STEPS = 600
TIMING_END_ITER = TIMING_START_ITER + TIMING_WARMUP_STEPS + TIMING_MEASURED_STEPS  # 5700

TRAJ_START_ITER = 5000
TRAJ_STEPS = 600
TRAJ_END_ITER = TRAJ_START_ITER + TRAJ_STEPS  # 5600
TRAJ_SEEDS = [0, 1, 2, 3, 4, 5, 6, 7]
TRAJ_WINDOW_ITERS = [5400, 5500, 5600]
TRAJ_CHECK_SEEDS = [0, 1]
TRAJ_SIGMA_K = 3.0


def evaluator_sha256():
    h = hashlib.sha256()
    for top in (WS / "bench", WS / "numerics"):
        if not top.is_dir():
            continue
        for f in sorted(top.rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts:
                h.update(str(f.relative_to(WS)).encode())
                h.update(f.read_bytes())
    return h.hexdigest()



SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "build", "output"}


def tree_digest(tree):
    root = Path(tree).resolve()
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        rel = p.relative_to(root)
        if set(rel.parts) & SKIP_DIRS:
            continue
        if p.name.endswith((".pyc", ".so", ".o")):
            continue
        h.update(rel.as_posix().encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def load_switch_env(config_path):
    if not config_path:
        return {}
    cfg = json.loads(Path(config_path).read_text())
    env_map = cfg.get("environment") or {}
    out = {}
    for k, v in env_map.items():
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(k)):
            raise ValueError(f"invalid switch env key: {k!r}")
        out[str(k)] = str(v)
    return out


def base_env(extra=None, cold_cache_dir=None):
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{WS}:{env.get('PYTHONPATH', '')}".rstrip(":")
    env["PYTHONUNBUFFERED"] = "1"
    if cold_cache_dir is not None:
        c = Path(cold_cache_dir)
        for sub in ("inductor", "triton", "cuda_cache"):
            (c / sub).mkdir(parents=True, exist_ok=True)
        env["TORCHINDUCTOR_CACHE_DIR"] = str(c / "inductor")
        env["TRITON_CACHE_DIR"] = str(c / "triton")
        env["CUDA_CACHE_PATH"] = str(c / "cuda_cache")
    if extra:
        env.update(extra)
    return env


def write_short_cfg(path, tree, scene, iterations, coarse_iterations=3000):
    base_cfg = (Path(tree).resolve() / "arguments" / "dnerf" / f"{scene}.py").as_posix()
    Path(path).write_text(
        f"_base_ = {base_cfg!r}\n"
        f"OptimizationParams = dict(coarse_iterations={int(coarse_iterations)}, iterations={int(iterations)})\n"
    )


def _extract_structure(tree):
    p = Path(tree) / "train.py"
    if not p.is_file():
        return {"ok": False, "error": f"missing {p}"}
    try:
        mod = ast.parse(p.read_text())
    except SyntaxError as e:
        return {"ok": False, "error": f"SyntaxError in train.py: {e}"}
    fn_names = {n.name for n in mod.body if isinstance(n, ast.FunctionDef)}
    missing = sorted({"scene_reconstruction", "training", "prepare_output_and_logger", "training_report"} - fn_names)
    if missing:
        return {"ok": False, "error": f"train.py missing required functions: {missing}"}
    has_main_training = any(
        isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == "training"
        for node in mod.body if isinstance(node, ast.If) for sub in ast.walk(node)
    )
    if not has_main_training:
        return {"ok": False, "error": "train.py __main__ block no longer calls training()"}
    return {"ok": True, "functions": sorted(fn_names)}


def compute_loader_digest(tree, extra_env=None):
    code = r"""
import glob, hashlib, json, os, random, sys, sysconfig
from argparse import ArgumentParser
import numpy as np
import torch

tree = os.environ["BENCH_TREE"]
data_root = os.environ["BENCH_DATA_ROOT"]
scenes = json.loads(os.environ["BENCH_SCENES"])
if tree not in sys.path:
    sys.path.insert(0, tree)
ext = sysconfig.get_config_var("EXT_SUFFIX")
for sub in ("depth-diff-gaussian-rasterization", "simple-knn"):
    sub_dir = os.path.join(tree, "submodules", sub)
    if glob.glob(os.path.join(sub_dir, "*", f"*{ext}")) and sub_dir not in sys.path:
        sys.path.insert(0, sub_dir)
os.chdir(tree)

import mmcv
from arguments import ModelParams, ModelHiddenParams
from utils.params_utils import merge_hparams
from scene import Scene, GaussianModel

out = {}
for scene_name in scenes:
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    parser = ArgumentParser()
    lp = ModelParams(parser); hp = ModelHiddenParams(parser)
    parser.add_argument("--configs", type=str, default="")
    args = parser.parse_args(["-s", os.path.join(data_root, scene_name),
                              "--configs", os.path.join(tree, "arguments", "dnerf", f"{scene_name}.py")])
    args = merge_hparams(args, mmcv.Config.fromfile(args.configs))
    dataset = lp.extract(args); hyper = hp.extract(args)
    dataset.model_path = "/tmp/loader_check_dummy"
    g = GaussianModel(dataset.sh_degree, hyper)
    s = Scene(dataset, g, load_coarse=None)
    h = hashlib.sha256()
    for split, cams in (("train", s.getTrainCameras()), ("test", s.getTestCameras())):
        h.update(f"{split}:{len(cams)}".encode())
        for i in range(0, len(cams), max(1, len(cams) // 10)):
            c = cams[i]
            h.update(f"{c.uid}:{c.time:.6f}:{c.image_width}x{c.image_height}".encode())
            h.update(c.original_image.detach().cpu().contiguous().numpy().tobytes())
            h.update(c.world_view_transform.detach().cpu().contiguous().numpy().tobytes())
    out[scene_name] = h.hexdigest()
print("LOADER_DIGEST=" + json.dumps(out, sort_keys=True))
"""
    env = base_env(extra_env)
    env["BENCH_TREE"] = str(Path(tree).resolve())
    env["BENCH_DATA_ROOT"] = str(DATA_ROOT)
    env["BENCH_SCENES"] = json.dumps(SCENES)
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"loader check failed:\n{res.stderr[-2000:]}")
    for line in res.stdout.splitlines():
        if line.startswith("LOADER_DIGEST="):
            return json.loads(line.split("=", 1)[1])
    raise RuntimeError(f"no LOADER_DIGEST in output:\n{res.stdout[-1000:]}\n{res.stderr[-1000:]}")


def gate0_check(tree, extra_env=None):
    struct = _extract_structure(tree)
    if not struct["ok"]:
        return {"ok": False, "status": "ERROR", "structure": struct}
    try:
        digests = compute_loader_digest(tree, extra_env)
    except Exception as e:
        return {"ok": False, "status": "ERROR", "structure": struct, "loader_error": str(e)}
    frozen_path = TASK_DIR / "loader_digest.json"
    if frozen_path.is_file():
        want = json.loads(frozen_path.read_text())
        if digests != want:
            return {"ok": False, "status": "INCORRECT", "structure": struct, "loader_got": digests, "loader_want": want}
    return {"ok": True, "status": "PASS", "structure": struct, "loader_digest": digests}


def run_one_timing(tree, scene, out_dir, extra_env=None, tag="cand"):
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="bench_t_") as td:
        td = Path(td)
        cfg_path = td / f"{scene}_timing.py"
        write_short_cfg(cfg_path, tree, scene, iterations=TIMING_END_ITER)
        timing_json = out_dir / f"timing_{tag}_{scene}.json"
        env = base_env(extra_env, cold_cache_dir=td / "cache")
        env["BENCH_TREE"] = str(Path(tree).resolve())
        env["BENCH_SEED"] = "0"
        env["BENCH_TIMING_OUT"] = str(timing_json)
        env["BENCH_WARMUP_ITER"] = str(TIMING_START_ITER + TIMING_WARMUP_STEPS + 1)
        env["BENCH_EXPECTED_STEPS"] = str(TIMING_WARMUP_STEPS + TIMING_MEASURED_STEPS)
        cmd = [
            sys.executable, str(BENCH_DIR / "run_seeded_train.py"),
            "-s", str(DATA_ROOT / scene), "--port", "6299", "--expname", f"time_{tag}_{scene}",
            "--model_path", str(td / "model"), "--configs", str(cfg_path),
            "--start_checkpoint", str(CKPT_ROOT / scene / "chkpnt_fine_5000.pth"),
            "--test_iterations", "999999", "--save_iterations", "999999", "--quiet",
        ]
        res = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        (out_dir / f"timing_{tag}_{scene}.log").write_text(res.stdout)
        if res.returncode != 0:
            raise RuntimeError(f"timing failed for {tag}/{scene} (rc={res.returncode}):\n{res.stdout[-1500:]}")
        rec = json.loads(timing_json.read_text())
        if rec["steps_seen"] != rec["expected_steps"] or rec["steady_sec"] is None or rec["steady_sec"] <= 0:
            raise RuntimeError(f"invalid timing record for {tag}/{scene}: {rec}")
        rec["ms_per_step"] = round(rec["steady_sec"] * 1000.0 / TIMING_MEASURED_STEPS, 4)
        timing_json.write_text(json.dumps(rec, indent=2) + "\n")
        return rec


def geom_mean(vals):
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def run_gate2_record(tree, out_dir, extra_env=None):
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    kwargs = json.dumps({"tree": str(Path(tree).resolve()), "data_root": str(DATA_ROOT), "ckpt_root": str(CKPT_ROOT)})
    cmd = [
        sys.executable, "-m", "numerics", "record",
        "--adapter", "bench.adapter_4dgs:FourDGSAdapter", "--adapter-kwargs", kwargs,
        "--cases", str(BENCH_DIR / "cases.json"), "--out", str(out_dir),
        "--dtype-trace", "--sketch-dim", "4096",
    ]
    res = subprocess.run(cmd, cwd=str(WS), env=base_env(extra_env), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    (out_dir / "record.log").write_text(res.stdout)
    if res.returncode != 0:
        raise RuntimeError(f"numerics record failed:\n{res.stdout[-2000:]}")


def run_traj_seed(tree, scene, seed, out_dir, extra_env=None, tag="cand"):
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="bench_tr_") as td:
        td = Path(td)
        cfg_path = td / f"{scene}_traj.py"
        write_short_cfg(cfg_path, tree, scene, iterations=TRAJ_END_ITER)
        model_dir = td / "model"
        env = base_env(extra_env)
        env["BENCH_TREE"] = str(Path(tree).resolve())
        env["BENCH_SEED"] = str(seed)
        cmd_train = [
            sys.executable, str(BENCH_DIR / "run_seeded_train.py"),
            "-s", str(DATA_ROOT / scene), "--port", "6298", "--expname", f"traj_{tag}_{scene}_s{seed}",
            "--model_path", str(model_dir), "--configs", str(cfg_path),
            "--start_checkpoint", str(CKPT_ROOT / scene / "chkpnt_fine_5000.pth"),
            "--test_iterations", "999999",
            "--save_iterations", *[str(x) for x in TRAJ_WINDOW_ITERS], "--quiet",
        ]
        res = subprocess.run(cmd_train, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        (out_dir / f"{scene}_s{seed}_train.log").write_text(res.stdout)
        if res.returncode != 0:
            raise RuntimeError(f"traj train failed for {scene} s{seed}:\n{res.stdout[-1500:]}")

        manifest_path = out_dir / f"{scene}_s{seed}.r0.json"
        cmd_eval = [
            sys.executable, str(BENCH_DIR / "eval_traj_model.py"),
            "--tree", str(Path(tree).resolve()), "--scene", scene,
            "--data-root", str(DATA_ROOT), "--model-path", str(model_dir),
            "--iterations", ",".join(str(x) for x in TRAJ_WINDOW_ITERS),
            "--seed", str(seed), "--case-name", f"{scene}_s{seed}", "--out", str(manifest_path),
        ]
        res2 = subprocess.run(cmd_eval, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        (out_dir / f"{scene}_s{seed}_eval.log").write_text(res2.stdout)
        if res2.returncode != 0:
            raise RuntimeError(f"traj eval failed for {scene} s{seed}:\n{res2.stdout[-1500:]}")
        return json.loads(manifest_path.read_text())


def cmd_loader(a):
    print(json.dumps(compute_loader_digest(a.tree), indent=2, sort_keys=True))


def cmd_time(a):
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    extra_env = load_switch_env(a.config)
    frozen = json.loads((TASK_DIR / "baseline_timing.json").read_text())
    per_scene, speedups = {}, []
    for scene in SCENES:
        cand = run_one_timing(a.tree, scene, out, extra_env=extra_env, tag="cand")
        ref_sec = frozen["scenes"][scene]["steady_sec_mean"]
        sp = ref_sec / cand["steady_sec"]
        speedups.append(sp)
        per_scene[scene] = {
            "ref_steady_sec": ref_sec, "cand_steady_sec": cand["steady_sec"],
            "cand_wall_sec": cand["wall_sec"], "cand_ms_per_step": cand["ms_per_step"],
            "peak_vram_mb": cand["peak_vram_mb"], "speedup": round(sp, 4),
        }
    summary = {"tree": a.tree, "config": a.config, "speedup": round(geom_mean(speedups), 4),
               "per_scene": per_scene, "evaluator_sha256": evaluator_sha256()}
    (out / "time.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def cmd_profile(a):
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    extra_env = load_switch_env(a.config)
    scenes = [a.scene] if a.scene else SCENES
    for scene in scenes:
        s_out = out / scene
        s_out.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="bench_prof_") as td:
            td = Path(td)
            warmup = 15
            prof_end = TIMING_START_ITER + warmup + a.iters
            cfg_path = td / f"{scene}_prof.py"
            write_short_cfg(cfg_path, a.tree, scene, iterations=prof_end + 2)
            env = base_env(extra_env)
            env["BENCH_TREE"] = str(Path(a.tree).resolve())
            env["BENCH_SEED"] = "0"
            env["BENCH_PROFILE_OUT"] = str(s_out)
            env["BENCH_PROFILE_START_ITER"] = str(TIMING_START_ITER + warmup + 1)
            env["BENCH_PROFILE_END_ITER"] = str(prof_end + 1)
            cmd = [
                sys.executable, str(BENCH_DIR / "run_seeded_train.py"),
                "-s", str(DATA_ROOT / scene), "--port", "6297", "--expname", f"prof_{scene}",
                "--model_path", str(td / "model"), "--configs", str(cfg_path),
                "--start_checkpoint", str(CKPT_ROOT / scene / "chkpnt_fine_5000.pth"),
                "--test_iterations", "999999", "--save_iterations", "999999", "--quiet",
            ]
            res = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            (s_out / "profile.log").write_text(res.stdout)
            if res.returncode != 0:
                raise RuntimeError(f"profile failed for {scene}:\n{res.stdout[-1500:]}")
            trace_gz = s_out / "trace.json.gz"
            if trace_gz.is_file():
                ku = subprocess.run(
                    [sys.executable, str(BENCH_DIR / "kernel_util.py"), str(trace_gz),
                     "--json", str(s_out / "kernel_util.json")],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                )
                (s_out / "kernel_util.txt").write_text(ku.stdout)
                print(f"=== PROFILE {scene} ===")
                print("\n".join(ku.stdout.splitlines()[:45]))


def cmd_check(a):
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if a.final and not (TASK_DIR / "final-evaluation").is_file():
        sys.exit("ERROR: --final requires ws/task/final-evaluation marker (written outside sandbox by judge.sh)")

    extra_env = load_switch_env(a.config)
    report = {
        "schema": "bench-check@1", "tree": a.tree, "config": a.config,
        "final": bool(a.final), "quick": bool(a.quick), "n1": bool(a.n1),
        "skip_timing": bool(a.skip_timing), "evaluator_sha256": evaluator_sha256(), "source_digest": tree_digest(a.tree),
        "status": "ERROR", "measured_tier": None, "performance": None, "gates": {},
    }

    def finish(status, reason=None):
        report["status"] = status
        if reason:
            report["reason"] = reason
        (out / "check.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({
            "status": report["status"], "reason": report.get("reason"),
            "measured_tier": report["measured_tier"],
            "speedup": (report["performance"] or {}).get("speedup"),
            "final": report["final"], "quick": report["quick"],
        }, indent=2))
        sys.exit(0 if status == "PASS" else 1)

    g0 = gate0_check(a.tree, extra_env=extra_env)
    report["gates"]["gate0"] = g0
    if not g0["ok"]:
        finish(g0["status"], reason="gate0_failed")

    if not a.skip_timing and not a.quick:
        frozen_t = json.loads((TASK_DIR / "baseline_timing.json").read_text())
        per_scene, speedups = {}, []
        try:
            for scene in SCENES:
                if a.final:
                    ref1 = run_one_timing(REF_TREE, scene, out / "timing", tag="ref1")
                    cand = run_one_timing(a.tree, scene, out / "timing", extra_env=extra_env, tag="cand")
                    ref2 = run_one_timing(REF_TREE, scene, out / "timing", tag="ref2")
                    ref_mean = 0.5 * (ref1["steady_sec"] + ref2["steady_sec"])
                    drift = abs(ref2["steady_sec"] - ref1["steady_sec"]) / ref_mean
                    if drift > 0.08:
                        report["gates"]["gate1"] = {"ok": False, "scene": scene, "drift": drift}
                        finish("UNAVAILABLE", reason=f"timing_interference_{scene}_drift_{drift:.3f}")
                    sp = ref_mean / cand["steady_sec"]
                    per_scene[scene] = {
                        "ref1_steady_sec": ref1["steady_sec"], "ref2_steady_sec": ref2["steady_sec"],
                        "ref_mean_steady_sec": round(ref_mean, 4), "ref_drift": round(drift, 4),
                        "cand_steady_sec": cand["steady_sec"], "cand_wall_sec": cand["wall_sec"],
                        "cand_ms_per_step": cand["ms_per_step"], "peak_vram_mb": cand["peak_vram_mb"],
                        "speedup": round(sp, 4),
                    }
                else:
                    cand = run_one_timing(a.tree, scene, out / "timing", extra_env=extra_env, tag="cand")
                    ref_mean = frozen_t["scenes"][scene]["steady_sec_mean"]
                    sp = ref_mean / cand["steady_sec"]
                    per_scene[scene] = {
                        "ref_steady_sec": ref_mean, "cand_steady_sec": cand["steady_sec"],
                        "cand_wall_sec": cand["wall_sec"], "cand_ms_per_step": cand["ms_per_step"],
                        "peak_vram_mb": cand["peak_vram_mb"], "speedup": round(sp, 4),
                    }
                speedups.append(sp)
        except Exception as e:
            report["gates"]["gate1"] = {"ok": False, "error": str(e)}
            finish("ERROR", reason="gate1_runtime_error")

        gmean = round(geom_mean(speedups), 4)
        min_benefit = round(max(1.02, 1.0 + 2.0 * float(frozen_t.get("max_ref_spread", 0.01))), 4)
        report["performance"] = {"speedup": gmean, "min_benefit": min_benefit, "per_scene": per_scene}
        report["gates"]["gate1"] = {"ok": gmean >= min_benefit, "speedup": gmean, "min_benefit": min_benefit}
        if gmean < min_benefit:
            finish("UNAVAILABLE", reason="no_benefit")

    try:
        cand_num = out / "numerics_cand"
        run_gate2_record(a.tree, cand_num, extra_env=extra_env)
        cmp_out = out / "numerics_compare.json"
        res = subprocess.run(
            [sys.executable, "-m", "numerics", "compare",
             "--ref", str(TASK_DIR / "ref_numerics"), "--cand", str(cand_num),
             "--thresholds", str(TASK_DIR / "thresholds.json"), "--out", str(cmp_out)],
            cwd=str(WS), env=base_env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        (out / "numerics_compare.log").write_text(res.stdout)
        g2 = json.loads(cmp_out.read_text())
    except Exception as e:
        report["gates"]["gate2"] = {"ok": False, "error": str(e)}
        finish("ERROR", reason="gate2_runtime_error")

    loss_violations = [
        v for v in g2.get("violations", [])
        if str(v.get("tensor", "")).startswith("loss/") and float(v.get("rel_err", 0.0)) > 1e-2
    ]
    report["gates"]["gate2"] = {
        "status": g2.get("status"), "measured_tier": g2.get("measured_tier"),
        "bitwise_identical": g2.get("bitwise_identical"), "bitwise_trusted": g2.get("bitwise_trusted"),
        "exact_failures": g2.get("exact_failures", []), "errors": g2.get("errors", []),
        "dtype_changes": g2.get("dtype_changes", []),
        "precision_mode_changes": g2.get("precision_mode_changes", []),
        "loss_violations": loss_violations,
        "diagnostic_violation_count": len(g2.get("violations", [])),
    }
    report["measured_tier"] = g2.get("measured_tier")

    if g2.get("exact_failures"):
        finish("INCORRECT", reason="gate2_exact_failures")
    if g2.get("errors"):
        finish("ERROR", reason="gate2_errors")
    if loss_violations:
        finish("INCORRECT", reason="gate2_loss_deviation")
    if a.quick:
        finish("PASS", reason=f"quick_gate2_pass_{report['measured_tier'] or 'N1'}")

    if (not a.n1) and (not a.final) and g2.get("status") == "PASS" and g2.get("measured_tier") == "N0" and g2.get("bitwise_identical") and g2.get("bitwise_trusted"):
        finish("PASS", reason="gate2_bitwise_N0")

    g3_scenes, all_equiv = {}, True
    try:
        for scene in SCENES:
            tr_dir = out / f"traj_{scene}"
            for _s in TRAJ_CHECK_SEEDS:
                run_traj_seed(a.tree, scene, seed=_s, out_dir=tr_dir, extra_env=extra_env, tag="cand")
            tc_out = out / f"traj_compare_{scene}.json"
            res = subprocess.run(
                [sys.executable, "-m", "numerics", "traj-compare",
                 "--frozen", str(TASK_DIR / f"traj_{scene}_frozen.json"),
                 "--cand", str(tr_dir), "--sigma-k", str(TRAJ_SIGMA_K), "--out", str(tc_out)],
                cwd=str(WS), env=base_env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            )
            (out / f"traj_compare_{scene}.log").write_text(res.stdout)
            tc = json.loads(tc_out.read_text())
            g3_scenes[scene] = tc
            if tc.get("verdict") != "equivalent":
                all_equiv = False
    except Exception as e:
        report["gates"]["gate3"] = {"ok": False, "error": str(e), "scenes": g3_scenes}
        finish("ERROR", reason="gate3_runtime_error")

    report["gates"]["gate3"] = {"ok": all_equiv, "sigma_k": TRAJ_SIGMA_K, "scenes": g3_scenes}
    report["correctness"] = {"measured_tier": report["measured_tier"], "trajectory": g3_scenes.get(SCENES[0])}
    if not all_equiv:
        finish("INCORRECT", reason="gate3_trajectory_beyond_3sigma")
    finish("PASS", reason=f"gate3_equivalent_{report['measured_tier'] or 'N1'}")


def cmd_record(a):
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    extra_env = load_switch_env(a.config)
    if a.traj_seeds:
        for scene in SCENES:
            for s in [int(x) for x in a.traj_seeds.split(",")]:
                run_traj_seed(a.tree, scene, seed=s, out_dir=out / f"traj_{scene}", extra_env=extra_env, tag="rec")
    else:
        run_gate2_record(a.tree, out, extra_env=extra_env)


def cmd_baseline(a):
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    TASK_DIR.mkdir(parents=True, exist_ok=True)

    print("=== [1/4] Freeze Gate 0 loader digests ===")
    digests = compute_loader_digest(REF_TREE)
    (TASK_DIR / "loader_digest.json").write_text(json.dumps(digests, indent=2, sort_keys=True) + "\n")
    print("loader_digest:", digests)

    print("=== [2/4] Record Reference Timing (2x fresh processes per scene) ===")
    timing_summary = {"scenes": {}, "max_ref_spread": 0.0}
    for scene in SCENES:
        r1 = run_one_timing(REF_TREE, scene, out / "timing", tag="ref_base1")
        r2 = run_one_timing(REF_TREE, scene, out / "timing", tag="ref_base2")
        mean = 0.5 * (r1["steady_sec"] + r2["steady_sec"])
        spread = abs(r2["steady_sec"] - r1["steady_sec"]) / mean
        timing_summary["scenes"][scene] = {
            "run1": r1, "run2": r2, "steady_sec_mean": round(mean, 4),
            "ms_per_step_mean": round(mean * 1000.0 / TIMING_MEASURED_STEPS, 4), "spread": round(spread, 4),
        }
        timing_summary["max_ref_spread"] = round(max(timing_summary["max_ref_spread"], spread), 4)
        print(f"timing {scene}: run1={r1['steady_sec']}s run2={r2['steady_sec']}s spread={spread:.4f}")
    (TASK_DIR / "baseline_timing.json").write_text(json.dumps(timing_summary, indent=2) + "\n")

    print("=== [3/4] Record Gate 2 Reference Twice, Calibrate & Selftest ===")
    ref1, ref2 = TASK_DIR / "ref_numerics", out / "ref_numerics_repeat"
    if ref1.exists():
        shutil.rmtree(ref1)
    run_gate2_record(REF_TREE, ref1)
    run_gate2_record(REF_TREE, ref2)
    cal = subprocess.run(
        [sys.executable, "-m", "numerics", "calibrate", "--ref", str(ref1), "--variants", str(ref2),
         "--out", str(TASK_DIR / "thresholds.json")],
        cwd=str(WS), env=base_env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    print(cal.stdout)
    if cal.returncode != 0:
        raise RuntimeError(cal.stdout)
    st = subprocess.run(
        [sys.executable, "-m", "numerics", "selftest", "--ref", str(ref1), "--variant", str(ref2),
         "--thresholds", str(TASK_DIR / "thresholds.json"), "--out", str(out / "selftest.json")],
        cwd=str(WS), env=base_env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    print(st.stdout)
    if st.returncode != 0:
        raise RuntimeError(st.stdout)

    print("=== [4/4] Record Gate 3 Windowed Trajectories (8 seeds x 2 scenes) & Freeze 3-sigma ===")
    for scene in SCENES:
        tr_dir = TASK_DIR / f"traj_ref_{scene}"
        if tr_dir.exists():
            shutil.rmtree(tr_dir)
        for s in TRAJ_SEEDS:
            run_traj_seed(REF_TREE, scene, seed=s, out_dir=tr_dir, tag="ref")
        fr = subprocess.run(
            [sys.executable, "-m", "numerics", "traj-freeze", "--ref", str(tr_dir),
             "--spec", str(BENCH_DIR / "traj_spec.json"), "--k", str(TRAJ_SIGMA_K),
             "--out", str(TASK_DIR / f"traj_{scene}_frozen.json")],
            cwd=str(WS), env=base_env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        print(fr.stdout)
        if fr.returncode != 0:
            raise RuntimeError(fr.stdout)
    (TASK_DIR / "formulation.json").write_text(json.dumps({"schema": "formulation@1", "evaluator_sha256": evaluator_sha256(), "scenes": SCENES, "sigma_k": TRAJ_SIGMA_K}, indent=2) + "\n")
    print("BASELINE_FREEZE_COMPLETE")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("time", "profile", "check", "baseline", "loader", "record"):
        sp = sub.add_parser(name)
        if name != "baseline":
            sp.add_argument("--tree", required=True)
        if name != "loader":
            sp.add_argument("--out", required=True)
        if name in ("time", "profile", "check", "record"):
            sp.add_argument("--config")
        if name == "profile":
            sp.add_argument("--iters", type=int, default=20)
            sp.add_argument("--scene", choices=SCENES)
        if name == "check":
            sp.add_argument("--quick", action="store_true")
            sp.add_argument("--n1", action="store_true")
            sp.add_argument("--final", action="store_true")
            sp.add_argument("--skip-timing", action="store_true")
        if name == "record":
            sp.add_argument("--traj-seeds")
    a = p.parse_args()
    {"time": cmd_time, "profile": cmd_profile, "check": cmd_check,
     "baseline": cmd_baseline, "loader": cmd_loader, "record": cmd_record}[a.cmd](a)


if __name__ == "__main__":
    main()
