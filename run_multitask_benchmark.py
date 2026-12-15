#!/usr/bin/env python3
"""Fault-tolerant, resumable multi-task & component ablation benchmark runner for HumanoidNDM.

Orchestrates the full end-to-end research pipeline per (task, variant):
  1. Iterative world-model + policy adaptation via `main_iteration.py` (in a clean subprocess
     with JAX/MuJoCo/pytorch-kinematics compatibility shims and offline W&B).
  2. Physics & Jacobian diagnostic evaluation via `evaluate_research_metrics.py` against
     ground-truth MuJoCo finite-difference Jacobians (Metrics 1-7 + jac_mag_ratio).
  3. Deterministic zero-noise MuJoCo policy rollout evaluation (`play_tracking_parallel.py` +
     `post_eval_collected_data` + `G1Kinematics`) recording all 9 policy metrics:
     success_rate, qpos, qvel, gl_pos, gl_rot, rp, root_height, smoothness, energy.
  4. Incremental aggregation into `<output_root>/master_summary.json` and
     `<output_root>/master_summary.csv` after every completed (task, variant).

Examples:
  # Run the 6-variant component ablation suite on leg_balance-friction:
  python run_multitask_benchmark.py --run_ablation_suite --rounds 25 --eval_envs 256

  # Run baseline_m5 vs. ours_m1_unconstrained across all remaining 17 tasks:
  python run_multitask_benchmark.py --all_tasks --skip_completed --rounds 25 --eval_envs 256

  # Fast local dry-run verifying config merging, evaluation, and summary generation:
  python run_multitask_benchmark.py --dry_run --output_root /tmp/bench_dryrun
"""

from __future__ import annotations

import argparse
import copy
import csv
import faulthandler
import gc
import json
import os
import pickle
import random
import re
import runpy
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from argparse import Namespace
from collections import deque
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Constants: Task Discovery, Completed Tasks, and Variant Presets
# ---------------------------------------------------------------------------
CONFIG_DIR = Path("config/iteration")
BASE_CONFIG_PATH = CONFIG_DIR / "base.json"
DEFAULT_COMPLETED_TASKS = {"leg_balance-friction"}
ABLATION_TASK = "leg_balance-friction"

VARIANT_PRESETS: dict[str, dict[str, Any]] = {
    "baseline_m5": {
        "description": "Original M=5 standard MLP decoder with ELU and no physics regularizers",
        "model_training": {
            "ensemble_num": 5,
            "control_affine": False,
            "constrain_positive_diag": False,
            "activation": "elu",
            "use_torque_saturation": False,
            "w_qdot": 0.0,
            "lambda_curv": 0.0,
            "lambda_stab": 0.0,
        },
    },
    "ours_m1_unconstrained": {
        "description": "M=1 control-affine SiLU with unconstrained diagonal + physics regularizers",
        "model_training": {
            "ensemble_num": 1,
            "control_affine": True,
            "constrain_positive_diag": False,
            "activation": "silu",
            "use_torque_saturation": True,
            "w_qdot": 1.0,
            "lambda_curv": 1e-3,
            "lambda_stab": 1e-2,
        },
    },
    "ours_m1_posdiag": {
        "description": "M=1 control-affine SiLU with Softplus positive diagonal + physics regularizers",
        "model_training": {
            "ensemble_num": 1,
            "control_affine": True,
            "constrain_positive_diag": True,
            "activation": "silu",
            "use_torque_saturation": True,
            "w_qdot": 1.0,
            "lambda_curv": 1e-3,
            "lambda_stab": 1e-2,
        },
    },
    # Component ablation suite presets (V0 .. V5) on leg_balance-friction
    "V0_baseline_m5": {
        "description": "V0: M=5 standard MLP, ELU, no regularizers",
        "model_training": {
            "ensemble_num": 5,
            "control_affine": False,
            "constrain_positive_diag": False,
            "activation": "elu",
            "use_torque_saturation": False,
            "w_qdot": 0.0,
            "lambda_curv": 0.0,
            "lambda_stab": 0.0,
        },
    },
    "V1_single_mlp": {
        "description": "V1: M=1 standard MLP, ELU, no regularizers",
        "model_training": {
            "ensemble_num": 1,
            "control_affine": False,
            "constrain_positive_diag": False,
            "activation": "elu",
            "use_torque_saturation": False,
            "w_qdot": 0.0,
            "lambda_curv": 0.0,
            "lambda_stab": 0.0,
        },
    },
    "V2_ca_unconstrained_elu": {
        "description": "V2: M=1 control-affine, unconstrained diagonal, ELU, no regularizers",
        "model_training": {
            "ensemble_num": 1,
            "control_affine": True,
            "constrain_positive_diag": False,
            "activation": "elu",
            "use_torque_saturation": True,
            "w_qdot": 0.0,
            "lambda_curv": 0.0,
            "lambda_stab": 0.0,
        },
    },
    "V3_ca_posdiag_elu": {
        "description": "V3: M=1 control-affine, Softplus positive diagonal, ELU, no regularizers",
        "model_training": {
            "ensemble_num": 1,
            "control_affine": True,
            "constrain_positive_diag": True,
            "activation": "elu",
            "use_torque_saturation": True,
            "w_qdot": 0.0,
            "lambda_curv": 0.0,
            "lambda_stab": 0.0,
        },
    },
    "V4_ca_unconstrained_silu": {
        "description": "V4: M=1 control-affine, unconstrained diagonal, SiLU, no regularizers",
        "model_training": {
            "ensemble_num": 1,
            "control_affine": True,
            "constrain_positive_diag": False,
            "activation": "silu",
            "use_torque_saturation": True,
            "w_qdot": 0.0,
            "lambda_curv": 0.0,
            "lambda_stab": 0.0,
        },
    },
    "V5_ca_unconstrained_silu_regs": {
        "description": "V5: M=1 control-affine, unconstrained diagonal, SiLU + qdot/curv/stab regularizers",
        "model_training": {
            "ensemble_num": 1,
            "control_affine": True,
            "constrain_positive_diag": False,
            "activation": "silu",
            "use_torque_saturation": True,
            "w_qdot": 1.0,
            "lambda_curv": 1e-3,
            "lambda_stab": 1e-2,
        },
    },
}

ABLATION_VARIANTS = [
    "V0_baseline_m5",
    "V1_single_mlp",
    "V2_ca_unconstrained_elu",
    "V3_ca_posdiag_elu",
    "V4_ca_unconstrained_silu",
    "V5_ca_unconstrained_silu_regs",
]

POLICY_METRIC_KEYS = [
    "success_rate",
    "qpos",
    "qvel",
    "gl_pos",
    "gl_rot",
    "rp",
    "root_height",
    "smoothness",
    "energy",
]


# ---------------------------------------------------------------------------
# Runtime Compatibility Shims (Offline W&B, JAX clip, pytorch-kinematics)
# ---------------------------------------------------------------------------
def apply_gpu_memory_env(env: dict[str, str] | os._Environ[str]) -> None:
    """Configure JAX + PyTorch GPU memory sharing and unbuffered logging for Colab/GPU runs."""
    env.setdefault("WANDB_MODE", "disabled")
    env.setdefault("PYTHONUNBUFFERED", "1")
    # Allow JAX/MJX and PyTorch to coexist on 15GB T4 / 22GB L4 GPUs without OOM kills:
    # `platform` allocator returns freed CUDA memory immediately instead of holding a BFC pool.
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    env.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
    if sys.platform.startswith("linux") and "DISPLAY" not in env:
        env.setdefault("MUJOCO_GL", "egl")


def apply_runtime_shims() -> None:
    """Apply runtime compatibility shims without modifying core repository files."""
    apply_gpu_memory_env(os.environ)

    # 1. Newer JAX versions removed a_min / a_max keyword arguments in jnp.clip.
    try:
        import jax.numpy as jnp

        if not getattr(jnp.clip, "_humanoidndm_patched", False):
            orig_clip = jnp.clip

            def _compat_clip(a, a_min=None, a_max=None, *, min=None, max=None):
                lo = min if min is not None else a_min
                hi = max if max is not None else a_max
                return orig_clip(a, lo, hi)

            _compat_clip._humanoidndm_patched = True  # type: ignore[attr-defined]
            jnp.clip = _compat_clip
    except Exception:
        pass

    # 2. Newer MuJoCo versions expose integer/np.int32 joint types in pytorch-kinematics.
    try:
        import mujoco
        import numpy as np
        import pytorch_kinematics.mjcf as pk_mjcf

        type_updates: dict[Any, str] = {
            0: "fixed",
            1: "fixed",
            2: "prismatic",
            3: "revolute",
            np.int32(0): "fixed",
            np.int32(1): "fixed",
            np.int32(2): "prismatic",
            np.int32(3): "revolute",
        }
        if hasattr(mujoco, "mjtJoint"):
            type_updates.update(
                {
                    mujoco.mjtJoint.mjJNT_FREE: "fixed",
                    mujoco.mjtJoint.mjJNT_BALL: "fixed",
                    mujoco.mjtJoint.mjJNT_SLIDE: "prismatic",
                    mujoco.mjtJoint.mjJNT_HINGE: "revolute",
                }
            )
        pk_mjcf.JOINT_TYPE_MAP.update(type_updates)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Config & Path Helpers
# ---------------------------------------------------------------------------
def deep_merge_dict(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, val in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(val, dict):
            merged[key] = deep_merge_dict(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def discover_all_tasks(config_dir: Path = CONFIG_DIR) -> list[str]:
    tasks: list[str] = []
    for path in sorted(config_dir.glob("*.json")):
        if path.name == "base.json":
            continue
        tasks.append(path.stem)
    return tasks


def normalize_task_name(raw: str) -> str:
    p = Path(raw)
    stem = p.stem if p.suffix == ".json" else p.name
    candidate = CONFIG_DIR / f"{stem}.json"
    if not candidate.is_file():
        raise FileNotFoundError(
            f"Task config not found for '{raw}'. Expected: {candidate}. "
            f"Available tasks: {discover_all_tasks()}"
        )
    return stem


def load_task_config_raw(task_name: str) -> dict[str, Any]:
    return json.loads((CONFIG_DIR / f"{task_name}.json").read_text())


def load_merged_task_config(task_name: str, variant_name: str | None = None) -> dict[str, Any]:
    base_cfg = json.loads(BASE_CONFIG_PATH.read_text())
    task_cfg = load_task_config_raw(task_name)
    merged = deep_merge_dict(base_cfg, task_cfg)
    if variant_name is not None:
        if variant_name not in VARIANT_PRESETS:
            raise KeyError(
                f"Unknown variant '{variant_name}'. Available: {list(VARIANT_PRESETS.keys())}"
            )
        merged = deep_merge_dict(merged, {"model_training": VARIANT_PRESETS[variant_name]["model_training"]})
    return merged


def build_override_config_for_main_iteration(task_name: str, variant_name: str) -> dict[str, Any]:
    """Build task + variant override dict compatible with main_iteration.py's deep_merge."""
    task_cfg = load_task_config_raw(task_name)
    variant_mt = VARIANT_PRESETS[variant_name]["model_training"]
    return deep_merge_dict(task_cfg, {"model_training": variant_mt})


def _find_latest_round_file(root_dir: Path, filename: str, max_round: int | None = None) -> Path | None:
    if not root_dir.is_dir():
        return None
    best_round = -1
    best_path: Path | None = None
    for child in root_dir.iterdir():
        if not child.is_dir():
            continue
        m = re.fullmatch(r"round(\d+)", child.name)
        if not m:
            continue
        r_idx = int(m.group(1))
        if max_round is not None and r_idx > max_round:
            continue
        candidate = child / filename
        if candidate.is_file() and r_idx > best_round:
            best_round = r_idx
            best_path = candidate
    return best_path


def resolve_trained_artifacts(
    run_dir: Path,
    exp_name: str,
    rounds: int,
) -> tuple[Path | None, Path | None]:
    """Locate final trained model.pth and policy.onnx (preferring persisted Drive artifacts)."""
    artifact_root = run_dir / "artifacts"
    storage_root = Path("storage/logs") / exp_name

    # Exact target round first
    for base in (artifact_root, storage_root):
        model_exact = base / "trained_model" / f"round{rounds}" / "model.pth"
        policy_exact = base / "finetuned_policy" / f"round{rounds}" / "policy.onnx"
        if model_exact.is_file() and policy_exact.is_file():
            return model_exact, policy_exact

    # Fallback: highest completed round <= rounds (only if exact round was skipped by main_iteration)
    model_path = None
    policy_path = None
    for base in (artifact_root, storage_root):
        if model_path is None:
            model_path = _find_latest_round_file(base / "trained_model", "model.pth", max_round=rounds)
        if policy_path is None:
            policy_path = _find_latest_round_file(base / "finetuned_policy", "policy.onnx", max_round=rounds)
    return model_path, policy_path


def persist_run_artifacts(run_dir: Path, exp_name: str, rounds: int) -> tuple[Path, Path]:
    """Copy final checkpoints (model.pth, policy.onnx, args.json) into output_root for persistence."""
    storage_root = Path("storage/logs") / exp_name
    artifact_root = run_dir / "artifacts"

    model_src = _find_latest_round_file(storage_root / "trained_model", "model.pth", max_round=rounds)
    policy_src = _find_latest_round_file(storage_root / "finetuned_policy", "policy.onnx", max_round=rounds)
    if model_src is None:
        raise FileNotFoundError(f"No trained model.pth found under {storage_root / 'trained_model'}")
    if policy_src is None:
        raise FileNotFoundError(f"No finetuned policy.onnx found under {storage_root / 'finetuned_policy'}")

    model_dst_dir = artifact_root / "trained_model" / model_src.parent.name
    policy_dst_dir = artifact_root / "finetuned_policy" / policy_src.parent.name
    model_dst_dir.mkdir(parents=True, exist_ok=True)
    policy_dst_dir.mkdir(parents=True, exist_ok=True)

    for fname in ("model.pth", "args.json"):
        src = model_src.parent / fname
        if src.is_file():
            shutil.copy2(src, model_dst_dir / fname)
    for fname in ("policy.onnx", "policy.onnx.data", "policy.pth", "args.json"):
        src = policy_src.parent / fname
        if src.is_file():
            shutil.copy2(src, policy_dst_dir / fname)

    return model_dst_dir / "model.pth", policy_dst_dir / "policy.onnx"


# ---------------------------------------------------------------------------
# Internal Subprocess Workers (Isolated Memory & Compatibility Shims)
# ---------------------------------------------------------------------------
def _run_internal_train(argv_tail: list[str]) -> None:
    faulthandler.enable(all_threads=True)
    apply_runtime_shims()
    sys.argv = ["main_iteration.py"] + argv_tail
    runpy.run_path("main_iteration.py", run_name="__main__")


def _run_internal_policy_eval(
    task_name: str,
    onnx_path: str,
    eval_envs: int,
    eval_seed: int,
    out_json: str,
    save_val_traj: str | None = None,
    max_timesteps: int | None = None,
) -> None:
    """Run deterministic zero-noise MuJoCo policy evaluation matching play_tracking_parallel.py."""
    faulthandler.enable(all_threads=True)
    apply_runtime_shims()

    import numpy as np
    import torch

    random.seed(eval_seed)
    np.random.seed(eval_seed)
    torch.manual_seed(eval_seed)

    import play_tracking_parallel as ptp
    from sim_mjx import ParallelSimG1TrackingMJX
    from utils.g1_tracking_constants import LINK_JOINT_NAMES_29
    from utils.kinematics.g1_kinematics import G1Kinematics

    merged_cfg = load_merged_task_config(task_name)
    common = merged_cfg["common"]
    dc = merged_cfg["data_collection"]
    pt = merged_cfg["policy_training"]
    # Use policy_training.modified_items (identical to data_collection for 17/18 tasks;
    # explicit eval domain for collect_kpsoft_eval_kphard).
    eval_modified_items = pt.get("modified_items") or dc.get("modified_items", {})

    captured_logs: dict[str, float] = {}

    def _noop_ensure_wandb(_args):
        return None

    def _capture_log_metrics(metrics: dict[str, Any], **_kwargs):
        for k, v in metrics.items():
            try:
                captured_logs[k] = float(v)
            except Exception:
                pass

    ptp.ensure_wandb_run = _noop_ensure_wandb
    ptp.log_metrics = _capture_log_metrics

    device = "cuda" if torch.cuda.is_available() else "cpu"
    g1_kinematics = G1Kinematics(LINK_JOINT_NAMES_29, device=device)

    sim = ParallelSimG1TrackingMJX(
        xml_path=common["xml_path"],
        modified_items=eval_modified_items,
        traj_path=common["traj_path"],
        num_envs=eval_envs,
        num_save_envs=eval_envs,
        episode_length=None,
        headless=True,
        enable_dynamic_dr=False,
        rp_termination_threshold=float(dc.get("rp_termination_threshold", 1.0)),
        random_reset=False,
        reset_noise=0.0,
        dynamic_noise=0.0,
        freq_noise_scale_range=[0.0, 0.0],
        low_freq_cutoff_hz=0.0,
    )
    mjx_data, _ = sim.reset(interval_start=False, random_start=False)

    tmp_exp = f"_bench_eval_{os.getpid()}"
    eval_args = Namespace(
        **{
            **common,
            **dc,
            "exp": tmp_exp,
            "save_dir": "eval_rollout",
            "onnx_path": onnx_path,
            "num_envs": eval_envs,
            "num_save_envs": eval_envs,
            "total_timesteps": max_timesteps if max_timesteps is not None else None,
            "headless": True,
            "eval": True,
            "action_noise": 0.0,
            "obs_noise": 0.0,
            "dynamic_noise": 0.0,
            "reset_noise": 0.0,
            "eval_with_obs_noise": False,
            "freq_noise_scale_range": [0.0, 0.0],
            "low_freq_cutoff_hz": 0.0,
            "modified_items": eval_modified_items,
        }
    )

    t0 = time.perf_counter()
    ptp.play(eval_args, sim, mjx_data, g1_kinematics)
    wall_s = time.perf_counter() - t0

    # Release GPU memory aggressively before exiting
    try:
        del sim, mjx_data, g1_kinematics
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    tmp_log_dir = Path("storage/logs") / tmp_exp
    traj_src = tmp_log_dir / "eval_rollout" / "trajectory.pkl"
    if save_val_traj and traj_src.is_file():
        dst = Path(save_val_traj)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(traj_src, dst)
    if tmp_log_dir.exists():
        shutil.rmtree(tmp_log_dir, ignore_errors=True)

    # Normalize metrics into both raw collect/* keys and clean short keys.
    result: dict[str, Any] = {
        "task": task_name,
        "onnx_path": onnx_path,
        "eval_envs": eval_envs,
        "eval_seed": eval_seed,
        "eval_wall_seconds": wall_s,
        "raw_collect_metrics": captured_logs,
        "metrics": {},
    }
    for key in POLICY_METRIC_KEYS:
        val = captured_logs.get(f"collect/{key}", float("nan"))
        result["metrics"][key] = val

    out_path = Path(out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    print(
        f"[Policy Eval] {task_name} ({Path(onnx_path).name}) | "
        f"success={result['metrics']['success_rate'] * 100.0:.2f}% | "
        f"qpos={result['metrics']['qpos']:.4f} | qvel={result['metrics']['qvel']:.4f} | "
        f"gl_pos={result['metrics']['gl_pos']:.4f} | energy={result['metrics']['energy']:.4f} "
        f"({wall_s:.1f}s)",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Subprocess Orchestration Steps
# ---------------------------------------------------------------------------
def _describe_exit_code(rc: int) -> str:
    if rc < 0:
        sig_num = -rc
        try:
            sig_name = signal.Signals(sig_num).name
        except ValueError:
            sig_name = f"SIG{sig_num}"
        hint = ""
        if sig_num == signal.SIGKILL:
            hint = " (killed by OS — likely GPU VRAM or system RAM OOM; try lowering --eval_envs)"
        elif sig_num == signal.SIGABRT:
            hint = " (native abort — check JAX/CUDA PJRT plugin versions or GPU memory)"
        return f"terminated by signal {sig_name} (code {rc}){hint}"
    if rc == 137:
        return "exit code 137 / SIGKILL (likely GPU VRAM or system RAM OOM; try lowering --eval_envs)"
    if rc == 134:
        return "exit code 134 / SIGABRT (native abort — check JAX/CUDA PJRT plugin versions)"
    return f"exit code {rc}"


def _run_subprocess(cmd: list[str], step_label: str) -> None:
    env = os.environ.copy()
    apply_gpu_memory_env(env)
    print(f"\n[{step_label}] Running: {' '.join(cmd)}", flush=True)

    tail: deque[str] = deque(maxlen=80)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        tail.append(line)
        print(line, end="", flush=True)
    rc = proc.wait()

    if rc != 0:
        detail = _describe_exit_code(rc)
        tail_text = "".join(tail).strip()
        msg = (
            f"[{step_label}] FAILED ({detail}).\n"
            f"Command: {' '.join(cmd)}\n"
            f"--- Last {len(tail)} lines of output ---\n{tail_text}"
        )
        print(f"\nERROR: {msg}", file=sys.stderr, flush=True)
        raise RuntimeError(msg)


def verify_task_assets(task_names: list[str]) -> None:
    """Fail fast with a clear message if required storage/ XML, mocap, or base policy files are missing."""
    missing: list[str] = []
    seen_paths: set[str] = set()
    for task in task_names:
        cfg = load_merged_task_config(task)
        common = cfg["common"]
        for key in ("xml_path", "traj_path", "onnx_path", "policy_path"):
            rel_path = common.get(key)
            if rel_path and rel_path not in seen_paths:
                seen_paths.add(rel_path)
                if not Path(rel_path).is_file():
                    missing.append(f"{rel_path} (required by {task}:{key})")
    if missing:
        joined = "\n  - ".join(missing)
        raise FileNotFoundError(
            "Missing required storage/ asset file(s):\n  - "
            f"{joined}\nEnsure storage/assets, storage/mocap, and storage/policy are tracked and checked out."
        )


def ensure_base_policy_and_val_traj(
    task_name: str,
    output_root: Path,
    eval_envs: int,
    eval_seed: int,
    force_reeval: bool = False,
    max_timesteps: int | None = None,
) -> tuple[dict[str, Any], Path]:
    """Evaluate pre-finetuned base policy once per task and cache a clean validation trajectory.pkl."""
    task_dir = output_root / task_name
    base_eval_json = task_dir / "base_policy_eval.json"
    val_traj_path = task_dir / "val_trajectory.pkl"

    if base_eval_json.is_file() and val_traj_path.is_file() and not force_reeval:
        print(f"[Cache Hit] Reusing Base Policy eval & val_trajectory.pkl for {task_name}")
        return json.loads(base_eval_json.read_text()), val_traj_path

    merged_cfg = load_merged_task_config(task_name)
    base_onnx = merged_cfg["common"]["onnx_path"]
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--_internal_policy_eval",
        "--_task",
        task_name,
        "--_onnx_path",
        base_onnx,
        "--_eval_envs",
        str(eval_envs),
        "--_eval_seed",
        str(eval_seed),
        "--_out_json",
        str(base_eval_json),
        "--_save_val_traj",
        str(val_traj_path),
    ]
    if max_timesteps is not None:
        cmd.extend(["--_max_timesteps", str(max_timesteps)])
    _run_subprocess(cmd, f"BasePolicyEval:{task_name}")
    return json.loads(base_eval_json.read_text()), val_traj_path


def run_task_variant(
    task_name: str,
    variant_name: str,
    val_traj_path: Path,
    output_root: Path,
    rounds: int,
    eval_envs: int,
    num_eval_samples: int,
    eval_seed: int,
    device: str,
    force_retrain: bool = False,
    force_reeval: bool = False,
) -> dict[str, Any]:
    """Run (or resume) training, dynamics diagnostics, and policy evaluation for one (task, variant)."""
    run_dir = output_root / task_name / variant_name
    run_dir.mkdir(parents=True, exist_ok=True)
    exp_name = f"bench_{task_name}__{variant_name}"

    override_cfg_path = run_dir / "config_override.json"
    override_cfg = build_override_config_for_main_iteration(task_name, variant_name)
    override_cfg_path.write_text(json.dumps(override_cfg, indent=2))

    # 1. Training (resumable)
    model_pth, policy_onnx = resolve_trained_artifacts(run_dir, exp_name, rounds)
    if (
        not force_retrain
        and model_pth is not None
        and policy_onnx is not None
        and model_pth.parent.name == f"round{rounds}"
        and policy_onnx.parent.name == f"round{rounds}"
    ):
        print(f"[Cache Hit] Skipping training for ({task_name}, {variant_name}): found round{rounds} checkpoints.")
    else:
        t_train = time.perf_counter()
        train_cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--_internal_train",
            "--exp",
            exp_name,
            "--base_config_file",
            str(BASE_CONFIG_PATH),
            "--config_file",
            str(override_cfg_path),
            "--iteration_num",
            str(rounds),
        ]
        _run_subprocess(train_cmd, f"Train:{task_name}/{variant_name}")
        model_pth, policy_onnx = persist_run_artifacts(run_dir, exp_name, rounds)
        (run_dir / "train_meta.json").write_text(
            json.dumps(
                {
                    "task": task_name,
                    "variant": variant_name,
                    "rounds": rounds,
                    "train_wall_seconds": time.perf_counter() - t_train,
                    "model_pth": str(model_pth),
                    "policy_onnx": str(policy_onnx),
                },
                indent=2,
            )
        )

    assert model_pth is not None and policy_onnx is not None

    # 2. World Model Physics & Jacobian Diagnostics (evaluate_research_metrics.py)
    diag_dir = run_dir / "research_eval"
    diag_summary_json = diag_dir / "metrics_summary.json"
    if diag_summary_json.is_file() and not force_reeval:
        print(f"[Cache Hit] Reusing research_eval metrics for ({task_name}, {variant_name})")
    else:
        eval_cmd = [
            sys.executable,
            "evaluate_research_metrics.py",
            "--ours_ckpt",
            str(model_pth),
            "--ours_label",
            variant_name,
            "--traj_path",
            str(val_traj_path),
            "--config_path",
            str(CONFIG_DIR / f"{task_name}.json"),
            "--output_dir",
            str(diag_dir),
            "--num_samples",
            str(num_eval_samples),
            "--device",
            device,
        ]
        _run_subprocess(eval_cmd, f"DynamicsEval:{task_name}/{variant_name}")

    diag_payload = json.loads(diag_summary_json.read_text())
    model_metrics = diag_payload["summaries"][0]

    # 3. Deterministic 256-Env Zero-Noise Policy Rollout Evaluation
    policy_eval_json = run_dir / "policy_eval.json"
    if policy_eval_json.is_file() and not force_reeval:
        print(f"[Cache Hit] Reusing policy_eval.json for ({task_name}, {variant_name})")
    else:
        pol_cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--_internal_policy_eval",
            "--_task",
            task_name,
            "--_onnx_path",
            str(policy_onnx),
            "--_eval_envs",
            str(eval_envs),
            "--_eval_seed",
            str(eval_seed),
            "--_out_json",
            str(policy_eval_json),
        ]
        _run_subprocess(pol_cmd, f"PolicyEval:{task_name}/{variant_name}")

    policy_payload = json.loads(policy_eval_json.read_text())

    # 4. Write per-run consolidated record
    record = build_summary_record(
        task_name=task_name,
        variant_name=variant_name,
        rounds=rounds,
        model_metrics=model_metrics,
        policy_metrics=policy_payload["metrics"],
        model_pth=str(model_pth),
        policy_onnx=str(policy_onnx),
    )
    (run_dir / "eval_result.json").write_text(json.dumps(record, indent=2))
    return record


# ---------------------------------------------------------------------------
# Aggregation & Formatting (master_summary.json + master_summary.csv)
# ---------------------------------------------------------------------------
def build_summary_record(
    task_name: str,
    variant_name: str,
    rounds: int,
    model_metrics: dict[str, Any] | None,
    policy_metrics: dict[str, Any],
    model_pth: str | None = None,
    policy_onnx: str | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "task": task_name,
        "variant": variant_name,
        "rounds": rounds,
        "architecture": (model_metrics or {}).get("architecture", "Pre-Finetune Base Policy"),
        "ensemble_num": (model_metrics or {}).get("ensemble_num", 0),
        "model_pth": model_pth or "",
        "policy_onnx": policy_onnx or "",
    }
    # Policy rollout metrics (all 9)
    for key in POLICY_METRIC_KEYS:
        row[f"policy_{key}"] = policy_metrics.get(key, float("nan"))
    # Model physics / Jacobian diagnostics
    model_fields = [
        "jac_rel_err_full_mean",
        "jac_rel_err_full_std",
        "jac_rel_err_qdot_mean",
        "jac_rel_err_qdot_std",
        "jac_mag_ratio_mean",
        "jac_mag_ratio_std",
        "diag_positivity_rate_pct_mean",
        "diag_dominance_ratio_mean",
        "taylor_slope_mean",
        "roughness_a_mean",
        "roughness_s_mean",
        "fft_hf_energy_ratio_mean",
        "grad_growth_ratio_128_mean",
        "grad_norm_128_max",
        "grad_explosion_rate_pct",
        "latency_ms_per_128_rollout",
        "mse_1step_state_mean",
        "mse_1step_qpos_mean",
        "mse_1step_qvel_mean",
        "mse_8step_state_mean",
        "mse_8step_qvel_mean",
        "mse_vs_jac_pearson_r",
    ]
    for field in model_fields:
        row[f"model_{field}"] = (model_metrics or {}).get(field, float("nan"))
    return row


def load_master_records(output_root: Path) -> dict[tuple[str, str], dict[str, Any]]:
    master_json = output_root / "master_summary.json"
    if not master_json.is_file():
        return {}
    try:
        payload = json.loads(master_json.read_text())
        return {(r["task"], r["variant"]): r for r in payload.get("records", [])}
    except Exception:
        return {}


def save_master_summary(
    output_root: Path, records_map: dict[tuple[str, str], dict[str, Any]]
) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    ordered = sorted(records_map.values(), key=lambda r: (r["task"], r["variant"]))
    payload = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "num_records": len(ordered),
        "records": ordered,
    }
    (output_root / "master_summary.json").write_text(json.dumps(payload, indent=2))

    if ordered:
        fieldnames = list(ordered[0].keys())
        for rec in ordered[1:]:
            for k in rec.keys():
                if k not in fieldnames:
                    fieldnames.append(k)
        with open(output_root / "master_summary.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(ordered)


def print_summary_table(records: list[dict[str, Any]], title: str = "Benchmark Summary") -> None:
    if not records:
        return
    print(f"\n### {title}\n")
    headers = [
        "Task",
        "Variant",
        "Success(%)",
        "qpos",
        "qvel",
        "gl_pos",
        "energy",
        "1-Step MSE",
        "JacMagRatio",
        "Roughness_a",
    ]
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join(["---"] * len(headers)) + " |")
    for r in records:
        sr = r.get("policy_success_rate", float("nan"))
        sr_str = f"{sr * 100.0:.2f}" if sr == sr else "N/A"
        def _f(k: str, fmt: str = ".4f") -> str:
            v = r.get(k, float("nan"))
            return f"{v:{fmt}}" if isinstance(v, (int, float)) and v == v else "N/A"
        vals = [
            r["task"],
            r["variant"],
            sr_str,
            _f("policy_qpos"),
            _f("policy_qvel"),
            _f("policy_gl_pos"),
            _f("policy_energy"),
            _f("model_mse_1step_state_mean", ".4e"),
            _f("model_jac_mag_ratio_mean", ".4f"),
            _f("model_roughness_a_mean", ".3e"),
        ]
        print("| " + " | ".join(vals) + " |")
    print()


# ---------------------------------------------------------------------------
# Fast Dry-Run Mode (Verifies End-to-End Wiring Without Multi-Round Training)
# ---------------------------------------------------------------------------
def run_dry_run(output_root: Path, device: str) -> None:
    """Fast local verification: config merge, model creation, eval suite, policy eval, CSV/JSON."""
    apply_runtime_shims()
    import torch
    from utils.network.model import HistoryModelEnsemble

    print("=== [DRY-RUN] Verifying multi-task & ablation benchmark pipeline ===")
    all_tasks = discover_all_tasks()
    print(f"[DRY-RUN] Discovered {len(all_tasks)} task configs under {CONFIG_DIR}:")
    print("  " + ", ".join(all_tasks))
    verify_task_assets(all_tasks)
    print("[DRY-RUN] All required storage/ XML, mocap, and base policy files verified.")

    # 1. Verify every task merges cleanly with every variant preset
    for task in all_tasks:
        for variant in ("baseline_m5", "ours_m1_unconstrained"):
            merged = load_merged_task_config(task, variant)
            expected_m = VARIANT_PRESETS[variant]["model_training"]["ensemble_num"]
            assert merged["model_training"]["ensemble_num"] == expected_m, (
                f"Variant override failed for {task}/{variant}"
            )
    for variant in ABLATION_VARIANTS:
        merged = load_merged_task_config(ABLATION_TASK, variant)
        assert merged["model_training"]["ensemble_num"] == VARIANT_PRESETS[variant]["model_training"]["ensemble_num"]
    print("[DRY-RUN] All 18 tasks x variants + 6 ablation presets merge cleanly.")

    # 2. Verify end-to-end eval & master summary on 1 task (leg_balance-friction) with tiny budget
    task_name = ABLATION_TASK
    variant_name = "ours_m1_unconstrained"
    run_dir = output_root / task_name / variant_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Create a tiny dummy checkpoint for ours_m1_unconstrained
    merged_cfg = load_merged_task_config(task_name, variant_name)
    model_args_dict = {
        **merged_cfg["common"],
        **merged_cfg["model_training"],
        "history_length": 4,
        "d_model": 32,
        "dim_feedforward": 16,
        "nhead": 4,
        "num_encoder_layers": 1,
        "decoder_hidden_layers": [64, 64],
    }
    ckpt_dir = run_dir / "artifacts" / "trained_model" / "round1"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "args.json").write_text(json.dumps(model_args_dict, indent=2))
    torch.manual_seed(0)
    model = HistoryModelEnsemble(Namespace(**model_args_dict), g1_kinematics=None).to(device)
    model_pth = ckpt_dir / "model.pth"
    torch.save({"model_state_dict": model.state_dict()}, model_pth)

    # Run 1-env 25-step base policy rollout to verify policy_eval + val_trajectory.pkl
    base_eval, val_traj = ensure_base_policy_and_val_traj(
        task_name=task_name,
        output_root=output_root,
        eval_envs=1,
        eval_seed=42,
        force_reeval=True,
        max_timesteps=25,
    )

    # Run evaluate_research_metrics.py in single-checkpoint mode on the dummy checkpoint
    diag_dir = run_dir / "research_eval"
    eval_cmd = [
        sys.executable,
        "evaluate_research_metrics.py",
        "--ours_ckpt",
        str(model_pth),
        "--ours_label",
        variant_name,
        "--traj_path",
        str(val_traj),
        "--config_path",
        str(CONFIG_DIR / f"{task_name}.json"),
        "--output_dir",
        str(diag_dir),
        "--num_samples",
        "4",
        "--device",
        device,
        "--no_plots",
    ]
    _run_subprocess(eval_cmd, f"DryRunDynamicsEval:{task_name}/{variant_name}")
    diag_payload = json.loads((diag_dir / "metrics_summary.json").read_text())
    model_metrics = diag_payload["summaries"][0]
    assert "jac_mag_ratio_mean" in model_metrics, "Missing jac_mag_ratio_mean in metrics_summary.json!"

    # Aggregate into master_summary.json & master_summary.csv
    records_map: dict[tuple[str, str], dict[str, Any]] = {}
    records_map[(task_name, "base_policy")] = build_summary_record(
        task_name=task_name,
        variant_name="base_policy",
        rounds=0,
        model_metrics=None,
        policy_metrics=base_eval["metrics"],
        policy_onnx=merged_cfg["common"]["onnx_path"],
    )
    records_map[(task_name, variant_name)] = build_summary_record(
        task_name=task_name,
        variant_name=variant_name,
        rounds=1,
        model_metrics=model_metrics,
        policy_metrics=base_eval["metrics"],
        model_pth=str(model_pth),
        policy_onnx=merged_cfg["common"]["onnx_path"],
    )
    save_master_summary(output_root, records_map)
    print_summary_table(list(records_map.values()), title="Dry-Run Verification Summary")
    assert (output_root / "master_summary.json").is_file()
    assert (output_root / "master_summary.csv").is_file()
    print(f"[DRY-RUN] SUCCESS — master_summary.json and master_summary.csv written to {output_root}")


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------
def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="Fault-tolerant multi-task & component ablation benchmark runner for HumanoidNDM."
    )
    parser.add_argument(
        "--tasks",
        type=str,
        nargs="+",
        default=None,
        help="Task config name(s) under config/iteration/ (e.g. walk_turn-friction squat_up-friction).",
    )
    parser.add_argument(
        "--all_tasks",
        action="store_true",
        help="Run across all non-base task configs in config/iteration/.",
    )
    parser.add_argument(
        "--skip_completed",
        action="store_true",
        help="Exclude leg_balance-friction from --all_tasks / --tasks (already benchmarked).",
    )
    parser.add_argument(
        "--variants",
        type=str,
        nargs="+",
        default=["baseline_m5", "ours_m1_unconstrained"],
        choices=list(VARIANT_PRESETS.keys()),
        help="Model variants to train and evaluate per task.",
    )
    parser.add_argument(
        "--run_ablation_suite",
        action="store_true",
        help="Run the 6-variant component ablation suite (V0..V5) on leg_balance-friction.",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=25,
        help="Number of iterative adaptation rounds per (task, variant) (default: 25).",
    )
    parser.add_argument(
        "--eval_envs",
        type=int,
        default=256,
        help="Number of parallel environments for deterministic zero-noise policy evaluation (default: 256).",
    )
    parser.add_argument(
        "--num_eval_samples",
        type=int,
        default=256,
        help="Number of validation windows for evaluate_research_metrics.py (default: 256).",
    )
    parser.add_argument(
        "--eval_seed",
        type=int,
        default=42,
        help="Random seed for deterministic zero-noise policy evaluation (default: 42).",
    )
    parser.add_argument(
        "--output_root",
        type=str,
        default="results_multitask",
        help="Root directory for checkpoints, diagnostics, and master_summary.{json,csv}.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if _torch_cuda_available() else "cpu",
        help="PyTorch device for dynamics evaluation (default: cuda if available else cpu).",
    )
    parser.add_argument(
        "--force_retrain",
        action="store_true",
        help="Ignore cached round checkpoints and re-run training.",
    )
    parser.add_argument(
        "--force_reeval",
        action="store_true",
        help="Ignore cached evaluation JSON files and re-run evaluation.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Run a fast synthetic end-to-end verification without multi-round training.",
    )

    # Internal subprocess dispatch flags (not for end users)
    parser.add_argument("--_internal_train", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_internal_policy_eval", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_task", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_onnx_path", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_eval_envs", type=int, default=256, help=argparse.SUPPRESS)
    parser.add_argument("--_eval_seed", type=int, default=42, help=argparse.SUPPRESS)
    parser.add_argument("--_out_json", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_save_val_traj", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_max_timesteps", type=int, default=None, help=argparse.SUPPRESS)

    return parser.parse_known_args()


def _torch_cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def main() -> None:
    args, unknown = parse_args()

    # Handle internal isolated subprocess workers first
    if args._internal_train:
        _run_internal_train(unknown)
        return

    if args._internal_policy_eval:
        if not args._task or not args._onnx_path or not args._out_json:
            raise ValueError("Internal policy eval requires --_task, --_onnx_path, --_out_json.")
        _run_internal_policy_eval(
            task_name=args._task,
            onnx_path=args._onnx_path,
            eval_envs=args._eval_envs,
            eval_seed=args._eval_seed,
            out_json=args._out_json,
            save_val_traj=args._save_val_traj,
            max_timesteps=args._max_timesteps,
        )
        return

    if unknown:
        raise ValueError(f"Unrecognized arguments: {unknown}")

    output_root = Path(args.output_root)

    if args.dry_run:
        run_dry_run(output_root=output_root, device=args.device)
        return

    # Build ordered job schedule: list of (task_name, list_of_variants)
    schedule: list[tuple[str, list[str]]] = []
    if args.run_ablation_suite:
        schedule.append((ABLATION_TASK, list(ABLATION_VARIANTS)))

    task_list: list[str] = []
    if args.all_tasks:
        task_list.extend(discover_all_tasks())
    if args.tasks:
        task_list.extend(normalize_task_name(t) for t in args.tasks)

    # Deduplicate preserving order
    seen: set[str] = set()
    filtered_tasks: list[str] = []
    for t in task_list:
        if t in seen:
            continue
        seen.add(t)
        if args.skip_completed and t in DEFAULT_COMPLETED_TASKS:
            continue
        filtered_tasks.append(t)

    for t in filtered_tasks:
        schedule.append((t, list(args.variants)))

    if not schedule:
        raise ValueError(
            "No jobs selected. Pass --run_ablation_suite, --all_tasks, --tasks <name ...>, or --dry_run."
        )

    verify_task_assets([task_name for task_name, _ in schedule])

    records_map = load_master_records(output_root)
    print(f"=== HumanoidNDM Multi-Task Benchmark Runner ===")
    print(f"Output root : {output_root.resolve()}")
    print(f"Rounds      : {args.rounds}")
    print(f"Eval envs   : {args.eval_envs} (seed={args.eval_seed})")
    print(f"Device      : {args.device}")
    print(f"Scheduled   : {len(schedule)} task blocks")

    for task_idx, (task_name, variants) in enumerate(schedule, start=1):
        print(f"\n{'=' * 78}")
        print(f"Task [{task_idx}/{len(schedule)}]: {task_name} | Variants: {variants}")
        print(f"{'=' * 78}")

        base_eval, val_traj_path = ensure_base_policy_and_val_traj(
            task_name=task_name,
            output_root=output_root,
            eval_envs=args.eval_envs,
            eval_seed=args.eval_seed,
            force_reeval=args.force_reeval,
        )
        merged_base = load_merged_task_config(task_name)
        records_map[(task_name, "base_policy")] = build_summary_record(
            task_name=task_name,
            variant_name="base_policy",
            rounds=0,
            model_metrics=None,
            policy_metrics=base_eval["metrics"],
            policy_onnx=merged_base["common"]["onnx_path"],
        )
        save_master_summary(output_root, records_map)

        task_records = [records_map[(task_name, "base_policy")]]
        for variant_name in variants:
            rec = run_task_variant(
                task_name=task_name,
                variant_name=variant_name,
                val_traj_path=val_traj_path,
                output_root=output_root,
                rounds=args.rounds,
                eval_envs=args.eval_envs,
                num_eval_samples=args.num_eval_samples,
                eval_seed=args.eval_seed,
                device=args.device,
                force_retrain=args.force_retrain,
                force_reeval=args.force_reeval,
            )
            records_map[(task_name, variant_name)] = rec
            task_records.append(rec)
            save_master_summary(output_root, records_map)

        print_summary_table(task_records, title=f"Task Results: {task_name}")

    print_summary_table(
        sorted(records_map.values(), key=lambda r: (r["task"], r["variant"])),
        title="Master Aggregated Summary (All Completed Tasks & Variants)",
    )
    print(
        f"Master summaries written to:\n"
        f"  - {(output_root / 'master_summary.json').resolve()}\n"
        f"  - {(output_root / 'master_summary.csv').resolve()}"
    )


if __name__ == "__main__":
    main()
