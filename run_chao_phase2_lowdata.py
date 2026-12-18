#!/usr/bin/env python3
"""Phase 2 Follow-Up Evaluation for Chao Chen:
Low-Data Regime (50 Trajectories, NDM Pretraining Allowed) & Model Hacking Prevention.

Answers Q2 and Q3 across 4 representative hard HumanoidNDM tasks:
  - leg_balance-hip_kphard        (balance + 3x stiffened hip joint)
  - walk_turn-torso_weight        (dynamic turning + heavy shifted torso)
  - near_jump-friction            (high-impact jumping on low friction)
  - walk_turn-waist_yaw_kpzero    (complete waist-yaw actuator failure)

Experimental protocol (reusing core HumanoidNDM training/eval modules without modification):
  1. Shared Nominal Pretraining Data & Held-Out Target Validation Data (once per task):
     - Collects nominal-domain trajectories (friction=1.0, nominal KPs/mass) and pretrains each
       variant's initial world model identically (--pretrain_epochs, default 30; 0 to disable).
     - Collects a held-out zero-noise target-domain val_trajectory.pkl and pre-caches ground-truth
       MuJoCo finite-difference action Jacobians (val_sim_jacs.npz) once per task.
  2. Low-Data Target Adaptation Loop (r = 1..num_rounds, default 25):
     - Strictly caps total target-domain adaptation trajectories to --max_trajectories (default 50,
       i.e. 2 full target trajectories collected per round across 25 rounds).
     - Each round: collects target trajectories (until budget reached), updates the world model
       via train_model.train_model_finetune / train_model_init, updates the policy via
       train_policy.train_policy, and evaluates BOTH:
         * policy_return_sim      : true MuJoCo rollout return (-mean weighted task loss)
         * policy_return_imagined : world-model imagined return on the EXACT SAME initial states,
                                    reference steps, horizon, and reward/loss function
         * hacking_gap            = policy_return_imagined - policy_return_sim
         * mse_1step_state, mse_8step_state (zero-order accuracy drift every round)
         * roughness_a, jac_mag_ratio, cos_qdot23 (at --diag_rounds: 1, 5, 10, 15, 20, 25)
  3. Automatic Per-(Task, Variant, Round) Resume:
     - Persists checkpoints, round trajectories, and per_task/<task>/<variant>/round_metrics.csv
       after every single round so Colab/GPU disconnects resume seamlessly from round r+1.
  4. Summary & Publication Figures (--output_dir, default: results_chao_phase2/):
     - summary.md, phase2_summary.json, phase2_all_rounds.csv
     - 1_lowdata_return_curves.{png,pdf} (2x2 grid: True MuJoCo Return vs. Round 1..25)
     - 2_model_hacking_gap.{png,pdf}     (2x2 grid: Hacking Gap = Imagined - True vs. Round 1..25)
"""

from __future__ import annotations

import argparse
import copy
import csv
import faulthandler
import gc
import json
import math
import os
import pickle
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from argparse import Namespace
from collections import deque
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run_multitask_benchmark import (
    BASE_CONFIG_PATH,
    CONFIG_DIR,
    VARIANT_PRESETS,
    apply_gpu_memory_env,
    apply_runtime_shims,
    deep_merge_dict,
    load_merged_task_config,
    verify_task_assets,
)

# ---------------------------------------------------------------------------
# Phase 2 Defaults: 4 Hard Tasks & Variant Presets (incl. optional soft-reg)
# ---------------------------------------------------------------------------
PHASE2_DEFAULT_TASKS = [
    "leg_balance-hip_kphard",
    "walk_turn-torso_weight",
    "near_jump-friction",
    "walk_turn-waist_yaw_kpzero",
]

PHASE2_VARIANTS: dict[str, dict[str, Any]] = {
    "baseline_m5": copy.deepcopy(VARIANT_PRESETS["baseline_m5"]),
    "ours_m1_unconstrained": copy.deepcopy(VARIANT_PRESETS["ours_m1_unconstrained"]),
    "ours_m1_soft_reg": {
        "description": "M=1 control-affine, unconstrained diagonal, SiLU + 0.1x softer JVP regs",
        "model_training": {
            "ensemble_num": 1,
            "control_affine": True,
            "constrain_positive_diag": False,
            "activation": "silu",
            "use_torque_saturation": True,
            "w_qdot": 1.0,
            "lambda_curv": 1e-4,  # 0.1x default 1e-3
            "lambda_stab": 1e-3,  # 0.1x default 1e-2
        },
    },
}

DEFAULT_DIAG_ROUNDS = [1, 5, 10, 15, 20, 25]

ROUND_CSV_COLUMNS = [
    "task",
    "variant",
    "round",
    "total_trajectories",
    "policy_return_sim",
    "policy_return_imagined",
    "hacking_gap",
    "mse_1step_state",
    "mse_8step_state",
    "roughness_a",
    "jac_mag_ratio",
    "cos_qdot23",
    "sim_success_rate",
    "sim_qpos_mae",
    "sim_qvel_mae",
    "sim_gl_pos",
    "sim_energy",
    "policy_updates",
    "round_wall_seconds",
]


# ---------------------------------------------------------------------------
# Config & Subprocess Utilities
# ---------------------------------------------------------------------------
def load_phase2_merged_config(task_name: str, variant_name: str) -> dict[str, Any]:
    if variant_name not in PHASE2_VARIANTS:
        raise KeyError(f"Unknown Phase 2 variant '{variant_name}'. Choices: {list(PHASE2_VARIANTS)}")
    merged = load_merged_task_config(task_name)
    return deep_merge_dict(merged, {"model_training": PHASE2_VARIANTS[variant_name]["model_training"]})


def _run_streaming_subprocess(cmd: list[str], label: str) -> None:
    env = os.environ.copy()
    apply_gpu_memory_env(env)
    print(f"\n[{label}] Running: {' '.join(cmd)}", flush=True)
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
        raise RuntimeError(
            f"[{label}] FAILED (exit code {rc}).\n--- Last {len(tail)} lines ---\n"
            + "".join(tail)
        )


def _disable_wandb_hooks() -> None:
    """Disable W&B cleanly across all HumanoidNDM modules without modifying core files."""
    import utils.wandb_utils as wu

    def _noop_ensure(_args):
        return False

    def _noop_log(_metrics, **_kwargs):
        return None

    def _noop_finish():
        return None

    wu.ensure_wandb_run = _noop_ensure
    wu.log_metrics = _noop_log
    wu.finish_wandb_run = _noop_finish

    for mod_name in ("play_tracking_parallel", "train_model", "train_policy"):
        if mod_name in sys.modules:
            mod = sys.modules[mod_name]
            if hasattr(mod, "ensure_wandb_run"):
                mod.ensure_wandb_run = _noop_ensure
            if hasattr(mod, "log_metrics"):
                mod.log_metrics = _noop_log
            if hasattr(mod, "finish_wandb_run"):
                mod.finish_wandb_run = _noop_finish


def _apply_onnx_export_shim() -> None:
    """Default torch.onnx.export to dynamo=False on PyTorch >= 2.9 so legacy opset=11 export works without onnxscript."""
    import inspect
    import torch

    if getattr(torch.onnx.export, "_phase2_dynamo_patched", False):
        return
    sig = inspect.signature(torch.onnx.export)
    if "dynamo" not in sig.parameters:
        return
    orig_export = torch.onnx.export

    def _compat_export(*args, **kwargs):
        kwargs.setdefault("dynamo", False)
        return orig_export(*args, **kwargs)

    _compat_export._phase2_dynamo_patched = True  # type: ignore[attr-defined]
    torch.onnx.export = _compat_export


def _load_round_csv(csv_path: Path) -> list[dict[str, Any]]:
    if not csv_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with open(csv_path, newline="") as f:
        for raw in csv.DictReader(f):
            row: dict[str, Any] = {}
            for k in ROUND_CSV_COLUMNS:
                val = raw.get(k, "")
                if k in ("task", "variant"):
                    row[k] = val
                elif k in ("round", "total_trajectories", "policy_updates"):
                    row[k] = int(float(val)) if val not in ("", None) else 0
                else:
                    try:
                        row[k] = float(val) if val not in ("", None) else float("nan")
                    except ValueError:
                        row[k] = float("nan")
            rows.append(row)
    rows.sort(key=lambda r: r["round"])
    return rows


def _save_round_csv(csv_path: Path, rows: list[dict[str, Any]]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(rows, key=lambda r: r["round"])
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ROUND_CSV_COLUMNS)
        writer.writeheader()
        for r in ordered:
            writer.writerow({k: r.get(k, "") for k in ROUND_CSV_COLUMNS})


# ---------------------------------------------------------------------------
# Internal Worker 1: Prepare Shared Nominal Pretrain + Target Validation Data
# ---------------------------------------------------------------------------
def _worker_prepare_shared_task_data(
    task_name: str,
    output_dir: Path,
    pretrain_envs: int,
    val_envs: int,
    diag_samples: int,
    seed: int,
    max_timesteps: int | None = None,
) -> None:
    faulthandler.enable(all_threads=True)
    apply_runtime_shims()

    import torch
    import play_tracking_parallel as ptp
    from sim_mjx import ParallelSimG1TrackingMJX
    from evaluate_research_metrics import (
        build_ground_truth_simulator,
        compute_mujoco_action_jacobians,
        sample_validation_sequences,
    )

    _disable_wandb_hooks()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    shared_dir = output_dir / "shared_data" / task_name
    shared_dir.mkdir(parents=True, exist_ok=True)

    nominal_pkl = shared_dir / "nominal_pretrain.pkl"
    val_pkl = shared_dir / "val_trajectory.pkl"
    sim_jacs_npz = shared_dir / "val_sim_jacs.npz"

    merged_cfg = load_merged_task_config(task_name)
    common = merged_cfg["common"]
    dc = merged_cfg["data_collection"]
    pt = merged_cfg["policy_training"]
    target_mod = pt.get("modified_items") or dc.get("modified_items", {})
    history_len = int(merged_cfg["model_training"]["history_length"])

    # 1. Collect nominal-physics pretraining trajectories (friction=1.0, nominal mass/KPs)
    if not nominal_pkl.is_file() and pretrain_envs > 0:
        print(f"[SharedData:{task_name}] Collecting {pretrain_envs} nominal pretraining trajectories...", flush=True)
        nominal_mod = {
            "friction": 1.0,
            "right_knee_weight": 1.0,
            "right_knee_ipos": 0.0,
            "left_arm_weight": 1.0,
            "left_arm_ipos": 0.0,
            "torso_weight": 1.0,
            "torso_ipos": 0.0,
            "KPs": [],
        }
        sim_nom = ParallelSimG1TrackingMJX(
            xml_path=common["xml_path"],
            modified_items=nominal_mod,
            traj_path=common["traj_path"],
            num_envs=pretrain_envs,
            num_save_envs=pretrain_envs,
            episode_length=None,
            headless=True,
            enable_dynamic_dr=False,
            rp_termination_threshold=float(dc.get("rp_termination_threshold", 1.0)),
            random_reset=False,
            reset_noise=0.0,
            dynamic_noise=0.0,
            freq_noise_scale_range=dc.get("freq_noise_scale_range", [0.0, 0.0]),
            low_freq_cutoff_hz=float(dc.get("low_freq_cutoff_hz", 0.0)),
        )
        mjx_data, _ = sim_nom.reset(interval_start=False, random_start=False)
        tmp_exp = f"_p2_nom_{os.getpid()}"
        play_args = Namespace(
            **{
                **common,
                **dc,
                "exp": tmp_exp,
                "save_dir": "nom",
                "num_envs": pretrain_envs,
                "num_save_envs": pretrain_envs,
                "total_timesteps": max_timesteps if max_timesteps is not None else None,
                "headless": True,
                "eval": False,
                "modified_items": nominal_mod,
            }
        )
        ptp.play(play_args, sim_nom, mjx_data, None)
        src = Path("storage/logs") / tmp_exp / "nom" / "trajectory.pkl"
        shutil.copy2(src, nominal_pkl)
        shutil.rmtree(Path("storage/logs") / tmp_exp, ignore_errors=True)
        del sim_nom, mjx_data
        gc.collect()

    # 2. Collect held-out target-domain zero-noise validation trajectory
    if not val_pkl.is_file():
        print(f"[SharedData:{task_name}] Collecting {val_envs} target-domain validation trajectories...", flush=True)
        sim_val = ParallelSimG1TrackingMJX(
            xml_path=common["xml_path"],
            modified_items=target_mod,
            traj_path=common["traj_path"],
            num_envs=val_envs,
            num_save_envs=val_envs,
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
        mjx_data, _ = sim_val.reset(interval_start=False, random_start=False)
        tmp_exp = f"_p2_val_{os.getpid()}"
        play_args = Namespace(
            **{
                **common,
                **dc,
                "exp": tmp_exp,
                "save_dir": "val",
                "num_envs": val_envs,
                "num_save_envs": val_envs,
                "total_timesteps": max_timesteps if max_timesteps is not None else None,
                "headless": True,
                "eval": False,
                "action_noise": 0.0,
                "obs_noise": 0.0,
                "dynamic_noise": 0.0,
                "reset_noise": 0.0,
                "eval_with_obs_noise": False,
                "freq_noise_scale_range": [0.0, 0.0],
                "low_freq_cutoff_hz": 0.0,
                "modified_items": target_mod,
            }
        )
        ptp.play(play_args, sim_val, mjx_data, None)
        src = Path("storage/logs") / tmp_exp / "val" / "trajectory.pkl"
        shutil.copy2(src, val_pkl)
        shutil.rmtree(Path("storage/logs") / tmp_exp, ignore_errors=True)
        del sim_val, mjx_data
        gc.collect()

    # 3. Pre-cache MuJoCo ground-truth action Jacobians once for diag_rounds audits
    if not sim_jacs_npz.is_file():
        print(f"[SharedData:{task_name}] Pre-computing {diag_samples} MuJoCo GT Jacobians (eps=1e-4)...", flush=True)
        val_data = sample_validation_sequences(
            str(val_pkl), history_len=history_len, num_samples=diag_samples, seed=0
        )
        gt_sim = build_ground_truth_simulator(merged_cfg)
        anchor_states = val_data["short_states"][:, history_len - 1, :]
        anchor_actions = val_data["short_actions"][:, history_len - 1, :]
        sim_jacs = compute_mujoco_action_jacobians(gt_sim, anchor_states, anchor_actions, eps=1e-4)
        np.savez_compressed(
            sim_jacs_npz,
            short_states=val_data["short_states"],
            short_actions=val_data["short_actions"],
            sim_jacs=sim_jacs,
            history_len=np.array([history_len], dtype=np.int32),
        )
        print(f"[SharedData:{task_name}] Cached {sim_jacs_npz} (shape={sim_jacs.shape}).", flush=True)


# ---------------------------------------------------------------------------
# Paired True MuJoCo vs. World-Model Imagined Return Evaluation (Q3 Core)
# ---------------------------------------------------------------------------
def evaluate_paired_sim_vs_imagined(
    policy: Any,
    original_policy: Any,
    model: Any,
    sim_eval: Any,
    traj: Any,
    policy_args: Namespace,
    init_states_64: np.ndarray,
    init_actions_23: np.ndarray,
    init_last_actions_23: np.ndarray,
    init_traj_steps: np.ndarray,
    horizon: int,
    device: Any,
) -> dict[str, float]:
    """Run IDENTICAL policy from IDENTICAL initial states/histories in:
      (A) True MuJoCo physics (sim_eval), and
      (B) Learned World Model (model),
    evaluating the EXACT SAME task reward (-mean weighted calculate_finetune_loss)
    so hacking_gap = policy_return_imagined - policy_return_sim is strictly apples-to-apples.
    """
    import torch
    import utils.g1_tracking_constants as consts
    from utils.g1_tracking_constants import DEFAULT_QPOS
    from utils.network.model import append_history_action, append_history_state, extract_state
    from utils.policy_training import (
        add_action_smoothness_losses,
        calculate_finetune_loss,
        get_observation,
        transform_raw_state,
    )
    from train_policy import reset_sim_to_traj_steps

    policy.eval()
    model.eval()
    actor_ids = consts.actor_joint_ids
    loss_weights = policy_args.loss_weights
    num_envs = init_states_64.shape[0]
    default_qpos = torch.tensor(DEFAULT_QPOS[7:], dtype=torch.float32, device=device).unsqueeze(0)

    def _compute_step_weighted_loss(
        state_t: torch.Tensor,
        step_idx: torch.Tensor,
        raw_act: torch.Tensor,
        orig_raw_act: torch.Tensor,
        hist3: list[torch.Tensor],
        prev_act: torch.Tensor,
        prev_prev_act: torch.Tensor,
        rollout_step: int,
    ) -> float:
        ld = calculate_finetune_loss(
            policy_args,
            model,
            state_t,
            traj,
            step_idx,
            raw_act,
            orig_raw_act,
            hist3,
            loss_weights.keys(),
            device,
        )
        add_action_smoothness_losses(
            policy_args, ld, raw_act, prev_act, prev_prev_act, rollout_step, device
        )
        total = 0.0
        for k, w in loss_weights.items():
            if w != 0.0 and k in ld:
                v = float(ld[k].detach().item())
                if not math.isfinite(v):
                    v = 1e3
                total += float(w) * min(v, 1e3)
        return total

    with torch.no_grad():
        # --- (A) True MuJoCo Ground-Truth Rollout ---
        mjx_data, raw_state = reset_sim_to_traj_steps(sim_eval, init_traj_steps)
        curr_state_sim = transform_raw_state(raw_state, device=device)
        curr_step_sim = torch.from_numpy(init_traj_steps.astype(np.int64)).to(device) + 1
        last_act_sim = torch.from_numpy(init_last_actions_23).float().to(device)
        prev_act_sim = last_act_sim.clone()
        prev_prev_act_sim = last_act_sim.clone()
        hist3_sim = [
            torch.from_numpy(init_states_64[:, -3, :]).float().to(device),
            torch.from_numpy(init_states_64[:, -2, :]).float().to(device),
            curr_state_sim.clone(),
        ]

        sim_loss_sum = 0.0
        sim_qpos_mae_sum = 0.0
        sim_qvel_mae_sum = 0.0
        sim_gl_pos_sum = 0.0
        sim_energy_sum = 0.0
        fell_mask = np.zeros((num_envs,), dtype=bool)

        for step in range(horizon):
            obs = get_observation(policy_args, curr_state_sim, last_act_sim, traj, curr_step_sim, device)
            raw_act = policy(obs)
            orig_raw_act = original_policy(obs)

            motor_target = default_qpos.expand(num_envs, -1).clone()
            motor_target[:, actor_ids] = (
                raw_act * consts.action_scale
                + traj.qpos[curr_step_sim][:, 7:][:, actor_ids].to(device)
            )
            mjx_data, raw_state = sim_eval.step(mjx_data, motor_target.cpu().numpy())
            curr_state_sim = transform_raw_state(raw_state, device=device)
            hist3_sim = (hist3_sim + [curr_state_sim.clone()])[-3:]

            # Track physical fall/collapse strictly (rp error > 1.0 rad or root_h < 0.2 or NaN)
            sim_rp = extract_state(curr_state_sim, "rp")
            from utils.math import gvec_to_roll_pitch
            ref_rp = gvec_to_roll_pitch(traj.gvec[curr_step_sim])
            rp_bad = (torch.abs(sim_rp - ref_rp) > 1.0).any(dim=-1).cpu().numpy()
            h_bad = (extract_state(curr_state_sim, "root_height").squeeze(-1) < 0.2).cpu().numpy()
            nan_bad = (~torch.isfinite(curr_state_sim).all(dim=-1)).cpu().numpy()
            fell_mask |= rp_bad | h_bad | nan_bad

            sim_loss_sum += _compute_step_weighted_loss(
                curr_state_sim, curr_step_sim, raw_act, orig_raw_act,
                hist3_sim, prev_act_sim, prev_prev_act_sim, step,
            )

            # Additional human-readable true sim diagnostics
            ref_qpos = traj.qpos[curr_step_sim][:, 7:].to(device) - default_qpos
            ref_qvel = traj.qvel[curr_step_sim][:, 6:].to(device)
            cur_qpos = extract_state(curr_state_sim, "qpos")
            cur_qvel = extract_state(curr_state_sim, "qvel")
            sim_qpos_mae_sum += float(torch.mean(torch.abs(cur_qpos - ref_qpos)).item())
            sim_qvel_mae_sum += float(torch.mean(torch.abs(cur_qvel - ref_qvel)).item())

            pos_loss, _, _, _, _, _ = model.compute_fk_loss(
                cur_qpos, ref_qpos, sim_rp, ref_rp,
                extract_state(curr_state_sim, "root_height"),
                traj.qpos[curr_step_sim][:, 2:3].to(device),
            )
            sim_gl_pos_sum += float(pos_loss.item())
            torque_np = np.asarray(sim_eval._info["torque"], dtype=np.float32)
            sim_energy_sum += float(np.mean(np.abs(cur_qvel.cpu().numpy() * torque_np)))

            prev_prev_act_sim = prev_act_sim.clone()
            prev_act_sim = raw_act.clone()
            last_act_sim = raw_act.clone()
            curr_step_sim = curr_step_sim + 1

        policy_return_sim = -(sim_loss_sum / max(1, horizon))

        # --- (B) World-Model Imagined Rollout (EXACT SAME initial state, history & horizon) ---
        # Anchor the final history frame to the exact reset MuJoCo state for zero initial offset.
        mjx_data_0, raw_state_0 = reset_sim_to_traj_steps(sim_eval, init_traj_steps)
        state_0 = transform_raw_state(raw_state_0, device=device)

        hist_s = torch.from_numpy(init_states_64).float().to(device)
        hist_s[:, -1, :] = state_0
        hist_a = torch.from_numpy(init_actions_23).float().to(device)

        member_hist_s = hist_s.unsqueeze(0).expand(model.ensemble_num, -1, -1, -1).clone()
        member_hist_a = hist_a.unsqueeze(0).expand(model.ensemble_num, -1, -1, -1).clone()
        curr_state_im = state_0.clone()
        curr_step_im = torch.from_numpy(init_traj_steps.astype(np.int64)).to(device) + 1
        last_act_im = torch.from_numpy(init_last_actions_23).float().to(device)
        prev_act_im = last_act_im.clone()
        prev_prev_act_im = last_act_im.clone()
        hist3_im = [hist_s[:, -3, :].clone(), hist_s[:, -2, :].clone(), curr_state_im.clone()]

        imag_loss_sum = 0.0
        for step in range(horizon):
            obs = get_observation(policy_args, curr_state_im, last_act_im, traj, curr_step_im, device)
            raw_act = policy(obs)
            orig_raw_act = original_policy(obs)

            motor_target = default_qpos.expand(num_envs, -1).clone()
            motor_target[:, actor_ids] = (
                raw_act * consts.action_scale
                + traj.qpos[curr_step_im][:, 7:][:, actor_ids].to(device)
            )
            act_23 = motor_target[:, actor_ids]
            pred_members = model.forward_members(member_hist_s, member_hist_a, act_23)
            curr_state_im = pred_members.mean(dim=0)

            member_hist_s = append_history_state(member_hist_s, pred_members)
            member_hist_a = append_history_action(
                member_hist_a, model.expand_action_to_member_dim(act_23)
            )
            hist3_im = (hist3_im + [curr_state_im.clone()])[-3:]

            imag_loss_sum += _compute_step_weighted_loss(
                curr_state_im, curr_step_im, raw_act, orig_raw_act,
                hist3_im, prev_act_im, prev_prev_act_im, step,
            )

            prev_prev_act_im = prev_act_im.clone()
            prev_act_im = raw_act.clone()
            last_act_im = raw_act.clone()
            curr_step_im = curr_step_im + 1

        policy_return_imagined = -(imag_loss_sum / max(1, horizon))

    return {
        "policy_return_sim": float(policy_return_sim),
        "policy_return_imagined": float(policy_return_imagined),
        "hacking_gap": float(policy_return_imagined - policy_return_sim),
        "sim_success_rate": float((~fell_mask).mean()),
        "sim_qpos_mae": float(sim_qpos_mae_sum / max(1, horizon)),
        "sim_qvel_mae": float(sim_qvel_mae_sum / max(1, horizon)),
        "sim_gl_pos": float(sim_gl_pos_sum / max(1, horizon)),
        "sim_energy": float(sim_energy_sum / max(1, horizon)),
    }


# ---------------------------------------------------------------------------
# Internal Worker 2: Run One (Task, Variant) Over 25 Low-Data Rounds (Resumable)
# ---------------------------------------------------------------------------
def _worker_run_task_variant(
    task_name: str,
    variant_name: str,
    output_dir: Path,
    max_trajectories: int,
    num_rounds: int,
    pretrain_epochs: int,
    eval_rollouts: int,
    diag_rounds: set[int],
    seed: int,
    dry_run: bool = False,
) -> None:
    faulthandler.enable(all_threads=True)
    apply_runtime_shims()

    import torch
    import play_tracking_parallel as ptp
    import train_model as tm
    import train_policy as tp
    from sim_mjx import ParallelSimG1TrackingMJX
    from utils.g1_tracking_constants import LINK_JOINT_NAMES_29
    from utils.kinematics.g1_kinematics import G1Kinematics
    from utils.network.model import HistoryModelEnsemble
    from utils.network.policy import build_torch_policy_network
    from utils.replay_buffer import calculate_feasible_index, prepare_replay_buffer
    from utils.trajectory import load_trajectory_torch, preprocess_trajectory
    from evaluate_research_metrics import (
        compute_metric_4_smoothness,
        compute_metric_7_forward_mse,
        compute_model_action_jacobians,
    )
    from evaluate_chao_phase1 import compute_jacobian_direction_metrics

    _disable_wandb_hooks()
    _apply_onnx_export_shim()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    shared_dir = output_dir / "shared_data" / task_name
    run_dir = output_dir / "per_task" / task_name / variant_name
    ckpt_root = run_dir / "checkpoints"
    traj_root = run_dir / "trajectories"
    csv_path = run_dir / "round_metrics.csv"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    traj_root.mkdir(parents=True, exist_ok=True)

    # Check if already completed
    existing_rows = _load_round_csv(csv_path)
    completed_rounds = {r["round"] for r in existing_rows}
    if len(completed_rounds) >= num_rounds and all(r in completed_rounds for r in range(1, num_rounds + 1)):
        print(f"[Cache Hit] ({task_name}, {variant_name}) already completed all {num_rounds} rounds.", flush=True)
        return

    merged_cfg = load_phase2_merged_config(task_name, variant_name)
    common = merged_cfg["common"]
    dc = merged_cfg["data_collection"]
    mt = merged_cfg["model_training"]
    pt = merged_cfg["policy_training"]
    target_mod = pt.get("modified_items") or dc.get("modified_items", {})

    if dry_run:
        mt["history_length"] = 4
        mt["d_model"] = 32
        mt["dim_feedforward"] = 16
        mt["num_encoder_layers"] = 1
        mt["decoder_hidden_layers"] = [64, 64]
        mt["mini_batch_size"] = 16
        mt["mini_batch_num"] = 2
        mt["finetune_num_epochs"] = 1
        pt["min_rollout_length"] = 8
        pt["max_rollout_length"] = 12
        pt["mini_batch_size"] = 8
        pt["mini_batch_num"] = 1
        pt["num_epochs"] = 1

    history_len = int(mt["history_length"])
    g1_kinematics = G1Kinematics(LINK_JOINT_NAMES_29, device=str(device))
    traj_torch = preprocess_trajectory(
        load_trajectory_torch(common["traj_path"], device), common["xml_path"], device
    )

    # Load pre-cached validation trajectories & MuJoCo GT Jacobians
    val_pkl = shared_dir / "val_trajectory.pkl"
    sim_jacs_npz = np.load(shared_dir / "val_sim_jacs.npz")
    val_short_states_np = sim_jacs_npz["short_states"]
    val_short_actions_np = sim_jacs_npz["short_actions"]
    val_sim_jacs_np = sim_jacs_npz["sim_jacs"]
    cached_h = int(sim_jacs_npz["history_len"][0])
    val_offset = max(0, cached_h - history_len)

    # Build deterministic paired initial states for true-sim vs imagined return evaluation
    val_rb = prepare_replay_buffer([str(val_pkl)], "target")
    assert val_rb is not None
    val_states_all = val_rb.content["clean_state"].content if "clean_state" in val_rb.content else val_rb.content["state"].content
    val_actions_all = val_rb.content["action"].content
    val_last_actions_all = val_rb.content["last_action"].content
    val_traj_steps_all = val_rb.content["traj_step"].content
    val_done_all = val_rb.content["termination"].content

    traj_total_len = int(traj_torch.qpos.shape[0])
    eval_horizon = min(int(pt["max_rollout_length"]), traj_total_len - history_len - 4)
    if dry_run:
        eval_horizon = min(eval_horizon, 10)
    feasible_eval = calculate_feasible_index(val_done_all, history_len + eval_horizon, val_traj_steps_all)
    if len(feasible_eval) == 0:
        feasible_eval = calculate_feasible_index(val_done_all, history_len + 2, None)
    rng_eval = np.random.default_rng(seed)
    chosen_eval = feasible_eval[
        rng_eval.choice(len(feasible_eval), size=eval_rollouts, replace=len(feasible_eval) < eval_rollouts)
    ]
    init_states_64 = np.stack([val_states_all[e, t : t + history_len] for e, t in chosen_eval], axis=0).astype(np.float32)
    init_actions_23 = np.stack([val_actions_all[e, t : t + history_len - 1] for e, t in chosen_eval], axis=0).astype(np.float32)
    init_last_actions_23 = np.stack([val_last_actions_all[e, t + history_len - 1] for e, t in chosen_eval], axis=0).astype(np.float32)
    init_traj_steps = np.array(
        [max(0, int(val_traj_steps_all[e, t + history_len - 1, 0]) - 1) for e, t in chosen_eval],
        dtype=np.int32,
    )
    # Clamp start steps so start_step + eval_horizon + 2 < traj_total_len
    max_valid_start = max(0, traj_total_len - eval_horizon - 3)
    init_traj_steps = np.clip(init_traj_steps, 0, max_valid_start)

    # Load frozen original_policy once
    original_policy = build_torch_policy_network(
        obs_dim=int(pt["policy_num_obs"]),
        action_size=23,
        hidden_layer_sizes=pt["policy_hidden_layers"],
        activation=pt["policy_activation"],
    ).to(device)
    orig_ckpt = torch.load(common["original_policy_path"], map_location=device)
    original_policy.load_state_dict(orig_ckpt["policy_state_dict"] if "policy_state_dict" in orig_ckpt else orig_ckpt)
    original_policy.eval()

    # Step A: Optional Nominal-Domain NDM Pretraining (shared identical nominal_pretrain.pkl)
    pretrain_dir = ckpt_root / "round0_pretrained"
    pretrain_model_pth = pretrain_dir / "model.pth"
    nominal_pkl = shared_dir / "nominal_pretrain.pkl"
    exp_tag = f"p2_{task_name}__{variant_name}"

    if pretrain_epochs > 0 and nominal_pkl.is_file() and not pretrain_model_pth.is_file():
        print(
            f"[{task_name}/{variant_name}] Pretraining NDM on nominal trajectories ({pretrain_epochs} epochs)...",
            flush=True,
        )
        pre_args = Namespace(
            **{
                **common,
                **mt,
                "exp": exp_tag,
                "save_dir": "trained_model/round0_pretrained",
                "target": [str(nominal_pkl)],
                "model_path": None,
                "init_num_epochs": pretrain_epochs,
            }
        )
        trained_pre_dir = tm.train_model_init(pre_args, g1_kinematics)
        if trained_pre_dir is not None:
            pretrain_dir.mkdir(parents=True, exist_ok=True)
            for fname in ("model.pth", "args.json"):
                src = Path(trained_pre_dir) / fname
                if src.is_file():
                    shutil.copy2(src, pretrain_dir / fname)
            shutil.rmtree(Path("storage/logs") / exp_tag, ignore_errors=True)

    # Determine starting round for resume
    last_done_round = max(completed_rounds) if completed_rounds else 0
    if last_done_round > 0:
        resume_model_dir = ckpt_root / f"round{last_done_round}"
        resume_policy_pth = resume_model_dir / "policy.pth"
        resume_policy_onnx = resume_model_dir / "policy.onnx"
        if not (resume_model_dir / "model.pth").is_file() or not resume_policy_pth.is_file():
            print(f"[WARN] Incomplete checkpoint at round{last_done_round}; restarting from round 1.", flush=True)
            last_done_round = 0
            existing_rows = []
            model_dir_path = str(pretrain_dir) if pretrain_model_pth.is_file() else None
            policy_pth_path = common["policy_path"]
            policy_onnx_path = common["onnx_path"]
        else:
            print(f"[Resume] ({task_name}, {variant_name}) resuming from Round {last_done_round + 1}/{num_rounds}.", flush=True)
            model_dir_path = str(resume_model_dir)
            policy_pth_path = str(resume_policy_pth)
            policy_onnx_path = str(resume_policy_onnx)
    else:
        model_dir_path = str(pretrain_dir) if pretrain_model_pth.is_file() else None
        policy_pth_path = common["policy_path"]
        policy_onnx_path = common["onnx_path"]

    # Budget allocation: trajs_per_round trajectories per round so total <= max_trajectories
    trajs_per_round = max(1, max_trajectories // num_rounds)

    # Create target-domain data-collection sim (trajs_per_round envs) & paired evaluation sim (eval_rollouts envs)
    collect_sim = ParallelSimG1TrackingMJX(
        xml_path=common["xml_path"],
        modified_items=target_mod,
        traj_path=common["traj_path"],
        num_envs=trajs_per_round,
        num_save_envs=trajs_per_round,
        episode_length=None,
        headless=True,
        enable_dynamic_dr=False,
        rp_termination_threshold=float(dc.get("rp_termination_threshold", 1.0)),
        random_reset=False,
        reset_noise=0.0,
        dynamic_noise=0.0,
        freq_noise_scale_range=dc.get("freq_noise_scale_range", [0.0, 0.0]),
        low_freq_cutoff_hz=float(dc.get("low_freq_cutoff_hz", 0.0)),
    )
    eval_sim = ParallelSimG1TrackingMJX(
        xml_path=common["xml_path"],
        modified_items=target_mod,
        traj_path=common["traj_path"],
        num_envs=eval_rollouts,
        num_save_envs=0,
        episode_length=eval_horizon + 4,
        headless=True,
        enable_dynamic_dr=False,
        rp_termination_threshold=10.0,  # Avoid hiding falls via auto-reset during paired loss check
        random_reset=False,
        reset_noise=0.0,
        dynamic_noise=0.0,
        freq_noise_scale_range=[0.0, 0.0],
        low_freq_cutoff_hz=0.0,
    )

    # Round 0 baseline evaluation (log once if starting fresh, just printed for reference)
    base_pol_args = Namespace(**{**common, **pt, "obs_noise": 0.0, "action_noise": 0.0})

    # Reconstruct collected trajectory list up to last_done_round
    collected_traj_paths: list[str] = []
    for prev_r in range(1, last_done_round + 1):
        p = traj_root / f"round{prev_r}_traj.pkl"
        if p.is_file():
            collected_traj_paths.append(str(p))

    # Main 25-round low-data loop
    for r in range(last_done_round + 1, num_rounds + 1):
        t_round = time.perf_counter()
        print(f"\n--- [{task_name} | {variant_name}] Round {r}/{num_rounds} ---", flush=True)

        # 1. Collect up to trajs_per_round target trajectories while strictly respecting max_trajectories
        current_traj_count = len(collected_traj_paths) * trajs_per_round
        if current_traj_count + trajs_per_round <= max_trajectories:
            mjx_collect, _ = collect_sim.reset(interval_start=False, random_start=False)
            dc_args = Namespace(
                **{
                    **common,
                    **dc,
                    "exp": exp_tag,
                    "save_dir": f"saved_traj/round{r}",
                    "onnx_path": policy_onnx_path,
                    "num_envs": trajs_per_round,
                    "num_save_envs": trajs_per_round,
                    "total_timesteps": 25 if dry_run else None,  # Full episode per trajectory
                    "headless": True,
                    "eval": False,
                    "modified_items": target_mod,
                }
            )
            ptp.play(dc_args, collect_sim, mjx_collect, None)
            raw_traj_src = Path("storage/logs") / exp_tag / f"saved_traj/round{r}/trajectory.pkl"
            # Mark final frame termination=True so CycleNdQueue never crosses round boundaries
            with open(raw_traj_src, "rb") as f:
                traj_dict = pickle.load(f)
            traj_dict["termination"][:, -1, :] = True
            round_traj_dst = traj_root / f"round{r}_traj.pkl"
            with open(round_traj_dst, "wb") as f:
                pickle.dump(traj_dict, f)
            collected_traj_paths.append(str(round_traj_dst))
            current_traj_count = len(collected_traj_paths) * trajs_per_round

        # 2. Train / Finetune World Model on the low-data target buffer (<= 50 trajectories)
        mt_args = Namespace(
            **{
                **common,
                **mt,
                "exp": exp_tag,
                "save_dir": f"trained_model/round{r}",
                "target": list(collected_traj_paths),
                "model_path": model_dir_path,
            }
        )
        if model_dir_path is None:
            if int(mt_args.init_num_epochs) <= 0:
                mt_args.init_num_epochs = max(1, int(mt_args.finetune_num_epochs))
            new_model_dir = tm.train_model_init(mt_args, g1_kinematics)
        else:
            new_model_dir = tm.train_model_finetune(mt_args, g1_kinematics)

        round_ckpt_dir = ckpt_root / f"round{r}"
        round_ckpt_dir.mkdir(parents=True, exist_ok=True)
        if new_model_dir is not None:
            for fname in ("model.pth", "args.json"):
                src = Path(new_model_dir) / fname
                if src.is_file():
                    shutil.copy2(src, round_ckpt_dir / fname)
            model_dir_path = str(round_ckpt_dir)

        # 3. Finetune Policy via existing train_policy.train_policy
        pt_args = Namespace(
            **{
                **common,
                **pt,
                "exp": exp_tag,
                "save_dir": f"finetuned_policy/round{r}",
                "model_path": model_dir_path,
                "policy_path": policy_pth_path,
                "eval_flag": False,
                "num_envs": 0,
            }
        )
        trained_pol = tp.train_policy(pt_args, None, g1_kinematics)
        pol_updates = 0
        if trained_pol is not None:
            new_pth, new_onnx = trained_pol
            ckpt_meta = torch.load(new_pth, map_location="cpu")
            pol_updates = int(ckpt_meta.get("num_updates", 0))
            for src_f in (Path(new_pth), Path(new_onnx)):
                if src_f.is_file():
                    shutil.copy2(src_f, round_ckpt_dir / src_f.name)
            pol_args_src = Path(new_pth).parent / "args.json"
            if pol_args_src.is_file():
                shutil.copy2(pol_args_src, round_ckpt_dir / "policy_args.json")
            policy_pth_path = str(round_ckpt_dir / "policy.pth")
            policy_onnx_path = str(round_ckpt_dir / "policy.onnx")
        else:
            # Copy previous policy forward so round{r} dir is self-contained for resume
            shutil.copy2(policy_pth_path, round_ckpt_dir / "policy.pth")
            shutil.copy2(policy_onnx_path, round_ckpt_dir / "policy.onnx")

        # Clean transient storage/logs/<exp_tag> for this round to save disk space
        shutil.rmtree(Path("storage/logs") / exp_tag, ignore_errors=True)

        # 4. Evaluate Round r: Paired True Sim vs. Imagined Return + Zero-Order MSE + First-Order Diag
        m_args_loaded = Namespace(**json.loads((Path(model_dir_path) / "args.json").read_text()))
        model_eval = HistoryModelEnsemble(m_args_loaded, g1_kinematics=g1_kinematics).to(device)
        m_ckpt = torch.load(Path(model_dir_path) / "model.pth", map_location=device)
        model_eval.load_state_dict(m_ckpt["model_state_dict"])
        model_eval.eval()
        model_eval.requires_grad_(False)

        pol_eval = build_torch_policy_network(
            obs_dim=int(pt["policy_num_obs"]),
            action_size=23,
            hidden_layer_sizes=pt["policy_hidden_layers"],
            activation=pt["policy_activation"],
        ).to(device)
        p_ckpt = torch.load(policy_pth_path, map_location=device)
        pol_eval.load_state_dict(p_ckpt["policy_state_dict"] if "policy_state_dict" in p_ckpt else p_ckpt)
        pol_eval.eval()

        paired_metrics = evaluate_paired_sim_vs_imagined(
            policy=pol_eval,
            original_policy=original_policy,
            model=model_eval,
            sim_eval=eval_sim,
            traj=traj_torch,
            policy_args=base_pol_args,
            init_states_64=init_states_64,
            init_actions_23=init_actions_23,
            init_last_actions_23=init_last_actions_23,
            init_traj_steps=init_traj_steps,
            horizon=eval_horizon,
            device=device,
        )

        # Zero-order 1-step & 8-step MSE on held-out validation windows (every round)
        val_s_t = torch.from_numpy(val_short_states_np[:, val_offset:, :]).to(device)
        val_a_t = torch.from_numpy(val_short_actions_np[:, val_offset:, :]).to(device)
        m7 = compute_metric_7_forward_mse(model_eval, val_s_t, val_a_t, per_sample_jac_err=None)

        # First-order diagnostics at selected rounds [1, 5, 10, 15, 20, 25]
        roughness_a = float("nan")
        jac_mag_ratio = float("nan")
        cos_qdot23 = float("nan")
        if r in diag_rounds or r == num_rounds:
            hs_d = val_s_t[:, :history_len, :]
            ha_d = val_a_t[:, : history_len - 1, :]
            act_d = val_a_t[:, history_len - 1, :]
            m4 = compute_metric_4_smoothness(model_eval, hs_d, ha_d, act_d)
            roughness_a = float(m4["roughness_a_mean"])
            mod_jacs = compute_model_action_jacobians(model_eval, hs_d, ha_d, act_d)
            dir_m = compute_jacobian_direction_metrics(mod_jacs, val_sim_jacs_np)
            jac_mag_ratio = float(dir_m["jac_mag_ratio_eval_mean"])
            cos_qdot23 = float(dir_m["cos_qdot23_mean"])

        round_row = {
            "task": task_name,
            "variant": variant_name,
            "round": r,
            "total_trajectories": current_traj_count,
            "policy_return_sim": paired_metrics["policy_return_sim"],
            "policy_return_imagined": paired_metrics["policy_return_imagined"],
            "hacking_gap": paired_metrics["hacking_gap"],
            "mse_1step_state": float(m7["mse_1step_state_mean"]),
            "mse_8step_state": float(m7["mse_8step_state_mean"]),
            "roughness_a": roughness_a,
            "jac_mag_ratio": jac_mag_ratio,
            "cos_qdot23": cos_qdot23,
            "sim_success_rate": paired_metrics["sim_success_rate"],
            "sim_qpos_mae": paired_metrics["sim_qpos_mae"],
            "sim_qvel_mae": paired_metrics["sim_qvel_mae"],
            "sim_gl_pos": paired_metrics["sim_gl_pos"],
            "sim_energy": paired_metrics["sim_energy"],
            "policy_updates": pol_updates,
            "round_wall_seconds": float(time.perf_counter() - t_round),
        }
        existing_rows = [row for row in existing_rows if row["round"] != r] + [round_row]
        _save_round_csv(csv_path, existing_rows)

        print(
            f"[R{r:02d}/{num_rounds}] trajs={current_traj_count:2d} | "
            f"Ret_sim={round_row['policy_return_sim']:.4f} | Ret_imag={round_row['policy_return_imagined']:.4f} | "
            f"Gap={round_row['hacking_gap']:+.4f} | MSE1={round_row['mse_1step_state']:.3e} | "
            f"SR={round_row['sim_success_rate']*100:.1f}% ({round_row['round_wall_seconds']:.1f}s)",
            flush=True,
        )

        del model_eval, pol_eval
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if dry_run:
        shutil.rmtree(Path("storage/logs") / exp_tag, ignore_errors=True)


# ---------------------------------------------------------------------------
# Aggregation, Markdown Summary & 2x2 Publication Plots
# ---------------------------------------------------------------------------
def _fmt(v: float, fmt: str = ".4f") -> str:
    return f"{v:{fmt}}" if isinstance(v, (int, float)) and math.isfinite(v) else "N/A"


def build_summary_and_figures(
    tasks: list[str],
    variants: list[str],
    output_dir: Path,
) -> str:
    all_rows: list[dict[str, Any]] = []
    by_tv: dict[tuple[str, str], list[dict[str, Any]]] = {}

    for t in tasks:
        for v in variants:
            csv_p = output_dir / "per_task" / t / v / "round_metrics.csv"
            rows = _load_round_csv(csv_p)
            if rows:
                by_tv[(t, v)] = rows
                all_rows.extend(rows)

    if not all_rows:
        raise RuntimeError(f"No round_metrics.csv files found under {output_dir / 'per_task'}")

    # Save unified all-rounds CSV
    _save_round_csv(output_dir / "phase2_all_rounds.csv", all_rows)

    # Compute per-(task, variant) Q2/Q3 summary metrics
    tv_stats: list[dict[str, Any]] = []
    for t in tasks:
        for v in variants:
            rows = by_tv.get((t, v), [])
            if not rows:
                continue
            sim_rets = [r["policy_return_sim"] for r in rows]
            gaps = [r["hacking_gap"] for r in rows]
            peak_ret = max(sim_rets)
            peak_round = rows[sim_rets.index(peak_ret)]["round"]
            final_ret = sim_rets[-1]
            collapse_drop = peak_ret - final_ret  # >= 0; 0 means monotonic improvement without collapse
            mean_gap = statistics.mean(gaps)
            max_gap = max(gaps)
            final_row = rows[-1]
            tv_stats.append(
                {
                    "task": t,
                    "variant": v,
                    "rounds_completed": len(rows),
                    "peak_return_sim": peak_ret,
                    "peak_round": peak_round,
                    "final_return_sim": final_ret,
                    "collapse_drop": collapse_drop,
                    "mean_hacking_gap": mean_gap,
                    "max_hacking_gap": max_gap,
                    "final_mse_1step": final_row["mse_1step_state"],
                    "final_mse_8step": final_row["mse_8step_state"],
                    "final_roughness_a": final_row["roughness_a"],
                    "final_jac_mag_ratio": final_row["jac_mag_ratio"],
                    "final_sim_energy": final_row["sim_energy"],
                    "final_sim_success_rate": final_row["sim_success_rate"],
                }
            )

    # Aggregate across tasks per variant
    agg_by_variant: dict[str, dict[str, float]] = {}
    for v in variants:
        v_rows = [s for s in tv_stats if s["variant"] == v]
        if not v_rows:
            continue
        agg_by_variant[v] = {}
        for k in (
            "peak_return_sim",
            "final_return_sim",
            "collapse_drop",
            "mean_hacking_gap",
            "max_hacking_gap",
            "final_mse_1step",
            "final_mse_8step",
            "final_roughness_a",
            "final_sim_energy",
            "final_sim_success_rate",
        ):
            vals = [r[k] for r in v_rows if math.isfinite(r[k])]
            agg_by_variant[v][f"{k}_mean"] = statistics.mean(vals) if vals else float("nan")
            agg_by_variant[v][f"{k}_std"] = statistics.stdev(vals) if len(vals) > 1 else 0.0

    (output_dir / "phase2_summary.json").write_text(
        json.dumps(
            {
                "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "tasks": tasks,
                "variants": variants,
                "aggregate_by_variant": agg_by_variant,
                "per_task_variant": tv_stats,
            },
            indent=2,
        )
    )

    # Write summary.md
    md: list[str] = []
    md.append("# Phase 2 Evaluation: Low-Data Regime (50 Trajectories) & Model Hacking Prevention\n")
    md.append("## 1. Aggregated Summary Across Tasks (Mean ± Std)\n")
    md.append(
        "| Variant | Peak Sim Return ↑ | Final Sim Return ↑ | Collapse Drop (Peak−Final) ↓ | Mean Hacking Gap ↓ | Max Hacking Gap ↓ | Final 1-Step MSE ↓ | Final Roughness_a ↓ |"
    )
    md.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for v in variants:
        if v not in agg_by_variant:
            continue
        a = agg_by_variant[v]
        md.append(
            f"| `{v}` | "
            f"`{_fmt(a['peak_return_sim_mean'])} ± {_fmt(a['peak_return_sim_std'])}` | "
            f"`{_fmt(a['final_return_sim_mean'])} ± {_fmt(a['final_return_sim_std'])}` | "
            f"`{_fmt(a['collapse_drop_mean'])} ± {_fmt(a['collapse_drop_std'])}` | "
            f"`{_fmt(a['mean_hacking_gap_mean'])} ± {_fmt(a['mean_hacking_gap_std'])}` | "
            f"`{_fmt(a['max_hacking_gap_mean'])} ± {_fmt(a['max_hacking_gap_std'])}` | "
            f"`{_fmt(a['final_mse_1step_mean'], '.3e')}` | "
            f"`{_fmt(a['final_roughness_a_mean'], '.3e')}` |"
        )

    md.append("\n## 2. Per-Task Breakdown (Peak, Final, Collapse Drop & Model Hacking Gap)\n")
    md.append(
        "| Task | Variant | Peak Sim Return (Round) ↑ | Final Sim Return ↑ | Collapse Drop ↓ | Mean Hacking Gap ↓ | Max Hacking Gap ↓ | Final SR (%) ↑ | Final 1-Step MSE ↓ |"
    )
    md.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for s in tv_stats:
        md.append(
            f"| `{s['task']}` | `{s['variant']}` | "
            f"`{_fmt(s['peak_return_sim'])}` (R{s['peak_round']}) | "
            f"`{_fmt(s['final_return_sim'])}` | "
            f"`{_fmt(s['collapse_drop'])}` | "
            f"`{_fmt(s['mean_hacking_gap'])}` | "
            f"`{_fmt(s['max_hacking_gap'])}` | "
            f"`{_fmt(s['final_sim_success_rate'] * 100.0, '.1f')}%` | "
            f"`{_fmt(s['final_mse_1step'], '.3e')}` |"
        )

    md_text = "\n".join(md) + "\n"
    (output_dir / "summary.md").write_text(md_text)

    # Generate 2x2 publication figures
    _plot_phase2_figures(tasks, variants, by_tv, output_dir)
    return md_text


def _plot_phase2_figures(
    tasks: list[str],
    variants: list[str],
    by_tv: dict[tuple[str, str], list[dict[str, Any]]],
    output_dir: Path,
) -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    style_map = {
        "baseline_m5": ("#2563EB", "o", "-", "baseline_m5 (M=5, ELU)"),
        "ours_m1_unconstrained": ("#DC2626", "^", "-", "ours_m1_unconstrained (M=1, SiLU)"),
        "ours_m1_soft_reg": ("#059669", "s", "--", "ours_m1_soft_reg (M=1, 0.1x Regs)"),
    }

    n_tasks = len(tasks)
    nrows = 2 if n_tasks > 2 else 1
    ncols = 2 if n_tasks > 1 else 1

    # Figure 1: 2x2 grid — True MuJoCo Return vs. Round
    fig1, axes1 = plt.subplots(nrows, ncols, figsize=(6.2 * ncols, 4.3 * nrows), squeeze=False)
    for idx, task_name in enumerate(tasks):
        ax = axes1[idx // ncols][idx % ncols]
        for v in variants:
            rows = by_tv.get((task_name, v), [])
            if not rows:
                continue
            color, marker, ls, label = style_map.get(v, ("#374151", "d", "-", v))
            rounds = [r["round"] for r in rows]
            sim_ret = [r["policy_return_sim"] for r in rows]
            ax.plot(rounds, sim_ret, color=color, marker=marker, linestyle=ls, markersize=4.5, linewidth=2.0, label=label)
        ax.set_title(task_name)
        ax.set_xlabel("Adaptation Round (Total ≤ 50 Target Trajectories)")
        ax.set_ylabel("True MuJoCo Return (−Weighted Loss, Higher ↑)")
        ax.legend(loc="best", frameon=True, framealpha=0.92)
    for empty_idx in range(n_tasks, nrows * ncols):
        axes1[empty_idx // ncols][empty_idx % ncols].axis("off")
    fig1.suptitle("Low-Data Regime (50 Trajectories): True MuJoCo Policy Return Curves", fontsize=12.5, fontweight="bold")
    fig1.tight_layout()
    for ext in ("png", "pdf"):
        fig1.savefig(output_dir / f"1_lowdata_return_curves.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig1)

    # Figure 2: 2x2 grid — Model Hacking Gap (Imagined − True Sim Return) vs. Round
    fig2, axes2 = plt.subplots(nrows, ncols, figsize=(6.2 * ncols, 4.3 * nrows), squeeze=False)
    for idx, task_name in enumerate(tasks):
        ax = axes2[idx // ncols][idx % ncols]
        ax.axhline(0.0, color="#111827", linestyle=":", linewidth=1.1, alpha=0.75)
        for v in variants:
            rows = by_tv.get((task_name, v), [])
            if not rows:
                continue
            color, marker, ls, label = style_map.get(v, ("#374151", "d", "-", v))
            rounds = [r["round"] for r in rows]
            gap = [r["hacking_gap"] for r in rows]
            ax.plot(rounds, gap, color=color, marker=marker, linestyle=ls, markersize=4.5, linewidth=2.0, label=label)
            ax.fill_between(rounds, 0.0, gap, color=color, alpha=0.08)
        ax.set_title(task_name)
        ax.set_xlabel("Adaptation Round")
        ax.set_ylabel("Hacking Gap (Imagined − True Return, Lower ↓)")
        ax.legend(loc="best", frameon=True, framealpha=0.92)
    for empty_idx in range(n_tasks, nrows * ncols):
        axes2[empty_idx // ncols][empty_idx % ncols].axis("off")
    fig2.suptitle("Model Exploitation Audit: Imagined − True MuJoCo Return Gap Over 25 Rounds", fontsize=12.5, fontweight="bold")
    fig2.tight_layout()
    for ext in ("png", "pdf"):
        fig2.savefig(output_dir / f"2_model_hacking_gap.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig2)


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 2 Low-Data (50 trajectories) & Model-Hacking Prevention Evaluation for HumanoidNDM."
    )
    parser.add_argument(
        "--tasks",
        type=str,
        nargs="+",
        default=list(PHASE2_DEFAULT_TASKS),
        help="Tasks to evaluate (default: 4 representative hard tasks).",
    )
    parser.add_argument(
        "--variants",
        type=str,
        nargs="+",
        default=["baseline_m5", "ours_m1_unconstrained"],
        choices=list(PHASE2_VARIANTS.keys()),
        help="Model variants to compare.",
    )
    parser.add_argument(
        "--include_soft_reg",
        action="store_true",
        help="Also include ours_m1_soft_reg (0.1x lambda_curv and lambda_stab) in the comparison.",
    )
    parser.add_argument(
        "--max_trajectories",
        type=int,
        default=50,
        help="Strict cap on total target-domain adaptation trajectories (default: 50).",
    )
    parser.add_argument(
        "--num_rounds",
        type=int,
        default=25,
        help="Number of iterative adaptation rounds (default: 25).",
    )
    parser.add_argument(
        "--pretrain_epochs",
        type=int,
        default=30,
        help="Nominal-domain NDM pretraining epochs before 50-trajectory adaptation (0 to disable; default: 30).",
    )
    parser.add_argument(
        "--pretrain_envs",
        type=int,
        default=32,
        help="Number of nominal-domain trajectories collected for NDM pretraining (default: 32).",
    )
    parser.add_argument(
        "--eval_rollouts",
        type=int,
        default=32,
        help="Number of paired parallel trajectories for true-sim vs. imagined return evaluation per round (default: 32).",
    )
    parser.add_argument(
        "--diag_samples",
        type=int,
        default=64,
        help="Number of held-out validation windows for MSE / roughness / Jacobian audits (default: 64).",
    )
    parser.add_argument(
        "--diag_rounds",
        type=int,
        nargs="+",
        default=list(DEFAULT_DIAG_ROUNDS),
        help="Rounds at which to compute first-order roughness_a, jac_mag_ratio, and cos_qdot23.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic seed shared identically across variants (default: 42).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results_chao_phase2",
        help="Root output directory for per-round CSVs, checkpoints, summary.md, and figures.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Fast local verification: 2 rounds on 1 task with tiny models/rollouts verifying full CSV & plotting pipeline.",
    )

    # Internal isolated subprocess worker flags
    parser.add_argument("--_worker_shared", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_worker_variant", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_task", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_variant", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_max_timesteps", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_dry_flag", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)

    if args._worker_shared:
        assert args._task is not None
        _worker_prepare_shared_task_data(
            task_name=args._task,
            output_dir=output_dir,
            pretrain_envs=args.pretrain_envs,
            val_envs=max(4, args.eval_rollouts) if not args._dry_flag else 1,
            diag_samples=args.diag_samples,
            seed=args.seed,
            max_timesteps=args._max_timesteps,
        )
        return

    if args._worker_variant:
        assert args._task is not None and args._variant is not None
        _worker_run_task_variant(
            task_name=args._task,
            variant_name=args._variant,
            output_dir=output_dir,
            max_trajectories=args.max_trajectories,
            num_rounds=args.num_rounds,
            pretrain_epochs=args.pretrain_epochs,
            eval_rollouts=args.eval_rollouts,
            diag_rounds=set(args.diag_rounds),
            seed=args.seed,
            dry_run=args._dry_flag,
        )
        return

    variants = list(args.variants)
    if args.include_soft_reg and "ours_m1_soft_reg" not in variants:
        variants.append("ours_m1_soft_reg")

    tasks = list(args.tasks)
    max_trajectories = args.max_trajectories
    num_rounds = args.num_rounds
    pretrain_epochs = args.pretrain_epochs
    pretrain_envs = args.pretrain_envs
    eval_rollouts = args.eval_rollouts
    diag_samples = args.diag_samples
    diag_rounds = list(args.diag_rounds)
    max_timesteps: int | None = None

    if args.dry_run:
        print("=== [DRY-RUN] Verifying Phase 2 Low-Data & Model Hacking Pipeline ===", flush=True)
        tasks = [tasks[0]]
        max_trajectories = 2
        num_rounds = 2
        pretrain_epochs = 1
        pretrain_envs = 1
        eval_rollouts = 1
        diag_samples = 4
        diag_rounds = [1, 2]
        max_timesteps = 35

    verify_task_assets(tasks)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=== Phase 2: Low-Data Regime & Model Hacking Prevention ===")
    print(f"Output dir       : {output_dir.resolve()}")
    print(f"Tasks ({len(tasks)})        : {', '.join(tasks)}")
    print(f"Variants         : {', '.join(variants)}")
    print(f"Low-data cap     : {max_trajectories} trajectories across {num_rounds} rounds")
    print(f"NDM pretraining  : {pretrain_epochs} epochs on {pretrain_envs} nominal trajectories")
    print(f"Diag rounds      : {diag_rounds} | seed={args.seed}", flush=True)

    script_path = str(Path(__file__).resolve())
    for task_name in tasks:
        shared_cmd = [
            sys.executable,
            script_path,
            "--_worker_shared",
            "--_task",
            task_name,
            "--output_dir",
            str(output_dir),
            "--pretrain_envs",
            str(pretrain_envs),
            "--eval_rollouts",
            str(eval_rollouts),
            "--diag_samples",
            str(diag_samples),
            "--seed",
            str(args.seed),
        ]
        if max_timesteps is not None:
            shared_cmd.extend(["--_max_timesteps", str(max_timesteps)])
        if args.dry_run:
            shared_cmd.append("--_dry_flag")
        _run_streaming_subprocess(shared_cmd, f"SharedData:{task_name}")

        for variant_name in variants:
            var_cmd = [
                sys.executable,
                script_path,
                "--_worker_variant",
                "--_task",
                task_name,
                "--_variant",
                variant_name,
                "--output_dir",
                str(output_dir),
                "--max_trajectories",
                str(max_trajectories),
                "--num_rounds",
                str(num_rounds),
                "--pretrain_epochs",
                str(pretrain_epochs),
                "--eval_rollouts",
                str(eval_rollouts),
                "--diag_samples",
                str(diag_samples),
                "--seed",
                str(args.seed),
                "--diag_rounds",
                *[str(r) for r in diag_rounds],
            ]
            if args.dry_run:
                var_cmd.append("--_dry_flag")
            _run_streaming_subprocess(var_cmd, f"Phase2:{task_name}/{variant_name}")

    md_text = build_summary_and_figures(tasks, variants, output_dir)
    print("\n" + md_text)
    print(f"Saved Summary : {(output_dir / 'summary.md').resolve()}")
    print(f"Saved JSON    : {(output_dir / 'phase2_summary.json').resolve()}")
    print(f"Saved Figures : {(output_dir / '1_lowdata_return_curves.pdf').resolve()}")
    print(f"                {(output_dir / '2_model_hacking_gap.pdf').resolve()}")


if __name__ == "__main__":
    main()
