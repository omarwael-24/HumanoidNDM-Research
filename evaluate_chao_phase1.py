#!/usr/bin/env python3
"""Phase 1 Follow-Up Evaluation for Chao Chen:
Gradient Direction Accuracy (Cosine Similarity) & Zero-Order vs. First-Order Balance.

Evaluates existing round25 checkpoints across all 18 HumanoidNDM out-of-distribution tasks
without retraining:
  - leg_balance-friction : V0_baseline_m5 vs. V5_ca_unconstrained_silu_regs
  - other 17 tasks       : baseline_m5    vs. ours_m1_unconstrained

Over the exact same 256 validation trajectory windows (seed=0) and central finite-difference
ground-truth MuJoCo action Jacobians (J_{a,sim} in R^{64x23}, eps=1e-4) used in DynamicsEval,
computes:
  1. Full Jacobian Cosine Similarity (flattened 64x23)
  2. Actuated qdot Jacobian Cosine Similarity (23x23 actuated velocity sub-block)
  3. Diagonal Sign Agreement (%) & Diagonal Cosine Similarity (23 actuated diagonals)
  4. Zero-Order vs. First-Order Balance joined with master_summary.csv metrics
     (model_mse_1step_state_mean, model_mse_8step_state_mean, model_roughness_a_mean,
      model_jac_mag_ratio_mean).

Outputs (saved under --output_dir, default: results_chao_phase1/):
  - phase1_cosine_balance.csv
  - phase1_cosine_balance.json
  - summary.md
  - 1_jacobian_cosine_similarity_18tasks.{png,pdf}
  - 2_zero_vs_first_order_balance.{png,pdf}
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import tempfile
import time
from argparse import Namespace
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from evaluate_research_metrics import (
    ACTUATED_QVEL_INDICES,
    build_ground_truth_simulator,
    compute_model_action_jacobians,
    compute_mujoco_action_jacobians,
    create_dry_run_fixtures,
    load_merged_task_config,
    load_world_model,
    sample_validation_sequences,
)

CONFIG_DIR = Path("config/iteration")
ABLATION_TASK = "leg_balance-friction"


# ---------------------------------------------------------------------------
# Task & Checkpoint Resolution
# ---------------------------------------------------------------------------
def discover_all_18_tasks(config_dir: Path = CONFIG_DIR) -> list[str]:
    return sorted(p.stem for p in config_dir.glob("*.json") if p.name != "base.json")


def get_task_variant_names(task_name: str) -> tuple[str, str]:
    if task_name == ABLATION_TASK:
        return "V0_baseline_m5", "V5_ca_unconstrained_silu_regs"
    return "baseline_m5", "ours_m1_unconstrained"


def load_master_summary_lookup(master_csv_path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    if not master_csv_path.is_file():
        return {}
    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    with open(master_csv_path, newline="") as f:
        for row in csv.DictReader(f):
            lookup[(row["task"], row["variant"])] = row
    return lookup


def _float_from_row(row: dict[str, Any] | None, key: str) -> float:
    if not row or key not in row or row[key] in ("", None, "nan", "NaN"):
        return float("nan")
    try:
        return float(row[key])
    except (TypeError, ValueError):
        return float("nan")


def resolve_checkpoint_path(
    results_root: Path,
    task_name: str,
    variant_name: str,
    master_row: dict[str, Any] | None,
) -> Path:
    candidates = [
        results_root / task_name / variant_name / "artifacts" / "trained_model" / "round25" / "model.pth",
    ]
    if master_row and master_row.get("model_pth"):
        raw = Path(master_row["model_pth"])
        candidates.append(raw)
        # Also try re-basing relative path starting at task_name under results_root
        parts = raw.parts
        if task_name in parts:
            idx = parts.index(task_name)
            candidates.append(results_root.joinpath(*parts[idx:]))

    # Fallback: highest round*/model.pth under artifacts/trained_model
    tm_dir = results_root / task_name / variant_name / "artifacts" / "trained_model"
    if tm_dir.is_dir():
        rounds = sorted(
            (p for p in tm_dir.glob("round*/model.pth") if p.is_file()),
            key=lambda p: int(p.parent.name.replace("round", "")) if p.parent.name.startswith("round") and p.parent.name[5:].isdigit() else -1,
            reverse=True,
        )
        candidates.extend(rounds)

    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(
        f"Checkpoint not found for ({task_name}, {variant_name}). Checked:\n  - "
        + "\n  - ".join(str(c) for c in candidates[:3])
    )


def resolve_val_traj_path(results_root: Path, task_name: str) -> Path:
    p = results_root / task_name / "val_trajectory.pkl"
    if p.is_file():
        return p
    raise FileNotFoundError(
        f"Validation trajectory not found for {task_name}: {p}"
    )


# ---------------------------------------------------------------------------
# Core Directional Accuracy Computation (Cosine Similarity & Sign Agreement)
# ---------------------------------------------------------------------------
def compute_jacobian_direction_metrics(
    model_jacs: torch.Tensor | np.ndarray,
    sim_jacs: np.ndarray,
) -> dict[str, float]:
    """Compute exact per-window cosine similarities & diagonal sign agreement vs. MuJoCo GT."""
    j_theta = (
        model_jacs.detach().cpu().numpy().astype(np.float64)
        if isinstance(model_jacs, torch.Tensor)
        else np.asarray(model_jacs, dtype=np.float64)
    )
    j_sim = np.asarray(sim_jacs, dtype=np.float64)
    if j_theta.shape != j_sim.shape:
        raise ValueError(f"Jacobian shape mismatch: model={j_theta.shape} vs sim={j_sim.shape}")

    n = j_theta.shape[0]

    # 1. Full 64x23 flattened cosine similarity
    flat_theta = j_theta.reshape(n, -1)
    flat_sim = j_sim.reshape(n, -1)
    dot_full = np.sum(flat_theta * flat_sim, axis=1)
    norm_full = np.linalg.norm(flat_theta, axis=1) * np.linalg.norm(flat_sim, axis=1) + 1e-12
    cos_full = dot_full / norm_full

    # 2. Actuated qdot 23x23 sub-block flattened cosine similarity
    q23_theta = j_theta[:, ACTUATED_QVEL_INDICES, :].reshape(n, -1)
    q23_sim = j_sim[:, ACTUATED_QVEL_INDICES, :].reshape(n, -1)
    dot_q23 = np.sum(q23_theta * q23_sim, axis=1)
    norm_q23 = np.linalg.norm(q23_theta, axis=1) * np.linalg.norm(q23_sim, axis=1) + 1e-12
    cos_qdot23 = dot_q23 / norm_q23

    # 3. 23 actuated velocity diagonals: sign agreement (%) & cosine similarity
    diag_theta = np.diagonal(j_theta[:, ACTUATED_QVEL_INDICES, :], axis1=1, axis2=2)  # [N, 23]
    diag_sim = np.diagonal(j_sim[:, ACTUATED_QVEL_INDICES, :], axis1=1, axis2=2)      # [N, 23]
    sign_agree_pct = (np.sign(diag_theta) == np.sign(diag_sim)).mean(axis=1) * 100.0
    dot_diag = np.sum(diag_theta * diag_sim, axis=1)
    norm_diag = np.linalg.norm(diag_theta, axis=1) * np.linalg.norm(diag_sim, axis=1) + 1e-12
    cos_diag = dot_diag / norm_diag

    # Sanity cross-check metrics (recomputed directly on these exact windows)
    sim_norms = np.linalg.norm(flat_sim, axis=1)
    theta_norms = np.linalg.norm(flat_theta, axis=1)
    jac_mag_ratio_eval = theta_norms / (sim_norms + 1e-8)
    jac_rel_err_eval = np.linalg.norm(flat_theta - flat_sim, axis=1) / (sim_norms + 1e-12)

    return {
        "cos_full_mean": float(cos_full.mean()),
        "cos_full_std": float(cos_full.std()),
        "cos_qdot23_mean": float(cos_qdot23.mean()),
        "cos_qdot23_std": float(cos_qdot23.std()),
        "diag_sign_agree_pct_mean": float(sign_agree_pct.mean()),
        "diag_sign_agree_pct_std": float(sign_agree_pct.std()),
        "cos_diag_mean": float(cos_diag.mean()),
        "cos_diag_std": float(cos_diag.std()),
        "jac_mag_ratio_eval_mean": float(jac_mag_ratio_eval.mean()),
        "jac_rel_err_eval_mean": float(jac_rel_err_eval.mean()),
    }


def evaluate_task_pair(
    task_name: str,
    baseline_var: str,
    ours_var: str,
    baseline_ckpt: Path,
    ours_ckpt: Path,
    val_traj_path: Path,
    config_path: Path,
    master_lookup: dict[tuple[str, str], dict[str, Any]],
    num_samples: int,
    seed: int,
    eps: float,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Evaluate baseline_m5 and ours_m1_unconstrained on identical validation windows & MuJoCo GT."""
    t0 = time.perf_counter()
    b_model, _, b_tag = load_world_model(str(baseline_ckpt), device)
    o_model, _, o_tag = load_world_model(str(ours_ckpt), device)
    max_h = max(int(b_model.history_len), int(o_model.history_len))

    data = sample_validation_sequences(
        str(val_traj_path),
        history_len=max_h,
        num_samples=num_samples,
        seed=seed,
    )

    config_dict = load_merged_task_config(str(config_path))
    sim = build_ground_truth_simulator(config_dict)
    anchor_states = data["short_states"][:, max_h - 1, :]
    anchor_actions = data["short_actions"][:, max_h - 1, :]
    sim_jacs = compute_mujoco_action_jacobians(sim, anchor_states, anchor_actions, eps=eps)

    rows: list[dict[str, Any]] = []
    for role, var_name, model, arch_tag in [
        ("baseline_m5", baseline_var, b_model, b_tag),
        ("ours_m1_unconstrained", ours_var, o_model, o_tag),
    ]:
        offset = max_h - int(model.history_len)
        hs = torch.from_numpy(data["short_states"][:, offset : offset + int(model.history_len), :]).to(device)
        ha = torch.from_numpy(data["short_actions"][:, offset : offset + int(model.history_len) - 1, :]).to(device)
        act = torch.from_numpy(data["short_actions"][:, offset + int(model.history_len) - 1, :]).to(device)

        model_jacs = compute_model_action_jacobians(model, hs, ha, act)
        dir_metrics = compute_jacobian_direction_metrics(model_jacs, sim_jacs)

        m_row = master_lookup.get((task_name, var_name))
        rows.append(
            {
                "task": task_name,
                "role": role,
                "variant": var_name,
                "architecture": arch_tag,
                "num_samples": int(num_samples),
                **dir_metrics,
                "model_mse_1step_state_mean": _float_from_row(m_row, "model_mse_1step_state_mean"),
                "model_mse_8step_state_mean": _float_from_row(m_row, "model_mse_8step_state_mean"),
                "model_roughness_a_mean": _float_from_row(m_row, "model_roughness_a_mean"),
                "model_jac_mag_ratio_mean": _float_from_row(m_row, "model_jac_mag_ratio_mean"),
                "model_jac_rel_err_full_mean": _float_from_row(m_row, "model_jac_rel_err_full_mean"),
            }
        )

    dt = time.perf_counter() - t0
    b_r, o_r = rows[0], rows[1]
    print(
        f"[{task_name}] ({dt:.1f}s) | "
        f"CosFull: B5={b_r['cos_full_mean']:.4f} vs O1={o_r['cos_full_mean']:.4f} | "
        f"CosQ23: B5={b_r['cos_qdot23_mean']:.4f} vs O1={o_r['cos_qdot23_mean']:.4f} | "
        f"DiagSign: B5={b_r['diag_sign_agree_pct_mean']:.2f}% vs O1={o_r['diag_sign_agree_pct_mean']:.2f}% | "
        f"CosDiag: B5={b_r['cos_diag_mean']:.4f} vs O1={o_r['cos_diag_mean']:.4f}",
        flush=True,
    )
    return rows


# ---------------------------------------------------------------------------
# Aggregation, Markdown Summary & CSV/JSON Saving
# ---------------------------------------------------------------------------
def aggregate_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tasks = sorted({r["task"] for r in rows})
    by_tr = {(r["task"], r["role"]): r for r in rows}

    agg_metrics = [
        ("cos_full_mean", "higher", "Full Action-Jacobian Cosine Similarity (64x23)"),
        ("cos_qdot23_mean", "higher", "Actuated qdot Cosine Similarity (23x23)"),
        ("diag_sign_agree_pct_mean", "higher", "Actuated Diagonal Sign Agreement (%)"),
        ("cos_diag_mean", "higher", "Actuated Diagonal Cosine Similarity (23-D)"),
        ("model_mse_1step_state_mean", "lower", "1-Step State MSE (Zero-Order)"),
        ("model_mse_8step_state_mean", "lower", "8-Step State MSE (Zero-Order)"),
        ("model_roughness_a_mean", "lower", "Action Curvature Roughness (Roughness_a)"),
        ("model_jac_mag_ratio_mean", "info", "Action-Jacobian Magnitude Ratio"),
    ]

    summary_rows: list[dict[str, Any]] = []
    for key, direction, label in agg_metrics:
        b_vals = [by_tr[(t, "baseline_m5")][key] for t in tasks if math.isfinite(by_tr[(t, "baseline_m5")][key])]
        o_vals = [by_tr[(t, "ours_m1_unconstrained")][key] for t in tasks if math.isfinite(by_tr[(t, "ours_m1_unconstrained")][key])]
        n_valid = min(len(b_vals), len(o_vals))
        if n_valid == 0:
            continue
        b_mean = statistics.mean(b_vals)
        b_std = statistics.stdev(b_vals) if len(b_vals) > 1 else 0.0
        o_mean = statistics.mean(o_vals)
        o_std = statistics.stdev(o_vals) if len(o_vals) > 1 else 0.0
        rel_pct = ((o_mean - b_mean) / abs(b_mean) * 100.0) if abs(b_mean) > 1e-12 else float("nan")

        if direction == "higher":
            wins = sum(
                1 for t in tasks
                if math.isfinite(by_tr[(t, "ours_m1_unconstrained")][key])
                and math.isfinite(by_tr[(t, "baseline_m5")][key])
                and by_tr[(t, "ours_m1_unconstrained")][key] > by_tr[(t, "baseline_m5")][key]
            )
        elif direction == "lower":
            wins = sum(
                1 for t in tasks
                if math.isfinite(by_tr[(t, "ours_m1_unconstrained")][key])
                and math.isfinite(by_tr[(t, "baseline_m5")][key])
                and by_tr[(t, "ours_m1_unconstrained")][key] < by_tr[(t, "baseline_m5")][key]
            )
        else:
            wins = -1

        summary_rows.append(
            {
                "metric_key": key,
                "label": label,
                "direction": direction,
                "num_tasks": n_valid,
                "baseline_mean": b_mean,
                "baseline_std": b_std,
                "ours_mean": o_mean,
                "ours_std": o_std,
                "delta": o_mean - b_mean,
                "rel_pct": rel_pct,
                "ours_wins": wins,
            }
        )

    return {
        "num_tasks": len(tasks),
        "tasks": tasks,
        "aggregate": summary_rows,
    }


def _fmt_val(v: float, fmt: str = ".4f") -> str:
    return f"{v:{fmt}}" if isinstance(v, (int, float)) and math.isfinite(v) else "N/A"


def write_outputs(
    rows: list[dict[str, Any]],
    agg: dict[str, Any],
    output_dir: Path,
) -> str:
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. CSV
    csv_path = output_dir / "phase1_cosine_balance.csv"
    fieldnames = list(rows[0].keys())
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # 2. JSON
    json_path = output_dir / "phase1_cosine_balance.json"
    json_path.write_text(
        json.dumps(
            {
                "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "aggregate": agg,
                "per_task_rows": rows,
            },
            indent=2,
        )
    )

    # 3. Markdown summary (also returned for stdout printing)
    tasks = agg["tasks"]
    by_tr = {(r["task"], r["role"]): r for r in rows}

    md: list[str] = []
    md.append(f"# Phase 1 Evaluation: Gradient Direction Accuracy & Zero-Order vs. First-Order Balance ({len(tasks)} Tasks)\n")
    md.append("## 1. Aggregated Summary (Mean ± Std Across Tasks)\n")
    md.append("| Metric | `baseline_m5` (M=5, ELU) | `ours_m1_unconstrained` (M=1, SiLU) | Relative Change | Ours Wins |")
    md.append("| --- | ---: | ---: | ---: | ---: |")
    for s in agg["aggregate"]:
        key = s["metric_key"]
        fmt = ".2f" if "pct" in key else (".4e" if ("mse" in key or "roughness" in key) else ".4f")
        b_str = f"{_fmt_val(s['baseline_mean'], fmt)} ± {_fmt_val(s['baseline_std'], fmt)}"
        o_str = f"{_fmt_val(s['ours_mean'], fmt)} ± {_fmt_val(s['ours_std'], fmt)}"
        rel_str = f"{s['rel_pct']:+.2f}%" if math.isfinite(s["rel_pct"]) else "N/A"
        win_str = f"{s['ours_wins']} / {s['num_tasks']}" if s["ours_wins"] >= 0 else "—"
        md.append(f"| {s['label']} | `{b_str}` | `{o_str}` | `{rel_str}` | **{win_str}** |")

    md.append("\n## 2. Per-Task Comparison (`baseline_m5` vs. `ours_m1_unconstrained`)\n")
    md.append(
        "| Task | CosFull (B5 / O1) | CosQdot23 (B5 / O1) | DiagSign% (B5 / O1) | CosDiag (B5 / O1) | 1-Step MSE (B5 / O1) | 8-Step MSE (B5 / O1) | JacMag (B5 / O1) |"
    )
    md.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for t in tasks:
        b = by_tr[(t, "baseline_m5")]
        o = by_tr[(t, "ours_m1_unconstrained")]
        md.append(
            f"| `{t}` | "
            f"`{_fmt_val(b['cos_full_mean'])}` / `{_fmt_val(o['cos_full_mean'])}` | "
            f"`{_fmt_val(b['cos_qdot23_mean'])}` / `{_fmt_val(o['cos_qdot23_mean'])}` | "
            f"`{_fmt_val(b['diag_sign_agree_pct_mean'], '.2f')}%` / `{_fmt_val(o['diag_sign_agree_pct_mean'], '.2f')}%` | "
            f"`{_fmt_val(b['cos_diag_mean'])}` / `{_fmt_val(o['cos_diag_mean'])}` | "
            f"`{_fmt_val(b['model_mse_1step_state_mean'], '.3e')}` / `{_fmt_val(o['model_mse_1step_state_mean'], '.3e')}` | "
            f"`{_fmt_val(b['model_mse_8step_state_mean'], '.3e')}` / `{_fmt_val(o['model_mse_8step_state_mean'], '.3e')}` | "
            f"`{_fmt_val(b['model_jac_mag_ratio_mean'])}` / `{_fmt_val(o['model_jac_mag_ratio_mean'])}` |"
        )

    md_text = "\n".join(md) + "\n"
    (output_dir / "summary.md").write_text(md_text)
    return md_text


# ---------------------------------------------------------------------------
# Publication-Quality Plots (300 DPI PNG + Vector PDF)
# ---------------------------------------------------------------------------
def _short_task_label(task: str) -> str:
    return task.replace("left_hip_pitch_collect_kpsoft_eval_kphard", "lhp_soft→hard").replace(
        "left_hip_roll_kpsoft", "lhr_kpsoft"
    ).replace("right_knee_weight", "rknee_wt").replace("waist_yaw_kpzero", "wyaw_kp0")


def generate_phase1_figures(
    rows: list[dict[str, Any]],
    agg: dict[str, Any],
    output_dir: Path,
) -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10.5,
            "legend.fontsize": 9.5,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    tasks = agg["tasks"]
    by_tr = {(r["task"], r["role"]): r for r in rows}
    n = len(tasks)

    c_base = "#2563EB"  # Royal blue
    c_ours = "#DC2626"  # Crimson red

    # -----------------------------------------------------------------------
    # Figure 1: Grouped Bar Chart — Actuated qdot (23x23) Cosine Similarity
    # -----------------------------------------------------------------------
    b_cos = np.array([by_tr[(t, "baseline_m5")]["cos_qdot23_mean"] for t in tasks])
    o_cos = np.array([by_tr[(t, "ours_m1_unconstrained")]["cos_qdot23_mean"] for t in tasks])
    b_std = np.array([by_tr[(t, "baseline_m5")]["cos_qdot23_std"] for t in tasks])
    o_std = np.array([by_tr[(t, "ours_m1_unconstrained")]["cos_qdot23_std"] for t in tasks])

    b_mean = float(np.mean(b_cos))
    o_mean = float(np.mean(o_cos))
    wins_q23 = int(np.sum(o_cos > b_cos))

    fig, ax = plt.subplots(figsize=(max(10.5, 0.72 * n), 5.2))
    x = np.arange(n)
    w = 0.38

    ax.bar(
        x - w / 2,
        b_cos,
        width=w,
        color=c_base,
        alpha=0.86,
        edgecolor="#1E3A8A",
        linewidth=0.6,
        yerr=b_std,
        capsize=2.0,
        error_kw={"elinewidth": 0.8, "alpha": 0.55},
        label=f"baseline_m5 (M=5, ELU) — Mean: {b_mean:.4f}",
    )
    ax.bar(
        x + w / 2,
        o_cos,
        width=w,
        color=c_ours,
        alpha=0.88,
        edgecolor="#991B1B",
        linewidth=0.6,
        yerr=o_std,
        capsize=2.0,
        error_kw={"elinewidth": 0.8, "alpha": 0.55},
        label=f"ours_m1_unconstrained (M=1, SiLU) — Mean: {o_mean:.4f}",
    )

    ax.axhline(b_mean, color=c_base, linestyle="--", linewidth=1.4, alpha=0.85)
    ax.axhline(o_mean, color=c_ours, linestyle="--", linewidth=1.4, alpha=0.85)

    # Subtle vertical dividers between motion families
    for i in range(1, n):
        if tasks[i].split("-")[0] != tasks[i - 1].split("-")[0]:
            ax.axvline(i - 0.5, color="#6B7280", linestyle=":", linewidth=0.9, alpha=0.6)

    ax.set_xticks(x)
    ax.set_xticklabels([_short_task_label(t) for t in tasks], rotation=38, ha="right", fontsize=8.8)
    ax.set_ylabel(r"Actuated $\dot{q}$ Action-Jacobian Cosine Similarity ($23 \times 23$)")
    ax.set_title(
        f"Gradient Direction Accuracy vs. MuJoCo Ground Truth Across {n} Tasks "
        f"(Ours > Baseline on {wins_q23}/{n} Tasks)",
        pad=28,
    )
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=True,
        framealpha=0.92,
    )
    ax.set_xlim(-0.65, n - 0.35)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(output_dir / f"1_jacobian_cosine_similarity_18tasks.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Figure 2: Two-Panel Scatter — Zero-Order MSE vs. First-Order Cosine Sim
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.1), sharey=True)
    panel_specs = [
        ("model_mse_1step_state_mean", "1-Step State MSE (Log Scale, Lower is Better)", "A. 1-Step Zero-Order vs. First-Order"),
        ("model_mse_8step_state_mean", "8-Step Rollout State MSE (Log Scale, Lower is Better)", "B. 8-Step Zero-Order vs. First-Order"),
    ]

    for ax, (mse_key, xlabel, title) in zip(axes, panel_specs):
        bx = np.array([by_tr[(t, "baseline_m5")][mse_key] for t in tasks], dtype=np.float64)
        ox = np.array([by_tr[(t, "ours_m1_unconstrained")][mse_key] for t in tasks], dtype=np.float64)
        valid = np.isfinite(bx) & np.isfinite(ox) & (bx > 0) & (ox > 0)

        if np.any(valid):
            # Paired directional arrows from baseline_m5 -> ours_m1_unconstrained
            for i in np.where(valid)[0]:
                ax.annotate(
                    "",
                    xy=(ox[i], o_cos[i]),
                    xytext=(bx[i], b_cos[i]),
                    arrowprops=dict(
                        arrowstyle="->,head_width=0.22,head_length=0.35",
                        color="#6B7280",
                        lw=1.0,
                        alpha=0.55,
                        shrinkA=4,
                        shrinkB=4,
                    ),
                    zorder=2,
                )

            ax.scatter(
                bx[valid],
                b_cos[valid],
                s=58,
                color=c_base,
                marker="o",
                edgecolor="white",
                linewidth=0.7,
                zorder=4,
                label="baseline_m5 (M=5, ELU)",
            )
            ax.scatter(
                ox[valid],
                o_cos[valid],
                s=68,
                color=c_ours,
                marker="^",
                edgecolor="white",
                linewidth=0.7,
                zorder=5,
                label="ours_m1_unconstrained (M=1, SiLU)",
            )
            ax.set_xscale("log")

            # Annotate extreme/representative points cleanly
            if np.sum(valid) <= 6:
                for i in np.where(valid)[0]:
                    ax.text(ox[i], o_cos[i], f" {_short_task_label(tasks[i])}", fontsize=7.5, alpha=0.8)
            else:
                highlight = {
                    "leg_balance-hip_kphard",
                    "walk_turn-waist_yaw_kpzero",
                    "near_jump-left_hip_pitch_collect_kpsoft_eval_kphard",
                    "squat_up-friction",
                    "walk_turn-torso_weight",
                }
                for i in np.where(valid)[0]:
                    if tasks[i] in highlight:
                        ax.text(
                            ox[i] * 1.04,
                            o_cos[i],
                            _short_task_label(tasks[i]),
                            fontsize=7.3,
                            color="#374151",
                            alpha=0.9,
                        )

        ax.text(
            0.03,
            0.96,
            "← Better Zero-Order MSE\n↑ Better First-Order Direction",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#F3F4F6", edgecolor="#D1D5DB", alpha=0.9),
        )
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.legend(loc="lower left", frameon=True, framealpha=0.92)

    axes[0].set_ylabel(r"Actuated $\dot{q}$ Action-Jacobian Cosine Similarity ($23 \times 23$)")
    fig.suptitle(
        f"Zero-Order Rollout Accuracy vs. First-Order Gradient Direction Balance ({n} Tasks)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(output_dir / f"2_zero_vs_first_order_balance.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Dry-Run Verification Fixture (No Trained Checkpoints Required)
# ---------------------------------------------------------------------------
def run_dry_run(output_dir: Path, num_samples: int, device: torch.device) -> None:
    print(f"=== [DRY-RUN] Verifying evaluate_chao_phase1.py pipeline ({num_samples} samples) ===")
    demo_tasks = ["leg_balance-friction", "walk_turn-torso_weight"]
    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_root = Path(tmp_str)
        all_rows: list[dict[str, Any]] = []
        synthetic_master: dict[tuple[str, str], dict[str, Any]] = {}

        for task_idx, task_name in enumerate(demo_tasks):
            cfg_path = CONFIG_DIR / f"{task_name}.json"
            cfg_dict = load_merged_task_config(str(cfg_path))
            task_tmp_dir = tmp_root / task_name
            task_tmp_dir.mkdir(parents=True, exist_ok=True)
            ours_ckpt, base_ckpt, traj_pkl = create_dry_run_fixtures(
                task_tmp_dir, cfg_dict, device
            )
            b_var, o_var = get_task_variant_names(task_name)
            # Populate synthetic master_summary MSE values for scatter plot check
            synthetic_master[(task_name, b_var)] = {
                "model_mse_1step_state_mean": str(0.03 + 0.01 * task_idx),
                "model_mse_8step_state_mean": str(0.05 + 0.01 * task_idx),
                "model_roughness_a_mean": "1.5",
                "model_jac_mag_ratio_mean": "0.08",
                "model_jac_rel_err_full_mean": "0.98",
            }
            synthetic_master[(task_name, o_var)] = {
                "model_mse_1step_state_mean": str(0.02 + 0.008 * task_idx),
                "model_mse_8step_state_mean": str(0.04 + 0.008 * task_idx),
                "model_roughness_a_mean": "0.02",
                "model_jac_mag_ratio_mean": "0.02",
                "model_jac_rel_err_full_mean": "0.99",
            }
            all_rows.extend(
                evaluate_task_pair(
                    task_name=task_name,
                    baseline_var=b_var,
                    ours_var=o_var,
                    baseline_ckpt=Path(base_ckpt),
                    ours_ckpt=Path(ours_ckpt),
                    val_traj_path=Path(traj_pkl),
                    config_path=cfg_path,
                    master_lookup=synthetic_master,
                    num_samples=num_samples,
                    seed=0,
                    eps=1e-4,
                    device=device,
                )
            )

        agg = aggregate_results(all_rows)
        md_text = write_outputs(all_rows, agg, output_dir)
        generate_phase1_figures(all_rows, agg, output_dir)
        print("\n" + md_text)
        print(f"[DRY-RUN] SUCCESS — outputs written to {output_dir.resolve()}")


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate gradient direction accuracy (cosine similarity) & zero- vs. first-order balance across all 18 HumanoidNDM tasks."
    )
    parser.add_argument(
        "--results_root",
        type=str,
        default="results_multitask",
        help="Root directory containing master_summary.csv, <task>/val_trajectory.pkl, and round25/model.pth checkpoints.",
    )
    parser.add_argument(
        "--master_csv",
        type=str,
        default=None,
        help="Optional explicit path to master_summary.csv (defaults to <results_root>/master_summary.csv).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results_chao_phase1",
        help="Output directory for CSV, JSON, summary.md, and PNG/PDF figures.",
    )
    parser.add_argument(
        "--tasks",
        type=str,
        nargs="+",
        default=None,
        help="Optional subset of tasks to evaluate (default: all 18 tasks in config/iteration/).",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=256,
        help="Number of validation windows per task (default: 256, matching DynamicsEval).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Window sampling seed (default: 0, matching evaluate_research_metrics.py).",
    )
    parser.add_argument(
        "--eps",
        type=float,
        default=1e-4,
        help="Central finite-difference step size for MuJoCo GT Jacobians (default: 1e-4).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="PyTorch device (default: cuda if available else cpu).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignore cached per-task JSON files in <output_dir>/per_task/ and recompute.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Run a fast synthetic 2-task verification without trained checkpoints.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    output_dir = Path(args.output_dir)

    if args.dry_run:
        run_dry_run(output_dir=output_dir, num_samples=min(args.num_samples, 8), device=device)
        return

    results_root = Path(args.results_root)
    master_csv = Path(args.master_csv) if args.master_csv else results_root / "master_summary.csv"
    master_lookup = load_master_summary_lookup(master_csv)
    if not master_lookup:
        print(f"[WARN] master_summary.csv not found or empty at {master_csv}; MSE/roughness columns will be NaN.")

    tasks = args.tasks if args.tasks else discover_all_18_tasks()
    cache_dir = output_dir / "per_task"
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Chao Phase 1 Evaluation: Gradient Direction Accuracy & Zero/First-Order Balance ===")
    print(f"Results root : {results_root.resolve()}")
    print(f"Master CSV   : {master_csv.resolve()}")
    print(f"Output dir   : {output_dir.resolve()}")
    print(f"Tasks ({len(tasks):2d})   : {', '.join(tasks)}")
    print(f"Samples/task : {args.num_samples} (seed={args.seed}, eps={args.eps:g}) | device={device}\n")

    all_rows: list[dict[str, Any]] = []
    for idx, task_name in enumerate(tasks, start=1):
        b_var, o_var = get_task_variant_names(task_name)
        cache_file = cache_dir / f"{task_name}.json"

        if cache_file.is_file() and not args.force:
            cached = json.loads(cache_file.read_text())
            print(f"[{idx:02d}/{len(tasks)}] [Cache Hit] {task_name}")
            all_rows.extend(cached)
            continue

        print(f"[{idx:02d}/{len(tasks)}] Evaluating {task_name} ({b_var} vs. {o_var})...", flush=True)
        b_ckpt = resolve_checkpoint_path(results_root, task_name, b_var, master_lookup.get((task_name, b_var)))
        o_ckpt = resolve_checkpoint_path(results_root, task_name, o_var, master_lookup.get((task_name, o_var)))
        val_traj = resolve_val_traj_path(results_root, task_name)
        cfg_path = CONFIG_DIR / f"{task_name}.json"

        task_rows = evaluate_task_pair(
            task_name=task_name,
            baseline_var=b_var,
            ours_var=o_var,
            baseline_ckpt=b_ckpt,
            ours_ckpt=o_ckpt,
            val_traj_path=val_traj,
            config_path=cfg_path,
            master_lookup=master_lookup,
            num_samples=args.num_samples,
            seed=args.seed,
            eps=args.eps,
            device=device,
        )
        cache_file.write_text(json.dumps(task_rows, indent=2))
        all_rows.extend(task_rows)

    agg = aggregate_results(all_rows)
    md_text = write_outputs(all_rows, agg, output_dir)
    generate_phase1_figures(all_rows, agg, output_dir)

    print("\n" + md_text)
    print(f"Saved CSV     : {(output_dir / 'phase1_cosine_balance.csv').resolve()}")
    print(f"Saved JSON    : {(output_dir / 'phase1_cosine_balance.json').resolve()}")
    print(f"Saved Summary : {(output_dir / 'summary.md').resolve()}")
    print(f"Saved Figures : {(output_dir / '1_jacobian_cosine_similarity_18tasks.pdf').resolve()}")
    print(f"                {(output_dir / '2_zero_vs_first_order_balance.pdf').resolve()}")


if __name__ == "__main__":
    main()
