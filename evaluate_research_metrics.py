#!/usr/bin/env python3
"""Standalone research evaluation, diagnostic, and plotting suite for HumanoidNDM.

Evaluates learned world models (both the physics-structured C^infinity control-affine
HistoryModelEnsemble and legacy ELU black-box HistoryModelEnsemble checkpoints) across
7 quantitative & visual benchmarks:

  1. Ground-Truth Action-Jacobian Relative Error (vs. MuJoCo finite differences)
  2. Action-Jacobian Diagonal Positivity Rate & Diagonal Dominance Ratio
  3. Taylor Remainder Convergence Test (Slope-2 Differentiability Audit)
  4. Directional Jacobian Smoothness & Curvature Norm
  5. 1D Line Spectral Analysis (FFT High-Frequency Energy Ratio)
  6. Long-Horizon Backpropagated Gradient Norm Profile (k = 1..128) + Latency
  7. Objective Mismatch Audit (1-step / 8-step Forward MSE vs. Jacobian Error)

Produces formatted terminal comparison tables, metrics_summary.json, metrics_summary.csv,
and 5 publication-quality figures (300 DPI PNG + vector PDF).
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import pickle
import sys
import tempfile
import time
from argparse import Namespace
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import pearsonr, spearmanr
import torch
import torch.nn as nn

try:
    import jax.numpy as _jnp

    _orig_jnp_clip = _jnp.clip

    def _compat_jnp_clip(a, a_min=None, a_max=None, *, min=None, max=None):
        lo = min if min is not None else a_min
        hi = max if max is not None else a_max
        return _orig_jnp_clip(a, lo, hi)

    _jnp.clip = _compat_jnp_clip
except Exception:
    pass

from sim_mjx import ParallelSimG1TrackingMJX
from utils import g1_tracking_constants as consts
from utils.math import quat_to_roll_pitch, roll_pitch_to_matrix
from utils.network.model import (
    HistoryModelEnsemble,
    QVEL_START,
    ROOT_HEIGHT_SLICE,
    VectorizedLinearHeads,
    append_history_action,
    append_history_state,
    build_state_scale_tensor,
    extract_state,
    mask_unobserved_root_state,
    original_state_info,
    state_dim,
    uses_actual_root_state,
    uses_estimated_root_height,
    uses_root_height,
)
from utils.replay_buffer import calculate_feasible_index, prepare_replay_buffer

QPOS_START, QPOS_END = original_state_info["qpos"]
QVEL_END = original_state_info["qvel"][1]
ACTUATED_QVEL_INDICES = [QVEL_START + j for j in consts.actor_joint_ids]


# ---------------------------------------------------------------------------
# Read-only legacy baseline model loader (for original M=5 ELU checkpoints)
# ---------------------------------------------------------------------------
class LegacyHistoryModelEnsemble(nn.Module):
    """Read-only mirror of the original black-box ELU HistoryModelEnsemble.

    Allows evaluating legacy checkpoints (with `state_heads` and action-concatenated
    ELU decoder) side-by-side with the new physics-structured model without modifying
    `utils/network/model.py`.
    """

    def __init__(self, args: Namespace, activation_function=nn.ELU):
        super().__init__()
        self.ensemble_num = max(1, int(args.ensemble_num))
        self.history_len = int(args.history_length)
        self.obs_joint_num = consts.obs_joint_num
        self.actor_joint_num = consts.actor_joint_num
        self.use_estimated_root_height = uses_estimated_root_height(args)
        self.use_actual_root_state = uses_actual_root_state(args)
        self.register_buffer("state_scale", build_state_scale_tensor())

        zero_root_mask = torch.ones((state_dim,), dtype=torch.float32)
        zero_root_mask[ROOT_HEIGHT_SLICE] = 0.0
        self.register_buffer("_zero_root_height_mask", zero_root_mask)

        self.transformer_embed_dim = int(args.d_model)
        if self.history_len > 1:
            self.history_proj = nn.Linear(
                state_dim + consts.actor_joint_num, self.transformer_embed_dim
            )
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=self.transformer_embed_dim,
                nhead=int(args.nhead),
                dim_feedforward=int(args.dim_feedforward),
                dropout=0.0,
                activation="gelu",
                batch_first=True,
            )
            self.history_encoder = nn.TransformerEncoder(
                encoder_layer, num_layers=int(args.num_encoder_layers)
            )
            self.history_pos_embed = nn.Parameter(
                torch.zeros(self.history_len - 1, self.transformer_embed_dim)
            )
            nn.init.normal_(self.history_pos_embed, mean=0.0, std=0.02)
        else:
            self.history_proj = None
            self.history_encoder = None
            self.register_parameter("history_pos_embed", None)

        input_feature_dim = (
            self.transformer_embed_dim + state_dim + consts.actor_joint_num
        )
        decoder_layers: list[nn.Module] = [
            nn.Linear(input_feature_dim, int(args.d_model)),
            activation_function(),
        ]
        current_dim = int(args.d_model)
        for layer_size in args.decoder_hidden_layers:
            decoder_layers.append(nn.Linear(current_dim, int(layer_size)))
            decoder_layers.append(activation_function())
            current_dim = int(layer_size)
        self.decoder_body = nn.Sequential(*decoder_layers)
        self.decoder_output_dim = current_dim
        self.state_heads = VectorizedLinearHeads(
            self.ensemble_num, self.decoder_output_dim, state_dim
        )

    @property
    def state_scale_tensor(self) -> torch.Tensor:
        return self.state_scale

    def _mask_unobserved_root_functional(self, state: torch.Tensor) -> torch.Tensor:
        if not uses_root_height(self):
            return state * self._zero_root_height_mask
        return state

    def _encode_history(
        self, previous_states_scaled: torch.Tensor, previous_actions: torch.Tensor
    ) -> torch.Tensor:
        if previous_states_scaled.shape[-2] == 0:
            return previous_states_scaled.new_zeros(
                *previous_states_scaled.shape[:-2], self.transformer_embed_dim
            )
        leading_shape = previous_states_scaled.shape[:-2]
        prev_s = previous_states_scaled.reshape(
            -1, previous_states_scaled.shape[-2], previous_states_scaled.shape[-1]
        )
        prev_a = previous_actions.reshape(
            -1, previous_actions.shape[-2], previous_actions.shape[-1]
        )
        tokens = self.history_proj(torch.cat([prev_s, prev_a], dim=-1))
        tokens = tokens + self.history_pos_embed.unsqueeze(0)
        features = self.history_encoder(tokens)
        return features[:, -1, :].reshape(*leading_shape, self.transformer_embed_dim)

    def single_step_scaled(
        self,
        history_embedding: torch.Tensor,
        current_state_scaled: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        masked_s = self._mask_unobserved_root_functional(current_state_scaled)
        full_input = torch.cat([history_embedding, masked_s, actions], dim=-1)
        shared_features = self.decoder_body(full_input)
        delta_state = self.state_heads(shared_features)
        if masked_s.dim() == 2:
            masked_s = masked_s.unsqueeze(0).expand(self.ensemble_num, *masked_s.shape)
        return self._mask_unobserved_root_functional(masked_s + delta_state)

    def expand_history_to_member_dim(self, history_state: torch.Tensor) -> torch.Tensor:
        if history_state.dim() == 4:
            return history_state
        return history_state.unsqueeze(0).expand(self.ensemble_num, *history_state.shape)

    def expand_history_action_to_member_dim(
        self, history_action: torch.Tensor
    ) -> torch.Tensor:
        if history_action.dim() == 4:
            return history_action
        return history_action.unsqueeze(0).expand(
            self.ensemble_num, *history_action.shape
        )

    def expand_action_to_member_dim(self, action: torch.Tensor) -> torch.Tensor:
        if action.dim() == 3:
            return action
        return action.unsqueeze(0).expand(self.ensemble_num, *action.shape)

    def forward_members(
        self,
        history_state: torch.Tensor,
        history_action: torch.Tensor,
        action: torch.Tensor,
    ) -> torch.Tensor:
        history_state = self._mask_unobserved_root_functional(history_state)
        use_member_dim = (
            history_state.dim() == 4
            or history_action.dim() == 4
            or action.dim() == 3
        )
        if use_member_dim:
            history_states = self.expand_history_to_member_dim(history_state)
            history_actions = self.expand_history_action_to_member_dim(history_action)
            actions = self.expand_action_to_member_dim(action)
        else:
            history_states = history_state
            history_actions = history_action
            actions = action

        history_state_scaled = history_states * self.state_scale_tensor
        prev_scaled = history_state_scaled[..., :-1, :]
        curr_scaled = history_state_scaled[..., -1, :]
        z_t = self._encode_history(prev_scaled, history_actions)
        next_scaled = self.single_step_scaled(z_t, curr_scaled, actions)
        return self._mask_unobserved_root_functional(
            next_scaled / self.state_scale_tensor
        )

    def forward(
        self,
        history_state: torch.Tensor,
        history_action: torch.Tensor,
        action: torch.Tensor,
    ) -> torch.Tensor:
        return self.forward_members(history_state, history_action, action).mean(dim=0)


# ---------------------------------------------------------------------------
# Helpers: SDPA Math context, config merging, checkpoint loading
# ---------------------------------------------------------------------------
@contextmanager
def math_sdpa_context():
    """Force pure-math SDPA & disable MHA fastpath so torch.func.jvp works on Transformers."""
    prev_fastpath = (
        torch.backends.mha.get_fastpath_enabled()
        if hasattr(torch.backends, "mha")
        else None
    )
    if prev_fastpath is not None:
        torch.backends.mha.set_fastpath_enabled(False)
    sdpa_ctx = (
        torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)
        if hasattr(torch.nn, "attention")
        and hasattr(torch.nn.attention, "sdpa_kernel")
        else nullcontext()
    )
    try:
        with sdpa_ctx:
            yield
    finally:
        if prev_fastpath is not None:
            torch.backends.mha.set_fastpath_enabled(prev_fastpath)


def deep_merge_dict(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for k, v in override.items():
        if k in merged and isinstance(merged[k], dict) and isinstance(v, dict):
            merged[k] = deep_merge_dict(merged[k], v)
        else:
            merged[k] = copy.deepcopy(v)
    return merged


def load_merged_task_config(config_path: str | None) -> dict[str, Any]:
    base_path = Path("config/iteration/base.json")
    cfg: dict[str, Any] = {}
    if base_path.is_file():
        cfg = json.loads(base_path.read_text())
    if config_path is not None:
        task_cfg = json.loads(Path(config_path).read_text())
        if cfg and any(k in task_cfg for k in ("common", "data_collection", "model_training")):
            cfg = deep_merge_dict(cfg, task_cfg)
        else:
            cfg = task_cfg
    return cfg


def resolve_checkpoint_and_args(
    ckpt_path: str, explicit_args_path: str | None = None
) -> tuple[Path, Namespace, dict[str, Any]]:
    p = Path(ckpt_path)
    if p.is_dir():
        model_file = p / "model.pth"
        args_file = Path(explicit_args_path) if explicit_args_path else p / "args.json"
    else:
        model_file = p
        args_file = (
            Path(explicit_args_path)
            if explicit_args_path
            else p.parent / "args.json"
        )

    if not model_file.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {model_file}")

    base_cfg = load_merged_task_config(None)
    default_model_args: dict[str, Any] = {}
    if base_cfg:
        default_model_args.update(base_cfg.get("common", {}))
        default_model_args.update(base_cfg.get("model_training", {}))

    raw_loaded: dict[str, Any] = {}
    if args_file.is_file():
        loaded = json.loads(args_file.read_text())
        if "model_training" in loaded:
            raw_loaded = {
                **loaded.get("common", {}),
                **loaded.get("model_training", {}),
            }
            merged = deep_merge_dict(base_cfg, loaded)
            default_model_args = {
                **merged.get("common", {}),
                **merged.get("model_training", {}),
            }
        else:
            raw_loaded = loaded
            default_model_args.update(loaded)

    return model_file, Namespace(**default_model_args), raw_loaded


def load_world_model(
    ckpt_path: str,
    device: torch.device,
    explicit_args_path: str | None = None,
) -> tuple[nn.Module, Namespace, str]:
    """Load either a HistoryModelEnsemble (any toggle configuration) or legacy ELU checkpoint."""
    model_file, model_args, raw_loaded = resolve_checkpoint_and_args(
        ckpt_path, explicit_args_path
    )
    checkpoint = torch.load(model_file, map_location=device, weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint)

    # Auto-detect architecture from state_dict keys.
    if "drift_head.weight" in state_dict:
        model_args.ensemble_num = int(state_dict["drift_head.weight"].shape[0])
        has_coupling = "coupling_head.weight" in state_dict
        has_torque_sat = "torque_raw_alpha" in state_dict
        model_args.control_affine = has_coupling
        model_args.use_torque_saturation = has_torque_sat

        # Backward compatibility: pre-toggle control-affine checkpoints saved before
        # `constrain_positive_diag` existed were trained with Softplus positive diagonal.
        if has_coupling and "constrain_positive_diag" not in raw_loaded:
            model_args.constrain_positive_diag = True

        model: nn.Module = HistoryModelEnsemble(model_args, g1_kinematics=None).to(device)
        act_label = model.activation_name.upper()
        if model.control_affine:
            diag_label = "PosDiag" if model.constrain_positive_diag else "Unconstrained"
            sat_label = "" if model.use_torque_saturation else ", NoSat"
            arch_tag = f"Control-Affine (M={model.ensemble_num}, {act_label}, {diag_label}{sat_label})"
        else:
            arch_tag = f"Standard MLP (M={model.ensemble_num}, {act_label})"
    else:
        if "state_heads.weight" in state_dict:
            model_args.ensemble_num = int(state_dict["state_heads.weight"].shape[0])
        model = LegacyHistoryModelEnsemble(model_args, activation_function=nn.ELU).to(device)
        arch_tag = f"Legacy Baseline (M={model.ensemble_num}, ELU)"

    # Load weights cleanly (ignore optional non-persistent buffers if absent).
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    allowed_missing = {
        "actuated_qvel_indices",
        "actuated_qvel_diag_basis",
        "coupling_offdiag_mask",
        "_zero_root_height_mask",
    }
    real_missing = [k for k in missing if k not in allowed_missing]
    if real_missing:
        print(f"[WARN] Missing keys when loading {model_file}: {real_missing}")
    if unexpected:
        print(f"[WARN] Unexpected keys when loading {model_file}: {unexpected}")

    model.eval()
    model.requires_grad_(False)
    return model, model_args, arch_tag


# ---------------------------------------------------------------------------
# Validation data loading (from trajectory.pkl)
# ---------------------------------------------------------------------------
def sample_validation_sequences(
    traj_pkl_path: str | list[str],
    history_len: int,
    num_samples: int,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Extract clean validation windows for 1-step, 8-step, and 128-step evaluation."""
    rng = np.random.default_rng(seed)
    traj_paths = [traj_pkl_path] if isinstance(traj_pkl_path, str) else list(traj_pkl_path)
    replay_buffer = prepare_replay_buffer(traj_paths, "target")
    if replay_buffer is None:
        raise RuntimeError(f"Failed to load replay buffer from {traj_paths}")

    done_content = replay_buffer.content["termination"].content
    traj_steps = (
        replay_buffer.content["traj_step"].content
        if "traj_step" in replay_buffer.content
        else None
    )
    state_key = "clean_state" if "clean_state" in replay_buffer.content else "state"
    state_arr = replay_buffer.content[state_key].content  # [E, T, 64]
    action_arr = replay_buffer.content["action"].content  # [E, T, 23]

    # 1. Sample 8-step evaluation windows (length = history_len + 8).
    short_len = history_len + 8
    short_feasible = calculate_feasible_index(done_content, short_len, traj_steps)
    if len(short_feasible) == 0:
        # Fallback: relax traj_step >= 3 filter if synthetic/short trajectory.
        short_feasible = calculate_feasible_index(done_content, short_len, None)
    if len(short_feasible) == 0:
        raise ValueError(
            f"No valid sequences of length {short_len} found in {traj_pkl_path}"
        )

    short_replace = len(short_feasible) < num_samples
    chosen_short = short_feasible[
        rng.choice(len(short_feasible), size=num_samples, replace=short_replace)
    ]
    short_states = np.stack(
        [state_arr[e, t : t + short_len] for e, t in chosen_short], axis=0
    ).astype(np.float32)
    short_actions = np.stack(
        [action_arr[e, t : t + short_len] for e, t in chosen_short], axis=0
    ).astype(np.float32)

    # 2. Sample 128-step rollout windows (length = history_len + 128).
    long_horizon = 128
    long_len = history_len + long_horizon
    long_feasible = calculate_feasible_index(done_content, long_len, traj_steps)
    if len(long_feasible) == 0:
        long_feasible = calculate_feasible_index(done_content, long_len, None)

    num_long = min(num_samples, 64)
    if len(long_feasible) > 0:
        long_replace = len(long_feasible) < num_long
        chosen_long = long_feasible[
            rng.choice(len(long_feasible), size=num_long, replace=long_replace)
        ]
        long_states = np.stack(
            [state_arr[e, t : t + long_len] for e, t in chosen_long], axis=0
        ).astype(np.float32)
        long_actions = np.stack(
            [action_arr[e, t : t + long_len] for e, t in chosen_long], axis=0
        ).astype(np.float32)
    else:
        print(
            f"[WARN] No continuous sequence of length {long_len} in {traj_pkl_path}; "
            "tiling action sequences from short windows for 128-step sensitivity audit."
        )
        long_states = np.zeros((num_long, long_len, state_dim), dtype=np.float32)
        long_actions = np.zeros(
            (num_long, long_len, consts.actor_joint_num), dtype=np.float32
        )
        for i in range(num_long):
            src_idx = i % len(short_states)
            long_states[i, :short_len] = short_states[src_idx]
            reps = math.ceil(long_len / short_len)
            tiled_act = np.tile(short_actions[src_idx], (reps, 1))[:long_len]
            long_actions[i] = tiled_act

    return {
        "short_states": short_states,    # [N, H+8, 64]
        "short_actions": short_actions,  # [N, H+8, 23]
        "long_states": long_states,      # [N_long, H+128, 64]
        "long_actions": long_actions,    # [N_long, H+128, 23]
    }


# ---------------------------------------------------------------------------
# MuJoCo ground-truth finite-difference Jacobian (Metric 1)
# ---------------------------------------------------------------------------
def build_ground_truth_simulator(
    config_dict: dict[str, Any],
) -> ParallelSimG1TrackingMJX:
    common = config_dict.get("common", {})
    dc = config_dict.get("data_collection", {})
    xml_path = common.get("xml_path", "storage/assets/unitree_g1/scene_mjx_track.xml")
    traj_path = common.get("traj_path", "storage/mocap/leg_balance.npz")
    if not Path(traj_path).is_file():
        traj_path = "storage/mocap/leg_balance.npz"
    modified_items = dc.get("modified_items", {"friction": 1.0})
    return ParallelSimG1TrackingMJX(
        xml_path=xml_path,
        modified_items=modified_items,
        traj_path=traj_path,
        num_envs=1,
        num_save_envs=0,
        headless=True,
        enable_dynamic_dr=False,
        rp_termination_threshold=100.0,
        random_reset=False,
        reset_noise=0.0,
        dynamic_noise=0.0,
    )


def _roll_pitch_to_quat_wxyz(rp: np.ndarray) -> np.ndarray:
    rot = roll_pitch_to_matrix(torch.tensor(rp, dtype=torch.float64)).numpy()
    quat_xyzw = Rotation.from_matrix(rot).as_quat()
    return np.array(
        [quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]], dtype=np.float64
    )


def _mujoco_single_step_from_64d(
    sim: ParallelSimG1TrackingMJX,
    state_64: np.ndarray,
    action_23: np.ndarray,
) -> np.ndarray:
    """Deterministically step 1-env CPU MuJoCo for one control step (n_sub substeps)."""
    mj_model = sim.mj_model
    mj_data = sim.mj_data
    mujoco.mj_resetData(mj_model, mj_data)

    gyro = state_64[0:3].astype(np.float64)
    rp = state_64[3:5].astype(np.float64)
    qpos_rel = state_64[QPOS_START:QPOS_END].astype(np.float64)
    qvel_jnt = state_64[QVEL_START:QVEL_END].astype(np.float64)
    root_h = float(state_64[63])

    mj_data.qpos[0:2] = 0.0
    mj_data.qpos[2] = root_h
    mj_data.qpos[3:7] = _roll_pitch_to_quat_wxyz(rp)
    mj_data.qpos[7:] = qpos_rel + consts.DEFAULT_QPOS[7:].astype(np.float64)

    mj_data.qvel[0:3] = 0.0
    mj_data.qvel[3:6] = gyro
    mj_data.qvel[6:] = qvel_jnt
    mujoco.mj_forward(mj_model, mj_data)

    motor_targets = consts.DEFAULT_QPOS[7:].astype(np.float64).copy()
    motor_targets[consts.actor_joint_ids] = action_23.astype(np.float64)
    kps = sim._kps_np.astype(np.float64)
    kds = sim._kds_np.astype(np.float64)
    t_lim = sim._torque_limit_np.astype(np.float64)

    for _ in range(sim.n_sub):
        pos_err = motor_targets - mj_data.qpos[7:]
        vel_err = -mj_data.qvel[6:]
        torque = np.clip(kps * pos_err + kds * vel_err, -t_lim, t_lim)
        mj_data.ctrl[:] = torque
        mujoco.mj_step(mj_model, mj_data)

    mujoco.mj_forward(mj_model, mj_data)
    next_gyro = mj_data.qvel[3:6].astype(np.float64)
    next_rp = quat_to_roll_pitch(mj_data.qpos[3:7]).astype(np.float64)
    next_qpos = mj_data.qpos[7:].astype(np.float64) - consts.DEFAULT_QPOS[7:].astype(
        np.float64
    )
    next_qvel = mj_data.qvel[6:].astype(np.float64)
    next_h = np.array([mj_data.xpos[1, 2]], dtype=np.float64)
    return np.concatenate([next_gyro, next_rp, next_qpos, next_qvel, next_h], axis=0)


def compute_mujoco_action_jacobians(
    sim: ParallelSimG1TrackingMJX,
    states_64: np.ndarray,
    actions_23: np.ndarray,
    eps: float = 1e-4,
) -> np.ndarray:
    """Compute central finite-difference J_{a,sim} = d s_{t+1}^{sim} / d a_t in R^{N x 64 x 23}."""
    num_samples = states_64.shape[0]
    act_dim = consts.actor_joint_num
    jacs = np.zeros((num_samples, state_dim, act_dim), dtype=np.float32)

    for i in range(num_samples):
        s_i = states_64[i]
        a_i = actions_23[i].astype(np.float64)
        for j in range(act_dim):
            a_plus = a_i.copy()
            a_minus = a_i.copy()
            a_plus[j] += eps
            a_minus[j] -= eps
            s_plus = _mujoco_single_step_from_64d(sim, s_i, a_plus)
            s_minus = _mujoco_single_step_from_64d(sim, s_i, a_minus)
            jacs[i, :, j] = ((s_plus - s_minus) / (2.0 * eps)).astype(np.float32)
    return jacs


# ---------------------------------------------------------------------------
# Learned Model Benchmarks (Metrics 1 through 7)
# ---------------------------------------------------------------------------
def compute_model_action_jacobians(
    model: nn.Module,
    history_states: torch.Tensor,
    history_actions: torch.Tensor,
    actions: torch.Tensor,
    chunk_size: int = 32,
) -> torch.Tensor:
    """Exact analytical J_{a,theta} = d s_hat_{t+1} / d a_t in R^{N x 64 x 23} via jacrev/vmap."""
    num_samples = history_states.shape[0]
    scale = model.state_scale_tensor
    jac_chunks = []

    with math_sdpa_context():
        for start in range(0, num_samples, chunk_size):
            end = min(start + chunk_size, num_samples)
            hs = history_states[start:end]
            ha = history_actions[start:end]
            act = actions[start:end]

            hs_scaled = model._mask_unobserved_root_functional(hs) * scale
            prev_s = hs_scaled[:, :-1, :]
            curr_s = hs_scaled[:, -1, :]
            with torch.no_grad():
                z_t = model._encode_history(prev_s, ha)  # [B, d_model]

            def single_action_map(z_i, s_i, a_i):
                s_next_scaled = model.single_step_scaled(
                    z_i.unsqueeze(0), s_i.unsqueeze(0), a_i.unsqueeze(0)
                ).mean(dim=0).squeeze(0)
                return model._mask_unobserved_root_functional(s_next_scaled / scale)

            def jac_single(z_i, s_i, a_i):
                return torch.func.jacrev(
                    lambda a_in: single_action_map(z_i, s_i, a_in)
                )(a_i)

            jac_b = torch.func.vmap(jac_single)(z_t, curr_s, act)  # [B, 64, 23]
            jac_chunks.append(jac_b.detach())

    return torch.cat(jac_chunks, dim=0)


def compute_metric_1_and_2(
    model_jacs: torch.Tensor,
    sim_jacs: np.ndarray | None,
) -> dict[str, Any]:
    """Metrics 1 & 2: Ground-truth Jacobian relative error + Diagonal positivity/dominance."""
    j_theta_np = model_jacs.cpu().numpy()  # [N, 64, 23]
    j_qdot_act = j_theta_np[:, ACTUATED_QVEL_INDICES, :]  # [N, 23, 23]
    diag = np.diagonal(j_qdot_act, axis1=1, axis2=2)  # [N, 23]

    pos_rate_per_sample = (diag > 0.0).mean(axis=1) * 100.0
    diag_abs_sum = np.abs(diag).sum(axis=1)
    total_abs_sum = np.abs(j_qdot_act).sum(axis=(1, 2)) + 1e-12
    dom_ratio_per_sample = diag_abs_sum / total_abs_sum

    out: dict[str, Any] = {
        "diag_positivity_rate_mean": float(pos_rate_per_sample.mean()),
        "diag_positivity_rate_std": float(pos_rate_per_sample.std()),
        "diag_dominance_ratio_mean": float(dom_ratio_per_sample.mean()),
        "diag_dominance_ratio_std": float(dom_ratio_per_sample.std()),
        "mean_j_qdot_23x23": j_qdot_act.mean(axis=0),  # [23, 23]
        "sample0_j_qdot_23x23": j_qdot_act[0],         # [23, 23]
    }

    if sim_jacs is not None:
        diff_full = j_theta_np - sim_jacs
        rel_full = np.linalg.norm(diff_full, axis=(1, 2)) / (
            np.linalg.norm(sim_jacs, axis=(1, 2)) + 1e-12
        )

        sim_qdot_29 = sim_jacs[:, QVEL_START:QVEL_END, :]
        mod_qdot_29 = j_theta_np[:, QVEL_START:QVEL_END, :]
        rel_qdot_29 = np.linalg.norm(mod_qdot_29 - sim_qdot_29, axis=(1, 2)) / (
            np.linalg.norm(sim_qdot_29, axis=(1, 2)) + 1e-12
        )

        sim_qdot_23 = sim_jacs[:, ACTUATED_QVEL_INDICES, :]
        rel_qdot_23 = np.linalg.norm(j_qdot_act - sim_qdot_23, axis=(1, 2)) / (
            np.linalg.norm(sim_qdot_23, axis=(1, 2)) + 1e-12
        )

        mag_ratio_full = np.linalg.norm(j_theta_np, axis=(1, 2)) / (
            np.linalg.norm(sim_jacs, axis=(1, 2)) + 1e-8
        )
        mag_ratio_qdot = np.linalg.norm(mod_qdot_29, axis=(1, 2)) / (
            np.linalg.norm(sim_qdot_29, axis=(1, 2)) + 1e-8
        )

        out.update(
            {
                "jac_rel_err_full_mean": float(rel_full.mean()),
                "jac_rel_err_full_std": float(rel_full.std()),
                "jac_rel_err_qdot_mean": float(rel_qdot_29.mean()),
                "jac_rel_err_qdot_std": float(rel_qdot_29.std()),
                "jac_rel_err_qdot23_mean": float(rel_qdot_23.mean()),
                "jac_rel_err_qdot23_std": float(rel_qdot_23.std()),
                "jac_mag_ratio_mean": float(mag_ratio_full.mean()),
                "jac_mag_ratio_std": float(mag_ratio_full.std()),
                "jac_mag_ratio_qdot_mean": float(mag_ratio_qdot.mean()),
                "jac_mag_ratio_qdot_std": float(mag_ratio_qdot.std()),
                "per_sample_jac_rel_err": rel_full,
            }
        )
    else:
        out.update(
            {
                "jac_rel_err_full_mean": float("nan"),
                "jac_rel_err_full_std": float("nan"),
                "jac_rel_err_qdot_mean": float("nan"),
                "jac_rel_err_qdot_std": float("nan"),
                "jac_rel_err_qdot23_mean": float("nan"),
                "jac_rel_err_qdot23_std": float("nan"),
                "jac_mag_ratio_mean": float("nan"),
                "jac_mag_ratio_std": float("nan"),
                "jac_mag_ratio_qdot_mean": float("nan"),
                "jac_mag_ratio_qdot_std": float("nan"),
                "per_sample_jac_rel_err": None,
            }
        )
    return out


def compute_metric_3_taylor(
    model: nn.Module,
    history_states: torch.Tensor,
    history_actions: torch.Tensor,
    actions: torch.Tensor,
    num_taylor_samples: int = 64,
    seed: int = 101,
) -> dict[str, Any]:
    """Metric 3: First-order Taylor remainder convergence R(h) in float64 across h in [1e-4, 1e-1]."""
    device = history_states.device
    model_f64 = copy.deepcopy(model).double().eval()
    n = min(num_taylor_samples, history_states.shape[0])

    hs = history_states[:n].double()
    ha = history_actions[:n].double()
    act = actions[:n].double()
    scale = model_f64.state_scale_tensor

    hs_scaled = model_f64._mask_unobserved_root_functional(hs) * scale
    prev_s = hs_scaled[:, :-1, :]
    curr_s = hs_scaled[:, -1, :]

    with torch.no_grad(), math_sdpa_context():
        z_t = model_f64._encode_history(prev_s, ha)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    x0 = torch.cat([curr_s, act], dim=-1)  # [n, 87]
    v = torch.randn(x0.shape, generator=gen, dtype=torch.float64).to(device)
    v = v / torch.clamp(torch.norm(v, dim=-1, keepdim=True), min=1e-12)

    step_sizes = np.logspace(-4, -1, 15)
    remainders = np.zeros((n, len(step_sizes)), dtype=np.float64)

    def w_batch(x_in: torch.Tensor) -> torch.Tensor:
        s_in = x_in[:, :state_dim]
        a_in = x_in[:, state_dim:]
        return model_f64.single_step_scaled(z_t, s_in, a_in).mean(dim=0)

    with torch.no_grad():
        y0, jvp_val = torch.func.jvp(w_batch, (x0,), (v,))
        for idx, h in enumerate(step_sizes):
            y_pert = w_batch(x0 + float(h) * v)
            rem = torch.norm(y_pert - y0 - float(h) * jvp_val, dim=-1)
            remainders[:, idx] = rem.cpu().numpy()

    log_h = np.log(step_sizes)
    slopes = []
    for i in range(n):
        r_i = np.maximum(remainders[i], 1e-15)
        slope = float(np.polyfit(log_h, np.log(r_i), 1)[0])
        slopes.append(slope)
    slopes_arr = np.asarray(slopes, dtype=np.float64)

    return {
        "taylor_slope_mean": float(slopes_arr.mean()),
        "taylor_slope_std": float(slopes_arr.std()),
        "step_sizes": step_sizes,
        "remainder_mean": remainders.mean(axis=0),
        "remainder_std": remainders.std(axis=0),
    }


def compute_metric_4_smoothness(
    model: nn.Module,
    history_states: torch.Tensor,
    history_actions: torch.Tensor,
    actions: torch.Tensor,
    delta: float = 1e-2,
    seed: int = 202,
) -> dict[str, Any]:
    """Metric 4: Directional Jacobian smoothness & curvature norm with Rademacher probes."""
    device = history_states.device
    dtype = history_states.dtype
    scale = model.state_scale_tensor

    hs_scaled = model._mask_unobserved_root_functional(history_states) * scale
    prev_s = hs_scaled[:, :-1, :]
    curr_s = hs_scaled[:, -1, :]

    with torch.no_grad(), math_sdpa_context():
        z_t = model._encode_history(prev_s, history_actions)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    v_s = (
        torch.randint(0, 2, curr_s.shape, generator=gen, dtype=torch.int64)
        .to(device=device, dtype=dtype)
        * 2.0
        - 1.0
    )
    v_s = model._mask_unobserved_root_functional(v_s)
    v_a = (
        torch.randint(0, 2, actions.shape, generator=gen, dtype=torch.int64)
        .to(device=device, dtype=dtype)
        * 2.0
        - 1.0
    )

    def step_s(s_in: torch.Tensor) -> torch.Tensor:
        return model.single_step_scaled(z_t, s_in, actions).mean(dim=0)

    def step_a(a_in: torch.Tensor) -> torch.Tensor:
        return model.single_step_scaled(z_t, curr_s, a_in).mean(dim=0)

    with torch.no_grad():
        _, jvp_s0 = torch.func.jvp(step_s, (curr_s,), (v_s,))
        _, jvp_sd = torch.func.jvp(step_s, (curr_s + delta * v_s,), (v_s,))
        rough_s = torch.sum(((jvp_sd - jvp_s0) / delta) ** 2, dim=-1).cpu().numpy()

        _, jvp_a0 = torch.func.jvp(step_a, (actions,), (v_a,))
        _, jvp_ad = torch.func.jvp(step_a, (actions + delta * v_a,), (v_a,))
        rough_a = torch.sum(((jvp_ad - jvp_a0) / delta) ** 2, dim=-1).cpu().numpy()

    return {
        "roughness_a_mean": float(rough_a.mean()),
        "roughness_a_std": float(rough_a.std()),
        "roughness_s_mean": float(rough_s.mean()),
        "roughness_s_std": float(rough_s.std()),
    }


def compute_metric_5_fft_spectrum(
    model: nn.Module,
    history_states: torch.Tensor,
    history_actions: torch.Tensor,
    actions: torch.Tensor,
    num_ray_samples: int = 64,
    num_points: int = 128,
    ray_half_width: float = 0.5,
    seed: int = 303,
) -> dict[str, Any]:
    """Metric 5: 1D line spectral analysis of directional action-Jacobian along action rays."""
    device = history_states.device
    dtype = history_states.dtype
    scale = model.state_scale_tensor
    n = min(num_ray_samples, history_states.shape[0])

    hs_scaled = model._mask_unobserved_root_functional(history_states[:n]) * scale
    prev_s = hs_scaled[:, :-1, :]
    curr_s = hs_scaled[:, -1, :]
    act = actions[:n]

    with torch.no_grad(), math_sdpa_context():
        z_t = model._encode_history(prev_s, history_actions[:n])

    gen = torch.Generator(device="cpu").manual_seed(seed)
    v_a = torch.randn(act.shape, generator=gen, dtype=torch.float32).to(
        device=device, dtype=dtype
    )
    v_a = v_a / torch.clamp(torch.norm(v_a, dim=-1, keepdim=True), min=1e-12)

    taus = torch.linspace(
        -ray_half_width, ray_half_width, num_points, device=device, dtype=dtype
    )

    # Evaluate g(tau) = J_a(z_t, s_tilde, a_t + tau * v_a) @ v_a -> [N, 128, 64]
    g_seq = torch.empty((n, num_points, state_dim), device=device, dtype=dtype)
    with torch.no_grad():
        for idx, tau in enumerate(taus):
            a_tau = act + tau * v_a
            _, jvp_tau = torch.func.jvp(
                lambda a_in: model.single_step_scaled(z_t, curr_s, a_in).mean(dim=0),
                (a_tau,),
                (v_a,),
            )
            g_seq[:, idx, :] = jvp_tau

    g_np = g_seq.cpu().numpy()  # [N, 128, 64]
    # Remove per-sample DC mean so spectrum captures non-constant Jacobian ripples.
    g_centered = g_np - g_np.mean(axis=1, keepdims=True)
    fft_vals = np.fft.rfft(g_centered, axis=1)  # [N, 65, 64]
    power_per_sample = np.mean(np.abs(fft_vals) ** 2, axis=2)  # [N, 65]
    freqs = np.fft.rfftfreq(num_points, d=(2.0 * ray_half_width) / num_points)

    # Upper 50% frequency bins (excluding DC bin 0).
    non_dc_power = power_per_sample[:, 1:]  # [N, 64]
    half_idx = non_dc_power.shape[1] // 2
    hf_ratios = non_dc_power[:, half_idx:].sum(axis=1) / (
        non_dc_power.sum(axis=1) + 1e-15
    )

    return {
        "fft_hf_energy_ratio_mean": float(hf_ratios.mean()),
        "fft_hf_energy_ratio_std": float(hf_ratios.std()),
        "freqs": freqs[1:],
        "power_mean": non_dc_power.mean(axis=0),
        "power_std": non_dc_power.std(axis=0),
    }


def compute_metric_6_long_horizon_gradients(
    model: nn.Module,
    long_states: torch.Tensor,
    long_actions: torch.Tensor,
    horizon: int = 128,
    chunk_size: int = 8,
    explode_threshold: float = 1e4,
) -> dict[str, Any]:
    """Metric 6: Exact sensitivity norm ||d s_hat_{t+k} / d a_t||_F across k=1..128 + latency."""
    device = long_states.device
    dtype = long_states.dtype
    history_len = model.history_len
    num_rollouts = long_states.shape[0]
    act_dim = consts.actor_joint_num

    # 1. Measure pure inference latency (ms per 128-step rollout, batch size 1).
    s_lat = long_states[:1, :history_len]
    ha_lat = long_actions[:1, : history_len - 1]
    a_seq_lat = long_actions[:1, history_len - 1 : history_len - 1 + horizon]

    def _run_inference_once():
        curr_hs = s_lat
        curr_ha = ha_lat
        for step in range(horizon):
            a_step = a_seq_lat[:, step, :]
            next_s = model.forward_members(curr_hs, curr_ha, a_step)
            curr_hs = append_history_state(curr_hs, next_s)
            curr_ha = append_history_action(
                curr_ha, model.expand_action_to_member_dim(a_step)
            )
        return curr_hs

    with torch.no_grad():
        _run_inference_once()  # warmup
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_timing_runs = 3
        for _ in range(n_timing_runs):
            _run_inference_once()
        if device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0 / n_timing_runs

    # 2. Compute exact ||d s_hat_{t+k} / d a_t||_F for k=1..128 via forward-mode jacfwd.
    grad_norms = np.zeros((num_rollouts, horizon), dtype=np.float64)
    eye_act = torch.eye(act_dim, device=device, dtype=dtype)  # [23, 23]

    with torch.no_grad(), math_sdpa_context():
        for start in range(0, num_rollouts, chunk_size):
            end = min(start + chunk_size, num_rollouts)
            bsz = end - start
            init_hs = long_states[start:end, :history_len]
            init_ha = long_actions[start:end, : history_len - 1]
            a0 = long_actions[start:end, history_len - 1, :]  # [B, 23]
            a_rest = long_actions[
                start:end, history_len : history_len - 1 + horizon, :
            ]  # [B, H-1, 23]

            def rollout_from_a0(a0_in: torch.Tensor) -> torch.Tensor:
                # Returns stacked ensemble-mean predictions [B, horizon, 64].
                curr_hs = init_hs
                curr_ha = init_ha
                preds = []
                for step in range(horizon):
                    a_step = a0_in if step == 0 else a_rest[:, step - 1, :]
                    next_members = model.forward_members(curr_hs, curr_ha, a_step)
                    preds.append(next_members.mean(dim=0))
                    curr_hs = append_history_state(curr_hs, next_members)
                    curr_ha = append_history_action(
                        curr_ha, model.expand_action_to_member_dim(a_step)
                    )
                return torch.stack(preds, dim=1)  # [B, horizon, 64]

            # Propagate all 23 action basis vectors via forward-mode JVP -> exact Jacobian!
            jac_sq_accum = torch.zeros((bsz, horizon), device=device, dtype=dtype)
            for j in range(act_dim):
                tangent_a0 = eye_act[j].unsqueeze(0).expand(bsz, -1)
                _, tangent_preds = torch.func.jvp(
                    rollout_from_a0, (a0,), (tangent_a0,)
                )  # [B, horizon, 64]
                jac_sq_accum = jac_sq_accum + torch.sum(
                    tangent_preds * tangent_preds, dim=-1
                )

            grad_norms[start:end] = torch.sqrt(jac_sq_accum).cpu().numpy()

    max_per_rollout = np.nanmax(grad_norms, axis=1)
    has_nonfinite = ~np.isfinite(grad_norms).all(axis=1)
    exploded_mask = has_nonfinite | (max_per_rollout > explode_threshold)
    explosion_rate_pct = float(exploded_mask.mean() * 100.0)

    finite_rollouts = grad_norms[~has_nonfinite]
    if len(finite_rollouts) > 0:
        growth_ratios = finite_rollouts[:, -1] / (finite_rollouts[:, 0] + 1e-12)
        growth_mean = float(growth_ratios.mean())
        growth_std = float(growth_ratios.std())
        max_norm = float(finite_rollouts.max())
        curve_mean = finite_rollouts.mean(axis=0)
        curve_std = finite_rollouts.std(axis=0)
    else:
        growth_mean = float("nan")
        growth_std = float("nan")
        max_norm = float("inf")
        curve_mean = np.full(horizon, np.nan)
        curve_std = np.full(horizon, np.nan)

    return {
        "grad_growth_ratio_mean": growth_mean,
        "grad_growth_ratio_std": growth_std,
        "grad_norm_max": max_norm,
        "grad_explosion_rate_pct": explosion_rate_pct,
        "latency_ms_per_128_rollout": float(latency_ms),
        "grad_curve_mean": curve_mean,
        "grad_curve_std": curve_std,
    }


def compute_metric_7_forward_mse(
    model: nn.Module,
    short_states: torch.Tensor,
    short_actions: torch.Tensor,
    per_sample_jac_err: np.ndarray | None,
) -> dict[str, Any]:
    """Metric 7: 1-step & 8-step forward state/qpos/qvel MSE and correlation with Jacobian error."""
    history_len = model.history_len
    horizon = 8

    curr_hs = short_states[:, :history_len]
    curr_ha = short_actions[:, : history_len - 1]
    preds = []
    with torch.no_grad():
        for step in range(horizon):
            a_step = short_actions[:, history_len - 1 + step, :]
            next_members = model.forward_members(curr_hs, curr_ha, a_step)
            preds.append(next_members.mean(dim=0))
            curr_hs = append_history_state(curr_hs, next_members)
            curr_ha = append_history_action(
                curr_ha, model.expand_action_to_member_dim(a_step)
            )

    pred_seq = torch.stack(preds, dim=1)  # [N, 8, 64]
    true_seq = short_states[:, history_len : history_len + horizon, :]  # [N, 8, 64]

    sq_err = (pred_seq - true_seq) ** 2
    mse_1_state = sq_err[:, 0, :].mean(dim=-1).cpu().numpy()
    mse_1_qpos = sq_err[:, 0, QPOS_START:QPOS_END].mean(dim=-1).cpu().numpy()
    mse_1_qvel = sq_err[:, 0, QVEL_START:QVEL_END].mean(dim=-1).cpu().numpy()

    mse_8_state = sq_err.mean(dim=(1, 2)).cpu().numpy()
    mse_8_qpos = sq_err[:, :, QPOS_START:QPOS_END].mean(dim=(1, 2)).cpu().numpy()
    mse_8_qvel = sq_err[:, :, QVEL_START:QVEL_END].mean(dim=(1, 2)).cpu().numpy()

    pearson_r = float("nan")
    spearman_rho = float("nan")
    if per_sample_jac_err is not None and len(mse_1_state) >= 3:
        if np.std(mse_1_state) > 1e-12 and np.std(per_sample_jac_err) > 1e-12:
            pearson_r = float(pearsonr(mse_1_state, per_sample_jac_err)[0])
            spearman_rho = float(spearmanr(mse_1_state, per_sample_jac_err)[0])

    return {
        "mse_1step_state_mean": float(mse_1_state.mean()),
        "mse_1step_state_std": float(mse_1_state.std()),
        "mse_1step_qpos_mean": float(mse_1_qpos.mean()),
        "mse_1step_qpos_std": float(mse_1_qpos.std()),
        "mse_1step_qvel_mean": float(mse_1_qvel.mean()),
        "mse_1step_qvel_std": float(mse_1_qvel.std()),
        "mse_8step_state_mean": float(mse_8_state.mean()),
        "mse_8step_state_std": float(mse_8_state.std()),
        "mse_8step_qpos_mean": float(mse_8_qpos.mean()),
        "mse_8step_qpos_std": float(mse_8_qpos.std()),
        "mse_8step_qvel_mean": float(mse_8_qvel.mean()),
        "mse_8step_qvel_std": float(mse_8_qvel.std()),
        "mse_vs_jac_pearson_r": pearson_r,
        "mse_vs_jac_spearman_rho": spearman_rho,
        "per_sample_mse_1step_state": mse_1_state,
    }


def evaluate_single_model(
    label: str,
    model: nn.Module,
    arch_tag: str,
    data: dict[str, np.ndarray],
    sim_jacs: np.ndarray | None,
    device: torch.device,
) -> dict[str, Any]:
    """Run all 7 benchmarks for one world model."""
    print(f"\n>>> Evaluating [{label}] — {arch_tag} on {device} ...")
    H = model.history_len
    short_states = torch.from_numpy(data["short_states"]).to(device)
    short_actions = torch.from_numpy(data["short_actions"]).to(device)
    long_states = torch.from_numpy(data["long_states"]).to(device)
    long_actions = torch.from_numpy(data["long_actions"]).to(device)

    hs = short_states[:, :H, :]
    ha = short_actions[:, : H - 1, :]
    act = short_actions[:, H - 1, :]

    model_jacs = compute_model_action_jacobians(model, hs, ha, act)
    m12 = compute_metric_1_and_2(model_jacs, sim_jacs)
    m3 = compute_metric_3_taylor(model, hs, ha, act)
    m4 = compute_metric_4_smoothness(model, hs, ha, act)
    m5 = compute_metric_5_fft_spectrum(model, hs, ha, act)
    m6 = compute_metric_6_long_horizon_gradients(model, long_states, long_actions)
    m7 = compute_metric_7_forward_mse(
        model, short_states, short_actions, m12["per_sample_jac_rel_err"]
    )

    return {
        "label": label,
        "arch_tag": arch_tag,
        "ensemble_num": int(model.ensemble_num),
        "history_len": int(H),
        "m12": m12,
        "m3": m3,
        "m4": m4,
        "m5": m5,
        "m6": m6,
        "m7": m7,
    }


# ---------------------------------------------------------------------------
# Summary Table, JSON, CSV & Publication-Quality Plotting (300 DPI PNG + PDF)
# ---------------------------------------------------------------------------
def build_flat_summary(res: dict[str, Any]) -> dict[str, Any]:
    m12, m3, m4, m5, m6, m7 = (
        res["m12"],
        res["m3"],
        res["m4"],
        res["m5"],
        res["m6"],
        res["m7"],
    )
    return {
        "label": res["label"],
        "architecture": res["arch_tag"],
        "ensemble_num": res["ensemble_num"],
        "jac_rel_err_full_mean": m12["jac_rel_err_full_mean"],
        "jac_rel_err_full_std": m12["jac_rel_err_full_std"],
        "jac_rel_err_qdot_mean": m12["jac_rel_err_qdot_mean"],
        "jac_rel_err_qdot_std": m12["jac_rel_err_qdot_std"],
        "jac_rel_err_qdot23_mean": m12["jac_rel_err_qdot23_mean"],
        "jac_rel_err_qdot23_std": m12["jac_rel_err_qdot23_std"],
        "jac_mag_ratio_mean": m12["jac_mag_ratio_mean"],
        "jac_mag_ratio_std": m12["jac_mag_ratio_std"],
        "jac_mag_ratio_qdot_mean": m12["jac_mag_ratio_qdot_mean"],
        "jac_mag_ratio_qdot_std": m12["jac_mag_ratio_qdot_std"],
        "diag_positivity_rate_pct_mean": m12["diag_positivity_rate_mean"],
        "diag_positivity_rate_pct_std": m12["diag_positivity_rate_std"],
        "diag_dominance_ratio_mean": m12["diag_dominance_ratio_mean"],
        "diag_dominance_ratio_std": m12["diag_dominance_ratio_std"],
        "taylor_slope_mean": m3["taylor_slope_mean"],
        "taylor_slope_std": m3["taylor_slope_std"],
        "roughness_a_mean": m4["roughness_a_mean"],
        "roughness_a_std": m4["roughness_a_std"],
        "roughness_s_mean": m4["roughness_s_mean"],
        "roughness_s_std": m4["roughness_s_std"],
        "fft_hf_energy_ratio_mean": m5["fft_hf_energy_ratio_mean"],
        "fft_hf_energy_ratio_std": m5["fft_hf_energy_ratio_std"],
        "grad_growth_ratio_128_mean": m6["grad_growth_ratio_mean"],
        "grad_growth_ratio_128_std": m6["grad_growth_ratio_std"],
        "grad_norm_128_max": m6["grad_norm_max"],
        "grad_explosion_rate_pct": m6["grad_explosion_rate_pct"],
        "latency_ms_per_128_rollout": m6["latency_ms_per_128_rollout"],
        "mse_1step_state_mean": m7["mse_1step_state_mean"],
        "mse_1step_state_std": m7["mse_1step_state_std"],
        "mse_1step_qpos_mean": m7["mse_1step_qpos_mean"],
        "mse_1step_qpos_std": m7["mse_1step_qpos_std"],
        "mse_1step_qvel_mean": m7["mse_1step_qvel_mean"],
        "mse_1step_qvel_std": m7["mse_1step_qvel_std"],
        "mse_8step_state_mean": m7["mse_8step_state_mean"],
        "mse_8step_state_std": m7["mse_8step_state_std"],
        "mse_8step_qpos_mean": m7["mse_8step_qpos_mean"],
        "mse_8step_qpos_std": m7["mse_8step_qpos_std"],
        "mse_8step_qvel_mean": m7["mse_8step_qvel_mean"],
        "mse_8step_qvel_std": m7["mse_8step_qvel_std"],
        "mse_vs_jac_pearson_r": m7["mse_vs_jac_pearson_r"],
        "mse_vs_jac_spearman_rho": m7["mse_vs_jac_spearman_rho"],
    }


def _fmt_pm(mean_val: float, std_val: float, fmt: str = ".4f") -> str:
    if not (math.isfinite(mean_val) and math.isfinite(std_val)):
        return "N/A"
    return f"{mean_val:{fmt}} ± {std_val:{fmt}}"


def print_comparison_table(summaries: list[dict[str, Any]]) -> None:
    rows = [
        ("Architecture", lambda s: s["architecture"]),
        (
            "M1: Action-Jac Rel Err (Full 64x23)",
            lambda s: _fmt_pm(s["jac_rel_err_full_mean"], s["jac_rel_err_full_std"]),
        ),
        (
            "M1: Action-Jac Rel Err (qdot 29x23)",
            lambda s: _fmt_pm(s["jac_rel_err_qdot_mean"], s["jac_rel_err_qdot_std"]),
        ),
        (
            "M1: Action-Jac Magnitude Ratio",
            lambda s: _fmt_pm(s["jac_mag_ratio_mean"], s["jac_mag_ratio_std"]),
        ),
        (
            "M2: Diag Positivity Rate (%)",
            lambda s: _fmt_pm(
                s["diag_positivity_rate_pct_mean"],
                s["diag_positivity_rate_pct_std"],
                ".2f",
            ),
        ),
        (
            "M2: Diag Dominance Ratio",
            lambda s: _fmt_pm(
                s["diag_dominance_ratio_mean"], s["diag_dominance_ratio_std"]
            ),
        ),
        (
            "M3: Taylor Remainder Slope (~2.0)",
            lambda s: _fmt_pm(s["taylor_slope_mean"], s["taylor_slope_std"], ".3f"),
        ),
        (
            "M4: Action Curvature Roughness",
            lambda s: _fmt_pm(s["roughness_a_mean"], s["roughness_a_std"], ".3e"),
        ),
        (
            "M4: State Curvature Roughness",
            lambda s: _fmt_pm(s["roughness_s_mean"], s["roughness_s_std"], ".3e"),
        ),
        (
            "M5: FFT High-Freq Energy Ratio",
            lambda s: _fmt_pm(
                s["fft_hf_energy_ratio_mean"], s["fft_hf_energy_ratio_std"], ".4f"
            ),
        ),
        (
            "M6: 128-Step Grad Growth Ratio",
            lambda s: _fmt_pm(
                s["grad_growth_ratio_128_mean"], s["grad_growth_ratio_128_std"], ".3e"
            ),
        ),
        (
            "M6: 128-Step Max Grad Norm",
            lambda s: f"{s['grad_norm_128_max']:.3e}",
        ),
        (
            "M6: Grad Explosion Rate (%)",
            lambda s: f"{s['grad_explosion_rate_pct']:.2f}%",
        ),
        (
            "M6: Inference Latency (ms / 128 steps)",
            lambda s: f"{s['latency_ms_per_128_rollout']:.2f} ms",
        ),
        (
            "M7: 1-Step State MSE",
            lambda s: _fmt_pm(
                s["mse_1step_state_mean"], s["mse_1step_state_std"], ".4e"
            ),
        ),
        (
            "M7: 1-Step qpos MSE",
            lambda s: _fmt_pm(
                s["mse_1step_qpos_mean"], s["mse_1step_qpos_std"], ".4e"
            ),
        ),
        (
            "M7: 1-Step qvel MSE",
            lambda s: _fmt_pm(
                s["mse_1step_qvel_mean"], s["mse_1step_qvel_std"], ".4e"
            ),
        ),
        (
            "M7: 8-Step State MSE",
            lambda s: _fmt_pm(
                s["mse_8step_state_mean"], s["mse_8step_state_std"], ".4e"
            ),
        ),
        (
            "M7: 8-Step qvel MSE",
            lambda s: _fmt_pm(
                s["mse_8step_qvel_mean"], s["mse_8step_qvel_std"], ".4e"
            ),
        ),
        (
            "M7: MSE vs Jac-Err Pearson r",
            lambda s: f"{s['mse_vs_jac_pearson_r']:.3f}"
            if math.isfinite(s["mse_vs_jac_pearson_r"])
            else "N/A",
        ),
    ]

    col_w = 38
    val_w = 30
    header = f"| {'Metric':<{col_w}} | " + " | ".join(
        f"{s['label']:<{val_w}}" for s in summaries
    ) + " |"
    sep = f"|{'-' * (col_w + 2)}|" + "|".join("-" * (val_w + 2) for _ in summaries) + "|"
    print("\n" + "=" * len(header))
    print("HUMANOID-NDM RESEARCH EVALUATION SUMMARY")
    print("=" * len(header))
    print(header)
    print(sep)
    for name, fn in rows:
        vals = " | ".join(f"{fn(s):<{val_w}}" for s in summaries)
        print(f"| {name:<{col_w}} | {vals} |")
    print("=" * len(header) + "\n")


def save_json_and_csv(
    summaries: list[dict[str, Any]],
    results: list[dict[str, Any]],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_payload = {
        "summaries": summaries,
        "curves": {
            r["label"]: {
                "taylor_h": r["m3"]["step_sizes"].tolist(),
                "taylor_remainder_mean": r["m3"]["remainder_mean"].tolist(),
                "taylor_remainder_std": r["m3"]["remainder_std"].tolist(),
                "horizon_grad_norm_mean": r["m6"]["grad_curve_mean"].tolist(),
                "horizon_grad_norm_std": r["m6"]["grad_curve_std"].tolist(),
                "fft_freqs": r["m5"]["freqs"].tolist(),
                "fft_power_mean": r["m5"]["power_mean"].tolist(),
            }
            for r in results
        },
    }
    json_path = output_dir / "metrics_summary.json"
    json_path.write_text(json.dumps(json_payload, indent=2))

    csv_path = output_dir / "metrics_summary.csv"
    fieldnames = list(summaries[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in summaries:
            writer.writerow(row)
    print(f"Saved JSON summary -> {json_path}")
    print(f"Saved CSV summary  -> {csv_path}")


def _save_fig(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    png_path = output_dir / f"{stem}.png"
    pdf_path = output_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure       -> {png_path} (+ .pdf)")


def generate_figures(
    results: list[dict[str, Any]],
    sim_jacs: np.ndarray | None,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10.5,
            "legend.fontsize": 9.5,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "lines.linewidth": 2.0,
        }
    )
    palette = ["#2563eb", "#dc2626", "#059669", "#7c3aed"]

    # Figure 1: Taylor Remainder Convergence (Log-Log)
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    ref_h = results[0]["m3"]["step_sizes"]
    ref_anchor = max(float(results[0]["m3"]["remainder_mean"][-1]), 1e-12)
    ref_line = ref_anchor * (ref_h / ref_h[-1]) ** 2
    ax.loglog(ref_h, ref_line, "k--", linewidth=1.4, label="Reference Slope 2 ($O(h^2)$)")
    for idx, res in enumerate(results):
        h = res["m3"]["step_sizes"]
        mu = np.maximum(res["m3"]["remainder_mean"], 1e-15)
        sd = res["m3"]["remainder_std"]
        slope = res["m3"]["taylor_slope_mean"]
        c = palette[idx % len(palette)]
        ax.loglog(h, mu, "-o", markersize=4, color=c, label=f"{res['label']} (slope={slope:.2f})")
        ax.fill_between(h, np.maximum(mu - sd, 1e-15), mu + sd, color=c, alpha=0.15)
    ax.set_xlabel("Perturbation Step Size $h$")
    ax.set_ylabel(r"Taylor Remainder $R(h) = \|w_\theta(x+hv) - w_\theta(x) - h J_\theta(x)v\|_2$")
    ax.set_title("First-Order Taylor Remainder Convergence ($C^2$ Audit)")
    ax.legend(loc="lower right")
    _save_fig(fig, output_dir, "1_taylor_convergence")

    # Figure 2: 128-Step Rollout Gradient Norm Profile
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ks = np.arange(1, len(results[0]["m6"]["grad_curve_mean"]) + 1)
    for idx, res in enumerate(results):
        mu = np.maximum(res["m6"]["grad_curve_mean"], 1e-12)
        sd = res["m6"]["grad_curve_std"]
        c = palette[idx % len(palette)]
        ax.semilogy(
            ks,
            mu,
            color=c,
            label=f"{res['label']} (growth={res['m6']['grad_growth_ratio_mean']:.2e})",
        )
        ax.fill_between(ks, np.maximum(mu - sd, 1e-12), mu + sd, color=c, alpha=0.16)
    ax.axhline(1e4, color="#64748b", linestyle=":", linewidth=1.2, label="Explosion Threshold ($10^4$)")
    ax.set_xlabel("Autoregressive Rollout Horizon $k$")
    ax.set_ylabel(r"Sensitivity Norm $\|\partial \hat{s}_{t+k} / \partial a_t\|_F$")
    ax.set_title("Long-Horizon Backpropagated Gradient Norm Profile ($L_\\pi = 128$)")
    ax.legend(loc="upper left")
    _save_fig(fig, output_dir, "2_horizon_128_grad_norms")

    # Figure 3: 1D FFT Power Spectrum of Directional Action-Jacobian
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    for idx, res in enumerate(results):
        freqs = res["m5"]["freqs"]
        p_mu = np.maximum(res["m5"]["power_mean"], 1e-15)
        hf = res["m5"]["fft_hf_energy_ratio_mean"] * 100.0
        c = palette[idx % len(palette)]
        ax.semilogy(freqs, p_mu, color=c, label=f"{res['label']} (HF ratio={hf:.2f}%)")
    mid_freq = float(results[0]["m5"]["freqs"][len(results[0]["m5"]["freqs"]) // 2])
    ax.axvline(mid_freq, color="#64748b", linestyle="--", linewidth=1.2, label="50% Nyquist Split")
    ax.set_xlabel("Spatial Frequency along Action Ray (cycles / unit action)")
    ax.set_ylabel("Mean Directional Jacobian Spectral Power")
    ax.set_title("1D Action-Ray FFT Spectrum of Directional Action-Jacobians")
    ax.legend(loc="upper right")
    _save_fig(fig, output_dir, "3_fft_jacobian_spectrum")

    # Figure 4: Objective Mismatch Audit (Forward MSE vs Jacobian Error & Diagonal Positivity)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6))
    ax_sc, ax_bar = axes
    has_sim = sim_jacs is not None
    for idx, res in enumerate(results):
        c = palette[idx % len(palette)]
        mse_s = res["m7"]["per_sample_mse_1step_state"]
        jac_e = res["m12"]["per_sample_jac_rel_err"]
        if has_sim and jac_e is not None:
            ax_sc.scatter(
                mse_s,
                jac_e,
                s=18,
                alpha=0.55,
                color=c,
                label=f"{res['label']} (r={res['m7']['mse_vs_jac_pearson_r']:.2f})",
            )
        else:
            ax_sc.hist(mse_s, bins=20, alpha=0.5, color=c, label=res["label"])
    if has_sim:
        ax_sc.set_xscale("log")
        ax_sc.set_xlabel("1-Step Forward State MSE (log scale)")
        ax_sc.set_ylabel(r"Action-Jacobian Relative Error $\|\hat{J}_a - J_{a,\mathrm{sim}}\|_F / \|J_{a,\mathrm{sim}}\|_F$")
        ax_sc.set_title("Gradient Reliability Gap: Forward MSE vs. Jacobian Error")
    else:
        ax_sc.set_xlabel("1-Step Forward State MSE")
        ax_sc.set_ylabel("Sample Count")
        ax_sc.set_title("1-Step Forward State MSE Distribution")
    ax_sc.legend()

    labels = [r["label"] for r in results]
    x_pos = np.arange(len(labels))
    pos_means = [r["m12"]["diag_positivity_rate_mean"] for r in results]
    pos_stds = [r["m12"]["diag_positivity_rate_std"] for r in results]
    bars = ax_bar.bar(
        x_pos,
        pos_means,
        yerr=pos_stds,
        capsize=5,
        color=[palette[i % len(palette)] for i in range(len(labels))],
        alpha=0.85,
        width=0.5,
    )
    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels(labels)
    ax_bar.set_ylim(0, 110)
    ax_bar.set_ylabel("Actuated Joint-Velocity Diagonal Positivity (%)")
    ax_bar.set_title("Non-Inverted Actuation Rate ($\\partial \\hat{\\dot{q}}_i / \\partial a_i > 0$)")
    for bar, val in zip(bars, pos_means):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2.0,
            min(val + 2.5, 104.0),
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    fig.tight_layout()
    _save_fig(fig, output_dir, "4_jacobian_vs_mse_gap")

    # Figure 5: 23x23 Actuated Joint-Velocity Jacobian Heatmap Comparison
    panels: list[tuple[str, np.ndarray]] = []
    if sim_jacs is not None:
        panels.append(
            ("Ground Truth MuJoCo ($J_{\\dot{q},\\mathrm{sim}}$)", sim_jacs[:, ACTUATED_QVEL_INDICES, :].mean(axis=0))
        )
    for res in results:
        panels.append(
            (f"{res['label']} ($J_{{\\dot{{q}},\\theta}}$)", res["m12"]["mean_j_qdot_23x23"])
        )

    n_panels = len(panels)
    vmax = max(float(np.percentile(np.abs(mat), 99)) for _, mat in panels)
    vmax = max(vmax, 1e-4)
    fig, axes = plt.subplots(1, n_panels, figsize=(4.8 * n_panels, 4.4), squeeze=False)
    im = None
    for ax, (title, mat) in zip(axes[0], panels):
        im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="equal")
        ax.set_title(title)
        ax.set_xlabel("Action Joint Index (23-DoF)")
        ax.set_ylabel("Actuated $\\dot{q}$ Joint Index (23-DoF)")
    fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.025, pad=0.03, label=r"$\partial \dot{q}_i / \partial a_j$")
    _save_fig(fig, output_dir, "5_jacobian_heatmap_comparison")


# ---------------------------------------------------------------------------
# Dry-run fixture generator (for self-contained testing without checkpoints)
# ---------------------------------------------------------------------------
def create_dry_run_fixtures(
    tmp_dir: Path,
    config_dict: dict[str, Any],
    device: torch.device,
) -> tuple[str, str, str]:
    """Generate temporary physics-structured (M=1), legacy baseline (M=5), and MuJoCo rollout."""
    print("[DRY-RUN] Generating synthetic MuJoCo rollout and dummy M=1 / M=5 checkpoints...")
    sim = build_ground_truth_simulator(config_dict)
    data, _ = sim.reset(random_start=False)

    num_steps = 150
    states = np.zeros((1, num_steps, state_dim), dtype=np.float32)
    actions = np.zeros((1, num_steps, consts.actor_joint_num), dtype=np.float32)
    terminations = np.zeros((1, num_steps, 1), dtype=bool)
    traj_steps = np.arange(3, num_steps + 3, dtype=np.int32).reshape(1, num_steps, 1)

    rng = np.random.default_rng(7)
    for t in range(num_steps):
        st = sim._state()
        rp = quat_to_roll_pitch(np.asarray(st.root_quat))
        s64 = np.concatenate(
            [
                np.asarray(st.root_gyro),
                rp,
                np.asarray(st.joint_qpos) - consts.DEFAULT_QPOS[7:],
                np.asarray(st.joint_qvel),
                np.asarray(st.root_height),
            ],
            axis=-1,
        )[0]
        states[0, t] = s64
        ref_act = np.asarray(st.ref_joint_qpos)[0, consts.actor_joint_ids]
        act = ref_act + rng.normal(0.0, 0.03, size=ref_act.shape).astype(np.float32)
        actions[0, t] = act

        motor_targets = consts.DEFAULT_QPOS[7:].copy()[None, :]
        motor_targets[0, consts.actor_joint_ids] = act
        data, _ = sim.step(data, motor_targets)

    traj_pkl = tmp_dir / "dryrun_trajectory.pkl"
    with open(traj_pkl, "wb") as f:
        pickle.dump(
            {
                "state": states,
                "clean_state": states.copy(),
                "action": actions,
                "last_action": np.zeros_like(actions),
                "termination": terminations,
                "fall": terminations.copy(),
                "traj_step": traj_steps,
                "torque": np.zeros((1, num_steps, 29), dtype=np.float32),
                "force": np.zeros((1, num_steps, 2), dtype=np.float32),
                "sound": np.zeros((1, num_steps, 1), dtype=np.float32),
            },
            f,
        )

    # Create dummy M=1 physics-structured checkpoint
    ours_dir = tmp_dir / "ours_m1"
    ours_dir.mkdir(parents=True, exist_ok=True)
    ours_args = {
        **config_dict.get("common", {}),
        **config_dict.get("model_training", {}),
        "ensemble_num": 1,
        "history_length": 4,
        "d_model": 32,
        "dim_feedforward": 16,
        "nhead": 4,
        "num_encoder_layers": 1,
        "decoder_hidden_layers": [64, 64],
    }
    (ours_dir / "args.json").write_text(json.dumps(ours_args, indent=2))
    torch.manual_seed(0)
    ours_model = HistoryModelEnsemble(Namespace(**ours_args), g1_kinematics=None).to(device)
    torch.save({"model_state_dict": ours_model.state_dict()}, ours_dir / "model.pth")

    # Create dummy M=5 legacy ELU baseline checkpoint
    base_dir = tmp_dir / "baseline_m5"
    base_dir.mkdir(parents=True, exist_ok=True)
    base_args = {**ours_args, "ensemble_num": 5}
    (base_dir / "args.json").write_text(json.dumps(base_args, indent=2))
    torch.manual_seed(1)
    base_model = LegacyHistoryModelEnsemble(Namespace(**base_args), activation_function=nn.ELU).to(device)
    torch.save({"model_state_dict": base_model.state_dict()}, base_dir / "model.pth")

    return str(ours_dir / "model.pth"), str(base_dir / "model.pth"), str(traj_pkl)


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Physics-Structured vs. Baseline Neural Dynamics models on 7 research metrics."
    )
    parser.add_argument(
        "--ours_ckpt",
        type=str,
        default=None,
        help="Path to our trained model.pth (or its directory containing model.pth & args.json).",
    )
    parser.add_argument(
        "--baseline_ckpt",
        type=str,
        default=None,
        help="Optional path to baseline model.pth (e.g., original M=5 ELU model) for side-by-side comparison.",
    )
    parser.add_argument(
        "--ours_args",
        type=str,
        default=None,
        help="Optional explicit args.json for --ours_ckpt (defaults to sibling args.json).",
    )
    parser.add_argument(
        "--baseline_args",
        type=str,
        default=None,
        help="Optional explicit args.json for --baseline_ckpt (defaults to sibling args.json).",
    )
    parser.add_argument(
        "--ours_label",
        type=str,
        default="Ours",
        help="Display label for --ours_ckpt in tables and plots.",
    )
    parser.add_argument(
        "--baseline_label",
        type=str,
        default="Baseline",
        help="Display label for --baseline_ckpt in tables and plots.",
    )
    parser.add_argument(
        "--traj_path",
        type=str,
        nargs="+",
        default=None,
        help="Path(s) to validation trajectory.pkl file(s).",
    )
    parser.add_argument(
        "--config_path",
        type=str,
        default=None,
        help="Optional task JSON (e.g., config/iteration/leg_balance-friction.json) for ground-truth MuJoCo physics.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="figures/research_eval",
        help="Output directory for JSON, CSV, and 300 DPI PNG/PDF figures.",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=256,
        help="Number of validation windows to sample.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="PyTorch device (default: cuda if available else cpu).",
    )
    parser.add_argument(
        "--skip_mujoco_gt",
        action="store_true",
        help="Skip MuJoCo finite-difference ground-truth Jacobian computation (Metric 1).",
    )
    parser.add_argument(
        "--no_plots",
        action="store_true",
        help="Skip Matplotlib figure generation (still writes JSON and CSV summaries).",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Generate temporary synthetic M=1 & M=5 checkpoints + MuJoCo rollout and run full benchmark.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    output_dir = Path(args.output_dir)
    config_dict = load_merged_task_config(args.config_path)

    tmp_ctx = tempfile.TemporaryDirectory() if args.dry_run else nullcontext()
    with tmp_ctx as tmp_dir_str:
        ours_ckpt = args.ours_ckpt
        baseline_ckpt = args.baseline_ckpt
        traj_path: str | list[str] | None = args.traj_path

        if args.dry_run:
            ours_ckpt, baseline_ckpt, traj_path = create_dry_run_fixtures(
                Path(tmp_dir_str), config_dict, device
            )
        else:
            if not ours_ckpt and not baseline_ckpt:
                raise ValueError(
                    "Provide at least --ours_ckpt or --baseline_ckpt (or pass --dry_run)."
                )
            if not traj_path:
                raise ValueError("Provide --traj_path to a validation trajectory.pkl.")

        models_to_eval: list[tuple[str, nn.Module, Namespace, str]] = []
        if baseline_ckpt:
            b_model, b_args, b_tag = load_world_model(
                baseline_ckpt, device, explicit_args_path=args.baseline_args
            )
            models_to_eval.append((args.baseline_label, b_model, b_args, b_tag))
        if ours_ckpt:
            o_model, o_args, o_tag = load_world_model(
                ours_ckpt, device, explicit_args_path=args.ours_args
            )
            models_to_eval.append((args.ours_label, o_model, o_args, o_tag))

        max_history_len = max(m.history_len for _, m, _, _ in models_to_eval)
        print(
            f"Sampling {args.num_samples} validation windows (history_len={max_history_len}) "
            f"from {traj_path}..."
        )
        base_data = sample_validation_sequences(
            traj_path, history_len=max_history_len, num_samples=args.num_samples
        )

        # Compute MuJoCo ground-truth action Jacobians once for all models (aligned at anchor step H-1).
        sim_jacs: np.ndarray | None = None
        if not args.skip_mujoco_gt:
            print("Computing ground-truth MuJoCo finite-difference action Jacobians...")
            sim = build_ground_truth_simulator(config_dict)
            anchor_states = base_data["short_states"][:, max_history_len - 1, :]
            anchor_actions = base_data["short_actions"][:, max_history_len - 1, :]
            t_gt = time.perf_counter()
            sim_jacs = compute_mujoco_action_jacobians(
                sim, anchor_states, anchor_actions, eps=1e-4
            )
            print(
                f"Computed {len(sim_jacs)} MuJoCo Jacobians (64x23) in "
                f"{time.perf_counter() - t_gt:.2f}s."
            )

        results: list[dict[str, Any]] = []
        for label, model, _m_args, arch_tag in models_to_eval:
            # Slice leading history prefix if this model has shorter history_len than max_history_len.
            offset = max_history_len - model.history_len
            model_data = {
                "short_states": base_data["short_states"][:, offset:, :],
                "short_actions": base_data["short_actions"][:, offset:, :],
                "long_states": base_data["long_states"][:, offset:, :],
                "long_actions": base_data["long_actions"][:, offset:, :],
            }
            results.append(
                evaluate_single_model(label, model, arch_tag, model_data, sim_jacs, device)
            )

        summaries = [build_flat_summary(r) for r in results]
        print_comparison_table(summaries)
        save_json_and_csv(summaries, results, output_dir)
        if not args.no_plots:
            generate_figures(results, sim_jacs, output_dir)
        print(f"All evaluation artifacts written to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
