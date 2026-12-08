import argparse
import json
import os
from contextlib import contextmanager

import jax
import jax.numpy as jnp
import numpy as np
import torch
from torch_optimizer import RAdam

import utils.g1_tracking_constants as consts
from sim_mjx import ParallelSimG1TrackingMJX
from utils.g1_tracking_constants import DEFAULT_QPOS, LINK_JOINT_NAMES_29
from utils.kinematics.g1_kinematics import G1Kinematics
from utils.math import (
    get_radam_effective_step_size,
    gvec_to_roll_pitch,
    print_loss_gradient_norms,
)
from utils.network.model import (
    HistoryModelEnsemble,
    append_history_action,
    append_history_state,
    extract_state,
)
from utils.network.policy import build_torch_policy_network
from utils.policy_training import (
    add_action_smoothness_losses,
    build_policy_data_loader,
    calculate_finetune_loss,
    calculate_model_metrics,
    calculate_policy_metrics,
    get_observation,
    resolve_policy_rollout_range,
    transform_raw_state,
)
from utils.replay_buffer import prepare_replay_buffer
from utils.trajectory import load_trajectory_torch, preprocess_trajectory
from utils.wandb_utils import (
    ensure_wandb_run,
    finish_wandb_run,
    log_metrics,
    resolve_policy_eval_log_step,
)


def build_initial_history(current_state, history_len):
    return current_state.unsqueeze(1).repeat(1, history_len, 1)


def build_initial_action_history(batch_size, history_len, action_dim, dtype, device):
    return torch.zeros((batch_size, history_len - 1, action_dim), dtype=dtype, device=device)


def unpack_policy_batch(data_batch, history_len, device):
    states, actions, traj_steps, last_actions, rollout_lengths = data_batch

    batch_size = states.shape[0]

    states = states.transpose(0, 1).to(device)
    actions = actions.transpose(0, 1).to(device)
    traj_steps = traj_steps.transpose(0, 1).to(device)
    last_actions = last_actions.transpose(0, 1).to(device)
    rollout_lengths = rollout_lengths.to(device=device, dtype=torch.long)

    current_step = traj_steps[history_len - 1, :, 0].detach().clone().to(torch.int32) - 1
    history_state = states[:history_len].transpose(0, 1)
    history_action = actions[:history_len - 1].transpose(0, 1)
    last_action = last_actions[history_len - 1, :, :]

    assert history_state.shape[0] == batch_size
    return current_step, history_state, history_action, last_action, rollout_lengths


@contextmanager
def deterministic_eval_context(sim, numpy_seed=0, torch_seed=0, jax_seed=0):
    np_rng_state = np.random.get_state()
    torch_rng_state = torch.random.get_rng_state()
    cuda_rng_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    sim_rng_state = None
    if sim is not None and hasattr(sim, "_info") and "rng" in sim._info:
        sim_rng_state = sim._info["rng"]

    np.random.seed(numpy_seed)
    torch.manual_seed(torch_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(torch_seed)
    if sim_rng_state is not None:
        sim._info["rng"] = jax.random.PRNGKey(jax_seed)

    try:
        yield
    finally:
        np.random.set_state(np_rng_state)
        torch.random.set_rng_state(torch_rng_state)
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state_all(cuda_rng_state)
        if sim_rng_state is not None:
            sim._info["rng"] = sim_rng_state


def get_saved_clean_trajectory_path(args):
    return os.path.join("storage/logs", args.exp, args.save_dir, "clean_trajectory.npz")


def get_deterministic_rollout_history_state_from_clean_trajectory(args, rollout_len, history_len, batch_size, device):
    clean_trajectory_path = get_saved_clean_trajectory_path(args)
    if not os.path.exists(clean_trajectory_path):
        return None

    clean_trajectory = np.load(clean_trajectory_path)
    states = clean_trajectory["state"]
    actions = clean_trajectory["action"]

    if states.ndim != 3 or actions.ndim != 3:
        raise ValueError(
            f"Expected clean trajectory arrays with shape (T, N, D), got state {states.shape}, action {actions.shape}"
        )
    if states.shape[:2] != actions.shape[:2]:
        raise ValueError(
            f"State/action leading dimensions do not match in {clean_trajectory_path}: {states.shape} vs {actions.shape}"
        )

    num_steps, num_envs = states.shape[:2]
    min_current_step = history_len - 1
    max_current_step = num_steps - 1 - rollout_len
    if max_current_step < min_current_step:
        return None

    feasible_current_steps = np.arange(min_current_step, max_current_step + 1, dtype=np.int32)
    env_indices = np.repeat(np.arange(num_envs, dtype=np.int32), len(feasible_current_steps))
    current_steps = np.tile(feasible_current_steps, num_envs)
    feasible_indices = np.stack([env_indices, current_steps], axis=1)
    begin_indices = feasible_indices[np.arange(batch_size) % len(feasible_indices)]

    sampled_histories = []
    sampled_action_histories = []
    sampled_last_actions = []
    sampled_current_steps = []

    for env_idx, current_step in begin_indices.tolist():
        history_start_idx = current_step - history_len + 1
        sampled_histories.append(states[history_start_idx:current_step + 1, env_idx])
        sampled_action_histories.append(actions[history_start_idx:current_step, env_idx])
        if current_step > 0:
            sampled_last_actions.append(actions[current_step - 1, env_idx])
        else:
            sampled_last_actions.append(np.zeros(actions.shape[-1], dtype=actions.dtype))
        sampled_current_steps.append(current_step)

    history_state = torch.from_numpy(np.stack(sampled_histories, axis=0)).float().to(device)
    history_action = torch.from_numpy(np.stack(sampled_action_histories, axis=0)).float().to(device)
    last_action = torch.from_numpy(np.stack(sampled_last_actions, axis=0)).float().to(device)
    current_step = torch.tensor(sampled_current_steps, dtype=torch.int32, device=device)
    return current_step, history_state, history_action, last_action


def reset_sim_to_traj_steps(sim, start_steps):
    start_steps = np.asarray(start_steps, dtype=np.int32).reshape(-1)
    if start_steps.shape[0] != sim.num_envs:
        raise ValueError(f"Expected {sim.num_envs} start steps, got shape {tuple(start_steps.shape)}")

    if hasattr(sim, "reset_to_traj_steps"):
        return sim.reset_to_traj_steps(start_steps)

    if sim.freq_noise_scale_range[1] > 0:
        sim._update_noisy_trajectories(jnp.arange(sim.num_envs))

    sim._info["traj_steps"] = jnp.asarray(start_steps + 1, dtype=jnp.int32)
    qpos_init = jnp.array(sim.traj.get(start_steps, "qpos"))
    qvel_init = jnp.array(sim.traj.get(start_steps, "qvel"))

    mjx_data = sim._reset_fn(sim.mjx_model_v)
    mjx_data = mjx_data.replace(qpos=qpos_init, qvel=qvel_init)

    sim._info["steps"] = jnp.ones((sim.num_envs,))
    sim._info["termination"] = jnp.zeros((sim.num_envs,))
    sim._info["fall"] = jnp.zeros((sim.num_envs,))
    sim._info["force"] = jnp.zeros((sim.num_envs, 2), dtype=np.float32)
    sim.last_motor_target = jnp.zeros((sim.num_envs, sim.joint_num), dtype=np.float32)
    sim.last_nn_action = jnp.zeros((sim.num_envs, len(sim.actor_joint_ids)), dtype=np.float32)

    sim._update_post_buffers(mjx_data)
    mjx_data = sim._forward_fn(sim.mjx_model_v, mjx_data)
    return mjx_data, sim._state()


def initialize_rollout_eval_history(args, sim, _replay_buffer, history_len, device):
    init_info = get_deterministic_rollout_history_state_from_clean_trajectory(
        args,
        args.max_rollout_length,
        history_len,
        sim.num_envs,
        device,
    )
    if init_info is None:
        print("Warning: saved clean trajectory is unavailable or too short for rollout evaluation. Falling back to deterministic fake history.")
        mjx_data, raw_state = sim.reset(interval_start=True)
        current_step = torch.from_numpy(np.array(sim._info["traj_steps"])).long() - 1
        current_state = transform_raw_state(raw_state, device=device)
        current_history = build_initial_history(current_state, history_len)
        current_action_history = build_initial_action_history(
            sim.num_envs,
            history_len,
            len(sim.actor_joint_ids),
            current_state.dtype,
            device,
        )
        last_action = torch.zeros(
            (sim.num_envs, len(sim.actor_joint_ids)),
            dtype=current_state.dtype,
            device=device,
        )
    else:
        current_step, clean_history, clean_action_history, last_action = init_info
        mjx_data, raw_state = reset_sim_to_traj_steps(sim, current_step.detach().cpu().numpy())
        current_state = transform_raw_state(raw_state, device=device)
        current_history = clean_history.clone()
        current_history[:, -1, :] = current_state
        current_action_history = clean_action_history.clone()

    history_state_list = [current_history[:, idx, :] for idx in range(current_history.shape[1])]
    return mjx_data, current_step.long(), current_state, current_history, current_action_history, history_state_list, last_action


def train_epoch(args, traj, policy, original_policy, model, replay_buffer, policy_optimizer, scheduler,
                batch_size, loss_weights, actor_joint_ids, device, epoch_num):
    data_loader = build_policy_data_loader(
        replay_buffer,
        name_list=["state", "action", "traj_step", "last_action"],
        args=args,
        rollout_prefix_length=model.history_len,
        mini_batch_size=batch_size,
    )
    if data_loader is None:
        print(f"Policy training skipped: no valid sequence of at least {model.history_len + args.min_rollout_length} frames.")
        return None, 0

    loss_sums = {}
    batch_count = 0
    effective_step_sum = 0.0
    grad_norm_sum = 0.0
    for data_batch in data_loader:
        init_info = unpack_policy_batch(data_batch, model.history_len, device)
        batch_losses, effective_step, grad_norm = _train_policy_batch(
            args, traj, policy, original_policy, model, init_info,
            policy_optimizer, loss_weights, actor_joint_ids, device, epoch_num,
        )
        for key, value in batch_losses.items():
            loss_sums[key] = loss_sums.get(key, 0.0) + value
        batch_count += 1
        effective_step_sum += effective_step
        grad_norm_sum += grad_norm

    if batch_count == 0:
        return None, 0
    loss_dict = {key: value / batch_count for key, value in loss_sums.items()}
    # Decay once per epoch, independent of how many optimizer updates it contains.
    if policy_optimizer.param_groups[0]["lr"] > args.policy_lr_final:
        scheduler.step()
    if args.log_performance:
        log_metrics({
            **loss_dict,
            "finetune/total_loss": sum(loss_dict.values()),
            "train/effective_step_size": effective_step_sum / batch_count,
            "train/policy_learning_rate": policy_optimizer.param_groups[0]["lr"],
            "train/total_norm": grad_norm_sum / batch_count,
            "train/policy_updates": batch_count,
        })
    return loss_dict, batch_count


def _train_policy_batch(args, traj, policy, original_policy, model, init_info,
                        policy_optimizer, loss_weights, actor_joint_ids, device, epoch_num):
    current_step, current_history, current_action_history, last_action, rollout_lengths = init_info

    batch_size = current_history.shape[0]
    max_rollout_length = int(rollout_lengths.max().item())
    member_history = current_history.unsqueeze(0).expand(model.ensemble_num, -1, -1, -1).clone()
    member_action_history = current_action_history.unsqueeze(0).expand(model.ensemble_num, -1, -1, -1).clone()
    current_history = current_history.clone()
    current_action_history = current_action_history.clone()
    current_state = current_history[:, -1, :].clone()
    current_step = current_step.clone()
    last_action = last_action.clone()
    previous_action = last_action.clone()
    previous_previous_action = last_action.clone()

    current_step = current_step + 1
    current_obs = get_observation(args, current_state, last_action, traj, current_step, device)
    history_states_list = [current_history[:, idx, :].clone() for idx in range(max(0, current_history.shape[1] - 3), current_history.shape[1])]
    member_history_states_list = [
        member_history[:, :, idx, :].clone()
        for idx in range(max(0, member_history.shape[2] - 3), member_history.shape[2])
    ]

    loss_dict = {"finetune/" + key: torch.tensor(0.0, device=device) for key in loss_weights.keys()}
    default_qpos = torch.tensor(DEFAULT_QPOS[7:], dtype=current_state.dtype, device=device).unsqueeze(0)

    current_discount = 1.0
    for step in range(max_rollout_length):
        active_mask = rollout_lengths > step
        active_count = int(active_mask.sum().item())
        if active_count == 0:
            break

        active_obs = current_obs[active_mask].to(device)
        active_current_step = current_step[active_mask]
        active_previous_action = previous_action[active_mask].clone()
        active_previous_previous_action = previous_previous_action[active_mask].clone()
        raw_action = policy(active_obs)

        original_raw_action = original_policy(active_obs).detach()
        action_mean = default_qpos.expand(active_count, -1).clone()
        action_mean[:, actor_joint_ids] = raw_action * consts.action_scale + traj.qpos[active_current_step][:, 7:][
            :, actor_joint_ids
        ].to(device)

        action_noise = torch.randn_like(action_mean) * args.action_noise
        action = action_mean + action_noise
        action_noise = action_noise / consts.action_scale

        pred_next_state = model.forward_members(
            member_history[:, active_mask, :, :],
            member_action_history[:, active_mask, :, :],
            action[:, actor_joint_ids],
        )
        current_action_with_member_dim = model.expand_action_to_member_dim(action[:, actor_joint_ids])
        next_current_state = pred_next_state.mean(dim=0)
        member_history[:, active_mask, :, :] = append_history_state(
            member_history[:, active_mask, :, :],
            pred_next_state,
        )
        member_action_history[:, active_mask, :, :] = append_history_action(
            member_action_history[:, active_mask, :, :],
            current_action_with_member_dim,
        )
        current_state[active_mask] = next_current_state

        history_states_list = (history_states_list + [current_state.clone()])[-3:]
        member_history_states_list = (
            member_history_states_list + [member_history[:, :, -1, :].clone()]
        )[-3:]
        if args.model_ensemble_loss_aggregation == "member_mean":
            member_loss_dicts = []
            for member_idx in range(model.ensemble_num):
                member_loss_dicts.append(calculate_finetune_loss(
                    args,
                    model,
                    pred_next_state[member_idx],
                    traj,
                    active_current_step,
                    raw_action,
                    original_raw_action,
                    [state[member_idx, active_mask] for state in member_history_states_list],
                    loss_weights.keys(),
                    device,
                ))
            loss_dict_temp = {
                key: torch.stack([member_loss[key] for member_loss in member_loss_dicts]).mean()
                for key in member_loss_dicts[0]
            }
        else:
            active_history_states_list = [state[active_mask] for state in history_states_list]
            loss_dict_temp = calculate_finetune_loss(
                args,
                model,
                current_state[active_mask],
                traj,
                active_current_step,
                raw_action,
                original_raw_action,
                active_history_states_list,
                loss_weights.keys(),
                device,
            )
        add_action_smoothness_losses(
            args,
            loss_dict_temp,
            raw_action,
            active_previous_action,
            active_previous_previous_action,
            step,
            device,
        )
        step_weight = active_count / batch_size
        for key in loss_dict_temp.keys():
            loss_dict["finetune/" + key] += loss_dict_temp[key] * loss_weights[key] * current_discount * step_weight
        current_discount *= args.gamma

        next_previous_previous_action = previous_previous_action.clone()
        next_previous_action = previous_action.clone()
        next_previous_previous_action[active_mask] = previous_action[active_mask]
        next_previous_action[active_mask] = raw_action
        previous_previous_action = next_previous_previous_action
        previous_action = next_previous_action
        last_action[active_mask] = raw_action + action_noise[:, actor_joint_ids]
        current_step[active_mask] = current_step[active_mask] + 1
        next_active_mask = rollout_lengths > (step + 1)
        if int(next_active_mask.sum().item()) > 0:
            current_obs[next_active_mask] = get_observation(
                args,
                current_state[next_active_mask],
                last_action[next_active_mask],
                traj,
                current_step[next_active_mask],
                device,
            )

    policy_optimizer.zero_grad()

    if args.eval_flag:
        all_loss_grad_maps = {}
        for full_key, loss_val in loss_dict.items():
            if isinstance(loss_val, torch.Tensor) and abs(loss_val.item()) > 0:
                loss_name = full_key.replace("finetune/", "")
                grads = torch.autograd.grad(
                    outputs=loss_val,
                    inputs=policy.parameters(),
                    allow_unused=True,
                    retain_graph=True,
                )
                all_loss_grad_maps[loss_name] = {p: g for p, g in zip(policy.parameters(), grads)}
        print_loss_gradient_norms(epoch_num, policy, all_loss_grad_maps)

    total_loss = sum(loss_dict.values())
    total_loss.backward()

    if any(p.grad is not None for p in policy.parameters()):
        total_norm = 0.0
        for p in policy.parameters():
            if p.grad is not None:
                param_norm = p.grad.detach().data.norm(2)
                total_norm += param_norm.item() ** 2
        total_norm = total_norm ** 0.5
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1, error_if_nonfinite=False)
        policy_optimizer.step()
        eff_step_size = get_radam_effective_step_size(policy_optimizer)
    else:
        eff_step_size = 0.0
        total_norm = 0.0

    return {key: value.detach() for key, value in loss_dict.items()}, eff_step_size, total_norm


def reduce_successful_metrics(metrics, fall_flag, valid_steps):
    """Exclude failed environments before averaging; no valid samples means undefined error."""
    successful = ~torch.as_tensor(np.asarray(fall_flag), dtype=torch.bool)
    denominator = torch.as_tensor(valid_steps)[successful].sum()
    return {
        key: value[successful].sum() / denominator if denominator > 0 else value.new_tensor(float("nan"))
        for key, value in metrics.items()
    }


def evaluate_epoch_rollout(args, sim, policy, model, traj, replay_buffer, actor_joint_ids, device, tag):
    if sim is None:
        return {}, {}
    policy.eval()
    model.eval()
    sim.episode_length = args.max_rollout_length + 2
    eval_log_step = resolve_policy_eval_log_step(
        args,
        metric_name=f"policy_rollout{args.max_rollout_length}_{tag}/total_loss",
    )

    with torch.no_grad(), deterministic_eval_context(sim):
        mjx_data, current_step, current_state, member_model_history, member_model_action_history, history_state_list, last_action = (
            initialize_rollout_eval_history(
                args,
                sim,
                replay_buffer,
                model.history_len,
                device,
            )
        )

        diff_dict_policy = {}
        policy_metrics = ["gyro", "rp", "qpos", "qvel", "smoothness", "force", "energy", "root_height", "gl_pos", "gl_rot"]
        policy_metrics.extend(["gt_gl_pos", "gt_gl_rot"])
        if args.key_qpos_joints:
            policy_metrics.append("key_qpos")
        if args.key_qvel_joints:
            policy_metrics.append("key_qvel")
        for item in policy_metrics:
            diff_dict_policy[f"policy_rollout{args.max_rollout_length}_{tag}/{item}"] = torch.zeros([args.num_envs], dtype=torch.float32)

        model_metrics = ["gyro", "rp", "qpos", "qvel", "root_height", "gl_pos", "gl_rot"]
        if args.key_qpos_joints:
            model_metrics.append("key_qpos")
        if args.key_qvel_joints:
            model_metrics.append("key_qvel")
        diff_dict_model = {f"model_rollout{args.max_rollout_length}_{tag}/{item}": 0 for item in model_metrics}
        diff_dict_model_rollout8 = {f"model_rollout8_{tag}/{item}": 0 for item in model_metrics}

        current_step = current_step + 1
        current_obs = get_observation(args, current_state, last_action, traj, current_step, device)
        fall_flag = np.array([False for _ in range(args.num_envs)])
        valid_steps = torch.zeros(args.num_envs)
        simulation_step = 0

        while True:
            current_obs = current_obs.to(device)
            raw_action = policy(current_obs)
            action = torch.tensor(DEFAULT_QPOS[7:]).repeat(args.num_envs, 1).to(device)
            action[:, actor_joint_ids] = (
                raw_action * consts.action_scale + traj.qpos[current_step][:, 7:][:, actor_joint_ids].to(device)
            ).detach()

            mjx_data, raw_state = sim.step(mjx_data, action.cpu().numpy())
            current_state = transform_raw_state(raw_state, device=device)
            history_state_list.append(current_state)

            if not args.headless:
                sim.view(mjx_data, view_id=0)
            fall_flag |= np.asarray(sim._info["fall"]) | np.asarray(mjx_data.qpos[:, 2] < 0.2)
            diff_dict_policy_temp = calculate_policy_metrics(
                args,
                model,
                current_state,
                traj,
                current_step,
                history_state_list,
                sim._info["torque"],
                sim._info["force"],
                device,
            )
            for key in diff_dict_policy_temp.keys():
                diff_dict_policy[f"policy_rollout{args.max_rollout_length}_{tag}/" + key] += diff_dict_policy_temp[key].cpu()
            valid_steps += (current_step >= 2).cpu()

            pred_next_state = model.forward_members(
                member_model_history,
                member_model_action_history,
                action[:, actor_joint_ids],
            )
            member_model_history = append_history_state(member_model_history, pred_next_state)
            member_model_action_history = append_history_action(member_model_action_history, action[:, actor_joint_ids])
            model_state = pred_next_state.mean(dim=0)

            diff_dict_model_temp = calculate_model_metrics(args, model, current_state, model_state)
            for key in diff_dict_model_temp.keys():
                diff_dict_model[f"model_rollout{args.max_rollout_length}_{tag}/" + key] += diff_dict_model_temp[key]
                if simulation_step <= 7:
                    diff_dict_model_rollout8[f"model_rollout8_{tag}/" + key] += diff_dict_model_temp[key]

            current_step += 1
            simulation_step += 1
            if simulation_step >= args.max_rollout_length:
                break
            current_obs = get_observation(args, current_state, raw_action, traj, current_step, device)

        diff_dict_policy = reduce_successful_metrics(diff_dict_policy, fall_flag, valid_steps)
        for key in diff_dict_model.keys():
            diff_dict_model[key] /= args.max_rollout_length
        for key in diff_dict_model_rollout8.keys():
            diff_dict_model_rollout8[key] /= 8

        prefix = f"policy_rollout{args.max_rollout_length}_{tag}"
        diff_dict_policy[f"{prefix}/total_loss"] = sum(
            value for key, value in diff_dict_policy.items()
            if not key.endswith(("/gt_gl_pos", "/gt_gl_rot"))
        )
        diff_dict_policy[f"{prefix}/fall"] = float(np.asarray(fall_flag).mean())
        diff_dict_policy[f"{prefix}/success_rate"] = 1.0 - diff_dict_policy[f"{prefix}/fall"]
        if args.log_performance:
            log_metrics(diff_dict_policy, step=eval_log_step)
            log_metrics({
                **diff_dict_model,
                **diff_dict_model_rollout8,
            }, step=eval_log_step)

    sim.episode_length = sim.traj_length
    return diff_dict_model, diff_dict_policy


def compute_clean_gl_pos_error_curve(clean_states, traj_steps, traj, g1_kinematics, device):
    if clean_states.shape[:2] != traj_steps.shape[:2]:
        raise ValueError(
            f"clean_states and traj_steps leading dimensions must match, got {clean_states.shape[:2]} "
            f"vs {traj_steps.shape[:2]}"
        )

    gl_pos_errors = []
    default_qpos = torch.tensor(DEFAULT_QPOS[7:], device=device, dtype=clean_states.dtype)
    for step in range(clean_states.shape[0]):
        state = clean_states[step].to(device)
        traj_step = traj_steps[step].to(device=device, dtype=torch.long).reshape(-1)

        current_qpos = extract_state(state, "qpos")
        current_rp = extract_state(state, "rp")
        current_root_height = extract_state(state, "root_height")

        target_qpos = traj.qpos[traj_step][:, 7:].to(device) - default_qpos
        target_rp = gvec_to_roll_pitch(traj.gvec[traj_step]).to(device)
        target_root_height = traj.qpos[traj_step][:, 2:3].to(device)

        kinematics_forward = getattr(g1_kinematics, "forward", g1_kinematics)
        position_loss, _, _, _, _, _ = kinematics_forward(
            current_qpos,
            target_qpos,
            current_rp,
            target_rp,
            current_root_height,
            target_root_height,
        )
        gl_pos_errors.append(position_loss)

    return torch.stack(gl_pos_errors)


def evaluate_epoch(args, sim, policy, model, traj, replay_buffer, actor_joint_ids, g1_kinematics, device):
    if sim is None:
        return {}, {}
    policy.eval()
    model.eval()
    eval_log_step = resolve_policy_eval_log_step(args, metric_name="policy/total_loss")

    with torch.no_grad(), deterministic_eval_context(sim):
        mjx_data, raw_state = sim.reset(random_start=False)
        diff_dict_policy = {}
        policy_metrics = ["gyro", "rp", "qpos", "qvel", "smoothness", "force", "energy", "root_height", "gl_pos", "gl_rot"]
        policy_metrics.extend(["gt_gl_pos", "gt_gl_rot"])
        if args.key_qpos_joints:
            policy_metrics.append("key_qpos")
        if args.key_qvel_joints:
            policy_metrics.append("key_qvel")
        for item in policy_metrics:
            diff_dict_policy[f"policy/{item}"] = torch.zeros([args.num_envs], dtype=torch.float32)

        current_step = torch.zeros(args.num_envs, dtype=torch.long)
        current_state = transform_raw_state(raw_state, device=device)
        history_state_list = [current_state]

        last_action = torch.zeros_like(traj.qpos[current_step][:, 7:][:, actor_joint_ids])

        current_step = current_step + 1
        current_obs = get_observation(args, current_state, last_action, traj, current_step, device)
        fall_flag = np.array([False for _ in range(args.num_envs)])
        valid_steps = torch.zeros(args.num_envs)
        clean_state_history = []
        clean_action_history = []
        clean_traj_step_history = []
        while True:
            current_obs = current_obs.to(device)
            raw_action = policy(current_obs)
            action = torch.tensor(DEFAULT_QPOS[7:]).repeat(args.num_envs, 1).to(device)
            action[:, actor_joint_ids] = (
                raw_action * consts.action_scale + traj.qpos[current_step][:, 7:][:, actor_joint_ids].to(device)
            ).detach()
            action = action.to(device)

            # Match collection: state_t (including instantaneous qvel) with action_t.
            clean_state_history.append(current_state.detach().clone())
            clean_action_history.append(action[:, actor_joint_ids].detach().clone())
            clean_traj_step_history.append(current_step.detach().clone())

            mjx_data, raw_state = sim.step(mjx_data, action.cpu().numpy())
            current_state = transform_raw_state(raw_state, device=device)
            history_state_list.append(current_state)

            if not args.headless:
                sim.view(mjx_data, view_id=0)

            fall_flag |= np.asarray(sim._info["fall"]) | np.asarray(mjx_data.qpos[:, 2] < 0.2)

            diff_dict_policy_temp = calculate_policy_metrics(
                args,
                model,
                current_state,
                traj,
                current_step,
                history_state_list,
                sim._info["torque"],
                sim._info["force"],
                device,
            )

            for key in diff_dict_policy_temp.keys():
                diff_dict_policy["policy/" + key] += diff_dict_policy_temp[key].cpu()
            valid_steps += (current_step >= 2).cpu()

            current_step += 1
            if current_step[0] >= traj.qpos.shape[0] - 1:
                break
            current_obs = get_observation(args, current_state, raw_action, traj, current_step, device)

        diff_dict_policy = reduce_successful_metrics(diff_dict_policy, fall_flag, valid_steps)

        clean_state_trajectory = torch.stack(clean_state_history, dim=0)
        clean_action_trajectory = torch.stack(clean_action_history, dim=0)

        # Use a single clean rollout for persistence and TNC to avoid env-to-env rollout drift.
        clean_state_trajectory_single_env = clean_state_trajectory[:, :1, :]
        clean_action_trajectory_single_env = clean_action_trajectory[:, :1, :]
        clean_traj_step_trajectory = torch.stack(clean_traj_step_history, dim=0)
        clean_traj_step_trajectory_single_env = clean_traj_step_trajectory[:, :1]
        clean_gl_pos_error_curve = compute_clean_gl_pos_error_curve(
            clean_state_trajectory_single_env,
            clean_traj_step_trajectory_single_env,
            traj,
            g1_kinematics,
            device,
        )
        eval_save_dir = os.path.join("storage/logs", args.exp, args.save_dir)
        os.makedirs(eval_save_dir, exist_ok=True)

        np.savez(
            os.path.join(eval_save_dir, "clean_trajectory.npz"),
            state=clean_state_trajectory_single_env.detach().cpu().numpy(),
            action=clean_action_trajectory_single_env.detach().cpu().numpy(),
            traj_step=clean_traj_step_trajectory_single_env.detach().cpu().numpy(),
            gl_pos_error=clean_gl_pos_error_curve.detach().cpu().numpy(),
        )

        diff_dict_policy["policy/total_loss"] = sum(
            value for key, value in diff_dict_policy.items()
            if key not in {"policy/gt_gl_pos", "policy/gt_gl_rot"}
        )
        diff_dict_policy["policy/fall"] = float(fall_flag.mean())
        diff_dict_policy["policy/success_rate"] = 1.0 - diff_dict_policy["policy/fall"]
        if args.log_performance:
            log_metrics(diff_dict_policy, step=eval_log_step)

    return diff_dict_policy


def train_policy(args, sim, g1_kinematics):
    ensure_wandb_run(args)
    resolve_policy_rollout_range(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using devices: {device}")
    policy = build_torch_policy_network(
        obs_dim=args.policy_num_obs,
        action_size=consts.actor_joint_num,
        hidden_layer_sizes=args.policy_hidden_layers,
        activation=args.policy_activation,
    )
    policy.to(device)
    policy_optimizer = RAdam(policy.parameters(), lr=args.policy_learning_rate, betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.ExponentialLR(policy_optimizer, gamma=args.policy_lr_decay)

    checkpoint = torch.load(args.policy_path)
    if "policy_state_dict" in checkpoint.keys():
        policy.load_state_dict(checkpoint["policy_state_dict"])
        policy_optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    else:
        policy.load_state_dict(torch.load(args.policy_path))
    print(f"Loaded policy and optimizer from {args.policy_path}")

    original_policy = build_torch_policy_network(
        obs_dim=args.policy_num_obs,
        action_size=consts.actor_joint_num,
        hidden_layer_sizes=args.policy_hidden_layers,
        activation=args.policy_activation,
    )
    original_policy.to(device)
    checkpoint = torch.load(args.original_policy_path)
    if "policy_state_dict" in checkpoint.keys():
        original_policy.load_state_dict(checkpoint["policy_state_dict"])
    else:
        original_policy.load_state_dict(checkpoint)

    traj = load_trajectory_torch(args.traj_path, device)
    traj = preprocess_trajectory(traj, args.xml_path, device)
    policy_loss_weights = args.loss_weights

    with open(os.path.join(args.model_path, "args.json"), "rb") as f:
        model_training_args = json.load(f)
        model_training_args = argparse.Namespace(**model_training_args)
    checkpoint = torch.load(os.path.join(args.model_path, "model.pth"), map_location=device)

    model = HistoryModelEnsemble(model_training_args, g1_kinematics)
    model.to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"Loaded model from {args.model_path}")
    model.requires_grad_(False)
    model.eval()

    target_replay_buffer = prepare_replay_buffer(model_training_args.target, "target")
    num_updates = 0
    for i in range(args.num_epochs):
        _, updates = train_epoch(
            args,
            traj,
            policy,
            original_policy,
            model,
            target_replay_buffer,
            policy_optimizer,
            scheduler,
            args.mini_batch_size,
            policy_loss_weights,
            consts.actor_joint_ids,
            device,
            i,
        )
        num_updates += updates
        if updates == 0:
            break

    if num_updates == 0:
        print("Policy training skipped: 0 optimizer updates; no checkpoint saved.")
        return None

    if args.eval_flag:
        evaluate_epoch(args, sim, policy, model, traj, target_replay_buffer, consts.actor_joint_ids, g1_kinematics, device)
        # evaluate_epoch_rollout(args, sim, policy, model, traj, target_replay_buffer, consts.actor_joint_ids, device, tag="after")

    save_dir = os.path.join("storage/logs", args.exp, args.save_dir)
    os.makedirs(save_dir, exist_ok=True)
    checkpoint = {
        "policy_state_dict": policy.state_dict(),
        "optimizer_state_dict": policy_optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "num_updates": num_updates,
    }
    pth_path = os.path.join(save_dir, "policy.pth")
    torch.save(checkpoint, pth_path)
    print(f"Policy saved to {pth_path} ({num_updates} optimizer updates)")

    dummy_input = torch.randn(1, args.policy_num_obs)
    onnx_path = pth_path.replace(".pth", ".onnx")
    policy.to("cpu")
    torch.onnx.export(
        policy,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=["obs"],
        output_names=["continuous_actions"],
        dynamic_axes={
            "obs": {0: "batch_size"},
            "continuous_actions": {0: "batch_size"},
        },
    )

    args_path = os.path.join(save_dir, "args.json")
    with open(args_path, "w") as f:
        json.dump(vars(args), f, indent=4)
        print(f"Arguments saved to {args_path}")

    return pth_path, onnx_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Load arguments from a JSON config file.")
    parser.add_argument("--config_file", type=str, required=True, help="Path to the JSON configuration file.")
    parser.add_argument("--exp", type=str, help="Experiment name.")
    parser.add_argument("--model_path", type=str, help="Path to trained model.")

    cmd_args = parser.parse_args()

    with open(cmd_args.config_file, "r") as f:
        config_dict = json.load(f)

    if cmd_args.exp:
        config_dict["exp"] = cmd_args.exp
    if cmd_args.model_path:
        config_dict["model_path"] = cmd_args.model_path

    args = argparse.Namespace(**config_dict)
    os.makedirs(args.save_dir, exist_ok=True)

    if args.num_envs > 0:
        sim = ParallelSimG1TrackingMJX(
            xml_path=args.xml_path,
            modified_items=args.modified_items,
            traj_path=args.traj_path,
            num_envs=args.num_envs,
            num_save_envs=0,
            headless=args.headless,
            enable_dynamic_dr=args.enable_dynamic_dr,
            rp_termination_threshold=10,
            dynamic_noise=args.dynamic_noise,
        )
    else:
        sim = None

    g1_kinematics = G1Kinematics(LINK_JOINT_NAMES_29, device="cuda" if torch.cuda.is_available() else "cpu")
    started_run = ensure_wandb_run(args)
    try:
        pth_path, onnx_path = train_policy(args, sim, g1_kinematics)
    finally:
        if started_run:
            finish_wandb_run()
