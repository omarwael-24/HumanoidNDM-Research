import argparse
import numpy as np
import os
import pickle
import json
import time
from argparse import Namespace
from tqdm import tqdm
import jax
import jax.numpy as jnp
import warnings

warnings.filterwarnings("ignore")

from sim_mjx import ParallelSimG1TrackingMJX
from utils.network.policy import PolicyTracking
from utils.g1_tracking_constants import DEFAULT_QPOS
from utils.math import quat_to_roll_pitch
from utils.network.model import extract_state
# FK Imports
import torch
from utils.kinematics.g1_fk_optimized import G1FKFast
from utils.kinematics.g1_height_solver_sim import (
    LEFT_FOOT_BOX_GEOM_NAME,
    RIGHT_FOOT_BOX_GEOM_NAME,
    solve_root_height_batch,
    get_foot_sole_samples,
)
import mujoco
from utils.wandb_utils import ensure_wandb_run, log_metrics


def _make_serializable(x, num_save_envs):
    if isinstance(x, dict):
        return {k: _make_serializable(v, num_save_envs) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_make_serializable(v, num_save_envs) for v in x]

    x = jax.device_get(x)
    if isinstance(x, np.ndarray):
        return x.tolist()[:num_save_envs]

    if hasattr(x, 'tolist'):
        return x.tolist()[:num_save_envs]

    return x[:num_save_envs]


def calculate_policy_metrics(state, traj, traj_step, history_states, torque, force):
    diff_dict = {}

    ref_qpos = traj.get(traj_step.astype(jnp.int32), "qpos")
    ref_qvel = traj.get(traj_step.astype(jnp.int32), "qvel")
    # ATTENTION: current_qpos has already subtract DEFAULT_QPOS
    target_qpos = ref_qpos[:, 7:] - np.array(DEFAULT_QPOS[7:])
    current_qpos = extract_state(state, "qpos")
    diff_dict["qpos"] = np.mean(np.abs(target_qpos - current_qpos), axis=-1)

    target_gyro = ref_qvel[:, 3:6]
    current_gyro = extract_state(state, "gyro")
    diff_dict["gyro"] = np.mean(np.abs(target_gyro - current_gyro), axis=-1)

    target_rp = quat_to_roll_pitch(ref_qpos[:, 3:7])
    current_rp = extract_state(state, "rp")
    diff_dict["rp"] = np.mean(np.abs(target_rp - current_rp), axis=-1)

    smoothness_error = np.diff(np.diff(history_states, axis=0), axis=0)
    diff_dict["smoothness"] = np.mean(np.square(smoothness_error), axis=(-2, -1))

    current_qvel = extract_state(state, "qvel")
    torque_np = np.array(torque)
    diff_dict["energy"] = np.mean(np.abs(current_qvel * torque_np), axis=-1)

    force = np.sum(force, axis=-1, keepdims=True)
    force = np.clip(force - 400, a_min=0, a_max=None)
    force = force / 100
    square_force = np.square(force)
    
    diff_dict["force"] = np.mean(np.abs(square_force), axis=-1)

    target_root_height = ref_qpos[:, 2:3]
    current_root_height = extract_state(state, "root_height")
    diff_dict["root_height"] = np.mean(np.abs(current_root_height - target_root_height), axis=-1)

    return diff_dict


def post_eval_collected_data(data_to_save, traj, g1_kinematics):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_envs = data_to_save['state'].shape[0]

    # 1. 筛选未跌倒的环境：检查该 batch 中 fall 是否曾为 True
    fall_anywhere = np.any(data_to_save['fall'].squeeze(-1), axis=1)  # (num_save_envs,)
    valid_env_indices = np.where(~fall_anywhere)[0]

    if len(valid_env_indices) == 0:
        print("Warning: All environments fell. Skipping post-evaluation.")
        log_metrics({"collect/success_rate": 0.0})
        return

    # 2. 在展平前计算 Smoothness (针对有效环境)
    # qpos 形状: (num_envs, timesteps, 29)
    valid_qpos_np = extract_state(data_to_save['state'][valid_env_indices], "qpos")
    valid_rp_np = extract_state(data_to_save['state'][valid_env_indices], "rp")
    valid_root_height_np = extract_state(data_to_save['state'][valid_env_indices], "root_height")
    # 计算二阶差分: np.diff 默认在最后轴，这里指定 axis=1 (时间轴)
    # acc = qpos[t+2] - 2*qpos[t+1] + qpos[t]
    smoothness_per_env = np.mean(np.square(np.diff(valid_qpos_np, n=2, axis=1)), axis=(1, 2))
    avg_smoothness = np.mean(smoothness_per_env)
    rp_smoothness_per_env = np.mean(np.square(np.diff(valid_rp_np, n=2, axis=1)), axis=(1, 2))
    avg_rp_smoothness = np.mean(rp_smoothness_per_env)
    height_smoothness_per_env = np.mean(np.square(np.diff(valid_root_height_np, n=2, axis=1)), axis=(1, 2))
    avg_height_smoothness = np.mean(height_smoothness_per_env)

    # 3. 提取并展平其他有效数据用于批量评估
    def flatten_valid(key):
        data = data_to_save[key]
        return torch.from_numpy(data[valid_env_indices]).reshape(-1, *data.shape[2:]).to(device)

    state_flat = flatten_valid('state')
    traj_step_flat = flatten_valid('traj_step').squeeze(-1).long()
    torque_flat = flatten_valid('torque')
    force_flat = flatten_valid('force')
    root_h_flat = extract_state(state_flat, "root_height")
    sound_flat = flatten_valid('sound')

    diff_dict = {}
    valid_mask = (traj_step_flat >= 1).float()

    # 获取 Traj Reference (需确保 traj 对象支持 tensor 转换或索引)
    ref_qpos_full = torch.tensor(np.array(traj.qpos), device=device)
    ref_qvel_full = torch.tensor(np.array(traj.qvel), device=device)

    target_qpos = ref_qpos_full[traj_step_flat][:, 7:] - torch.tensor(DEFAULT_QPOS[7:], device=device)
    current_qpos = extract_state(state_flat, "qpos")
    diff_dict["qpos"] = torch.mean(torch.abs(target_qpos - current_qpos), dim=1) * valid_mask

    target_qvel = ref_qvel_full[traj_step_flat][:, -29:]
    current_qvel = extract_state(state_flat, "qvel")
    diff_dict["qvel"] = torch.mean(torch.abs(target_qvel - current_qvel), dim=1) * valid_mask

    current_gyro = extract_state(state_flat, "gyro")[:, 2:3]
    diff_dict["gyro"] = torch.mean(torch.abs(current_gyro), dim=1) * valid_mask  # Target gyro 为 0

    # Root Height & FK Loss
    target_root_h = ref_qpos_full[traj_step_flat][:, 2:3]
    diff_dict["root_height"] = torch.mean(torch.abs(target_root_h - root_h_flat), dim=1) * valid_mask

    # 调用 model 计算 FK 相关指标 (gl_pos, gl_rot)
    current_rp = extract_state(state_flat, "rp")
    # 假设 traj 包含 gvec 且有对应的转换函数
    from utils.math import gvec_to_roll_pitch
    target_rp = gvec_to_roll_pitch(torch.tensor(np.array(traj.gvec), device=device)[traj_step_flat])
    diff_dict["rp"] = torch.mean(torch.abs(target_rp - current_rp), dim=1) * valid_mask

    pos_loss, rot_loss, _, _, _, _ = g1_kinematics(
        current_qpos, target_qpos, current_rp, target_rp, root_h_flat, target_root_h, reduction="none"
    )
    diff_dict["gl_pos"] = pos_loss * valid_mask
    diff_dict["gl_rot"] = rot_loss * valid_mask

    # Energy & Force
    diff_dict["energy"] = torch.mean(torch.abs(current_qvel * torque_flat), dim=1) * valid_mask

    force_sum = torch.sum(force_flat, dim=-1, keepdim=True)
    force_scaled = torch.clamp(force_sum - 80, min=0) / 100
    diff_dict["force"] = torch.mean(torch.square(force_scaled), dim=1) * valid_mask

    final_logs = {f"collect/{k}": torch.mean(v).item() for k, v in diff_dict.items()}
    final_logs["collect/smoothness"] = float(avg_smoothness)
    final_logs["collect/rp_smoothness"] = float(avg_rp_smoothness)
    final_logs["collect/height_smoothness"] = float(avg_height_smoothness)
    final_logs["collect/success_rate"] = len(valid_env_indices) / num_envs

    log_metrics(final_logs)


def sample_action_noise(args, ou_noise_state, reset_mask, num_perturb_envs):
    if args.action_noise_type == "ou":
        ou_noise_state[reset_mask] = args.ou_action_noise_mu
        decay = np.exp(-args.ou_action_noise_theta * args.ou_action_noise_dt)
        innovation_scale = args.ou_action_noise_sigma * np.sqrt(1.0 - decay * decay)
        noise_update = np.random.normal(
            loc=0.0,
            scale=innovation_scale,
            size=ou_noise_state[:num_perturb_envs].shape,
        )
        ou_noise_state[:num_perturb_envs] = (
            args.ou_action_noise_mu
            + decay * (ou_noise_state[:num_perturb_envs] - args.ou_action_noise_mu)
            + noise_update
        )
        noise = np.zeros_like(ou_noise_state)
        noise[:num_perturb_envs] = ou_noise_state[:num_perturb_envs]
        return noise, ou_noise_state

    noise = np.random.normal(loc=0.0, scale=args.action_noise, size=ou_noise_state.shape)
    noise[num_perturb_envs:] = 0.0
    return noise, ou_noise_state


def play(args, sim, mjx_data, g1_kinematics):
    if g1_kinematics is not None:
        ensure_wandb_run(args)
    do_eval = bool(getattr(args, "eval", False)) and g1_kinematics is not None
    policy = PolicyTracking(onnx_path=args.onnx_path, num_envs=args.num_envs)
    if not hasattr(args, 'total_timesteps') or args.total_timesteps is None:
        args.total_timesteps = sim.traj_length - 1
    args.obs_noise = float(getattr(args, "obs_noise", 0.0))
    if args.obs_noise < 0.0:
        raise ValueError("obs_noise must be non-negative.")
    args.dynamic_noise = float(getattr(args, "dynamic_noise", 0.0))
    if args.dynamic_noise < 0.0:
        raise ValueError("dynamic_noise must be non-negative.")
    args.eval_with_obs_noise = bool(getattr(args, "eval_with_obs_noise", False))

    last_action = sim.last_nn_action
    state = sim._state()
    ou_noise_state = np.ones((args.num_envs, sim.joint_num), dtype=np.float32) * args.ou_action_noise_mu

    if do_eval:
        diff_dict = {"force": np.zeros((args.num_envs, )), "qpos": np.zeros((args.num_envs, )), "gyro": np.zeros((args.num_envs, )),
                     "rp": np.zeros((args.num_envs, )), "smoothness": np.zeros((args.num_envs, )), "fall": np.zeros((args.num_envs, )),
                     "energy": np.zeros((args.num_envs, )), "root_height": np.zeros((args.num_envs, ))}
        fall_flag = np.array([False for _ in range(args.num_envs)])
        history_obs = np.zeros([3, args.num_envs, 29], dtype=np.float32)

    use_actual_root_state = bool(getattr(args, "use_actual_root_state", False))
    if not use_actual_root_state:
        fk_solver = G1FKFast(device='cpu')
        mj_model_for_mesh = mujoco.MjModel.from_xml_path(args.xml_path)
        l_foot_samples = get_foot_sole_samples(mj_model_for_mesh, LEFT_FOOT_BOX_GEOM_NAME).to(device='cpu')
        r_foot_samples = get_foot_sole_samples(mj_model_for_mesh, RIGHT_FOOT_BOX_GEOM_NAME).to(device='cpu')

    _step = 0
    state_list = []
    action_list = []
    termination_list = []
    fall_list = []
    clean_state_list = []
    traj_step_list = []
    torque_list = []
    force_list = []
    last_action_list = []
    ref_qpos_list = []
    render_dt = 1.0 / 50.0
    next_render_time = time.perf_counter()

    for _step in tqdm(range(args.total_timesteps), desc="Simulating"):
        # state_to_record
        #   gyro: original
        #   rp: original
        #   qpos: original - default
        #   qvel: original
        # action_to_record: execute_action
        # nn_action: policy output
        num_perturb_envs = args.num_envs if args.eval_with_obs_noise else args.num_save_envs
        state_to_record, clean_state, action_to_record, nn_action = \
            policy.infer(
                state, last_action, sim._info["steps"], num_perturb_envs,
                obs_noise=args.obs_noise,
            )
        
        if use_actual_root_state:
            root_height = np.asarray(state.root_height, dtype=clean_state.dtype)
        else:
            clean_rp = extract_state(clean_state, "rp")
            clean_qpos = extract_state(clean_state, "qpos")
            root_height = solve_root_height_batch(
                fk_solver, clean_qpos, clean_rp, l_foot_samples, r_foot_samples, device='cpu'
            )[:, np.newaxis].astype(clean_state.dtype, copy=False)
        state_to_record = np.concatenate([state_to_record, root_height], axis=-1)
        clean_state = np.concatenate([clean_state, root_height], axis=-1)

        reset_mask = np.array(sim._info["steps"]) == 1
        noise, ou_noise_state = sample_action_noise(args, ou_noise_state, reset_mask, num_perturb_envs)
        action_to_record[:num_perturb_envs] += noise[:num_perturb_envs]
        nn_action[:num_perturb_envs] += noise[:num_perturb_envs, policy.actor_joint_ids]
        state_list.append(state_to_record)
        clean_state_list.append(clean_state)
        action_list.append(action_to_record[:, policy.actor_joint_ids])
        last_action_list.append(np.array(last_action).copy())
        traj_step_list.append(np.expand_dims(sim._info["traj_steps"], axis=1))   # one step after current step

        torque_list.append(sim._info["torque"].copy())
        force_list.append(sim._info["force"].copy())

        if _step == 0:
            ref_qpos_list.append(sim._info["full_qpos"].copy())
        ref_qpos_list.append(sim._info["ref_qpos"].copy())

        if do_eval:
            history_obs = np.roll(history_obs, -1, axis=0)
            history_obs[-1] = extract_state(state_to_record, "qpos")
            diff_dict_temp = calculate_policy_metrics(
                state_to_record, sim.traj, sim._info["traj_steps"] - 1, history_obs,
                sim._info["torque"], sim._info["force"]
            )
            for key in diff_dict_temp.keys():
                diff_dict[key] += diff_dict_temp[key]

            fall_flag = fall_flag | np.bool(sim._info["fall"].copy())

        mjx_data, state = sim.step(mjx_data, action_to_record)
        termination_list.append(np.expand_dims(np.array(sim._info["termination"].copy()), axis=1))
        fall_list.append(np.expand_dims(np.array(sim._info["fall"].copy()), axis=1))

        last_action = np.where(np.array(sim._info["steps"])[:, np.newaxis] == 1,
                               np.zeros((args.num_envs, len(policy.actor_joint_ids))), nn_action)

        if not args.headless:
            now = time.perf_counter()
            if now < next_render_time:
                time.sleep(next_render_time - now)
            sim.view(mjx_data, view_id=0)
            next_render_time += render_dt
            if next_render_time < time.perf_counter():
                next_render_time = time.perf_counter() + render_dt

    data_to_save = {
        "state": np.transpose(np.stack(state_list), (1, 0, 2))[:args.num_save_envs],
        "clean_state" : np.transpose(np.stack(clean_state_list), (1, 0, 2))[:args.num_save_envs],
        "action": np.transpose(np.stack(action_list), (1, 0, 2))[:args.num_save_envs],
        "last_action": np.transpose(np.stack(last_action_list), (1, 0, 2))[:args.num_save_envs],
        "termination": np.transpose(np.stack(termination_list), (1, 0, 2))[:args.num_save_envs],
        "fall": np.transpose(np.stack(fall_list), (1, 0, 2))[:args.num_save_envs],
        "traj_step": np.transpose(np.stack(traj_step_list), (1, 0, 2))[:args.num_save_envs],
        "torque": np.transpose(np.stack(torque_list), (1, 0, 2))[:args.num_save_envs],
        "force": np.clip(np.transpose(np.stack(force_list), (1, 0, 2))[:args.num_save_envs], 0, 500),
        "sound": np.zeros((args.num_save_envs, args.total_timesteps, 1)),
        "ref_qpos": np.transpose(np.stack(ref_qpos_list[:-1]), (1, 0, 2))[:args.num_save_envs],
    }

    if do_eval:
        g1_kinematics = g1_kinematics.compile()
        post_eval_collected_data(data_to_save, sim.traj, g1_kinematics)

    # include per-environment DR params alongside the trajectory
    raw_dr = sim._dr_params
    data_to_save['dr_param'] = _make_serializable(raw_dr, args.num_save_envs)

    save_dir = os.path.join("storage/logs", args.exp, args.save_dir)
    os.makedirs(save_dir, exist_ok=True)

    data_path = os.path.join(save_dir, "trajectory.pkl")
    with open(data_path, 'wb') as f:
        pickle.dump(data_to_save, f)
        print("Sim trajectory saved to {}".format(data_path))

    args_path = os.path.join(save_dir, "args.json")
    with open(args_path, 'w') as f:
        json.dump(vars(args), f, indent=4)
        print("Arguments saved to {}".format(args_path))

    return mjx_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Load arguments from a JSON config file.")
    parser.add_argument("--exp", type=str, help="Experiment name.")
    parser.add_argument("--config_file", type=str, required=True, help="Path to the JSON configuration file.")
    parser.add_argument("--dynamic_noise", type=float, help="Gaussian qpos transition noise std applied in simulator step")
    parser.add_argument("--obs_noise", type=float, help="state2noise scale applied only to policy observation")
    parser.add_argument("--modified_items", type=str, required=False, help="modified_items.")
    temp_args = parser.parse_args()

    with open(temp_args.config_file, 'r') as f:
        config_dict = json.load(f)
    if temp_args.dynamic_noise is not None:
        config_dict["dynamic_noise"] = temp_args.dynamic_noise
    if temp_args.obs_noise is not None:
        config_dict["obs_noise"] = temp_args.obs_noise
    if temp_args.modified_items:
        modified_items = json.loads(temp_args.modified_items)
        config_dict["modified_items"] = modified_items
    if temp_args.exp:
        config_dict["exp"] = temp_args.exp
    args = Namespace(**config_dict)
    os.makedirs(args.save_dir, exist_ok=True)

    # separate simulator initialization to save time
    sim = ParallelSimG1TrackingMJX(
        xml_path=args.xml_path,
        modified_items=args.modified_items,
        traj_path=args.traj_path,
        num_envs=args.num_envs,
        num_save_envs=args.num_save_envs,
        episode_length=args.episode_length,
        headless=args.headless,
        rp_termination_threshold=args.rp_termination_threshold,
        random_reset=args.random_reset,
        reset_noise=args.reset_noise,
        dynamic_noise=args.dynamic_noise,
        freq_noise_scale_range=args.freq_noise_scale_range,
        low_freq_cutoff_hz=args.low_freq_cutoff_hz
    )
    mjx_data, state = sim.reset()

    mjx_data = play(args, sim, mjx_data, None)
