import numpy as np
import torch

from utils.network.model import (
    extract_state,
    mask_unobserved_root_state,
    state_dim,
    uses_root_height,
)
from utils.math import gvec_to_roll_pitch, quat_to_roll_pitch, roll_pitch_to_gvec
from utils.g1_tracking_constants import DEFAULT_QPOS
from utils.noise import noise_config
from utils import g1_tracking_constants as consts


def resolve_policy_rollout_range(args):
    min_rollout_length = args.min_rollout_length
    max_rollout_length = args.max_rollout_length

    if min_rollout_length <= 0:
        raise ValueError(f"min_rollout_length must be positive, got {min_rollout_length}")
    if max_rollout_length < min_rollout_length:
        raise ValueError(
            f"max_rollout_length must be >= min_rollout_length, got {max_rollout_length} < {min_rollout_length}"
        )

    return min_rollout_length, max_rollout_length


def build_policy_data_loader(replay_buffer, name_list, args, rollout_prefix_length, mini_batch_size):
    min_rollout_length, max_rollout_length = resolve_policy_rollout_range(args)
    mini_batch_num = max(1, int(args.mini_batch_num))
    return replay_buffer.generate_variable_length_data_loader(
        name_list=name_list,
        min_rollout_length=min_rollout_length,
        max_rollout_length=max_rollout_length,
        rollout_prefix_length=rollout_prefix_length,
        mini_batch_size=mini_batch_size,
        mini_batch_num=mini_batch_num,
    )


def add_obs_noise_to_state(current_state, obs_noise):
    if obs_noise <= 0.0:
        return current_state

    noise = torch.zeros_like(current_state)
    scale = float(obs_noise)
    for name in ["gyro", "rp", "qpos", "qvel", "root_height"]:
        component_noise = extract_state(noise, name)
        component_noise.copy_(torch.randn_like(component_noise) * (noise_config[name] * scale))
    return current_state + noise


def get_observation(args, current_state, last_action, traj, traj_step, device):
    assert current_state.shape[1] == state_dim
    current_state = current_state.to(device)
    last_action = last_action.to(device)
    obs_state = add_obs_noise_to_state(current_state, float(args.obs_noise))
    gyro = extract_state(obs_state, "gyro")
    rp = extract_state(obs_state, "rp")
    gvec = roll_pitch_to_gvec(rp)
    qpos = extract_state(obs_state, "qpos")
    qvel = extract_state(obs_state, "qvel") * consts.joint_vel_scale
    ref_gvec = traj.gvec[traj_step]
    dif_qpos = traj.qpos[traj_step][:, 7:] - (extract_state(obs_state, "qpos") + torch.tensor(DEFAULT_QPOS[7:]).to(device))
    dif_qvel = (traj.qvel[traj_step][:, 6:] - extract_state(obs_state, "qvel")) * consts.joint_vel_scale

    return torch.cat([gyro, gvec, qpos, qvel, last_action, ref_gvec, dif_qpos, dif_qvel], dim=-1)


def transform_raw_state(state, device):
    root_rp = quat_to_roll_pitch(np.array(state.root_quat))
    root_height = np.array(state.root_height)

    state_tensor = torch.tensor(np.concatenate(
        [
            state.root_gyro,
            root_rp,
            state.joint_qpos - np.array(DEFAULT_QPOS[7:]),
            state.joint_qvel,
            root_height,
        ],
        axis=-1), dtype=torch.float32, device=device)

    return state_tensor


def calculate_finetune_loss(args, model, current_state, traj, current_step, action,
                            original_action, history_states_list, loss_items, device):
    loss_dict = {}

    def mse(pred, target):
        return torch.nn.functional.mse_loss(pred, target.to(device))

    if "mse" in loss_items:
        loss_dict["mse"] = mse(action, original_action)

    if "rp" in loss_items:
        current_rp = extract_state(current_state, "rp")
        target_rp = gvec_to_roll_pitch(traj.gvec[current_step])
        loss_dict["rp"] = mse(current_rp, target_rp)

    current_qpos = extract_state(current_state, "qpos")
    target_qpos = traj.qpos[current_step][:, 7:] - torch.tensor(DEFAULT_QPOS[7:]).to(device)
    if "qpos" in loss_items:
        loss_dict["qpos"] = mse(current_qpos, target_qpos)

    if "key_qpos" in loss_items and args.key_qpos_joints:
        key_qpos_pred = current_qpos[:, args.key_qpos_joints]
        key_qpos_target = target_qpos[:, args.key_qpos_joints]
        loss_dict["key_qpos"] = mse(key_qpos_pred, key_qpos_target)

    current_qvel = extract_state(current_state, "qvel")
    target_qvel = traj.qvel[current_step][:, 6:]
    if "qvel" in loss_items:
        loss_dict["qvel"] = mse(current_qvel, target_qvel)

    if "key_qvel" in loss_items and args.key_qvel_joints:
        key_qvel_pred = current_qvel[:, args.key_qvel_joints]
        key_qvel_target = target_qvel[:, args.key_qvel_joints]
        loss_dict["key_qvel"] = mse(key_qvel_pred, key_qvel_target)

    if "gyro" in loss_items:
        current_gyro = extract_state(current_state, "gyro")[:, 2:3]
        target_gyro = torch.zeros_like(traj.gyro[current_step][:, 2:3])
        loss_dict["gyro"] = mse(current_gyro, target_gyro)

    current_root_height = extract_state(current_state, "root_height")
    target_root_height = traj.qpos[current_step][:, 2].unsqueeze(-1)  # 确保形状对齐为 [B, 1]
    if not uses_root_height(args):
        current_root_height = target_root_height
    if "root_height" in loss_items:
        loss_dict["root_height"] = mse(current_root_height, target_root_height)

    if "smoothness" in loss_items:
        if len(history_states_list) >= 3:
            history_states = torch.stack(history_states_list[-3:], dim=0)
            qpos_seq = extract_state(history_states, "qpos")  # [3, batch_size, dim]
            smoothness_loss = torch.diff(torch.diff(qpos_seq, dim=0), dim=0).squeeze(0)  # [batch_size, dim]
            loss_dict["smoothness"] = mse(smoothness_loss, torch.zeros_like(smoothness_loss))
        else:
            loss_dict["smoothness"] = torch.tensor(0.0, device=device)

    current_rp = extract_state(current_state, "rp")
    target_rp = gvec_to_roll_pitch(traj.gvec[current_step])
    position_loss, rotation_loss, _, _, _, _ = model.compute_fk_loss(
        current_qpos, target_qpos, current_rp, target_rp, current_root_height, target_root_height
    )

    if "gl_pos" in loss_items:
        loss_dict["gl_pos"] = position_loss
    if "gl_rot" in loss_items:
        loss_dict["gl_rot"] = rotation_loss

    return loss_dict


def add_action_smoothness_losses(args, loss_dict, action, previous_action, previous_previous_action, rollout_step, device):
    if "action_rate" in args.loss_weights:
        if rollout_step == 0:
            loss_dict["action_rate"] = torch.tensor(0.0, device=device)
        else:
            action_rate = action - previous_action
            loss_dict["action_rate"] = torch.mean(torch.square(action_rate))

    if "action_acc" in args.loss_weights:
        if rollout_step < 2:
            loss_dict["action_acc"] = torch.tensor(0.0, device=device)
        else:
            action_acc = action - 2.0 * previous_action + previous_previous_action
            loss_dict["action_acc"] = torch.mean(torch.square(action_acc))


def calculate_policy_metrics(args, model, state, traj, traj_step, history_state_list, torque, force, device):
    assert state.shape[-1] == state_dim
    diff_dict = {}

    # 1. 创建有效性掩码 (mask): 形状为 [batch_size]，只有 traj_step >= 2 的位置为 1
    # 注意：traj_step 可能是 tensor 也可能是 long 标量，这里统一处理为 tensor 以进行 mask 操作
    if not isinstance(traj_step, torch.Tensor):
        traj_step_tensor = torch.full((state.shape[0],), traj_step, device=device)
    else:
        traj_step_tensor = traj_step.to(device)

    valid_mask = (traj_step_tensor >= 2).float()  # [batch_size]

    target_qpos = traj.qpos[traj_step][:, 7:] - torch.tensor(DEFAULT_QPOS[7:]).to(device)
    current_qpos = extract_state(state, "qpos").detach().clone().to(device)
    # 使用 mask 过滤：乘以 valid_mask
    diff_dict["qpos"] = torch.mean(torch.abs(target_qpos - current_qpos), dim=1) * valid_mask
    if args.key_qpos_joints:
        diff_dict["key_qpos"] = torch.mean(torch.abs(target_qpos[:, args.key_qpos_joints] - current_qpos[:, args.key_qpos_joints]), dim=1) * valid_mask

    target_qvel = traj.qvel[traj_step][:, -29:]
    current_qvel = extract_state(state, "qvel").detach().clone().to(device)
    diff_dict["qvel"] = torch.mean(torch.abs(target_qvel - current_qvel), dim=1) * valid_mask
    if args.key_qvel_joints:
        diff_dict["key_qvel"] = torch.mean(torch.abs(target_qvel[:, args.key_qvel_joints] - current_qvel[:, args.key_qvel_joints]), dim=1) * valid_mask

    target_gyro = torch.zeros_like(traj.gyro[traj_step][:, 2:3])
    current_gyro = extract_state(state, "gyro")[:, 2:3].detach().clone().to(device)
    diff_dict["gyro"] = torch.mean(torch.abs(target_gyro - current_gyro), dim=1) * valid_mask

    target_rp = gvec_to_roll_pitch(traj.gvec[traj_step]).to(device)
    current_rp = extract_state(state, "rp").to(device)
    diff_dict["rp"] = torch.mean(torch.abs(target_rp - current_rp), dim=1) * valid_mask

    root_height_tensor = extract_state(state, "root_height").detach().clone().to(device)
    target_root_height = traj.qpos[traj_step][:, 2:3].to(device)
    diff_dict["root_height"] = torch.mean(torch.abs(target_root_height - root_height_tensor), dim=1) * valid_mask

    fk_root_height = root_height_tensor
    if not uses_root_height(args):
        fk_root_height = target_root_height
    position_loss, rotation_loss, _, _, _, _ = model.compute_fk_loss(
        current_qpos, target_qpos, current_rp, target_rp,
        fk_root_height, target_root_height, reduction="none",
    )
    diff_dict["gl_pos"] = position_loss * valid_mask
    diff_dict["gl_rot"] = rotation_loss * valid_mask

    gt_position_loss, gt_rotation_loss, _, _, _, _ = model.compute_fk_loss(
        current_qpos,
        target_qpos,
        current_rp,
        target_rp,
        root_height_tensor,
        target_root_height,
        reduction="none",
    )
    diff_dict["gt_gl_pos"] = gt_position_loss * valid_mask
    diff_dict["gt_gl_rot"] = gt_rotation_loss * valid_mask

    if len(history_state_list) >= 3:
        history_states = torch.stack(history_state_list[-3:], dim=0)
        smoothness_error = torch.diff(torch.diff(extract_state(history_states, "qpos"), dim=0), dim=0).to(device)
        diff_dict["smoothness"] = torch.mean(torch.square(smoothness_error), dim=(0, 2)) * valid_mask
    else:
        diff_dict["smoothness"] = torch.zeros([state.shape[0]], dtype=torch.float32).to(device)

    current_torque = torch.from_numpy(np.array(torque)).to(device)
    # 这里 current_qvel 在上面已经定义过
    diff_dict["energy"] = torch.mean(torch.abs(current_qvel * current_torque), dim=1) * valid_mask

    force_tensor = torch.from_numpy(np.array(force)).to(device)
    force_sum = torch.sum(force_tensor, dim=-1, keepdim=True)
    force_clamped = torch.clamp(force_sum - 400, min=0)
    force_scaled = force_clamped / 100
    diff_dict["force"] = torch.mean(torch.square(force_scaled), dim=1) * valid_mask

    return diff_dict


def calculate_model_metrics(args, model, true_state, pred_state):
    assert true_state.shape[1] == state_dim
    assert pred_state.shape[1] == state_dim
    diff_dict = {}
    true_state = mask_unobserved_root_state(args, true_state)
    pred_state = mask_unobserved_root_state(args, pred_state)

    pred_root_gyro = extract_state(pred_state, "gyro")
    true_root_gyro = extract_state(true_state, "gyro")
    diff_dict["gyro"] = torch.mean(torch.norm(pred_root_gyro - true_root_gyro, p=2, dim=-1)).item()

    pred_rp = extract_state(pred_state, "rp")
    true_rp = extract_state(true_state, "rp")
    diff_dict["rp"] = torch.mean(torch.norm(pred_rp - true_rp, p=2, dim=-1)).item()

    pred_qpos = extract_state(pred_state, "qpos")
    true_qpos = extract_state(true_state, "qpos")
    diff_dict["qpos"] = torch.mean(torch.norm(pred_qpos - true_qpos, p=2, dim=-1)).item()
    if args.key_qpos_joints:
        diff_dict["key_qpos"] = torch.mean(torch.norm(pred_qpos[:, args.key_qpos_joints] - true_qpos[:, args.key_qpos_joints], p=2, dim=-1)).item()

    pred_qvel = extract_state(pred_state, "qvel")
    true_qvel = extract_state(true_state, "qvel")
    diff_dict["qvel"] = torch.mean(torch.norm(pred_qvel - true_qvel, p=2, dim=-1)).item()
    if args.key_qvel_joints:
        diff_dict["key_qvel"] = torch.mean(torch.norm(pred_qvel[:, args.key_qvel_joints] - true_qvel[:, args.key_qvel_joints], p=2, dim=-1)).item()

    pred_root_height = extract_state(pred_state, "root_height")
    true_root_height = extract_state(true_state, "root_height")
    position_loss, rotation_loss, _, _, _, _ = model.compute_fk_loss(
        pred_qpos, true_qpos, pred_rp, true_rp, pred_root_height, true_root_height
    )
    diff_dict["gl_pos"] = position_loss.item()
    diff_dict["gl_rot"] = rotation_loss.item()

    diff_dict["root_height"] = torch.mean(torch.norm(pred_root_height - true_root_height, p=2, dim=-1)).item()

    return diff_dict
