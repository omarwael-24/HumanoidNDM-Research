import numpy as np
import torch
from scipy.spatial.transform import Rotation as R


def quat2rotvec(quat, rot_axis=None):
    quat = np.asarray(quat)
    batched = quat.ndim == 2

    if rot_axis is None:
        rot_axis = np.array([0.0, 0.0, -1.0], dtype=np.float32)

    if batched:
        # Convert to (N, 4) with (x, y, z, w) ordering
        quat_xyzw = np.concatenate([quat[:, 1:4], quat[:, [0]]], axis=1)
        rot = R.from_quat(quat_xyzw).as_matrix()  # shape: (N, 3, 3)
        gvec = np.einsum("nij,j->ni", rot.transpose(0, 2, 1), rot_axis)
    else:
        # Single quaternion
        quat_xyzw = np.array([quat[1], quat[2], quat[3], quat[0]])
        rot = R.from_quat(quat_xyzw).as_matrix()  # shape: (3, 3)
        gvec = rot.T @ rot_axis

    return gvec


def quat_inverse_np(q):
    # q: (..., 4)
    return q * np.array([1., -1., -1., -1.])

def quat_multiply_np(q1, q2):
    # q1: (..., 4), q2: (..., 4)
    w1, x1, y1, z1 = np.split(q1, 4, axis=-1)
    w2, x2, y2, z2 = np.split(q2, 4, axis=-1)
    return np.concatenate([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2
    ], axis=-1)

def quat_rotate_vector_np(q, v):
    # q: (B, 4), v: (B, N, 3) or (B, 3) or (3,)
    # 支持batch，自动广播
    if v.ndim == 1:
        v = np.tile(v[None, :], (q.shape[0], 1))

    if v.ndim == 3:
        B, N, _ = v.shape
        q = q[:, None, :]  # (B, 1, 4)
        q_inv = quat_inverse_np(q)
        v_quat = np.concatenate([np.zeros((B, N, 1)), v], axis=-1)
        res_quat = quat_multiply_np(quat_multiply_np(q, v_quat), q_inv)
        return res_quat[..., 1:]
    else:
        # v: (B, 3)
        q_inv = quat_inverse_np(q)
        v_quat = np.concatenate([np.zeros((q.shape[0], 1)), v], axis=-1)
        res_quat = quat_multiply_np(quat_multiply_np(q, v_quat), q_inv)
        return res_quat[..., 1:]


def global_to_local_batch(xpos, xquat, cvel, root_pos, root_quat, root_vel):
    # xpos: (B, N, 3), xquat: (B, N, 4), cvel: (B, N, 6)
    # root_pos: (B, 3), root_quat: (B, 4), root_vel: (B, 6)
    # 坐标
    relative_pos = xpos - root_pos[:, None, :]
    local_xpos = quat_rotate_vector_np(root_quat, relative_pos)
    # 姿态
    local_xquat = quat_multiply_np(quat_inverse_np(root_quat[:, None, :]), xquat)
    # 速度
    relative_vel = cvel - root_vel[:, None, :]
    local_lin_vel = quat_rotate_vector_np(root_quat, relative_vel[..., :3])
    local_ang_vel = quat_rotate_vector_np(root_quat, relative_vel[..., 3:])
    local_cvel = np.concatenate([local_lin_vel, local_ang_vel], axis=-1)
    return local_xpos, local_xquat, local_cvel


def quat_to_roll_pitch(quat):
    """
    将四元数 [..., 4] (wxyz) 转换为 Roll, Pitch [..., 2]
    支持 numpy 和 torch，兼容 [N, 4] 和 [B, N, 4] 等任意维度
    """
    is_torch = 'torch' in str(type(quat))  # 更鲁棒的库类型判断
    lib = torch if is_torch else np

    # 使用 ... 切片提取最后一位的分量
    # 无论输入是 [N, 4] 还是 [B, N, 4]，w, x, y, z 都会保持对应的 [N] 或 [B, N] 形状
    w = quat[..., 0]
    x = quat[..., 1]
    y = quat[..., 2]
    z = quat[..., 3]

    # 计算旋转矩阵中世界 Z 轴在局部系的投影
    gx = 2 * (x * z - w * y)
    gy = 2 * (y * z + w * x)
    gz = w ** 2 - x ** 2 - y ** 2 + z ** 2

    # 计算 Pitch 和 Roll
    pitch = lib.atan2(-gx, lib.sqrt(gy ** 2 + gz ** 2))
    roll = lib.atan2(gy, gz)

    # 在最后一个维度进行堆叠
    if is_torch:
        return torch.stack([roll, pitch], dim=-1)

    return np.stack([roll, pitch], axis=-1)


def roll_pitch_to_matrix(rp):
    """Yaw-free body-to-world rotation Ry(pitch) @ Rx(roll), matching quat_to_roll_pitch."""
    roll, pitch = rp.unbind(dim=-1)
    sr, cr = torch.sin(roll), torch.cos(roll)
    sp, cp = torch.sin(pitch), torch.cos(pitch)
    zero = torch.zeros_like(roll)
    return torch.stack(
        [cp, sp * sr, sp * cr, zero, cr, -sr, -sp, cp * sr, cp * cr], dim=-1
    ).reshape(*rp.shape[:-1], 3, 3)


def roll_pitch_to_gvec(rp):
    """
    将 Roll, Pitch [N, 2] 转换为重力向量 gvec [N, 3]
    转换过程对 torch 张量是完全可导的
    """
    is_torch = torch is not None and isinstance(rp, torch.Tensor)
    lib = torch if is_torch else np

    roll = rp[:, 0]
    pitch = rp[:, 1]

    sr, cr = lib.sin(roll), lib.cos(roll)
    sp, cp = lib.sin(pitch), lib.cos(pitch)

    # 调整符号以匹配 rot.T @ [0, 0, -1]
    # 原理：旋转矩阵的转置 R^T 会改变非对角线元素的符号
    gx = sp  # 去掉负号
    gy = -sr * cp  # 增加负号
    gz = -cr * cp  # 保持不变

    if is_torch:
        return torch.stack([gx, gy, gz], dim=-1)
    return np.stack([gx, gy, gz], axis=-1)


def gvec_to_roll_pitch(gvec):
    """
    修正版：将重力向量 gvec [N, 3] 转换为 Roll, Pitch [N, 2]
    通过对 gy, gz 取反，将重力向量（向下）转为姿态参考（向上），解决 PI 偏差问题
    """
    is_torch = torch is not None and isinstance(gvec, torch.Tensor)
    lib = torch if is_torch else np

    gx = gvec[:, 0]
    gy = gvec[:, 1]
    gz = gvec[:, 2]

    # 1. Pitch 的计算保持不变，gx 对应 sin(pitch)
    pitch = lib.atan2(gx, lib.sqrt(gy ** 2 + gz ** 2))

    # 2. Roll 的计算：
    # 在 roll_pitch_to_gvec 中，gy = -sr*cp, gz = -cr*cp
    # 为了得到正确的 roll，我们需要抵消掉里面的负号
    # 使用 atan2(-gy, -gz) 相当于计算 atan2(sr*cp, cr*cp)
    roll = lib.atan2(-gy, -gz)

    if is_torch:
        return torch.stack([roll, pitch], dim=-1)
    return np.stack([roll, pitch], axis=-1)


def get_grad_vector(parameters, loss_to_param_grad_map):
    grad_vector = []
    for parameter in parameters:
        gradient = loss_to_param_grad_map.get(parameter)
        if gradient is None:
            gradient = torch.zeros_like(parameter.detach())
        grad_vector.append(gradient.reshape(-1))

    if not grad_vector:
        return None
    return torch.cat(grad_vector)


def print_loss_gradient_norms(epoch_num, policy, loss_grad_maps):
    print(f"--- Epoch {epoch_num} Loss Gradient Norm Stats ---")
    for loss_name, grad_map in loss_grad_maps.items():
        if not grad_map:
            continue

        grad_vector = get_grad_vector(policy.parameters(), grad_map)
        if grad_vector is None:
            print(f"  ||∇L_{loss_name:<15}||: None (No gradient)")
        else:
            norm = torch.linalg.norm(grad_vector)
            print(f"  ||∇L_{loss_name:<15}||: {norm.item():.6e}")
    print("-" * 60)


def get_radam_effective_step_size(optimizer):
    effective_steps = []
    for group in optimizer.param_groups:
        learning_rate = group["lr"]
        epsilon = group["eps"]
        for parameter in group["params"]:
            if parameter.grad is None:
                continue

            state = optimizer.state[parameter]
            if not state:
                continue

            denominator = state["exp_avg_sq"].sqrt().add(epsilon)
            update = (state["exp_avg"] / denominator).abs().mean().item()
            effective_steps.append(update * learning_rate)

    return np.mean(effective_steps) if effective_steps else 0.0
