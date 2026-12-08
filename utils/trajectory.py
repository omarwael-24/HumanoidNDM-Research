import copy
import os
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'

import torch
import numpy as np
import jax
import jax.numpy as jnp
from jax import Array
import mujoco
import pickle
from utils.math import quat2rotvec
from torch import Tensor
from typing import Union


class SingleData:
    qpos: Array
    qvel: Array

    # global body properties
    xpos: Array
    xquat: Array
    cvel: Array
    subtree_com: Array

    # global site properties
    site_xpos: Array
    site_xmat: Array

    def __init__(
            self,
            qpos: Array,
            qvel: Array,
            xpos: Array = jnp.empty(0),
            xquat: Array = jnp.empty(0),
            cvel: Array = jnp.empty(0),
            subtree_com: Array = jnp.empty(0),
            site_xpos: Array = jnp.empty(0),
            site_xmat: Array = jnp.empty(0),
    ):
        self.qpos = qpos
        self.qvel = qvel
        self.xpos = xpos
        self.xquat = xquat
        self.cvel = cvel
        self.subtree_com = subtree_com
        self.site_xpos = site_xpos
        self.site_xmat = site_xmat

    def get(self, index: int | jax.Array, attribute_name: str) -> Array:
        if not hasattr(self, attribute_name):
            raise AttributeError(
                f"'{attribute_name}' is not a valid attribute of SingleData."
            )

        data = getattr(self, attribute_name)

        if not isinstance(data, Array):
            raise TypeError(
                f"Attribute '{attribute_name}' is not a JAX array."
            )

        # Handle scalar or empty arrays directly
        if data.ndim == 0 and data.size == 0:
            return data

        # Convert int index to JAX array for consistent processing
        if isinstance(index, int):
            index = jnp.array(index)

        # Now 'index' is guaranteed to be a JAX array
        if index.ndim == 0:  # If it's a single index (scalar JAX array)
            if index < 0 or index >= data.shape[0]:
                raise IndexError(
                    f"Index {index} is out of bounds for attribute '{attribute_name}' of shape {data.shape}."
                )
            return data[index]
        elif index.ndim == 1:  # If it's a 1D array of indices
            # Check if all indices are within bounds
            if not (jnp.all(index >= 0) and jnp.all(index < data.shape[0])):
                raise IndexError(
                    f"One or more indices in {index} are out of bounds for attribute '{attribute_name}' of shape {data.shape}."
                )
            return data[index]
        else:
            raise ValueError(
                f"Unsupported index shape: {index.shape}. 'get' function expects a scalar int, or a 0D/1D JAX array of indices."
            )


class SingleDataTorch:
    qpos: Tensor
    qvel: Tensor

    # global body properties
    xpos: Tensor
    xquat: Tensor
    cvel: Tensor
    subtree_com: Tensor

    # global site properties
    site_xpos: Tensor
    site_xmat: Tensor

    def __init__(
            self,
            qpos: Tensor,
            qvel: Tensor,
            xpos: Tensor = torch.empty(0),
            xquat: Tensor = torch.empty(0),
            cvel: Tensor = torch.empty(0),
            subtree_com: Tensor = torch.empty(0),
            site_xpos: Tensor = torch.empty(0),
            site_xmat: Tensor = torch.empty(0),
    ):
        self.qpos = qpos
        self.qvel = qvel
        self.xpos = xpos
        self.xquat = xquat
        self.cvel = cvel
        self.subtree_com = subtree_com
        self.site_xpos = site_xpos
        self.site_xmat = site_xmat

    def get(self, index: Union[int, Tensor], attribute_name: str) -> Tensor:
        if not hasattr(self, attribute_name):
            raise AttributeError(
                f"'{attribute_name}' is not a valid attribute of SingleData."
            )

        data = getattr(self, attribute_name)

        if not isinstance(data, Tensor):
            raise TypeError(
                f"Attribute '{attribute_name}' is not a PyTorch tensor."
            )

        # 处理空张量
        if data.numel() == 0:
            return data

        # 确保 index 是 Tensor 方便统一逻辑，或者直接处理 int
        if isinstance(index, int):
            # 边界检查
            if index < 0 or index >= data.shape[0]:
                raise IndexError(
                    f"Index {index} is out of bounds for '{attribute_name}' with shape {data.shape}."
                )
            return data[index]

        elif isinstance(index, Tensor):
            # 确保 index 是长整型用于索引
            index = index.long()

            # 边界检查 (PyTorch 中使用 all() 检查)
            if not torch.all((index >= 0) & (index < data.shape[0])):
                raise IndexError(
                    f"One or more indices in {index} are out of bounds for '{attribute_name}'."
                )

            if index.ndim <= 1:
                return data[index]
            else:
                raise ValueError(
                    f"Unsupported index shape: {index.shape}. Expected scalar or 1D tensor."
                )
        else:
            raise TypeError("Index must be an int or a torch.Tensor")


def load_trajectory(path):
    data = jnp.load(path, allow_pickle=True)
    converted_data = {}
    for key, value in data.items():
        if key in ["qpos", "qvel", "xpos", "xquat", "cvel", "subtree_com", "site_xpos", "site_xmat",]:
            converted_data[key] = jnp.array(value)

    return SingleData(**converted_data)


def load_trajectory_torch(path, device):
    data = jnp.load(path, allow_pickle=True)
    converted_data = {}
    for key, value in data.items():
        if key in ["qpos", "qvel", "xpos", "xquat", "cvel", "subtree_com", "site_xpos", "site_xmat",]:
            converted_data[key] = torch.tensor(value)

    return SingleDataTorch(**converted_data)


def get_backend(tensor):
    """返回对应的数学库后端"""
    if str(type(tensor)).find('torch') != -1:
        import torch
        return torch, 'torch'
    else:
        import jax.numpy as jnp
        return jnp, 'jax'


def complement_traj(xml_path, traj):
    # 1. 识别后端
    xp, mode = get_backend(traj.qpos)

    n_frames = traj.qpos.shape[0]
    # 使用 list 存储中间结果，避开 JAX 不可变性问题
    gyros = []
    gvecs = []

    mj_model = mujoco.MjModel.from_xml_path(xml_path)
    mj_data = mujoco.MjData(mj_model)

    for i in range(n_frames):
        # Mujoco 需要 numpy 输入
        mj_data.qpos = np.array(traj.qpos[i])
        mj_data.qvel = np.array(traj.qvel[i])
        mujoco.mj_forward(mj_model, mj_data)

        # 传感器数据处理
        gyro = np.array(mj_data.sensordata[18:21])
        # 假设 quat2rotvec 已定义且支持 numpy
        gvec = quat2rotvec(np.array(mj_data.qpos[3:7]))

        gyros.append(gyro)
        gvecs.append(gvec)

    # 2. 转换回对应的后端类型
    if mode == 'torch':
        import torch
        traj.gyro = torch.tensor(np.stack(gyros), dtype=traj.qpos.dtype, device=traj.qpos.device)
        traj.gvec = torch.tensor(np.stack(gvecs), dtype=traj.qpos.dtype, device=traj.qpos.device)
        traj.gvec = torch.nn.functional.normalize(traj.gvec, p=2, dim=-1)
    else:
        import jax.numpy as jnp
        traj.gyro = jnp.array(np.stack(gyros))
        traj.gvec = jnp.array(np.stack(gvecs))
        norm = jnp.linalg.norm(traj.gvec, axis=-1, keepdims=True)
        traj.gvec = traj.gvec / jnp.clip(norm, a_min=1e-9)

    return traj


def recalculate_traj_angular_velocity(traj, frequency: float):
    xp, mode = get_backend(traj.qpos)

    def quat_mul_angle_axis(q1, q2):
        # 统一索引方式
        w1, x1, y1, z1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]
        w2, x2, y2, z2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]

        # 四元数乘法逻辑 (w 为实部)
        w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
        x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
        y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
        z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2

        s = 2 * (w ** 2) - 1
        # 统一使用 xp.acos/arccos 和 xp.clip
        acos_fn = xp.acos if mode == 'torch' else xp.arccos
        angle = acos_fn(xp.clip(s, -1.0, 1.0))

        axis = xp.stack([x, y, z], axis=1)
        norm = xp.linalg.norm(axis, axis=-1, keepdims=True)
        axis = axis / xp.clip(norm, 1e-9)
        return angle, axis

    freejoint_quat = traj.qpos[:, 3:7]
    # 兼容 torch.cat 和 jnp.concatenate
    concat_fn = xp.cat if mode == 'torch' else xp.concatenate

    freejoint_quat_inv = concat_fn([freejoint_quat[:, :1], -freejoint_quat[:, 1:]], axis=1)
    angle, axis = quat_mul_angle_axis(freejoint_quat_inv[:-1], freejoint_quat[1:])

    # 增加维度以进行广播
    freejoint_angvel = axis * angle[..., xp.newaxis] * frequency

    # 注意：JAX 不支持 traj.qvel[1:, 3:6] = ...
    # 为了兼容，我们先在本地更新数组，再整体赋值
    qvel_updated = np.array(traj.qvel) if mode == 'jax' else traj.qvel.clone()
    qvel_updated[1:, 3:6] = freejoint_angvel

    gyro_updated = np.array(traj.gyro) if mode == 'jax' else traj.gyro.clone()
    gyro_updated[1:, :] = freejoint_angvel

    traj.qvel = xp.array(qvel_updated) if mode == 'jax' else qvel_updated
    traj.gyro = xp.array(gyro_updated) if mode == 'jax' else gyro_updated

    return traj


def recalculate_traj_linear_velocity(traj, frequency: float):
    xp, mode = get_backend(traj.qpos)
    linear_vel = (traj.qpos[1:, :3] - traj.qpos[:-1, :3]) * frequency

    # 采用先转为可变数组再赋值的策略
    qvel_updated = np.array(traj.qvel) if mode == 'jax' else traj.qvel.clone()
    qvel_updated[1:, :3] = linear_vel
    traj.qvel = xp.array(qvel_updated) if mode == 'jax' else qvel_updated

    return traj


def recalculate_traj_joint_velocity(traj, frequency: float):
    xp, mode = get_backend(traj.qpos)
    joint_pos = traj.qpos[:, 7:]
    joint_vel = (joint_pos[1:] - joint_pos[:-1]) * frequency

    qvel_updated = np.array(traj.qvel) if mode == 'jax' else traj.qvel.clone()
    qvel_updated[1:, 6:] = joint_vel
    traj.qvel = xp.array(qvel_updated) if mode == 'jax' else qvel_updated

    return traj


def preprocess_trajectory(traj, xml_path, device):
    traj = complement_traj(xml_path, traj)
    traj = recalculate_traj_angular_velocity(traj, frequency=50)
    traj = recalculate_traj_linear_velocity(traj, frequency=50)
    traj = recalculate_traj_joint_velocity(traj, frequency=50)
    if device:
        for attr_name in ["qpos", "qvel", "gyro", "gvec", "xpos", "xquat", "cvel", "subtree_com", "site_xpos", "site_xmat"]:
            val = getattr(traj, attr_name).to(device)
            if val is not None and hasattr(val, "shape") and val.shape[0] > 0:
                setattr(traj, attr_name, val)

    return traj



def load_data(path):
    with open(path, 'rb') as f:
        loaded_data = pickle.load(f)
    return loaded_data


def find_best_traj(data_list, original_traj, aux_item):
    if aux_item is None:
        return original_traj

    current_best_qpos = None
    current_best_criteria = 1e7
    current_best_traj = copy.deepcopy(original_traj)
    for data_path in data_list:
        loaded_data = load_data(data_path)
        auxs = loaded_data[aux_item]
        if aux_item == "force":
            summed_force = np.sum(auxs, axis=-1)
            criteria = np.sum(np.where(summed_force > 400, (summed_force - 400)**2, 0), axis=-1)
            best_index = np.argmin(criteria)
            if criteria[best_index] < current_best_criteria:
                current_best_criteria = criteria[best_index]
                current_best_qpos = loaded_data["ref_qpos"][best_index]

    print("Current best criteria: ", current_best_criteria)
    current_best_traj.qpos = torch.tensor(current_best_qpos)

    return current_best_traj
