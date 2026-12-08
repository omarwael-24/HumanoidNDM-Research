import jax
import jax.numpy as jnp
import mujoco
import mujoco.mjx as mjx
import mujoco.viewer
import numpy as np
import torch
from ml_collections import config_dict
from dataclasses import dataclass
from pathlib import Path
import os

from utils import g1_tracking_constants as consts
from utils.trajectory import (
    load_trajectory,
    complement_traj,
    recalculate_traj_angular_velocity,
    recalculate_traj_linear_velocity,
    recalculate_traj_joint_velocity,
    SingleData, preprocess_trajectory,
)
from utils.domain_randomize_dance import DR_RANGE, domain_randomize
from utils.math import quat2rotvec, quat_to_roll_pitch, global_to_local_batch, quat_inverse_np, quat_rotate_vector_np

DOMAIN_RAND_CONFIG = config_dict.create(
    kp_range=[0.75, 1.25],
    kd_range=[0.75, 1.25],
    rfi_lim=0.1,
    rfi_lim_range=[0.5, 1.5],
)


def get_body_id(model: mujoco.MjModel, body_name: str) -> int:
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
        raise ValueError(f"Body not found in MuJoCo model: {body_name}")
    return body_id


def get_sensor_data(
        model: mujoco.MjModel, data: mjx.Data, sensor_name: str
) -> jax.Array:
    """Gets sensor data given sensor name."""
    sensor_id = model.sensor(sensor_name).id
    sensor_adr = model.sensor_adr[sensor_id]
    sensor_dim = model.sensor_dim[sensor_id]
    return data.sensordata[:, sensor_adr: sensor_adr + sensor_dim]


def get_collision_distance(contact, geom1: int, geom2: int) -> np.ndarray:
    geom = contact.geom  # (..., N, 2)
    dist = contact.dist  # (..., N)
    mask = (geom == np.array([geom1, geom2])).all(-1) | (
        geom == np.array([geom2, geom1])
    ).all(-1)  # (..., N)
    masked_dist = np.where(mask, dist, np.inf)  # (..., N)
    nearest = masked_dist.min(axis=-1)  # (...,)
    return np.where(np.isfinite(nearest), nearest, 0.0)


def geoms_colliding(mj_data, geom1: int, geom2: int):
    """
    Vectorised collision predicate.

    Returns
    -------
    np.ndarray[bool] with shape equal to mj_data.contact.dist.shape[:-1]
    """
    if mj_data.contact.geom.size == 0:  # handles empty batches
        batch_shape = mj_data.contact.dist.shape[:-1]
        return np.zeros(batch_shape, dtype=bool)

    dist = get_collision_distance(mj_data.contact, geom1, geom2)
    return dist < 0


def _make_torque_step(model_static, kps, kds, τ_lim, n_sub):  # 建议传入model_static获取传感器索引
    kps, kds, τ_lim = map(jnp.asarray, (kps, kds, τ_lim))

    # 获取传感器在 sensordata 中的地址和维度 (假设左右足各1维)
    l_id = model_static.sensor("left_foot_force").id
    r_id = model_static.sensor("right_foot_force").id
    l_adr, l_dim = model_static.sensor_adr[l_id], model_static.sensor_dim[l_id]
    r_adr, r_dim = model_static.sensor_adr[r_id], model_static.sensor_dim[r_id]

    @jax.jit
    def _step(
        model: mjx.Model,  # 这里的 model 是单个模型
        rng: jax.Array,
        data: mjx.Data,
        qpos_des: jax.Array,
        kp_scale: jax.Array,
        kd_scale: jax.Array,
        rfi_lim_scale: jax.Array,
    ):
        def body(carry, _):
            # scan 内部的 body 函数只处理单个环境
            rng, d = carry
            rng, rng_rfi = jax.random.split(rng, 2)
            pos_err = qpos_des - d.qpos[7:]
            vel_err = -d.qvel[6:]
            τ = (kp_scale * kps) * pos_err + (kd_scale * kds) * vel_err
            τ += rfi_lim_scale * jax.random.uniform(
                rng_rfi, shape=τ.shape, minval=-1.0, maxval=1.0
            )
            τ = jnp.clip(τ, -τ_lim, τ_lim)

            # Step
            d = mjx.step(model, d.replace(ctrl=τ))

            # 记录当前 substep 的力 (N, 2)
            force_step = jnp.concatenate([
                d.sensordata[l_adr: l_adr + l_dim],
                d.sensordata[r_adr: r_adr + r_dim]
            ], axis=-1)

            return (rng, d), force_step

        # scan 的第二个返回值会堆叠每一轮 body 返回的 force_step
        (rng, data), force_history = jax.lax.scan(body, (rng, data), None, length=n_sub)

        # force_history 形状为 (n_sub, 2)
        return rng, data, force_history

    return _step


def _make_reset_fn(qpos0, qvel0):
    qpos0 = jnp.asarray(qpos0)
    @jax.jit
    def _reset(model):
        d = mjx.make_data(model).replace(qpos=qpos0, qvel=qvel0)
        return mjx.forward(model, d)
    return _reset


@dataclass
class State:
    joint_qpos: np.ndarray
    joint_qvel: np.ndarray
    root_quat: np.ndarray
    root_gyro: np.ndarray
    root_height: np.ndarray
    ref_joint_qpos: np.ndarray
    ref_joint_qvel: np.ndarray
    ref_gvec: np.ndarray
    xpos: np.ndarray
    xquat: np.ndarray
    cvel: np.ndarray
    info: dict


@dataclass
class CpuData:
    qpos: np.ndarray
    qvel: np.ndarray
    ctrl: np.ndarray
    xpos: np.ndarray
    xquat: np.ndarray
    cvel: np.ndarray
    sensordata: np.ndarray

    def replace(self, **kwargs):
        values = {
            "qpos": self.qpos,
            "qvel": self.qvel,
            "ctrl": self.ctrl,
            "xpos": self.xpos,
            "xquat": self.xquat,
            "cvel": self.cvel,
            "sensordata": self.sensordata,
        }
        values.update(kwargs)
        return CpuData(**values)

# -------------------------------------------------------------------------------

class ParallelSimG1TrackingMJX:
    """
    N-way MuJoCo-on-JAX simulator.
    Host <------ NumPy  |  JAX device ------> MuJoCo
    Only the public state accessor crosses the host/device boundary.
    """

    def __init__(
        self,
        xml_path: str,
        modified_items: dict,
        traj_path: str,
        num_envs: int,
        num_save_envs: int,
        ctrl_dt: float = 0.02,
        sim_dt: float = 0.002,
        episode_length: int = None,
        headless: bool = False,
        enable_dynamic_dr: bool = False,
        rp_termination_threshold: float = 1,
        random_reset: bool = False,
        reset_noise: float = 0.0,
        dynamic_noise: float = 0.0,
        freq_noise_scale_range: list = [0.0, 0.0],
        low_freq_cutoff_hz: float = 0.0
    ):
        self.num_envs = num_envs
        self.num_save_envs = num_save_envs
        self.ctrl_dt, self.sim_dt = ctrl_dt, sim_dt
        self.n_sub = int(ctrl_dt / sim_dt)
        self.headless = headless
        self.enable_dynamic_dr = enable_dynamic_dr
        self.enable_env_dr = True if len(modified_items) == 0 else False
        self.rp_termination_threshold = rp_termination_threshold
        self.random_reset = random_reset
        self.reset_noise = reset_noise
        self.dynamic_noise = float(dynamic_noise)
        if self.dynamic_noise < 0.0:
            raise ValueError(f"dynamic_noise must be non-negative, got {self.dynamic_noise}")
        self.freq_noise_scale_range = [float(value) for value in freq_noise_scale_range]
        self.low_freq_cutoff_hz = low_freq_cutoff_hz
        self.xml_path = xml_path

        self.traj = load_trajectory(traj_path)
        self.traj = preprocess_trajectory(self.traj, xml_path, None)
        self.traj_qpos_np = np.asarray(self.traj.qpos, dtype=np.float32).copy()
        self.traj_qvel_np = np.asarray(self.traj.qvel, dtype=np.float32).copy()

        self.traj_length = self.traj.qpos.shape[0]
        if self.freq_noise_scale_range[1] > 0:
            self._initialize_noisy_trajectory_buffers()
        else:
            self.traj_qpos_with_noise, self.traj_qvel_with_noise = None, None
            self.traj_qpos_with_noise_np, self.traj_qvel_with_noise_np = None, None
        self.episode_length = episode_length if episode_length is not None else self.traj_length
        if self.episode_length > self.traj_length:
             raise ValueError(f"episode_length ({self.episode_length}) must be less than cropped trajectory length ({self.traj_length}).")

        # load MuJoCo once
        abs_xml_path = Path(xml_path).resolve()
        original_cwd = os.getcwd()
        os.chdir(abs_xml_path.parent)
        self.mj_model = mujoco.MjModel.from_xml_path(abs_xml_path.name)
        os.chdir(original_cwd)
        if "friction" in modified_items.keys():
            foot_floor_name = ["left_foot1_floor", "left_foot2_floor", "left_foot3_floor",
                               "right_foot1_floor", "right_foot2_floor", "right_foot3_floor"]
            for name in foot_floor_name:
                idx = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_PAIR, name)
                self.mj_model.pair_friction[idx, 0] = modified_items["friction"]
                self.mj_model.pair_friction[idx, 1] = modified_items["friction"]
        if "right_knee_weight" in modified_items.keys() or "right_knee_ipos" in modified_items.keys():
            right_knee_body_id = get_body_id(self.mj_model, "right_knee_link")
        if "right_knee_weight" in modified_items.keys():
            weight_scale = modified_items["right_knee_weight"]
            self.mj_model.body_mass[right_knee_body_id] *= weight_scale
        if "right_knee_ipos" in modified_items.keys():
            ipos_delta = modified_items["right_knee_ipos"]
            self.mj_model.body_ipos[right_knee_body_id] += [0, ipos_delta, 0]
        if "left_arm_weight" in modified_items.keys():
            weight_scale = modified_items["left_arm_weight"]
            for i in range(18, 22):
                self.mj_model.body_mass[i] *= weight_scale
        if "left_arm_ipos" in modified_items.keys():
            ipos_delta = modified_items["left_arm_ipos"]
            for i in range(18, 22):
                self.mj_model.body_ipos[i] += [0, ipos_delta, 0]
        if "torso_weight" in modified_items.keys():
            weight_scale = modified_items["torso_weight"]
            self.mj_model.body_mass[16] *= weight_scale
        if "torso_ipos" in modified_items.keys():
            ipos_delta = modified_items["torso_ipos"]
            self.mj_model.body_ipos[16] += [ipos_delta, 0, 0]

        self.mj_model.opt.timestep = sim_dt
        self.use_cpu_mujoco = self.num_envs == 1

        self.joint_num = self.mj_model.nq - 7
        nq, nv = self.mj_model.nq, self.mj_model.nv

        self._kps = jnp.asarray(consts.KPs, dtype=jnp.float32)
        self._kds = jnp.asarray(consts.KDs, dtype=jnp.float32)
        if modified_items.get("KPs"):
            self._kps = jnp.asarray(np.float32(modified_items["KPs"]), dtype=jnp.float32)
        self._torque_limit = jnp.asarray(consts.TORQUE_LIMIT, dtype=jnp.float32)
        self._kps_np = np.asarray(self._kps, dtype=np.float32)
        self._kds_np = np.asarray(self._kds, dtype=np.float32)
        self._torque_limit_np = np.asarray(self._torque_limit, dtype=np.float32)
        self.qpos_init = jnp.array(self.traj.get(0, "qpos"))
        self.qvel_init = jnp.array(self.traj.get(0, "qvel"))
        self.qpos_init_np = np.asarray(self.qpos_init, dtype=np.float32)
        self.qvel_init_np = np.asarray(self.qvel_init, dtype=np.float32)

        if self.use_cpu_mujoco:
            self.mjx_model = None
            self.mjx_model_v = None
            self.mjx_model_in_axes = None
            self._step_fn = None
            self._reset_fn = None
            self._forward_fn = None
            self._dr_params = self._make_cpu_dr_params(modified_items)
            self.mj_data = mujoco.MjData(self.mj_model)
        else:
            self.mjx_model = mjx.put_model(self.mj_model)

            # make vmap models and collect per-env DR params (if any)
            self.mjx_model_v, self.mjx_model_in_axes, dr_params = self._make_vmap_models(modified_items)
            try:
                dr_params_host = jax.device_get(dr_params)
            except Exception:
                dr_params_host = dr_params
            self._dr_params = dr_params_host

            # compile per-robot kernels **once**
            torque_step_1env = _make_torque_step(
                self.mj_model, self._kps, self._kds, self._torque_limit, self.n_sub  # 传入 mj_model 用于获取地址
            )
            reset_1env = _make_reset_fn(self.qpos_init, self.qvel_init)

            self._step_fn = jax.jit(
                jax.vmap(
                    torque_step_1env,
                    in_axes=(self.mjx_model_in_axes, 0, 0, 0, 0, 0, 0)
                )
            )
            self._reset_fn = jax.jit(
                jax.vmap(reset_1env, in_axes=(0,))
            )
            self._forward_fn = jax.jit(
                jax.vmap(mjx.forward, in_axes=(self.mjx_model_in_axes, 0))
            )

            if not headless:
                self.mj_data = mujoco.MjData(self.mj_model)

        # create viewer only if needed (kept on host)
        if not headless:
            self.viewer = mujoco.viewer.launch_passive(self.mj_model, self.mj_data)

        # allocate host buffers (only thing that stays in NumPy)
        self._buf = {
            "qpos": np.empty((num_envs, nq), dtype=np.float32),
            "qvel": np.empty((num_envs, nv), dtype=np.float32),
            "root_quat": np.empty((num_envs, 4), dtype=np.float32),
            "root_gyro": np.empty((num_envs, 3), dtype=np.float32),
            "root_height": np.empty((num_envs, 1), dtype=np.float32),
            "ref_qpos": np.empty((num_envs, nq), dtype=np.float32),
            "ref_qvel": np.empty((num_envs, nv), dtype=np.float32),
            "ref_gvec": np.empty((num_envs, 3), dtype=np.float32),
            "xpos": np.empty_like(np.zeros((num_envs, self.mj_model.nbody, 3), dtype=np.float32)),
            "xquat": np.empty_like(np.zeros((num_envs, self.mj_model.nbody, 4), dtype=np.float32)),
            "cvel": np.empty_like(np.zeros((num_envs, self.mj_model.nbody, 6), dtype=np.float32)),
        }

        # ids
        self._torso_imu_site_id = self.mj_model.site("imu_in_torso").id
        self._pelvis_imu_site_id = self.mj_model.site("imu_in_pelvis").id
        self._floor_geom_id = self.mj_model.geom("floor").id

        # domain randomization ranges
        self.dr_config = DOMAIN_RAND_CONFIG
        self._info = {
            "steps": np.zeros((num_envs,), dtype=np.float32) if self.use_cpu_mujoco else jnp.zeros((num_envs,)),
            "traj_steps": np.zeros((num_envs,), dtype=np.int32) if self.use_cpu_mujoco else jnp.zeros((num_envs,)),
            "rng": jax.random.PRNGKey(123),
            "dr_kp_scale": np.ones((num_envs, self.joint_num), dtype=np.float32)
            if self.use_cpu_mujoco else jnp.ones((num_envs, self.joint_num), dtype=np.float32),
            "dr_kd_scale": np.ones((num_envs, self.joint_num), dtype=np.float32)
            if self.use_cpu_mujoco else jnp.ones((num_envs, self.joint_num), dtype=np.float32),
            "dr_rfi_lim_scale": np.zeros((num_envs, self.joint_num), dtype=np.float32)
            if self.use_cpu_mujoco else jnp.zeros((num_envs, self.joint_num), dtype=np.float32),
            "termination": np.zeros((num_envs,), dtype=bool) if self.use_cpu_mujoco else jnp.zeros((num_envs,)),
            "fall": np.zeros((num_envs,), dtype=bool) if self.use_cpu_mujoco else jnp.zeros((num_envs,)),
            # store per-env domain randomization parameters (host-side)
            "dr_params": self._dr_params,
            "torque": np.zeros((num_envs, self.joint_num), dtype=np.float32)
            if self.use_cpu_mujoco else jnp.zeros((num_envs, self.joint_num), dtype=np.float32),
            "force": np.zeros((num_envs, 2), dtype=np.float32)
            if self.use_cpu_mujoco else jnp.zeros((num_envs, 2), dtype=np.float32),
            "local_privilege": np.zeros((num_envs, 28, 13), dtype=np.float32),
            "global_privilege": np.zeros((num_envs, 28, 13), dtype=np.float32),
            "ref_qpos": np.zeros((num_envs, nq), dtype=np.float32),
            "root_height": np.zeros((num_envs, 1), dtype=np.float32),
            "full_qpos": np.zeros((num_envs, nq), dtype=np.float32),
        }

        self.actor_joint_ids = consts.actor_joint_ids
        self.last_motor_target = jnp.zeros((num_envs, self.joint_num), dtype=np.float32)
        self.last_nn_action = jnp.zeros((num_envs, len(self.actor_joint_ids)), dtype=np.float32)
        self.action_scale = 0.5
        
        if self.freq_noise_scale_range[1] > 0:
            print("Generating initial noisy trajectories...")
            self._update_noisy_trajectories(jnp.arange(self.num_envs))

    def _initialize_noisy_trajectory_buffers(self):
        self.traj_qpos_with_noise = jnp.repeat(
            jnp.asarray(self.traj.qpos)[jnp.newaxis, :, :],
            self.num_envs,
            axis=0,
        )
        self.traj_qvel_with_noise = jnp.repeat(
            jnp.asarray(self.traj.qvel)[jnp.newaxis, :, :],
            self.num_envs,
            axis=0,
        )
        self.traj_qpos_with_noise_np = np.repeat(
            self.traj_qpos_np[None], self.num_envs, axis=0
        )
        self.traj_qvel_with_noise_np = np.repeat(
            self.traj_qvel_np[None], self.num_envs, axis=0
        )

    def apply_freq_noise_scale_range(self, freq_noise_scale_range, mjx_data):
        if len(freq_noise_scale_range) != 2:
            raise ValueError(
                "freq_noise_scale_range must contain exactly two values, "
                f"got {freq_noise_scale_range}"
            )

        min_scale, max_scale = (float(value) for value in freq_noise_scale_range)
        if min_scale < 0.0 or max_scale < min_scale:
            raise ValueError(
                "freq_noise_scale_range must satisfy 0 <= min <= max, "
                f"got {[min_scale, max_scale]}"
            )

        self.freq_noise_scale_range = [min_scale, max_scale]
        if max_scale > 0.0:
            if self.traj_qpos_with_noise is None:
                self._initialize_noisy_trajectory_buffers()
            self._update_noisy_trajectories(jnp.arange(self.num_envs))

        # Keep the first sample of the new collection round aligned with the
        # newly generated reference trajectories.
        self._update_post_buffers(mjx_data)

    def _add_freq_noise(self, key, traj, noise_level, cutoff_hz):
        """
        仅针对传入的 traj (关节部分) 施加频域噪声。
        确保 IFFT 后结果为纯实数，且不改变直流分量（DC Offset）。
        """
        N = traj.shape[0]
        D = traj.shape[1]
        dt = self.ctrl_dt

        # 1. FFT 变换
        traj_fft = jnp.fft.fft(traj, axis=0)

        # 2. 准备噪声
        # 只生成前一半频谱 (0 到 N/2) 的随机噪声
        half_n = N // 2 + 1
        rng_real, rng_imag = jax.random.split(key)
        noise_real = jax.random.normal(rng_real, (half_n, D))
        noise_imag = jax.random.normal(rng_imag, (half_n, D))
        raw_noise_half = noise_real + 1j * noise_imag

        # 3. 创建频率掩码 (仅保留低频)
        # cutoff_idx 确定保留多少个频率分量
        cutoff_idx = int(cutoff_hz * N * dt)

        # 构造掩码：[0, cutoff_idx] 设为 1.0
        # 注意：mask[0] 对应直流分量(DC)，通常设为 0 以防关节整体漂移
        freqs_indices = jnp.arange(half_n)
        mask_half = jnp.where((freqs_indices > 0) & (freqs_indices <= cutoff_idx), 1.0, 0.0)

        # 应用掩码和噪声强度
        scaled_noise_half = raw_noise_half * mask_half[:, None] * noise_level

        # 4. 构造完整的共轭对称频谱 (Conjugate Symmetry)
        # 只有满足共轭对称，IFFT 后的结果才是纯实数
        def fill_noise(noise_half):
            full_noise = jnp.zeros((N, D), dtype=jnp.complex64)
            full_noise = full_noise.at[:half_n].set(noise_half)

            # 镜像填充：noise[N-i] = conj(noise[i])
            # 使用 jnp.flip 和 jnp.conj 批量处理
            rev_noise = jnp.conj(jnp.flip(noise_half[1:(N - half_n + 1 + 1)], axis=0))
            # 简化的镜像逻辑，确保对应关系准确
            indices = jnp.arange(1, N - half_n + 1)
            full_noise = full_noise.at[N - indices].set(jnp.conj(noise_half[indices]))
            return full_noise

        final_noise_full = fill_noise(scaled_noise_half)

        # 5. 叠加噪声并逆变换
        noisy_traj_fft = traj_fft + final_noise_full
        noisy_traj = jnp.fft.ifft(noisy_traj_fft, axis=0)

        # 虽然构造了对称性，由于浮点精度仍需取 .real
        return jnp.real(noisy_traj)

    def _update_noisy_trajectories(self, env_ids):
        """
        Regenerate noisy trajectories for a given set of environment indices.
        Only environments with index < self.num_save_envs will have noise applied.
        """
        if self.freq_noise_scale_range[1] <= 0:
            return

        # Filter env_ids to only include those within num_save_envs
        env_ids_jnp = jnp.asarray(env_ids)
        valid_mask = env_ids_jnp < self.num_save_envs
        valid_env_ids = env_ids_jnp[valid_mask]
        
        if valid_env_ids.shape[0] == 0:
            return

        num_to_update = valid_env_ids.shape[0]
        valid_env_ids_np = np.array(valid_env_ids, dtype=np.int32)
        
        # Split RNG for the number of environments we are updating
        self._info["rng"], rng = jax.random.split(self._info["rng"])
        rngs = jax.random.split(rng, num_to_update)
        
        # Pick noise levels for these environments
        self._info["rng"], noise_rng = jax.random.split(self._info["rng"])
        selected_noise_levels = jax.random.uniform(
            noise_rng,
            shape=(num_to_update,),
            minval=self.freq_noise_scale_range[0],
            maxval=self.freq_noise_scale_range[1],
        )

        qpos_orig = jnp.asarray(self.traj.qpos)
        whole_body_joint_indices = jnp.arange(7, 36)
        whole_body_qpos_orig = qpos_orig[:, whole_body_joint_indices]

        # Generate noisy joint qpos using vmap
        noisy_whole_body_qpos = jax.vmap(self._add_freq_noise, in_axes=(0, None, 0, None))(
            rngs, whole_body_qpos_orig, selected_noise_levels, self.low_freq_cutoff_hz
        )

        # Print noise info for the first environment being updated
        qpos_diff = noisy_whole_body_qpos[0] - whole_body_qpos_orig
        print(f"--- reference qpos noise info (env {valid_env_ids[0]}) ---")
        print(f"Mean absolute noise: {jnp.mean(jnp.abs(qpos_diff))}")
        print(f"Max absolute noise: {jnp.max(jnp.abs(qpos_diff))}")
        print("--------------------------")

        # Update the main trajectory buffer for qpos
        # Use jnp.ix_ to avoid broadcasting errors with advanced indexing
        indices = jnp.ix_(valid_env_ids, jnp.arange(self.traj_length), whole_body_joint_indices)
        self.traj_qpos_with_noise = self.traj_qpos_with_noise.at[indices].set(noisy_whole_body_qpos)
        if self.traj_qpos_with_noise_np is not None:
            self.traj_qpos_with_noise_np[valid_env_ids_np] = np.asarray(self.traj_qpos_with_noise[valid_env_ids_np])

        # Recalculate velocities using torch-based preprocess_trajectory
        # This is done for each updated environment
        new_qvel = self.traj_qvel_with_noise
        
        for env_id in valid_env_ids_np:
            # Convert current noisy qpos to torch
            qpos_torch = torch.from_numpy(np.asarray(self.traj_qpos_with_noise[env_id]).copy())
            qvel_torch_zeros = torch.zeros_like(torch.from_numpy(self.traj_qvel_np))
            
            temp_traj = SingleData(qpos=qpos_torch, qvel=qvel_torch_zeros)
            temp_traj.gyro = torch.zeros((temp_traj.qpos.shape[0], 3))
            
            # Recalculate all velocity components
            temp_traj = preprocess_trajectory(temp_traj, self.xml_path, None)
            
            # Update the main trajectory buffer for qvel
            new_qvel = new_qvel.at[env_id].set(jnp.asarray(temp_traj.qvel.numpy()))
        
        self.traj_qvel_with_noise = new_qvel
        if self.traj_qvel_with_noise_np is not None:
            self.traj_qvel_with_noise_np[valid_env_ids_np] = np.asarray(self.traj_qvel_with_noise[valid_env_ids_np])

    def _make_vmap_models(self, modified_items):
        # domain_randomize 函数需要一个 JAX PRNGKey
        rng = jax.random.PRNGKey(42)
        # 为每个环境生成不同的随机数
        rngs = jax.random.split(rng, self.num_envs)

        vmap_models, in_axes, vmap_params = domain_randomize(self.mjx_model, rngs, modified_items)
        return vmap_models, in_axes, vmap_params

    def _make_cpu_dr_params(self, modified_items):
        nbody = self.mj_model.nbody
        ndof = self.joint_num

        if modified_items:
            params = {
                "pair_friction": np.array([1.0], dtype=np.float32),
                "dof_frictionloss_scale": np.ones((1, ndof), dtype=np.float32),
                "dof_armature_scale": np.ones((1, ndof), dtype=np.float32),
                "torso_ipos_delta": np.zeros((1, 3), dtype=np.float32),
                "body_mass_scale": np.ones((1, nbody), dtype=np.float32),
                "torso_mass_delta": np.zeros((1,), dtype=np.float32),
                "qpos0_jitter": np.zeros((1, ndof), dtype=np.float32),
            }
            if "friction" in modified_items:
                params["pair_friction"][0] = np.float32(modified_items["friction"])
            if "right_knee_weight" in modified_items:
                right_knee_body_id = get_body_id(self.mj_model, "right_knee_link")
                params["body_mass_scale"][0, right_knee_body_id] = np.float32(modified_items["right_knee_weight"])
            if "left_arm_weight" in modified_items:
                params["body_mass_scale"][0, 18:22] = np.float32(modified_items["left_arm_weight"])
            if "torso_weight" in modified_items:
                params["body_mass_scale"][0, 16] = np.float32(modified_items["torso_weight"])
            if "torso_ipos" in modified_items:
                params["torso_ipos_delta"][0] = np.array([modified_items["torso_ipos"], 0.0, 0.0], dtype=np.float32)
            return params

        rng = jax.random.PRNGKey(42)

        rng, key = jax.random.split(rng)
        pair_friction = float(jax.random.uniform(
            key,
            minval=DR_RANGE["pair_friction"][0],
            maxval=DR_RANGE["pair_friction"][1],
        ))
        pair_ids = [3, 4, 5, 8, 9, 10]
        valid_pair_ids = [idx for idx in pair_ids if idx < self.mj_model.npair]
        if valid_pair_ids:
            self.mj_model.pair_friction[valid_pair_ids, 0:2] = pair_friction

        rng, key = jax.random.split(rng)
        frictionloss_scale = np.asarray(jax.random.uniform(
            key,
            shape=(ndof,),
            minval=DR_RANGE["dof_frictionloss_scale"][0],
            maxval=DR_RANGE["dof_frictionloss_scale"][1],
        ), dtype=np.float32)
        self.mj_model.dof_frictionloss[6:] *= frictionloss_scale

        rng, key = jax.random.split(rng)
        armature_scale = np.asarray(jax.random.uniform(
            key,
            shape=(ndof,),
            minval=DR_RANGE["dof_armature_scale"][0],
            maxval=DR_RANGE["dof_armature_scale"][1],
        ), dtype=np.float32)
        self.mj_model.dof_armature[6:] *= armature_scale

        rng, key = jax.random.split(rng)
        torso_ipos_delta = np.asarray(jax.random.uniform(
            key,
            shape=(3,),
            minval=DR_RANGE["torso_ipos_delta"][0],
            maxval=DR_RANGE["torso_ipos_delta"][1],
        ), dtype=np.float32)
        self.mj_model.body_ipos[16] += torso_ipos_delta

        rng, key = jax.random.split(rng)
        body_mass_scale = np.asarray(jax.random.uniform(
            key,
            shape=(nbody,),
            minval=DR_RANGE["body_mass_scale"][0],
            maxval=DR_RANGE["body_mass_scale"][1],
        ), dtype=np.float32)
        self.mj_model.body_mass[:] *= body_mass_scale

        rng, key = jax.random.split(rng)
        torso_mass_delta = float(jax.random.uniform(
            key,
            minval=DR_RANGE["torso_mass_delta"][0],
            maxval=DR_RANGE["torso_mass_delta"][1],
        ))
        self.mj_model.body_mass[16] += torso_mass_delta

        rng, key = jax.random.split(rng)
        qpos0_jitter = np.asarray(jax.random.uniform(
            key,
            shape=(ndof,),
            minval=DR_RANGE["qpos0_jitter"][0],
            maxval=DR_RANGE["qpos0_jitter"][1],
        ), dtype=np.float32)
        self.mj_model.qpos0[7:] += qpos0_jitter

        return {
            "pair_friction": np.array([pair_friction], dtype=np.float32),
            "dof_frictionloss_scale": frictionloss_scale[None],
            "dof_armature_scale": armature_scale[None],
            "torso_ipos_delta": torso_ipos_delta[None],
            "body_mass_scale": body_mass_scale[None],
            "torso_mass_delta": np.array([torso_mass_delta], dtype=np.float32),
            "qpos0_jitter": qpos0_jitter[None],
        }

    def _cpu_data(self):
        return CpuData(
            qpos=self.mj_data.qpos[None].astype(np.float32, copy=True),
            qvel=self.mj_data.qvel[None].astype(np.float32, copy=True),
            ctrl=self.mj_data.ctrl[None].astype(np.float32, copy=True),
            xpos=self.mj_data.xpos[None].astype(np.float32, copy=True),
            xquat=self.mj_data.xquat[None].astype(np.float32, copy=True),
            cvel=self.mj_data.cvel[None].astype(np.float32, copy=True),
            sensordata=self.mj_data.sensordata[None].astype(np.float32, copy=True),
        )

    def _get_traj_np(self, indices, attr_name):
        indices = np.asarray(indices, dtype=np.int32).reshape(-1)
        if attr_name == "qpos":
            return self.traj_qpos_np[indices]
        if attr_name == "qvel":
            return self.traj_qvel_np[indices]
        return np.asarray(getattr(self.traj, attr_name))[indices]

    def _get_ref_np(self, traj_steps):
        traj_steps = np.asarray(traj_steps, dtype=np.int32).reshape(-1)
        if self.freq_noise_scale_range[1] > 0:
            env_indices = np.arange(self.num_envs, dtype=np.int32)
            if self.traj_qpos_with_noise_np is not None and self.traj_qvel_with_noise_np is not None:
                return (
                    self.traj_qpos_with_noise_np[env_indices, traj_steps],
                    self.traj_qvel_with_noise_np[env_indices, traj_steps],
                )
            return (
                np.asarray(self.traj_qpos_with_noise[env_indices, traj_steps]),
                np.asarray(self.traj_qvel_with_noise[env_indices, traj_steps]),
            )
        return self._get_traj_np(traj_steps, "qpos"), self._get_traj_np(traj_steps, "qvel")

    def _read_cpu_foot_force(self):
        left_id = self.mj_model.sensor("left_foot_force").id
        right_id = self.mj_model.sensor("right_foot_force").id
        left_adr = self.mj_model.sensor_adr[left_id]
        right_adr = self.mj_model.sensor_adr[right_id]
        left_dim = self.mj_model.sensor_dim[left_id]
        right_dim = self.mj_model.sensor_dim[right_id]
        return np.concatenate([
            self.mj_data.sensordata[left_adr:left_adr + left_dim],
            self.mj_data.sensordata[right_adr:right_adr + right_dim],
        ]).astype(np.float32, copy=False)

    def _reset_cpu_to_start_steps(self, start_steps):
        start_steps = np.asarray(start_steps, dtype=np.int32).reshape(-1)
        if start_steps.shape[0] != 1:
            raise ValueError(f"CPU MuJoCo mode expects one start step, got shape {tuple(start_steps.shape)}")

        qpos_init = self._get_traj_np(start_steps, "qpos")[0]
        qvel_init = self._get_traj_np(start_steps, "qvel")[0]
        self.mj_data.qpos[:] = qpos_init
        self.mj_data.qvel[:] = qvel_init
        self.mj_data.ctrl[:] = 0.0
        mujoco.mj_forward(self.mj_model, self.mj_data)

        self._info["steps"] = np.ones((self.num_envs,), dtype=np.float32)
        self._info["traj_steps"] = (start_steps + 1).astype(np.int32)
        self._info["termination"] = np.zeros((self.num_envs,), dtype=bool)
        self._info["fall"] = np.zeros((self.num_envs,), dtype=bool)
        self._info["force"] = np.zeros((self.num_envs, 2), dtype=np.float32)
        self._info["torque"] = np.zeros((self.num_envs, self.joint_num), dtype=np.float32)
        self.last_motor_target = np.zeros((self.num_envs, self.joint_num), dtype=np.float32)
        self.last_nn_action = np.zeros((self.num_envs, len(self.actor_joint_ids)), dtype=np.float32)

        self._reset_dynamic_dr()
        cpu_d = self._cpu_data()
        self._update_post_buffers(cpu_d)
        return cpu_d, self._state()

    def _reset_cpu(self, random_start=False, interval_start=False, max_start=None):
        if self.freq_noise_scale_range[1] > 0:
            self._update_noisy_trajectories(jnp.arange(self.num_envs))

        if random_start:
            max_start = self.traj_length - self.episode_length if max_start is None else max_start
            if max_start <= 0:
                start_steps = np.zeros((self.num_envs,), dtype=np.int32)
            else:
                self._info["rng"], rng = jax.random.split(self._info["rng"])
                start_steps = np.asarray(jax.random.randint(
                    rng,
                    (self.num_envs,),
                    minval=0,
                    maxval=max_start,
                    dtype=jnp.int32,
                ), dtype=np.int32)
        elif interval_start:
            max_start = self.traj_length - self.episode_length if max_start is None else max_start
            start_steps = np.linspace(0, max_start, self.num_envs, endpoint=False, dtype=np.int32)
        else:
            start_steps = np.zeros((self.num_envs,), dtype=np.int32)

        return self._reset_cpu_to_start_steps(start_steps)

    def reset_to_traj_steps(self, start_steps):
        start_steps = np.asarray(start_steps, dtype=np.int32).reshape(-1)
        if start_steps.shape[0] != self.num_envs:
            raise ValueError(f"Expected {self.num_envs} start steps, got shape {tuple(start_steps.shape)}")

        if self.use_cpu_mujoco:
            if self.freq_noise_scale_range[1] > 0:
                self._update_noisy_trajectories(jnp.arange(self.num_envs))
            return self._reset_cpu_to_start_steps(start_steps)

        if self.freq_noise_scale_range[1] > 0:
            self._update_noisy_trajectories(jnp.arange(self.num_envs))

        self._info["traj_steps"] = jnp.asarray(start_steps + 1, dtype=jnp.int32)
        qpos_init = jnp.array(self.traj.get(start_steps, "qpos"))
        qvel_init = jnp.array(self.traj.get(start_steps, "qvel"))

        mjx_data = self._reset_fn(self.mjx_model_v)
        mjx_data = mjx_data.replace(qpos=qpos_init, qvel=qvel_init)

        self._info["steps"] = jnp.ones((self.num_envs,))
        self._info["termination"] = jnp.zeros((self.num_envs,))
        self._info["fall"] = jnp.zeros((self.num_envs,))
        self._info["force"] = jnp.zeros((self.num_envs, 2), dtype=np.float32)
        self._info["torque"] = jnp.zeros((self.num_envs, self.joint_num), dtype=np.float32)
        self.last_motor_target = jnp.zeros((self.num_envs, self.joint_num), dtype=np.float32)
        self.last_nn_action = jnp.zeros((self.num_envs, len(self.actor_joint_ids)), dtype=np.float32)

        self._reset_dynamic_dr()
        self._update_post_buffers(mjx_data)
        mjx_data = self._forward_fn(self.mjx_model_v, mjx_data)
        return mjx_data, self._state()

    # ----------  public API  ------------------------------------------------------
    def reset(self, random_start=False, interval_start=False, max_start=None):
        if self.use_cpu_mujoco:
            return self._reset_cpu(random_start=random_start, interval_start=interval_start, max_start=max_start)

        if self.freq_noise_scale_range[1] > 0:
            self._update_noisy_trajectories(jnp.arange(self.num_envs))
        if random_start:
            self._info["rng"], rng = jax.random.split(self._info["rng"])
            random_steps = jax.random.randint(rng, (self.num_envs,), minval=0,
                                              maxval=self.traj_length - self.episode_length, dtype=jnp.int32)
            self._info["traj_steps"] = random_steps + 1

            # Get qpos and qvel from trajectory
            qpos_init = jnp.array(self.traj.get(random_steps, "qpos"))
            qvel_init = jnp.array(self.traj.get(random_steps, "qvel"))

            # We need to call _reset_fn to get a fresh data structure, but then override it
            # Or just use _reset_fn with dummy and then replace.
            # _reset_fn uses self.qpos_init which is static.
            # We can't easily change _reset_fn to take dynamic qpos without recompiling or passing it as arg.
            # But _reset_fn is compiled once.

            # Use standard reset then replace
            mjx_d = self._reset_fn(self.mjx_model_v)
            mjx_d = mjx_d.replace(qpos=qpos_init, qvel=qvel_init)

            # Also reset other info fields
            self._info["steps"] = jnp.ones((self.num_envs,))
            # traj_steps is already set
        elif interval_start:
            # Spread start steps evenly across the valid range
            max_start = self.traj_length - self.episode_length if max_start is None else max_start
            interval_steps = jnp.linspace(0, max_start, self.num_envs, endpoint=False, dtype=jnp.int32)
            self._info["traj_steps"] = interval_steps + 1

            qpos_init = jnp.array(self.traj.get(interval_steps, "qpos"))
            qvel_init = jnp.array(self.traj.get(interval_steps, "qvel"))

            mjx_d = self._reset_fn(self.mjx_model_v)
            mjx_d = mjx_d.replace(qpos=qpos_init, qvel=qvel_init)

            self._info["steps"] = jnp.ones((self.num_envs,))
        else:
            mjx_d = self._reset_fn(self.mjx_model_v)
            self._info["steps"] = jnp.ones((self.num_envs,))
            self._info["traj_steps"] = jnp.ones((self.num_envs,))

        self._update_post_buffers(mjx_d)
        mjx_d = self._forward_fn(self.mjx_model_v, mjx_d)
        self.last_motor_target = jnp.zeros((self.num_envs, self.joint_num), dtype=np.float32)
        self.last_nn_action = jnp.zeros((self.num_envs, len(self.actor_joint_ids)), dtype=np.float32)
        self._reset_dynamic_dr()
        # state
        #   gyro: original
        #   quat: original
        #   qpos: original
        #   qvel: original
        return mjx_d, self._state()

    def step(self, mjx_d, motor_targets: np.ndarray):
        if self.use_cpu_mujoco:
            return self._step_cpu(motor_targets)

        self.last_motor_target = motor_targets
        self.last_nn_action = (motor_targets[:, self.actor_joint_ids] - self._buf["ref_qpos"][:, 7:][:, self.actor_joint_ids]) / self.action_scale

        rng_main, rng_batch = jax.random.split(self._info["rng"])
        self._info["rng"] = rng_main
        rngs = jax.random.split(rng_batch, self.num_envs)

        # 接收返回的 sub_forces
        rng_out, mjx_d, sub_forces = self._step_fn(
            self.mjx_model_v,
            rngs,
            mjx_d,
            jnp.asarray(motor_targets),
            self._info["dr_kp_scale"],
            self._info["dr_kd_scale"],
            self._info["dr_rfi_lim_scale"],
        )
        if self.dynamic_noise > 0.0:
            self._info["rng"], dynamic_noise_key = jax.random.split(self._info["rng"])
            qpos_noise = jax.random.normal(
                dynamic_noise_key,
                shape=mjx_d.qpos[:, 7:].shape,
                dtype=mjx_d.qpos.dtype,
            ) * self.dynamic_noise
            qpos = mjx_d.qpos.at[:, 7:].add(qpos_noise)
            mjx_d = mjx_d.replace(qpos=qpos)

        # sub_forces 原始 vmap 后形状可能是 (num_envs, 10, 2)
        # 如果 scan 在内部是 axis 0，则 sub_forces 形状为 (num_envs, 10, 2)
        self._info["force"] = jnp.mean(sub_forces, axis=1)

        mjx_d = self._post_step(mjx_d)
        self._update_post_buffers(mjx_d)
        # state
        #   gyro: original
        #   quat: original
        #   qpos: original
        #   qvel: original
        return mjx_d, self._state()

    def view(self, mjx_d, view_id):
        if self.use_cpu_mujoco:
            if not self.headless:
                mujoco.mj_forward(self.mj_model, self.mj_data)
                self.viewer.sync()
            else:
                raise RuntimeError("Viewer is not available in headless mode.")
            return

        if not self.headless:  # cheap host sync for a single env
            mujoco.mjx.get_data_into(
                self.mj_data,
                self.mj_model,
                jax.tree_map(lambda x: x[view_id], mjx_d),
            )
            mujoco.mj_forward(self.mj_model, self.mj_data)
            self.viewer.sync()
        else:
            raise RuntimeError("Viewer is not available in headless mode.")

    # ----------  internals --------------------------------------------------------
    def _step_cpu(self, motor_targets: np.ndarray):
        motor_targets = np.asarray(motor_targets, dtype=np.float32).reshape(self.num_envs, self.joint_num)
        self.last_motor_target = motor_targets.copy()
        self.last_nn_action = (
            motor_targets[:, self.actor_joint_ids]
            - self._buf["ref_qpos"][:, 7:][:, self.actor_joint_ids]
        ) / self.action_scale

        if self.enable_dynamic_dr:
            self._info["rng"], rng_batch = jax.random.split(self._info["rng"])
            rngs = np.asarray(jax.random.split(rng_batch, self.n_sub))
        else:
            rngs = None

        kp_scale = np.asarray(self._info["dr_kp_scale"], dtype=np.float32)[0]
        kd_scale = np.asarray(self._info["dr_kd_scale"], dtype=np.float32)[0]
        rfi_lim_scale = np.asarray(self._info["dr_rfi_lim_scale"], dtype=np.float32)[0]
        force_history = []

        for i in range(self.n_sub):
            pos_err = motor_targets[0] - self.mj_data.qpos[7:]
            vel_err = -self.mj_data.qvel[6:]
            torque = (kp_scale * self._kps_np) * pos_err + (kd_scale * self._kds_np) * vel_err
            if self.enable_dynamic_dr:
                rfi_noise = np.asarray(jax.random.uniform(
                    rngs[i],
                    shape=(self.joint_num,),
                    minval=-1.0,
                    maxval=1.0,
                ), dtype=np.float32)
                torque = torque + rfi_lim_scale * rfi_noise
            torque = np.clip(torque, -self._torque_limit_np, self._torque_limit_np)
            self.mj_data.ctrl[:] = torque
            mujoco.mj_step(self.mj_model, self.mj_data)
            force_history.append(self._read_cpu_foot_force())

        if force_history:
            self._info["force"] = np.mean(np.stack(force_history, axis=0), axis=0, keepdims=True)
        else:
            self._info["force"] = np.zeros((self.num_envs, 2), dtype=np.float32)

        if self.dynamic_noise > 0.0:
            self._info["rng"], dynamic_noise_key = jax.random.split(self._info["rng"])
            qpos_noise = np.asarray(jax.random.normal(
                dynamic_noise_key,
                shape=(self.joint_num,),
            ), dtype=np.float32) * self.dynamic_noise
            self.mj_data.qpos[7:] += qpos_noise
            mujoco.mj_forward(self.mj_model, self.mj_data)

        cpu_d = self._post_step_cpu()
        self._update_post_buffers(cpu_d)
        return cpu_d, self._state()

    def _post_step_cpu(self):
        timeout = (np.asarray(self._info["steps"]) >= self.episode_length - 1) | \
                  (np.asarray(self._info["traj_steps"]) >= self.traj_length - 1)
        fall = np.asarray(self.get_termination(self._cpu_data()), dtype=bool)
        done = fall | timeout
        done_ids = np.where(done)[0]

        if self.freq_noise_scale_range[1] > 0 and len(done_ids) > 0:
            self._update_noisy_trajectories(done_ids)

        if len(done_ids) > 0:
            if self.random_reset:
                max_start = self.traj_length - self.episode_length
                if max_start <= 0:
                    reset_index = np.zeros((len(done_ids),), dtype=np.int32)
                else:
                    self._info["rng"], rng = jax.random.split(self._info["rng"])
                    reset_index = np.asarray(jax.random.randint(
                        rng,
                        (len(done_ids),),
                        minval=0,
                        maxval=max_start,
                        dtype=jnp.int32,
                    ), dtype=np.int32)
                self._info["traj_steps"][done_ids] = reset_index
                qpos = self._get_traj_np(reset_index, "qpos")[0].copy()
                qvel = self.qvel_init_np.copy()
            else:
                qpos = self.qpos_init_np.copy()
                qvel = self.qvel_init_np.copy()
                self._info["traj_steps"][done_ids] = 0

            if self.reset_noise > 0.0:
                self._info["rng"], rng = jax.random.split(self._info["rng"])
                qpos[7:] += np.asarray(jax.random.uniform(
                    rng,
                    (self.joint_num,),
                    minval=-self.reset_noise,
                    maxval=self.reset_noise,
                ), dtype=np.float32)

            self.mj_data.qpos[:] = qpos
            self.mj_data.qvel[:] = qvel
            self.mj_data.ctrl[:] = 0.0
            mujoco.mj_forward(self.mj_model, self.mj_data)

        self._post_episode_cpu(done_ids)

        self._info["steps"] = np.asarray(self._info["steps"], dtype=np.float32) + 1
        self._info["traj_steps"] = np.asarray(self._info["traj_steps"], dtype=np.int32) + 1
        self._info["steps"] = np.where(done, 1, self._info["steps"])
        self._info["termination"] = done
        self._info["fall"] = fall
        self._info["force"] = np.where(
            np.asarray(done)[:, None],
            np.zeros_like(np.asarray(self._info["force"], dtype=np.float32)),
            np.asarray(self._info["force"], dtype=np.float32),
        )
        mujoco.mj_forward(self.mj_model, self.mj_data)
        return self._cpu_data()

    def _reset_dynamic_dr(self):
        """Apply randomized gains and force limits from the first episode."""
        if self.enable_dynamic_dr:
            if self.use_cpu_mujoco:
                self._post_episode_cpu(np.arange(self.num_envs))
            else:
                self._post_episode(jnp.arange(self.num_envs))

    def _post_episode_cpu(self, done_ids):
        if len(done_ids) == 0:
            return

        if self.enable_dynamic_dr:
            self._info["rng"], rng = jax.random.split(self._info["rng"])
            rng, key_kp, key_kd, key_rfi = jax.random.split(rng, 4)
            kp_scale = np.asarray(jax.random.uniform(
                key_kp,
                shape=(self.num_envs, self.joint_num),
                minval=self.dr_config.kp_range[0],
                maxval=self.dr_config.kp_range[1],
            ), dtype=np.float32)
            kd_scale = np.asarray(jax.random.uniform(
                key_kd,
                shape=(self.num_envs, self.joint_num),
                minval=self.dr_config.kd_range[0],
                maxval=self.dr_config.kd_range[1],
            ), dtype=np.float32)
            rfi_lim_noise_scale = np.asarray(jax.random.uniform(
                key_rfi,
                shape=(self.num_envs, self.joint_num),
                minval=self.dr_config.rfi_lim_range[0],
                maxval=self.dr_config.rfi_lim_range[1],
            ), dtype=np.float32)
            rfi_lim_scale = self.dr_config.rfi_lim * rfi_lim_noise_scale * self._torque_limit_np[None]
        else:
            kp_scale = np.ones((self.num_envs, self.joint_num), dtype=np.float32)
            kd_scale = np.ones((self.num_envs, self.joint_num), dtype=np.float32)
            rfi_lim_scale = np.zeros((self.num_envs, self.joint_num), dtype=np.float32)

        dr_kp = np.asarray(self._info["dr_kp_scale"], dtype=np.float32)
        dr_kd = np.asarray(self._info["dr_kd_scale"], dtype=np.float32)
        dr_rfi = np.asarray(self._info["dr_rfi_lim_scale"], dtype=np.float32)
        dr_kp[done_ids] = kp_scale[done_ids]
        dr_kd[done_ids] = kd_scale[done_ids]
        dr_rfi[done_ids] = rfi_lim_scale[done_ids]
        self._info["dr_kp_scale"] = dr_kp
        self._info["dr_kd_scale"] = dr_kd
        self._info["dr_rfi_lim_scale"] = dr_rfi

    def _update_post_buffers(self, mjx_d):
        """Single device→host hop per ctrl step."""
        if self.use_cpu_mujoco:
            np_d = mjx_d
            self._buf["qpos"][:] = np_d.qpos
            self._buf["qvel"][:] = np_d.qvel
            self._buf["root_quat"][:] = np_d.qpos[:, 3:7]
            self._buf["root_gyro"][:] = np_d.qvel[:, 3:6]
            self._buf["root_height"][:] = np_d.xpos[:, 1, 2:3]

            self._buf["xpos"][:] = np_d.xpos
            self._buf["xquat"][:] = np_d.xquat
            self._buf["cvel"][:] = np_d.cvel
            ref_qpos, ref_qvel = self._get_ref_np(np.asarray(self._info["traj_steps"], dtype=np.int32))
            self._buf["ref_qpos"][:] = ref_qpos
            self._buf["ref_qvel"][:] = ref_qvel

            ref_quat = self._buf["ref_qpos"][:, 3:7]
            gravity = np.array([0, 0, -1.0], dtype=np.float32)
            self._buf["ref_gvec"][:] = quat_rotate_vector_np(quat_inverse_np(ref_quat), gravity)

            xpos = self._buf["xpos"]
            xquat = self._buf["xquat"]
            cvel = self._buf["cvel"]
            local_xpos, local_xquat, local_cvel = global_to_local_batch(
                xpos, xquat, cvel, xpos[:, 1, :], xquat[:, 1, :], cvel[:, 1, :]
            )
            self._info["local_privilege"] = np.concatenate([
                local_xpos[:, 1:, :],
                local_xquat[:, 1:, :],
                local_cvel[:, 1:, :]
            ], axis=-1)
            self._info["global_privilege"] = np.concatenate([
                xpos[:, 1:, :],
                xquat[:, 1:, :],
                cvel[:, 1:, :]
            ], axis=-1)
            self._info["ref_qpos"] = self._buf["ref_qpos"]
            self._info["root_height"] = self._buf["root_height"]
            self._info["full_qpos"] = self._buf["qpos"]
            self._info["torque"] = np_d.ctrl
            return

        np_d = jax.device_get(mjx_d)  # async, cheap
        self._buf["qpos"][:] = np_d.qpos
        self._buf["qvel"][:] = np_d.qvel
        self._buf["root_quat"][:] = np_d.qpos[:, 3:7]
        self._buf["root_gyro"][:] = np_d.qvel[:, 3:6]
        self._buf["root_height"][:] = np_d.xpos[:, 1, 2:3]

        self._buf["xpos"][:] = np_d.xpos
        self._buf["xquat"][:] = np_d.xquat
        self._buf["cvel"][:] = np_d.cvel
        if self.freq_noise_scale_range[1] > 0:
            traj_indices = self._info['traj_steps'].astype(jnp.int32)
            env_indices = jnp.arange(self.num_envs)
            
            # Get pre-generated noisy qpos/qvel and assign directly
            self._buf["ref_qpos"][:] = self.traj_qpos_with_noise[env_indices, traj_indices]
            self._buf["ref_qvel"][:] = self.traj_qvel_with_noise[env_indices, traj_indices]
        else:
            self._buf["ref_qpos"][:] = self.traj.get(self._info['traj_steps'].astype(jnp.int32), "qpos")
            self._buf["ref_qvel"][:] = self.traj.get(self._info['traj_steps'].astype(jnp.int32), "qvel")

        # calculate ref_gvec
        ref_quat = self._buf["ref_qpos"][:, 3:7]
        gravity = np.array([0, 0, -1.0], dtype=np.float32)
        self._buf["ref_gvec"][:] = quat_rotate_vector_np(quat_inverse_np(ref_quat), gravity)

        xpos = self._buf["xpos"]
        xquat = self._buf["xquat"]
        cvel = self._buf["cvel"]
        local_xpos, local_xquat, local_cvel = global_to_local_batch(
            xpos, xquat, cvel, xpos[:, 1, :], xquat[:, 1, :], cvel[:, 1, :]
        )
        self._info["local_privilege"] = np.concatenate([
            local_xpos[:, 1:, :],
            local_xquat[:, 1:, :],
            local_cvel[:, 1:, :]
        ], axis=-1)
        self._info["global_privilege"] = np.concatenate([
            xpos[:, 1:, :],
            xquat[:, 1:, :],
            cvel[:, 1:, :]
        ], axis=-1)
        self._info["ref_qpos"] = self._buf["ref_qpos"]
        self._info["root_height"] = self._buf["root_height"]
        self._info["full_qpos"] = self._buf["qpos"]
        self._info["torque"] = mjx_d.ctrl

    def _state(self) -> State:
        b = self._buf
        return State(
            joint_qpos=b["qpos"][:, 7:],
            joint_qvel=b["qvel"][:, 6:],
            root_quat=b["root_quat"],
            root_gyro=b["root_gyro"],
            root_height=b["root_height"],
            ref_joint_qpos=b["ref_qpos"][:, 7:],
            ref_joint_qvel=b["ref_qvel"][:, 6:],
            ref_gvec=b["ref_gvec"],
            xpos=b["xpos"],
            xquat=b["xquat"],
            cvel=b["cvel"],
            info={
                "steps": self._info["steps"],
                "traj_steps": self._info["traj_steps"],
                "rng": self._info["rng"],
                "dr_kp_scale": self._info["dr_kp_scale"],
                "dr_kd_scale": self._info["dr_kd_scale"],
                "dr_rfi_lim_scale": self._info["dr_rfi_lim_scale"],
                "termination": self._info["termination"],
                "fall": self._info["fall"],
                "torque": self._info["torque"],
                "force": self._info["force"],
            },
        )

    def _post_step(self, mjx_d: mjx.Data):
        timeout = (self._info["steps"] >= self.episode_length - 1) | \
                  (self._info["traj_steps"] >= self.traj_length - 1)
        fall = self.get_termination(mjx_d)
        done_ids = jnp.where(fall | timeout)[0]
        if self.freq_noise_scale_range[1] > 0 and len(done_ids) > 0:
            self._update_noisy_trajectories(done_ids)
        if self.random_reset and len(done_ids) > 0:
            self._info["rng"], rng = jax.random.split(self._info["rng"])
            self._info["traj_steps"] = self._info["traj_steps"].at[done_ids].set(
                jax.random.randint(rng, (len(done_ids),), minval=0, maxval=self.traj_length - self.episode_length,
                                   dtype=jnp.int32))
            reset_index = self._info["traj_steps"][done_ids].astype(jnp.int32)
            qpos = mjx_d.qpos
            self._info["rng"], rng = jax.random.split(self._info["rng"])
            qpos = qpos.at[done_ids].set(jnp.array(self.traj.get(reset_index, "qpos")))
            qpos = qpos.at[done_ids, 7:].set(qpos[done_ids, 7:] +
                                             jax.random.uniform(rng, (len(done_ids), self.mjx_model.nq - 7),
                                                                minval=-self.reset_noise, maxval=self.reset_noise))
            qvel = mjx_d.qvel.at[done_ids].set(self.qvel_init)
            ctrl = mjx_d.ctrl.at[done_ids].set(0.0)
            mjx_d = mjx_d.replace(qpos=qpos, qvel=qvel, ctrl=ctrl)
        if not self.random_reset:
            self._info["rng"], rng = jax.random.split(self._info["rng"])
            qpos = mjx_d.qpos.at[done_ids].set(self.qpos_init)
            qpos = qpos.at[done_ids, 7:].set(qpos[done_ids, 7:] +
                                             jax.random.uniform(rng, (len(done_ids), self.mjx_model.nq - 7),
                                                                minval=-self.reset_noise, maxval=self.reset_noise))
            qvel = mjx_d.qvel.at[done_ids].set(self.qvel_init)
            self._info["traj_steps"] = self._info["traj_steps"].at[done_ids].set(0)
            ctrl = mjx_d.ctrl.at[done_ids].set(0.0)
            mjx_d = mjx_d.replace(qpos=qpos, qvel=qvel, ctrl=ctrl)

        self._post_episode(done_ids)

        # update
        self._info["steps"] += 1
        self._info["traj_steps"] += 1
        # after reset, traj should step once
        self._info["steps"] = jnp.where(timeout | fall, 1, self._info["steps"])
        self._info["termination"] = timeout | fall
        self._info["fall"] = fall
        self._info["force"] = jnp.where((timeout | fall)[:, None], 0.0, self._info["force"])
        mjx_d = self._forward_fn(self.mjx_model_v, mjx_d)
        return mjx_d

    def _post_episode(self, done_ids):
        self._info["rng"], rng = jax.random.split(self._info["rng"])
        # randomize torque
        rng, key_kp, key_kd, key_rfi, key_delay = jax.random.split(rng, 5)
        kp_scale = jax.random.uniform(
            key_kp,
            shape=(self.num_envs, self.joint_num),
            minval=self.dr_config.kp_range[0],
            maxval=self.dr_config.kp_range[1],
        )
        kp_scale = jnp.where(self.enable_dynamic_dr, kp_scale, jnp.ones_like(kp_scale))

        kd_scale = jax.random.uniform(
            key_kd,
            shape=(self.num_envs, self.joint_num),
            minval=self.dr_config.kd_range[0],
            maxval=self.dr_config.kd_range[1],
        )
        kd_scale = jnp.where(self.enable_dynamic_dr, kd_scale, jnp.ones_like(kd_scale))

        rfi_lim_noise_scale = jax.random.uniform(
            key_rfi,
            shape=(self.num_envs, self.joint_num),
            minval=self.dr_config.rfi_lim_range[0],
            maxval=self.dr_config.rfi_lim_range[1],
        )
        rfi_lim_scale = (
            self.dr_config.rfi_lim * rfi_lim_noise_scale * self._torque_limit
        )
        rfi_lim_scale = jnp.where(
            self.enable_dynamic_dr, rfi_lim_scale, jnp.zeros_like(rfi_lim_scale)
        )

        self._info["dr_kp_scale"] = (
            self._info["dr_kp_scale"].at[done_ids].set(kp_scale[done_ids])
        )
        self._info["dr_kd_scale"] = (
            self._info["dr_kd_scale"].at[done_ids].set(kd_scale[done_ids])
        )
        self._info["dr_rfi_lim_scale"] = (
            self._info["dr_rfi_lim_scale"].at[done_ids].set(rfi_lim_scale[done_ids])
        )

    def get_termination(self, mjx_d: mjx.Data):
        """Check if the robot is upright and for NaN values."""
        if self.use_cpu_mujoco:
            np_d = mjx_d
        else:
            np_d = jax.device_get(mjx_d)

        qpos_nan = np.isnan(np_d.qpos).any(axis=-1)
        qvel_nan = np.isnan(np_d.qvel).any(axis=-1)
        done_nan = qpos_nan | qvel_nan

        safe_qpos_quat = np.where(
            np.expand_dims(~done_nan, axis=-1),  # 扩展维度以匹配四元数的 shape
            np_d.qpos[:, 3:7],
            np.array([1.0, 0.0, 0.0, 0.0])  # 默认安全四元数
        )
        current_rp = quat_to_roll_pitch(safe_qpos_quat)
        if self.use_cpu_mujoco:
            ref_qpos = self._get_traj_np(np.asarray(self._info["traj_steps"], dtype=np.int32), "qpos")
        else:
            ref_qpos = self.traj.get(self._info['traj_steps'].astype(jnp.int32), "qpos")
        ref_rp = quat_to_roll_pitch(ref_qpos[:, 3:7])
        done_orientation = np.any(np.abs(ref_rp - current_rp) > self.rp_termination_threshold, axis=-1)

        # 5. 组合所有终止条件
        done_fall = done_nan | done_orientation

        return done_fall

    def get_foot_force_sensor_data(self, mjx_d: mjx.Data) -> jnp.ndarray:
        left_foot_sensor_force = self.get_sensor_data(self.mj_model, mjx_d, "left_foot_force")
        right_foot_sensor_force = self.get_sensor_data(self.mj_model, mjx_d, "right_foot_force")

        contact_magnitudes = jnp.concatenate([left_foot_sensor_force, right_foot_sensor_force], axis=-1)
        return contact_magnitudes

    def open_loop_play(self, mjx_d: mjx.Data, action_sequence: np.ndarray, actor_joint_ids: list, action_scale: float):
        """
        Executes an open-loop action sequence and calculates errors.

        Args:
            mjx_d: Initial MuJoCo data.
            action_sequence: Numpy array of shape (horizon, num_envs, action_dim).
            actor_joint_ids: List of joint indices controlled by the actor.
            action_scale: Scaling factor for actions.

        Returns:
            mjx_d: Final MuJoCo data.
            metrics: Dictionary containing accumulated errors (qpos, rp).
        """
        horizon = action_sequence.shape[0]
        total_loss_q = 0.0
        total_loss_rp = 0.0

        # We need to access trajectory for reference
        # Assuming sim._info["traj_steps"] is correct for the start of the sequence

        # To avoid modifying the internal state permanently if this is just a check,
        # the caller should handle saving/restoring sim._info if necessary.
        # This function simply steps forward.

        curr_mjx = mjx_d

        for i in range(horizon):
            raw_act = action_sequence[i]

            # Construct full motor targets
            ref_q = np.array(self._info["ref_qpos"])[:, 7:]
            full_act = np.array(consts.DEFAULT_QPOS[7:]).reshape(1, -1).repeat(self.num_envs, axis=0)
            full_act[:, actor_joint_ids] = raw_act * action_scale + ref_q[:, actor_joint_ids]
            motor_targets = full_act

            # Step simulation
            curr_mjx, raw_state_step = self.step(curr_mjx, motor_targets)
            if not self.headless:
                self.view(curr_mjx, view_id=0)
            # Calculate Errors
            # Current traj_steps has been incremented by step()
            # User specified to use traj_steps - 1 for error calculation
            current_indices = np.array(self._info["traj_steps"]).astype(int) - 1

            # Fetch Reference from Trajectory using corrected indices
            target_q_full = self.traj.get(current_indices, "qpos")

            # Qpos Error
            curr_q = np.array(raw_state_step.joint_qpos)
            target_q = target_q_full[:, 7:]
            loss_q = np.mean(np.abs(curr_q - target_q))
            total_loss_q += loss_q

            # RP Error
            curr_rp = quat_to_roll_pitch(np.array(raw_state_step.root_quat))

            target_quat = target_q_full[:, 3:7]
            target_rp = quat_to_roll_pitch(target_quat)

            loss_rp = np.mean(np.abs(curr_rp - target_rp))
            total_loss_rp += loss_rp

        metrics = {
            "loss_qpos": total_loss_q / horizon,
            "loss_rp": total_loss_rp / horizon
        }

        return curr_mjx, metrics

    @staticmethod
    def get_sensor_data(
        model: mujoco.MjModel, data: mjx.Data, sensor_name: str
    ) -> jax.Array:
        """Gets sensor data given sensor name."""
        sensor_id = model.sensor(sensor_name).id
        sensor_adr = model.sensor_adr[sensor_id]
        sensor_dim = model.sensor_dim[sensor_id]
        return data.sensordata[:, sensor_adr : sensor_adr + sensor_dim]
