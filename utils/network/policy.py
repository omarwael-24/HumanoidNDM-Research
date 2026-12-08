import numpy as np
import onnxruntime as rt
import torch

from utils import g1_tracking_constants as consts
from utils.math import quat_to_roll_pitch, roll_pitch_to_gvec
from utils.noise import state2noise


class MLP(torch.nn.Module):
    def __init__(
        self,
        layer_sizes: list[int],  # first entry = input dim
        activation: str = "swish",
        activate_final: bool = False,
        bias: bool = True,
        layer_norm: bool = False,
    ):
        super().__init__()

        act = torch.nn.SiLU() if activation == "swish" else torch.nn.ReLU()
        layers = []
        for idx in range(len(layer_sizes) - 1):
            in_dim, out_dim = layer_sizes[idx], layer_sizes[idx + 1]
            layers.append(torch.nn.Linear(in_dim, out_dim, bias=bias))
            if layer_norm:
                layers.append(torch.nn.LayerNorm(out_dim))
            if idx < len(layer_sizes) - 2 or activate_final:
                layers.append(act)
        self.net = torch.nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.net(x)
        loc, _ = torch.chunk(x, 2, dim=-1)
        return torch.tanh(loc)


def build_torch_policy_network(
    obs_dim: int,
    action_size: int,
    hidden_layer_sizes: list[int],
    activation: str = "swish",
    layer_norm: bool = False,
) -> torch.nn.Module:
    # [in] + hidden + [out]
    layer_sizes = [obs_dim] + list(hidden_layer_sizes) + [action_size * 2]
    return MLP(layer_sizes, activation=activation, layer_norm=layer_norm)


class PolicyTracking:
    def __init__(self, onnx_path=None, num_envs=1):
        self.num_envs = num_envs
        self.action_scale = consts.action_scale
        self.joint_vel_scale = consts.joint_vel_scale

        self._output_names = ["continuous_actions"]
        if onnx_path:
            self._infer_fn = rt.InferenceSession(
                onnx_path, providers=["CPUExecutionProvider"]
            )

        self._obs_joint_ids = consts.obs_joint_ids
        self.actor_joint_ids = consts.actor_joint_ids

        self._num_obs_joints = 29
        self._num_action_joints = len(self.actor_joint_ids)

        self._default_qpos = np.full((num_envs, len(consts.DEFAULT_QPOS)), consts.DEFAULT_QPOS)

    def infer(self, state, last_action, steps=None, num_noisy_envs=None, obs_noise=0.0):
        nn_obs, state_to_record, clean_state = self.get_nn_obs(
            state,
            last_action,
            steps,
            num_noisy_envs,
            obs_noise,
        )
        nn_action = self._infer_fn.run(self._output_names, {"obs": nn_obs})[0]

        motor_targets = self._default_qpos[:, 7:].copy()
        motor_targets[:, self.actor_joint_ids] = (
            state.ref_joint_qpos[:, self.actor_joint_ids] + nn_action * self.action_scale
        )

        return state_to_record, clean_state, motor_targets, nn_action

    def get_nn_obs(self, state, last_action, steps, num_noisy_envs, obs_noise):
        clean_data = {
            "gyro": np.array(state.root_gyro),
            "rp": quat_to_roll_pitch(np.array(state.root_quat)),
            "qpos": state.joint_qpos,
            "qvel": state.joint_qvel,
        }
        obs_data = state2noise(clean_data, obs_noise, num_noisy_envs)

        clean_state = np.concat(
            [
                clean_data["gyro"],
                clean_data["rp"],
                clean_data["qpos"] - self._default_qpos[:, 7:],
                clean_data["qvel"],
            ],
            axis=1,
        ).astype(np.float32)
        obs = np.concat(
            [
                obs_data["gyro"],
                roll_pitch_to_gvec(obs_data["rp"]),
                obs_data["qpos"] - self._default_qpos[:, 7:],
                obs_data["qvel"] * self.joint_vel_scale,
                last_action,
                state.ref_gvec,
                state.ref_joint_qpos - obs_data["qpos"],
                (state.ref_joint_qvel - obs_data["qvel"]) * self.joint_vel_scale,
            ],
            axis=1,
        ).astype(np.float32)

        return obs, clean_state.copy(), clean_state
