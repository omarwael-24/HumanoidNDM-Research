import math

import torch
import torch.nn as nn

from utils import g1_tracking_constants as consts
from utils.g1_tracking_constants import LINK_JOINT_NAMES_29


JOINT_NUM = 29
original_state_info = {
    "gyro": (0, 3),
    "rp": (3, 5),
    "qpos": (5, 5 + JOINT_NUM),
    "qvel": (5 + JOINT_NUM, 5 + 2 * JOINT_NUM),
    "root_height": (5 + 2 * JOINT_NUM, 6 + 2 * JOINT_NUM),
}
state_dim = max(index for bounds in original_state_info.values() for index in bounds)
ROOT_HEIGHT_SLICE = slice(*original_state_info["root_height"])

obs_scale_info = {
    "gyro": 0.1,
    "rp": 1,
    "qpos": 1.0,
    "qvel": 0.5,
    "root_height": 1.0,
}


def decompose_state(state, segment_info, keys_to_extract=None):
    keys_to_extract = segment_info.keys() if keys_to_extract is None else keys_to_extract
    extracted = {}
    tensors = []

    for key in keys_to_extract:
        if key not in segment_info:
            continue
        start_idx, end_idx = segment_info[key]
        extracted[key] = state[..., start_idx:end_idx]
        tensors.append(extracted[key])

    if not tensors:
        return extracted, state.new_empty(*state.shape[:-1], 0)
    return extracted, torch.cat(tensors, dim=-1)


def extract_state(state, key_to_extract):
    start_idx, end_idx = original_state_info[key_to_extract]
    return state[..., start_idx:end_idx]


def uses_estimated_root_height(args):
    return bool(getattr(args, "use_estimated_root_height", True))


def uses_actual_root_state(args):
    return bool(getattr(args, "use_actual_root_state", False))


def uses_root_height(args):
    return uses_actual_root_state(args) or uses_estimated_root_height(args)


def replace_state_root_height(state, root_height):
    state = state.clone()
    target = state[..., ROOT_HEIGHT_SLICE]
    root_height = torch.as_tensor(root_height, dtype=state.dtype, device=state.device)
    state[..., ROOT_HEIGHT_SLICE] = root_height.expand_as(target)
    return state


def mask_state_root_height(state):
    return replace_state_root_height(state, 0.0)


def mask_unobserved_root_state(args, state):
    if not uses_root_height(args):
        state = mask_state_root_height(state)
    return state


def build_state_scale_tensor():
    return torch.cat([
        torch.tensor(obs_scale_info["gyro"]).repeat(3),
        torch.tensor(obs_scale_info["rp"]).repeat(2),
        torch.tensor(obs_scale_info["qpos"]).repeat(consts.obs_joint_num),
        torch.tensor(obs_scale_info["qvel"]).repeat(consts.obs_joint_num),
        torch.tensor(obs_scale_info["root_height"]).repeat(1),
    ])


class VectorizedLinearHeads(nn.Module):
    def __init__(self, ensemble_num, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.weight = nn.Parameter(torch.empty(ensemble_num, out_features, in_features))
        self.bias = nn.Parameter(torch.empty(ensemble_num, out_features))
        self.reset_parameters()

    def reset_parameters(self):
        for weight in self.weight:
            nn.init.kaiming_uniform_(weight, a=math.sqrt(5))
        bound = 1 / math.sqrt(self.in_features)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, features: torch.Tensor):
        if features.dim() == 2:
            output = torch.einsum("bi,eoi->ebo", features, self.weight)
        elif features.dim() == 3:
            output = torch.einsum("ebi,eoi->ebo", features, self.weight)
        else:
            raise ValueError(f"Expected features to be rank 2 or 3, got shape {tuple(features.shape)}")
        return output + self.bias[:, None, :]


def append_history_state(history_state: torch.Tensor, next_state: torch.Tensor):
    if history_state.dim() == 3:
        if next_state.dim() == 2:
            next_history_state = next_state.unsqueeze(1)
        elif next_state.dim() == 3:
            expanded_history = history_state.unsqueeze(0).expand(next_state.shape[0], *history_state.shape)
            next_history_state = next_state.unsqueeze(2)
            history_state = expanded_history
        else:
            raise ValueError(
                f"Expected next_state to have rank 2 or 3 for rank-3 history, got shape {tuple(next_state.shape)}"
            )
        return torch.cat([history_state[..., 1:, :], next_history_state], dim=-2)

    if history_state.dim() == 4:
        if next_state.dim() != 3:
            raise ValueError(
                f"Expected next_state to have rank 3 for rank-4 history, got shape {tuple(next_state.shape)}"
            )
        return torch.cat([history_state[..., 1:, :], next_state.unsqueeze(-2)], dim=-2)

    raise ValueError(f"Expected history_state to have rank 3 or 4, got shape {tuple(history_state.shape)}")


def append_history_action(history_action: torch.Tensor, next_action: torch.Tensor):
    if history_action.shape[-2] == 0:
        return history_action

    if history_action.dim() == 3:
        if next_action.dim() == 2:
            next_history_action = next_action.unsqueeze(1)
        elif next_action.dim() == 3:
            expanded_history = history_action.unsqueeze(0).expand(next_action.shape[0], *history_action.shape)
            next_history_action = next_action.unsqueeze(2)
            history_action = expanded_history
        else:
            raise ValueError(
                f"Expected next_action to have rank 2 or 3 for rank-3 history, got shape {tuple(next_action.shape)}"
            )
        return torch.cat([history_action[..., 1:, :], next_history_action], dim=-2)

    if history_action.dim() == 4:
        if next_action.dim() != 3:
            raise ValueError(
                f"Expected next_action to have rank 3 for rank-4 history, got shape {tuple(next_action.shape)}"
            )
        return torch.cat([history_action[..., 1:, :], next_action.unsqueeze(-2)], dim=-2)

    raise ValueError(f"Expected history_action to have rank 3 or 4, got shape {tuple(history_action.shape)}")


class HistoryModelEnsemble(nn.Module):
    def __init__(
        self,
        args,
        g1_kinematics=None,
        activation_function=nn.ELU,
        pred_items: list | None = None,
    ):
        super().__init__()
        self.ensemble_num = max(1, int(args.ensemble_num))
        self._setup_common_attributes(args, g1_kinematics, pred_items)

        self.transformer_embed_dim = args.d_model
        if self.history_len > 1:
            self.history_proj = nn.Linear(state_dim + consts.actor_joint_num, self.transformer_embed_dim)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=self.transformer_embed_dim,
                nhead=args.nhead,
                dim_feedforward=args.dim_feedforward,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
            )
            self.history_encoder = nn.TransformerEncoder(encoder_layer, num_layers=args.num_encoder_layers)
            self.history_pos_embed = nn.Parameter(torch.zeros(self.history_len - 1, self.transformer_embed_dim))
            nn.init.normal_(self.history_pos_embed, mean=0.0, std=0.02)
        else:
            self.history_proj = None
            self.history_encoder = None
            self.register_parameter("history_pos_embed", None)

        input_feature_dim = self.transformer_embed_dim + state_dim + consts.actor_joint_num
        self._build_decoder_body(input_feature_dim, args, activation_function)
        self.state_heads = VectorizedLinearHeads(self.ensemble_num, self.decoder_output_dim, state_dim)

    def _setup_common_attributes(self, args, g1_kinematics, pred_items):
        self.pred_items = pred_items or list(original_state_info.keys())
        self.history_len = args.history_length
        self.obs_joint_num = consts.obs_joint_num
        self.actor_joint_num = consts.actor_joint_num
        self.use_estimated_root_height = uses_estimated_root_height(args)
        self.use_actual_root_state = uses_actual_root_state(args)

        self.register_buffer("state_scale", build_state_scale_tensor())
        if g1_kinematics is not None:
            self.compute_fk_loss = g1_kinematics.compile()

        self.feet_indices = [
            LINK_JOINT_NAMES_29.index("left_ankle_roll_link"),
            LINK_JOINT_NAMES_29.index("right_ankle_roll_link"),
        ]
        self.key_qpos_joints = args.key_qpos_joints
        self.key_qvel_joints = args.key_qvel_joints

    @property
    def state_scale_tensor(self):
        return self.state_scale

    def _predict_next_state_from_scaled_state(self, state_scaled: torch.Tensor, delta_state: torch.Tensor):
        # qvel is instantaneous; predict displacement independently of endpoint velocity.
        next_state_scaled = state_scaled + delta_state
        return mask_unobserved_root_state(self, next_state_scaled / self.state_scale_tensor)

    def _encode_history(self, previous_states_scaled: torch.Tensor, previous_actions: torch.Tensor):
        if previous_states_scaled.shape[-2] == 0:
            return previous_states_scaled.new_zeros(*previous_states_scaled.shape[:-2], self.transformer_embed_dim)
        if previous_states_scaled.shape[:-1] != previous_actions.shape[:-1]:
            raise ValueError(
                "Expected previous_states_scaled and previous_actions to have matching leading dimensions, got "
                f"{tuple(previous_states_scaled.shape)} and {tuple(previous_actions.shape)}"
            )

        leading_shape = previous_states_scaled.shape[:-2]
        previous_states_flat = previous_states_scaled.reshape(-1, previous_states_scaled.shape[-2], previous_states_scaled.shape[-1])
        previous_actions_flat = previous_actions.reshape(-1, previous_actions.shape[-2], previous_actions.shape[-1])
        history_inputs = torch.cat([previous_states_flat, previous_actions_flat], dim=-1)
        history_tokens = self.history_proj(history_inputs)
        history_tokens = history_tokens + self.history_pos_embed.unsqueeze(0)
        history_features = self.history_encoder(history_tokens)
        history_embedding = history_features[:, -1, :]
        return history_embedding.reshape(*leading_shape, self.transformer_embed_dim)

    def _build_decoder_body(self, input_feature_dim, args, activation_function):
        decoder_layers = [nn.Linear(input_feature_dim, args.d_model), activation_function()]
        current_dim = args.d_model
        for layer_size in args.decoder_hidden_layers:
            decoder_layers.append(nn.Linear(current_dim, layer_size))
            decoder_layers.append(activation_function())
            current_dim = layer_size
        self.decoder_body = nn.Sequential(*decoder_layers)
        self.decoder_output_dim = current_dim

    def loss(self, pred_state, true_state):
        loss_dict = {}
        pred_state = mask_unobserved_root_state(self, pred_state)
        true_state = mask_unobserved_root_state(self, true_state)

        pred_decomposed, _ = decompose_state(pred_state * self.state_scale_tensor, original_state_info, self.pred_items)
        true_decomposed, _ = decompose_state(true_state * self.state_scale_tensor, original_state_info, self.pred_items)

        for key in self.pred_items:
            loss_dict[key] = torch.mean(torch.norm(pred_decomposed[key] - true_decomposed[key], p=2, dim=-1))

        pred_root_height = pred_decomposed["root_height"]
        true_root_height = true_decomposed["root_height"]
        pos_loss, rot_loss, _, _, _, _ = self.compute_fk_loss(
            pred_decomposed["qpos"],
            true_decomposed["qpos"],
            pred_decomposed["rp"],
            true_decomposed["rp"],
            pred_root_height,
            true_root_height,
        )

        loss_dict["gl_pos"] = pos_loss
        loss_dict["gl_rot"] = rot_loss

        loss_dict["key_qpos"] = torch.mean(
            torch.norm(
                pred_decomposed["qpos"][:, self.key_qpos_joints] - true_decomposed["qpos"][:, self.key_qpos_joints],
                p=2,
                dim=-1,
            )
        )
        loss_dict["key_qvel"] = torch.mean(
            torch.norm(
                pred_decomposed["qvel"][:, self.key_qvel_joints] - true_decomposed["qvel"][:, self.key_qvel_joints],
                p=2,
                dim=-1,
            )
        )
        return loss_dict
    def expand_history_to_member_dim(self, history_state: torch.Tensor):
        if history_state.dim() == 4:
            return history_state
        if history_state.dim() != 3:
            raise ValueError(
                f"Expected history_state to have rank 3 or 4, got shape {tuple(history_state.shape)}"
            )
        return history_state.unsqueeze(0).expand(self.ensemble_num, *history_state.shape)

    def expand_history_action_to_member_dim(self, history_action: torch.Tensor):
        if history_action.dim() == 4:
            return history_action
        if history_action.dim() != 3:
            raise ValueError(
                f"Expected history_action to have rank 3 or 4, got shape {tuple(history_action.shape)}"
            )
        return history_action.unsqueeze(0).expand(self.ensemble_num, *history_action.shape)

    def expand_action_to_member_dim(self, action: torch.Tensor):
        if action.dim() == 3:
            return action
        if action.dim() != 2:
            raise ValueError(f"Expected action to have rank 2 or 3, got shape {tuple(action.shape)}")
        return action.unsqueeze(0).expand(self.ensemble_num, *action.shape)

    def forward_members(
        self,
        history_state: torch.Tensor,
        history_action: torch.Tensor,
        action: torch.Tensor,
    ):
        history_state = mask_unobserved_root_state(self, history_state)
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

        if history_states.shape[-2] != self.history_len:
            raise ValueError(
                f"Expected history length {self.history_len}, got shape {tuple(history_states.shape)}"
            )
        if history_actions.shape[-2] != self.history_len - 1:
            raise ValueError(
                f"Expected action history length {self.history_len - 1}, got shape {tuple(history_actions.shape)}"
            )

        history_state_scaled = history_states * self.state_scale_tensor
        previous_states_scaled = history_state_scaled[..., :-1, :]
        current_state_scaled = history_state_scaled[..., -1, :]
        history_embedding = self._encode_history(previous_states_scaled, history_actions)

        full_input = torch.cat([history_embedding, current_state_scaled, actions], dim=-1)
        shared_features = self.decoder_body(full_input)
        delta_state = self.state_heads(shared_features)

        if current_state_scaled.dim() == 2:
            current_state_scaled = current_state_scaled.unsqueeze(0).expand(self.ensemble_num, *current_state_scaled.shape)
        return self._predict_next_state_from_scaled_state(current_state_scaled, delta_state)

    def forward(
        self,
        history_state: torch.Tensor,
        history_action: torch.Tensor,
        action: torch.Tensor,
    ):
        return self.forward_members(history_state, history_action, action).mean(dim=0)


    def loss_members(self, pred_states, true_state):
        if pred_states.dim() != 3:
            raise ValueError(f"Expected pred_states to have shape [ensemble, batch, dim], got {tuple(pred_states.shape)}")

        true_states = true_state.unsqueeze(0).expand(pred_states.shape[0], *true_state.shape)
        flat_pred_states = pred_states.reshape(-1, pred_states.shape[-1])
        flat_true_states = true_states.reshape(-1, true_states.shape[-1])
        return self.loss(flat_pred_states, flat_true_states)
