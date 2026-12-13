import math

import torch
import torch.nn as nn
import torch.nn.functional as F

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
QVEL_START, QVEL_END = original_state_info["qvel"]
CTRL_DT = 0.02
MU_MIN = 1e-2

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
        activation_function=None,
        pred_items: list | None = None,
    ):
        super().__init__()
        self.ensemble_num = max(1, int(args.ensemble_num))
        self._setup_common_attributes(args, g1_kinematics, pred_items)

        act_cls = self._resolve_activation_cls(activation_function)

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

        if self.control_affine:
            # 1. Action-free state-history backbone: [z_t, s_tilde] -> h_t
            input_feature_dim = self.transformer_embed_dim + state_dim
            self._build_decoder_body(input_feature_dim, args, act_cls)

            # 2. Optional monotone smooth torque-saturation layer: psi(s_tilde, a_t)
            if self.use_torque_saturation:
                init_raw_alpha = math.log(math.expm1(0.2))
                init_raw_gamma = math.log(math.expm1(1.0))
                self.torque_raw_alpha = nn.Parameter(
                    torch.full((self.ensemble_num, self.actor_joint_num), init_raw_alpha)
                )
                self.torque_raw_gamma = nn.Parameter(
                    torch.full((self.ensemble_num, self.actor_joint_num), init_raw_gamma)
                )
                self.torque_bias_head = VectorizedLinearHeads(
                    self.ensemble_num, state_dim, self.actor_joint_num
                )
                with torch.no_grad():
                    self.torque_bias_head.weight.mul_(0.1)
                    self.torque_bias_head.bias.mul_(0.1)
            else:
                self.register_parameter("torque_raw_alpha", None)
                self.register_parameter("torque_raw_gamma", None)
                self.torque_bias_head = None

            # 3. Control-affine residual heads: drift, off-diagonal coupling, and diagonal gain
            self.drift_head = VectorizedLinearHeads(
                self.ensemble_num, self.decoder_output_dim, state_dim
            )
            with torch.no_grad():
                self.drift_head.weight.mul_(0.1)
                self.drift_head.bias.mul_(0.1)
            self.coupling_head = VectorizedLinearHeads(
                self.ensemble_num, self.decoder_output_dim, state_dim * self.actor_joint_num
            )
            with torch.no_grad():
                self.coupling_head.weight.mul_(0.1)
                self.coupling_head.bias.mul_(0.1)
            self.diag_gain_head = VectorizedLinearHeads(
                self.ensemble_num, self.decoder_output_dim, self.actor_joint_num
            )
            init_diag_bias = math.log(math.expm1(0.05)) if self.constrain_positive_diag else 0.05
            with torch.no_grad():
                self.diag_gain_head.weight.mul_(0.1)
                self.diag_gain_head.bias.fill_(init_diag_bias)
        else:
            # Standard concatenated MLP decoder: [z_t, s_tilde, a_t] -> delta_state
            input_feature_dim = self.transformer_embed_dim + state_dim + self.actor_joint_num
            self._build_decoder_body(input_feature_dim, args, act_cls)
            self.register_parameter("torque_raw_alpha", None)
            self.register_parameter("torque_raw_gamma", None)
            self.torque_bias_head = None
            self.coupling_head = None
            self.diag_gain_head = None
            self.drift_head = VectorizedLinearHeads(
                self.ensemble_num, self.decoder_output_dim, state_dim
            )
            with torch.no_grad():
                self.drift_head.weight.mul_(0.1)
                self.drift_head.bias.mul_(0.1)

    @property
    def state_heads(self):
        return self.drift_head

    def _resolve_activation_cls(self, activation_function):
        if activation_function is not None:
            self.activation_name = getattr(activation_function, "__name__", str(activation_function)).lower()
            return activation_function
        act_name = str(self.activation_name).strip().lower()
        if act_name in ("silu", "swish"):
            self.activation_name = "silu"
            return nn.SiLU
        if act_name == "elu":
            self.activation_name = "elu"
            return nn.ELU
        raise ValueError(f"Unsupported model activation '{self.activation_name}'. Expected 'silu' or 'elu'.")

    def _setup_common_attributes(self, args, g1_kinematics, pred_items):
        self.pred_items = pred_items or list(original_state_info.keys())
        self.history_len = args.history_length
        self.obs_joint_num = consts.obs_joint_num
        self.actor_joint_num = consts.actor_joint_num
        self.actor_joint_ids = list(consts.actor_joint_ids)
        self.use_estimated_root_height = uses_estimated_root_height(args)
        self.use_actual_root_state = uses_actual_root_state(args)

        self.control_affine = bool(getattr(args, "control_affine", True))
        # Default True when absent from legacy args.json so pre-existing control-affine checkpoints match.
        self.constrain_positive_diag = bool(getattr(args, "constrain_positive_diag", True))
        self.activation_name = str(getattr(args, "activation", "silu")).lower()
        self.use_torque_saturation = bool(getattr(args, "use_torque_saturation", True))

        self.w_qdot = float(getattr(args, "w_qdot", 1.0))
        self.lambda_curv = float(getattr(args, "lambda_curv", 1e-3))
        self.lambda_stab = float(getattr(args, "lambda_stab", 1e-2))
        self.collocation_radius = float(getattr(args, "collocation_radius", 0.15))
        self.collocation_state_std = float(getattr(args, "collocation_state_std", 0.05))
        self.gamma_max = float(getattr(args, "gamma_max", 2.0))
        self.ctrl_dt = float(getattr(args, "ctrl_dt", CTRL_DT))
        self.mu_min = float(getattr(args, "mu_min", MU_MIN))

        self.register_buffer("state_scale", build_state_scale_tensor())

        # Exact mapping from 23-DoF action index j to 64-D state qvel index (34 + actor_joint_ids[j])
        actuated_qvel_indices = [QVEL_START + joint_idx for joint_idx in self.actor_joint_ids]
        self.register_buffer(
            "actuated_qvel_indices",
            torch.tensor(actuated_qvel_indices, dtype=torch.long),
        )
        diag_basis = torch.zeros((state_dim, self.actor_joint_num), dtype=torch.float32)
        for action_idx, state_qvel_idx in enumerate(actuated_qvel_indices):
            diag_basis[state_qvel_idx, action_idx] = 1.0
        self.register_buffer("actuated_qvel_diag_basis", diag_basis)
        self.register_buffer("coupling_offdiag_mask", 1.0 - diag_basis)

        zero_root_mask = torch.ones((state_dim,), dtype=torch.float32)
        zero_root_mask[ROOT_HEIGHT_SLICE] = 0.0
        self.register_buffer("_zero_root_height_mask", zero_root_mask)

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

    def _mask_unobserved_root_functional(self, state: torch.Tensor) -> torch.Tensor:
        if not uses_root_height(self):
            return state * self._zero_root_height_mask
        return state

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

    def _apply_torque_saturation(
        self,
        current_state_scaled: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        actions_eb = actions.unsqueeze(0) if actions.dim() == 2 else actions
        if not self.use_torque_saturation:
            if actions_eb.shape[0] == 1 and self.ensemble_num > 1:
                actions_eb = actions_eb.expand(self.ensemble_num, *actions_eb.shape[1:])
            return actions_eb
        bias = self.torque_bias_head(current_state_scaled)
        alpha = F.softplus(self.torque_raw_alpha)[:, None, :]
        gamma = F.softplus(self.torque_raw_gamma)[:, None, :]
        return actions_eb + alpha * torch.tanh(gamma * actions_eb + bias)

    def _compute_control_affine_delta(
        self,
        history_embedding: torch.Tensor,
        current_state_scaled: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        if not self.control_affine:
            if history_embedding.dim() == 2 and actions.dim() == 3:
                history_embedding = history_embedding.unsqueeze(0).expand(actions.shape[0], -1, -1)
                current_state_scaled = current_state_scaled.unsqueeze(0).expand(actions.shape[0], -1, -1)
            elif history_embedding.dim() == 3 and actions.dim() == 2:
                actions = actions.unsqueeze(0).expand(history_embedding.shape[0], -1, -1)
            decoder_input = torch.cat([history_embedding, current_state_scaled, actions], dim=-1)
            shared_features = self.decoder_body(decoder_input)
            return self.drift_head(shared_features)

        backbone_input = torch.cat([history_embedding, current_state_scaled], dim=-1)
        shared_features = self.decoder_body(backbone_input)

        drift = self.drift_head(shared_features)
        coupling_raw = self.coupling_head(shared_features).reshape(
            *drift.shape[:-1], state_dim, self.actor_joint_num
        )
        diag_raw = self.diag_gain_head(shared_features)
        if self.constrain_positive_diag:
            diag_gain = F.softplus(diag_raw) + self.mu_min
        else:
            diag_gain = diag_raw
        control_matrix = (
            coupling_raw * self.coupling_offdiag_mask
            + diag_gain.unsqueeze(-2) * self.actuated_qvel_diag_basis
        )
        psi = self._apply_torque_saturation(current_state_scaled, actions)
        return drift + torch.einsum("ebij,ebj->ebi", control_matrix, psi)

    def single_step_scaled(
        self,
        history_embedding: torch.Tensor,
        current_state_scaled: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        """Single-step transition w_theta(z_t, s_tilde, a) -> s_tilde_{t+1} in scaled state space."""
        masked_state_scaled = self._mask_unobserved_root_functional(current_state_scaled)
        delta_state = self._compute_control_affine_delta(
            history_embedding, masked_state_scaled, actions
        )
        if masked_state_scaled.dim() == 2:
            masked_state_scaled = masked_state_scaled.unsqueeze(0).expand(
                self.ensemble_num, *masked_state_scaled.shape
            )
        next_state_scaled = masked_state_scaled + delta_state
        return self._mask_unobserved_root_functional(next_state_scaled)

    def compute_regularization_losses(
        self,
        history_state: torch.Tensor,
        history_action: torch.Tensor,
        action: torch.Tensor,
        *,
        lambda_curv: float | None = None,
        lambda_stab: float | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute stochastic log-uniform JVP curvature and spectral stability regularizers."""
        eff_lambda_curv = self.lambda_curv if lambda_curv is None else float(lambda_curv)
        eff_lambda_stab = self.lambda_stab if lambda_stab is None else float(lambda_stab)

        history_state = self._mask_unobserved_root_functional(history_state)
        history_state_scaled = history_state * self.state_scale_tensor
        previous_states_scaled = history_state_scaled[..., :-1, :]
        current_state_scaled = history_state_scaled[..., -1, :]

        with torch.no_grad():
            history_embedding = self._encode_history(previous_states_scaled, history_action)

        # Ensure batch-first [B, E, D] layout for vmap over batch samples.
        if history_embedding.dim() == 2:
            batch_size = history_embedding.shape[0]
            z_be = history_embedding.unsqueeze(1).expand(batch_size, self.ensemble_num, -1)
            s_be = current_state_scaled.detach().unsqueeze(1).expand(batch_size, self.ensemble_num, -1)
            a_be = action.detach().unsqueeze(1).expand(batch_size, self.ensemble_num, -1)
        else:
            z_be = history_embedding.transpose(0, 1)
            s_be = current_state_scaled.detach().transpose(0, 1)
            a_be = action.detach().transpose(0, 1)
            batch_size = z_be.shape[0]

        device = s_be.device
        dtype = s_be.dtype

        if eff_lambda_curv <= 0.0 and eff_lambda_stab <= 0.0:
            zero = s_be.new_zeros(())
            return {"curv": zero, "act_curv": zero, "stab": zero}

        # Sample collocation states and actions around the batch.
        xi_s = torch.randn_like(s_be) * self.collocation_state_std
        s_coll = self._mask_unobserved_root_functional(s_be + xi_s)
        xi_a = torch.empty_like(a_be).uniform_(-self.collocation_radius, self.collocation_radius)
        a_coll = torch.clamp(a_be + xi_a, -1.0, 1.0)

        # Sample Rademacher probes v_s in {-1, +1}^64 and v_a in {-1, +1}^23.
        v_s = torch.randint(0, 2, s_coll.shape, device=device, dtype=dtype) * 2.0 - 1.0
        v_s = self._mask_unobserved_root_functional(v_s)
        v_a = torch.randint(0, 2, a_coll.shape, device=device, dtype=dtype) * 2.0 - 1.0

        # Sample log-uniform finite-difference step sizes in [1e-2, 1e-1].
        log_low = math.log(1e-2)
        log_high = math.log(1e-1)
        delta_s = torch.exp(
            torch.empty((batch_size, self.ensemble_num, 1), device=device, dtype=dtype).uniform_(
                log_low, log_high
            )
        )
        delta_a = torch.exp(
            torch.empty((batch_size, self.ensemble_num, 1), device=device, dtype=dtype).uniform_(
                log_low, log_high
            )
        )

        def single_sample_step(z_sample, s_sample, a_sample):
            return self.single_step_scaled(
                z_sample.unsqueeze(1), s_sample.unsqueeze(1), a_sample.unsqueeze(1)
            ).squeeze(1)

        def jvp_state_single(z_sample, s_sample, a_sample, v_sample):
            _, tangent = torch.func.jvp(
                lambda s_in: single_sample_step(z_sample, s_in, a_sample),
                (s_sample,),
                (v_sample,),
            )
            return tangent

        def jvp_action_single(z_sample, s_sample, a_sample, v_sample):
            _, tangent = torch.func.jvp(
                lambda a_in: single_sample_step(z_sample, s_sample, a_in),
                (a_sample,),
                (v_sample,),
            )
            return tangent

        jvp_s_0 = torch.func.vmap(jvp_state_single)(z_be, s_coll, a_coll, v_s)

        if eff_lambda_curv > 0.0:
            jvp_s_d = torch.func.vmap(jvp_state_single)(
                z_be, s_coll + delta_s * v_s, a_coll, v_s
            )
            diff_s = (jvp_s_d - jvp_s_0) / delta_s
            r_curv = torch.mean(torch.sum(diff_s * diff_s, dim=-1))

            jvp_a_0 = torch.func.vmap(jvp_action_single)(z_be, s_coll, a_coll, v_a)
            jvp_a_d = torch.func.vmap(jvp_action_single)(
                z_be, s_coll, a_coll + delta_a * v_a, v_a
            )
            diff_a = (jvp_a_d - jvp_a_0) / delta_a
            r_act_curv = torch.mean(torch.sum(diff_a * diff_a, dim=-1))
        else:
            r_curv = s_be.new_zeros(())
            r_act_curv = s_be.new_zeros(())

        if eff_lambda_stab > 0.0:
            jvp_norm = torch.sqrt(torch.sum(jvp_s_0 * jvp_s_0, dim=-1) + 1e-12)
            v_norm = torch.norm(v_s, p=2, dim=-1)
            growth_bound = 1.0 + self.gamma_max * self.ctrl_dt
            excess = F.relu(jvp_norm - growth_bound * v_norm)
            r_stab = torch.mean(excess * excess)
        else:
            r_stab = s_be.new_zeros(())

        return {
            "curv": r_curv,
            "act_curv": r_act_curv,
            "stab": r_stab,
        }

    def loss(self, pred_state, true_state):
        loss_dict = {}
        pred_state = mask_unobserved_root_state(self, pred_state)
        true_state = mask_unobserved_root_state(self, true_state)

        pred_decomposed, _ = decompose_state(pred_state * self.state_scale_tensor, original_state_info, self.pred_items)
        true_decomposed, _ = decompose_state(true_state * self.state_scale_tensor, original_state_info, self.pred_items)

        for key in self.pred_items:
            loss_dict[key] = torch.mean(torch.norm(pred_decomposed[key] - true_decomposed[key], p=2, dim=-1))

        # Direct phase-space L2 supervision on unscaled joint velocities qdot
        pred_qvel_raw = extract_state(pred_state, "qvel")
        true_qvel_raw = extract_state(true_state, "qvel")
        loss_dict["qdot_phase"] = F.mse_loss(pred_qvel_raw, true_qvel_raw)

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

        delta_state = self._compute_control_affine_delta(
            history_embedding, current_state_scaled, actions
        )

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
