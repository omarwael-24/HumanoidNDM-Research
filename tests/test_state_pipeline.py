import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from train_model import train_init_epoch
from utils import g1_tracking_constants as consts
from utils.network.model import (
    HistoryModelEnsemble,
    QVEL_START,
    append_history_action,
    append_history_state,
    extract_state,
    mask_unobserved_root_state,
    original_state_info,
    state_dim,
)
from utils.network.policy import build_torch_policy_network
from utils.policy_training import (
    calculate_finetune_loss,
    calculate_model_metrics,
    get_observation,
    transform_raw_state,
)


class DifferentiableKinematicsStub:
    """Keep these state/gradient integration tests independent of FK compilation."""

    def compile(self):
        def loss(qpos, target_qpos, rp, target_rp, height, target_height):
            position = (qpos - target_qpos).square().mean()
            position = position + (height - target_height).square().mean()
            rotation = (rp - target_rp).square().mean()
            return position, rotation, None, None, None, None

        return loss


class StatePipelineTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.batch = 2
        self.config = json.loads(
            (
                Path(__file__).resolve().parents[1] / "config/iteration/base.json"
            ).read_text()
        )
        self.raw = SimpleNamespace(
            root_gyro=np.full((self.batch, 3), 0.1, dtype=np.float32),
            root_quat=np.tile([1.0, 0.0, 0.0, 0.0], (self.batch, 1)),
            joint_qpos=np.tile(consts.DEFAULT_QPOS[7:], (self.batch, 1)),
            joint_qvel=np.full((self.batch, 29), 0.2, dtype=np.float32),
            root_height=np.full((self.batch, 1), 0.8, dtype=np.float32),
        )
        self.state = transform_raw_state(self.raw, "cpu")

    def make_model(self, history_length):
        args = SimpleNamespace(
            **(self.config["common"] | self.config["model_training"])
        )
        args.history_length = history_length
        args.ensemble_num = 2
        args.d_model = 16
        args.dim_feedforward = 16
        args.num_encoder_layers = 1
        args.decoder_hidden_layers = [16]
        args.key_qpos_joints = [0, 3]
        args.key_qvel_joints = [1, 4]
        return HistoryModelEnsemble(args, DifferentiableKinematicsStub())

    def test_raw_state_and_height_modes(self):
        self.assertEqual(state_dim, 64)
        self.assertEqual(tuple(self.state.shape), (self.batch, 64))
        self.assertEqual(
            set(original_state_info), {"gyro", "rp", "qpos", "qvel", "root_height"}
        )
        torch.testing.assert_close(
            extract_state(self.state, "qpos"), torch.zeros(2, 29)
        )
        for actual, estimated in ((False, False), (False, True), (True, False)):
            with self.subTest(actual=actual, estimated=estimated):
                args = SimpleNamespace(
                    use_actual_root_state=actual, use_estimated_root_height=estimated
                )
                observed = mask_unobserved_root_state(args, self.state)
                torch.testing.assert_close(observed[:, :63], self.state[:, :63])
                expected_height = torch.full(
                    (2, 1), 0.8 if actual or estimated else 0.0
                )
                torch.testing.assert_close(
                    extract_state(observed, "root_height"), expected_height
                )
        torch.testing.assert_close(
            extract_state(self.state, "root_height"), torch.full((2, 1), 0.8)
        )

    def test_model_training_and_metrics_with_64d_sequences(self):
        for history_length in (1, 3):
            with self.subTest(history_length=history_length):
                model = self.make_model(history_length)
                steps = history_length + 3
                states = self.state[:, None].repeat(1, steps, 1)
                actions = torch.randn(self.batch, steps, consts.actor_joint_num) * 0.05
                optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
                before = model.state_heads.weight.detach().clone()
                losses = train_init_epoch(
                    [(states, states.clone(), actions)],
                    model,
                    optimizer,
                    self.config["model_training"]["loss_weights"],
                    "target",
                    True,
                    0.8,
                    "cpu",
                )
                expected_loss_keys = {
                    f"target/{key}"
                    for key in self.config["model_training"]["loss_weights"]
                } | {"target/qdot_phase", "target/curv", "target/act_curv", "target/stab"}
                self.assertEqual(set(losses), expected_loss_keys)
                self.assertTrue(all(torch.isfinite(value) for value in losses.values()))
                self.assertFalse(torch.equal(before, model.state_heads.weight))
                prediction = model(
                    states[:, :history_length],
                    actions[:, : history_length - 1],
                    actions[:, 0],
                )
                self.assertEqual(tuple(prediction.shape), (self.batch, 64))
                metrics = calculate_model_metrics(model, model, self.state, prediction)
                self.assertEqual(
                    set(metrics), set(self.config["model_training"]["loss_weights"])
                )
                self.assertTrue(all(np.isfinite(value) for value in metrics.values()))

    def test_policy_gradients_through_64d_model(self):
        args = SimpleNamespace(
            **(self.config["common"] | self.config["policy_training"])
        )
        model = self.make_model(history_length=3).requires_grad_(False)
        qpos = torch.tensor(np.tile(consts.DEFAULT_QPOS, (5, 1)), dtype=torch.float32)
        traj = SimpleNamespace(
            qpos=qpos,
            qvel=torch.zeros(5, 35),
            gvec=torch.tensor([[0.0, 0.0, -1.0]]).repeat(5, 1),
            gyro=torch.zeros(5, 3),
        )
        last_action = torch.zeros(self.batch, consts.actor_joint_num)
        step = torch.ones(self.batch, dtype=torch.long)
        observation = get_observation(args, self.state, last_action, traj, step, "cpu")
        self.assertEqual(observation.shape[-1], args.policy_num_obs)
        policy = build_torch_policy_network(
            args.policy_num_obs, consts.actor_joint_num, [16]
        )
        action = policy(observation)
        prediction = model(
            self.state[:, None].repeat(1, 3, 1),
            last_action[:, None].repeat(1, 2, 1),
            action,
        )
        losses = calculate_finetune_loss(
            args,
            model,
            prediction,
            traj,
            step,
            action,
            last_action,
            [self.state, self.state, prediction],
            [
                "qpos",
                "qvel",
                "root_height",
                "rp",
                "gyro",
                "mse",
                "smoothness",
                "gl_pos",
                "gl_rot",
            ],
            "cpu",
        )
        # Only state losses drive this backward pass: gradients must pass through the model.
        loss = losses["gl_pos"] + losses["gl_rot"]
        loss.backward()
        gradients = [p.grad for p in policy.parameters()]
        self.assertTrue(
            all(g is not None and torch.isfinite(g).all() for g in gradients)
        )
        self.assertGreater(sum(g.abs().sum().item() for g in gradients), 0.0)

    def test_policy_epoch_uses_all_configured_batches(self):
        from torch_optimizer import RAdam

        from train_policy import train_epoch
        from utils.replay_buffer import ReplayBuffer

        for batch_count in (1, 2, 3):
            for aggregation in ("mean_state", "member_mean"):
                with self.subTest(batches=batch_count, aggregation=aggregation):
                    np.random.seed(7)
                    args = SimpleNamespace(
                        **(self.config["common"] | self.config["policy_training"])
                    )
                    args.mini_batch_num = batch_count
                    args.mini_batch_size = self.batch
                    args.min_rollout_length = 2
                    args.max_rollout_length = 3
                    args.model_ensemble_loss_aggregation = aggregation
                    args.eval_flag = False
                    args.log_performance = True
                    args.loss_weights = {"qpos": 1.0}
                    model = self.make_model(history_length=3).requires_grad_(False)
                    steps = 14
                    replay = ReplayBuffer(
                        ["state", "action", "traj_step", "last_action"],
                        max_size=self.batch * steps,
                    )
                    replay.load(
                        {
                            "state": self.state[:, None].repeat(1, steps, 1).numpy(),
                            "action": np.zeros(
                                (self.batch, steps, consts.actor_joint_num),
                                dtype=np.float32,
                            ),
                            "last_action": np.zeros(
                                (self.batch, steps, consts.actor_joint_num),
                                dtype=np.float32,
                            ),
                            "traj_step": np.tile(
                                np.arange(1, steps + 1)[None, :, None],
                                (self.batch, 1, 1),
                            ),
                            "termination": np.zeros((self.batch, steps, 1), dtype=bool),
                        }
                    )
                    traj = SimpleNamespace(
                        qpos=torch.tensor(
                            np.tile(consts.DEFAULT_QPOS, (steps + 1, 1)),
                            dtype=torch.float32,
                        ),
                        qvel=torch.zeros(steps + 1, 35),
                        gvec=torch.tensor([[0.0, 0.0, -1.0]]).repeat(steps + 1, 1),
                        gyro=torch.zeros(steps + 1, 3),
                    )
                    policy = build_torch_policy_network(
                        args.policy_num_obs, consts.actor_joint_num, [16]
                    )
                    original_policy = build_torch_policy_network(
                        args.policy_num_obs, consts.actor_joint_num, [16]
                    )
                    optimizer = RAdam(policy.parameters(), lr=1e-3)
                    scheduler = torch.optim.lr_scheduler.ExponentialLR(
                        optimizer, gamma=0.5
                    )
                    before = next(policy.parameters()).detach().clone()
                    with patch("train_policy.log_metrics") as log:
                        losses, updates = train_epoch(
                            args,
                            traj,
                            policy,
                            original_policy,
                            model,
                            replay,
                            optimizer,
                            scheduler,
                            args.mini_batch_size,
                            args.loss_weights,
                            consts.actor_joint_ids,
                            "cpu",
                            0,
                        )
                    self.assertTrue(
                        all(
                            state["step"] == batch_count
                            for state in optimizer.state.values()
                        )
                    )
                    self.assertEqual(updates, batch_count)
                    self.assertTrue(
                        all(
                            torch.isfinite(v) and not v.requires_grad
                            for v in losses.values()
                        )
                    )
                    self.assertFalse(torch.equal(before, next(policy.parameters())))
                    self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 5e-4)
                    self.assertEqual(scheduler.last_epoch, 1)
                    log.assert_called_once()

    def test_policy_epoch_without_valid_sequences_does_not_update(self):
        from torch_optimizer import RAdam

        from train_policy import train_epoch
        from utils.replay_buffer import ReplayBuffer

        args = SimpleNamespace(
            **(self.config["common"] | self.config["policy_training"])
        )
        args.min_rollout_length = 2
        args.max_rollout_length = 3
        model = self.make_model(history_length=3)
        policy = build_torch_policy_network(
            args.policy_num_obs, consts.actor_joint_num, [16]
        )
        optimizer = RAdam(policy.parameters(), lr=1e-3)
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.5)
        replay = ReplayBuffer(
            ["state", "action", "traj_step", "last_action"], max_size=1
        )
        replay.load(
            {
                "state": np.zeros((1, 1, 64), dtype=np.float32),
                "action": np.zeros((1, 1, consts.actor_joint_num), dtype=np.float32),
                "last_action": np.zeros(
                    (1, 1, consts.actor_joint_num), dtype=np.float32
                ),
                "traj_step": np.ones((1, 1, 1)),
                "termination": np.zeros((1, 1, 1), dtype=bool),
            }
        )
        losses, updates = train_epoch(
            args,
            None,
            policy,
            None,
            model,
            replay,
            optimizer,
            scheduler,
            1,
            args.loss_weights,
            consts.actor_joint_ids,
            "cpu",
            0,
        )
        self.assertIsNone(losses)
        self.assertEqual(updates, 0)
        self.assertFalse(optimizer.state)
        self.assertEqual(scheduler.last_epoch, 0)

    def test_shape_and_integration_equivalence_ensemble_1_and_5(self):
        self.assertEqual(self.config["model_training"]["ensemble_num"], 1)
        for ensemble_num in (1, 5):
            with self.subTest(ensemble_num=ensemble_num):
                args = SimpleNamespace(
                    **(self.config["common"] | self.config["model_training"])
                )
                args.history_length = 3
                args.ensemble_num = ensemble_num
                args.d_model = 16
                args.dim_feedforward = 16
                args.num_encoder_layers = 1
                args.decoder_hidden_layers = [32]
                args.key_qpos_joints = [0, 3]
                args.key_qvel_joints = [1, 4]
                model = HistoryModelEnsemble(args, DifferentiableKinematicsStub())

                # Verify C^infinity SiLU action-free backbone
                self.assertEqual(
                    model.decoder_body[0].in_features, args.d_model + state_dim
                )
                self.assertTrue(
                    any(isinstance(m, torch.nn.SiLU) for m in model.decoder_body)
                )
                self.assertFalse(
                    any(isinstance(m, torch.nn.ELU) for m in model.decoder_body)
                )

                history_state = self.state[:, None].repeat(1, 3, 1)
                history_action = torch.randn(self.batch, 2, consts.actor_joint_num) * 0.2
                action = torch.randn(self.batch, consts.actor_joint_num) * 0.2

                pred_members = model.forward_members(history_state, history_action, action)
                pred_mean = model(history_state, history_action, action)
                self.assertEqual(tuple(pred_members.shape), (ensemble_num, self.batch, 64))
                self.assertEqual(tuple(pred_mean.shape), (self.batch, 64))
                torch.testing.assert_close(pred_mean, pred_members.mean(dim=0))

                # Multi-step autoregressive rollout compatibility with train_policy.py
                member_hist = history_state.unsqueeze(0).expand(ensemble_num, -1, -1, -1).clone()
                member_act_hist = history_action.unsqueeze(0).expand(ensemble_num, -1, -1, -1).clone()
                for _ in range(4):
                    step_act = torch.randn(self.batch, consts.actor_joint_num) * 0.1
                    next_members = model.forward_members(member_hist, member_act_hist, step_act)
                    self.assertEqual(tuple(next_members.shape), (ensemble_num, self.batch, 64))
                    self.assertTrue(torch.isfinite(next_members).all())
                    member_hist = append_history_state(member_hist, next_members)
                    member_act_hist = append_history_action(
                        member_act_hist, model.expand_action_to_member_dim(step_act)
                    )

                # Verify G1Kinematics / loss compatibility on 64-D outputs
                loss_dict = model.loss_members(pred_members, self.state)
                self.assertIn("qdot_phase", loss_dict)
                self.assertTrue(all(torch.isfinite(v) for v in loss_dict.values()))

    def test_action_jacobian_diagonal_positivity(self):
        for ensemble_num in (1, 5):
            with self.subTest(ensemble_num=ensemble_num):
                args = SimpleNamespace(
                    **(self.config["common"] | self.config["model_training"])
                )
                args.history_length = 3
                args.ensemble_num = ensemble_num
                args.constrain_positive_diag = True
                args.d_model = 16
                args.dim_feedforward = 16
                args.num_encoder_layers = 1
                args.decoder_hidden_layers = [32]
                model = HistoryModelEnsemble(args, DifferentiableKinematicsStub()).eval()

                for scale in (0.1, 2.0):
                    history_state = torch.randn(4, 3, state_dim) * scale
                    history_action = torch.randn(4, 2, consts.actor_joint_num) * 0.5
                    action = torch.empty(4, consts.actor_joint_num).uniform_(-1.0, 1.0)

                    for sample_idx in range(4):
                        hs = history_state[sample_idx : sample_idx + 1]
                        ha = history_action[sample_idx : sample_idx + 1]
                        act = action[sample_idx]

                        jac_members = torch.func.jacrev(
                            lambda a_in: model.forward_members(hs, ha, a_in.unsqueeze(0)).squeeze(1)
                        )(act)  # [E, 64, 23]
                        self.assertEqual(
                            tuple(jac_members.shape),
                            (ensemble_num, state_dim, consts.actor_joint_num),
                        )

                        for action_idx, joint_idx in enumerate(consts.actor_joint_ids):
                            qvel_state_idx = QVEL_START + joint_idx
                            diag_entries = jac_members[:, qvel_state_idx, action_idx]
                            self.assertTrue(
                                bool((diag_entries > 0.0).all()),
                                f"Expected strictly positive diagonal Jacobian at action {action_idx} "
                                f"(qvel index {qvel_state_idx}), got {diag_entries.tolist()}",
                            )

    def test_ablation_config_toggles(self):
        configs = [
            dict(ensemble_num=5, control_affine=False, constrain_positive_diag=False, activation="elu", use_torque_saturation=False),
            dict(ensemble_num=1, control_affine=False, constrain_positive_diag=False, activation="elu", use_torque_saturation=False),
            dict(ensemble_num=1, control_affine=True, constrain_positive_diag=False, activation="elu", use_torque_saturation=True),
            dict(ensemble_num=1, control_affine=True, constrain_positive_diag=True, activation="elu", use_torque_saturation=True),
            dict(ensemble_num=1, control_affine=True, constrain_positive_diag=False, activation="silu", use_torque_saturation=False),
            dict(ensemble_num=1, control_affine=True, constrain_positive_diag=False, activation="silu", use_torque_saturation=True),
        ]
        history_state = torch.randn(2, 3, state_dim) * 0.1
        history_action = torch.randn(2, 2, consts.actor_joint_num) * 0.1
        action = torch.randn(2, consts.actor_joint_num) * 0.1

        for overrides in configs:
            with self.subTest(**overrides):
                args = SimpleNamespace(**(self.config["common"] | self.config["model_training"]))
                args.history_length = 3
                args.d_model = 16
                args.dim_feedforward = 16
                args.num_encoder_layers = 1
                args.decoder_hidden_layers = [32]
                for k, v in overrides.items():
                    setattr(args, k, v)

                model = HistoryModelEnsemble(args, DifferentiableKinematicsStub())
                pred_members = model.forward_members(history_state, history_action, action)
                self.assertEqual(tuple(pred_members.shape), (overrides["ensemble_num"], 2, state_dim))
                self.assertTrue(torch.isfinite(pred_members).all())

                regs = model.compute_regularization_losses(
                    history_state, history_action, action, lambda_curv=1e-3, lambda_stab=1e-2
                )
                self.assertTrue(all(torch.isfinite(v) for v in regs.values()))

                # Confirm unconstrained diagonal can take negative values when forced negative
                if overrides["control_affine"] and not overrides["constrain_positive_diag"]:
                    with torch.no_grad():
                        model.diag_gain_head.weight.zero_()
                        model.diag_gain_head.bias.fill_(-5.0)
                    jac = torch.func.jacrev(
                        lambda a_in: model.forward_members(
                            history_state[:1], history_action[:1], a_in.unsqueeze(0)
                        ).squeeze(1)
                    )(action[0])
                    diag_vals = torch.stack(
                        [jac[0, QVEL_START + j_idx, a_idx] for a_idx, j_idx in enumerate(consts.actor_joint_ids)]
                    )
                    self.assertTrue(bool((diag_vals < 0.0).all()))

    def test_taylor_remainder_slope_2(self):
        args = SimpleNamespace(
            **(self.config["common"] | self.config["model_training"])
        )
        args.history_length = 3
        args.ensemble_num = 1
        args.d_model = 16
        args.dim_feedforward = 16
        args.num_encoder_layers = 1
        args.decoder_hidden_layers = [32]
        model = HistoryModelEnsemble(args, DifferentiableKinematicsStub()).double().eval()

        torch.manual_seed(42)
        z_t = torch.randn(1, 2, args.d_model, dtype=torch.float64)
        s_t = torch.randn(1, 2, state_dim, dtype=torch.float64) * 0.5
        a_t = torch.empty(1, 2, consts.actor_joint_num, dtype=torch.float64).uniform_(-0.8, 0.8)

        v_s = torch.randn_like(s_t)
        v_s = v_s / torch.norm(v_s)
        v_a = torch.randn_like(a_t)
        v_a = v_a / torch.norm(v_a)

        step_sizes = np.geomspace(1e-3, 1e-1, num=5)

        for mode in ("state", "action"):
            with self.subTest(mode=mode):
                if mode == "state":
                    fn = lambda x: model.single_step_scaled(z_t, x, a_t)
                    x0, v = s_t, v_s
                else:
                    fn = lambda x: model.single_step_scaled(z_t, s_t, x)
                    x0, v = a_t, v_a

                y0, jvp_val = torch.func.jvp(fn, (x0,), (v,))
                remainders = []
                for h in step_sizes:
                    y_pert = fn(x0 + float(h) * v)
                    rem = torch.norm(y_pert - y0 - float(h) * jvp_val).item()
                    remainders.append(rem)

                log_h = np.log(step_sizes)
                log_r = np.log(np.asarray(remainders))
                slope = float(np.polyfit(log_h, log_r, 1)[0])
                self.assertGreaterEqual(
                    slope,
                    1.85,
                    f"Taylor remainder slope ({slope:.4f}) below 1.85 for {mode}: {remainders}",
                )
                self.assertLessEqual(
                    slope,
                    2.15,
                    f"Taylor remainder slope ({slope:.4f}) above 2.15 for {mode}: {remainders}",
                )

    def test_128_step_rollout_gradient_stability(self):
        torch.manual_seed(11)
        args = SimpleNamespace(
            **(self.config["common"] | self.config["model_training"])
        )
        args.history_length = 3
        args.ensemble_num = 1
        args.d_model = 16
        args.dim_feedforward = 16
        args.num_encoder_layers = 1
        args.decoder_hidden_layers = [32]
        args.key_qpos_joints = [0, 3]
        args.key_qvel_joints = [1, 4]
        model = HistoryModelEnsemble(args, DifferentiableKinematicsStub())

        # Train briefly with curvature + spectral stability regularization.
        steps_train = args.history_length + 3
        train_states = self.state[:, None].repeat(1, steps_train, 1)
        train_actions = torch.randn(self.batch, steps_train, consts.actor_joint_num) * 0.05
        model_opt = torch.optim.Adam(model.parameters(), lr=2e-3)
        for _ in range(5):
            reg_losses = train_init_epoch(
                [(train_states, train_states.clone(), train_actions)],
                model,
                model_opt,
                self.config["model_training"]["loss_weights"],
                "target",
                False,
                0.8,
                "cpu",
                w_qdot=args.w_qdot,
                lambda_curv=args.lambda_curv,
                lambda_stab=args.lambda_stab,
            )
            self.assertTrue(all(torch.isfinite(v) for v in reg_losses.values()))

        # Freeze model and run a 128-step autoregressive policy rollout with backprop.
        model.requires_grad_(False).eval()
        policy_args = SimpleNamespace(
            **(self.config["common"] | self.config["policy_training"])
        )
        policy = build_torch_policy_network(
            policy_args.policy_num_obs, consts.actor_joint_num, [32]
        )

        horizon = 128
        traj = SimpleNamespace(
            qpos=torch.tensor(
                np.tile(consts.DEFAULT_QPOS, (horizon + 4, 1)), dtype=torch.float32
            ),
            qvel=torch.zeros(horizon + 4, 35),
            gvec=torch.tensor([[0.0, 0.0, -1.0]]).repeat(horizon + 4, 1),
            gyro=torch.zeros(horizon + 4, 3),
        )

        current_state = self.state.clone()
        member_history = current_state.unsqueeze(1).repeat(1, args.history_length, 1).unsqueeze(0)
        member_action_history = torch.zeros(
            (1, self.batch, args.history_length - 1, consts.actor_joint_num),
            dtype=current_state.dtype,
        )
        last_action = torch.zeros(self.batch, consts.actor_joint_num)
        default_qpos = torch.tensor(consts.DEFAULT_QPOS[7:], dtype=torch.float32).unsqueeze(0)

        total_loss = torch.tensor(0.0)
        for step in range(horizon):
            step_idx = torch.full((self.batch,), step + 1, dtype=torch.long)
            obs = get_observation(policy_args, current_state, last_action, traj, step_idx, "cpu")
            raw_action = policy(obs)
            motor_target = default_qpos.expand(self.batch, -1).clone()
            motor_target[:, consts.actor_joint_ids] = (
                raw_action * consts.action_scale
                + traj.qpos[step_idx][:, 7:][:, consts.actor_joint_ids]
            )
            act = motor_target[:, consts.actor_joint_ids]

            pred_next = model.forward_members(member_history, member_action_history, act)
            self.assertTrue(torch.isfinite(pred_next).all(), f"Non-finite state at step {step}")
            current_state = pred_next.mean(dim=0)
            member_history = append_history_state(member_history, pred_next)
            member_action_history = append_history_action(
                member_action_history, model.expand_action_to_member_dim(act)
            )
            last_action = raw_action

            step_loss = (
                extract_state(current_state, "qpos").square().mean()
                + extract_state(current_state, "rp").square().mean()
            )
            total_loss = total_loss + step_loss / horizon

        policy.zero_grad()
        total_loss.backward()

        grad_norm_sq = 0.0
        for param in policy.parameters():
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.isfinite(param.grad).all())
            grad_norm_sq += param.grad.detach().norm(2).item() ** 2
        grad_norm = grad_norm_sq ** 0.5
        self.assertGreater(grad_norm, 0.0)
        self.assertLess(grad_norm, 1e6, f"128-step rollout gradient norm exploded: {grad_norm}")


if __name__ == "__main__":
    unittest.main()
