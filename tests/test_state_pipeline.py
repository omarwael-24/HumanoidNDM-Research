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
                self.assertEqual(
                    set(losses),
                    {
                        f"target/{key}"
                        for key in self.config["model_training"]["loss_weights"]
                    },
                )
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


if __name__ == "__main__":
    unittest.main()
