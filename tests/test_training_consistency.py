import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import mujoco
import numpy as np
import torch
from scipy.spatial.transform import Rotation

import train_model
import train_policy
from utils import g1_tracking_constants as C
from utils.kinematics.g1_height_solver_sim import get_foot_sole_samples, solve_root_height_batch
from utils.kinematics.g1_kinematics import G1Kinematics
from utils.math import quat_to_roll_pitch, roll_pitch_to_gvec, roll_pitch_to_matrix
from utils.network.model import HistoryModelEnsemble, extract_state, state_dim
from utils.network.policy import PolicyTracking, build_torch_policy_network
from utils.policy_training import calculate_policy_metrics, get_observation, transform_raw_state
from utils.replay_buffer import ReplayBuffer


class TrainingConsistencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads(Path("config/iteration/base.json").read_text())
        cls.fk = G1Kinematics(C.LINK_JOINT_NAMES_29, device="cpu")
        # Exercise real FK and its gradients without paying torch.compile startup cost.
        cls.fk.compile = lambda: cls.fk.forward

    def model_args(self):
        args = NS(**(self.config["common"] | self.config["model_training"]))
        args.history_length = 3
        args.ensemble_num = 2
        args.d_model = 16
        args.dim_feedforward = 16
        args.num_encoder_layers = 1
        args.decoder_hidden_layers = [16]
        args.log_performance = False
        return args

    def trajectory(self, steps):
        return NS(
            qpos=torch.tensor(np.tile(C.DEFAULT_QPOS, (steps, 1)), dtype=torch.float32),
            qvel=torch.zeros(steps, 35),
            gvec=torch.tensor([[0., 0., -1.]]).repeat(steps, 1),
            gyro=torch.zeros(steps, 3),
        )

    def replay(self, steps):
        state = np.zeros((2, steps, state_dim), dtype=np.float32)
        state[..., -1] = 0.8
        data = {
            "state": state, "clean_state": state.copy(),
            "action": np.tile(np.asarray(C.DEFAULT_QPOS[7:])[C.actor_joint_ids], (2, steps, 1)).astype(np.float32),
            "last_action": np.zeros((2, steps, C.actor_joint_num), dtype=np.float32),
            "traj_step": np.tile(np.arange(3, steps + 3)[None, :, None], (2, 1, 1)),
            "termination": np.zeros((2, steps, 1), dtype=bool),
        }
        replay = ReplayBuffer(list(data), 2 * steps)
        replay.load(data)
        return replay

    def test_collection_training_and_eval_have_identical_velocity_observations(self):
        raw = NS(
            root_gyro=np.zeros((1, 3)), root_quat=np.array([[1., 0., 0., 0.]]),
            joint_qpos=np.array([C.DEFAULT_QPOS[7:]], dtype=np.float32),
            joint_qvel=np.full((1, 29), 2.), root_height=np.array([[0.8]]),
            ref_gvec=np.array([[0., 0., -1.]]),
            ref_joint_qpos=np.array([C.DEFAULT_QPOS[7:]], dtype=np.float32),
            ref_joint_qvel=np.zeros((1, 29)),
        )
        last_action = np.zeros((1, C.actor_joint_num), dtype=np.float32)
        tracker = PolicyTracking(num_envs=1)
        # Includes an episode reset and a new collection round while still moving.
        for step in (1, 10, 11):
            raw.joint_qpos += 0.02
            if step == 11:
                tracker = PolicyTracking(num_envs=1)
            obs, recorded, clean = tracker.get_nn_obs(raw, last_action, np.array([step]), 1, 0.)
            state = torch.tensor(np.concatenate([recorded, raw.root_height], axis=1), dtype=torch.float32)
            torch.testing.assert_close(extract_state(state, "qvel"), torch.full((1, 29), 2.))
            torch.testing.assert_close(state, transform_raw_state(raw, "cpu"))
            np.testing.assert_array_equal(recorded, clean)
            train_obs = get_observation(NS(obs_noise=0.), state, torch.tensor(last_action), self.trajectory(1), torch.tensor([0]), "cpu")
            np.testing.assert_allclose(obs, train_obs.numpy(), atol=1e-7)

    def test_position_and_velocity_heads_are_independent(self):
        model = HistoryModelEnsemble(self.model_args())
        state = torch.zeros(2, state_dim)
        extract_state(state, "qvel")[:] = 3.
        delta = torch.zeros_like(state, requires_grad=True)
        predicted = model._predict_next_state_from_scaled_state(state * model.state_scale, delta)
        torch.testing.assert_close(predicted, state)
        extract_state(predicted, "qpos").sum().backward()
        self.assertTrue((extract_state(delta.grad, "qpos") != 0).all())
        self.assertTrue((extract_state(delta.grad, "qvel") == 0).all())

    def test_rotation_and_height_agree_with_mujoco(self):
        model = mujoco.MjModel.from_xml_path(self.config["common"]["xml_path"])
        data = mujoco.MjData(model)
        foot_names = ("left_foot_box_collision", "right_foot_box_collision")
        samples = [get_foot_sole_samples(model, name) for name in foot_names]
        for roll, pitch in ((20., 30.), (-25., 15.), (10., -35.)):
            quat = Rotation.from_euler("xyz", [roll, pitch, 0.], degrees=True).as_quat()[[3, 0, 1, 2]]
            rp = torch.tensor(quat_to_roll_pitch(quat)[None], dtype=torch.float32)
            rotation = roll_pitch_to_matrix(rp)
            torch.testing.assert_close(-rotation[:, 2], roll_pitch_to_gvec(rp))
            height = solve_root_height_batch(self.fk.fk_solver, np.zeros((1, 29)), rp.numpy(), *samples)[0]
            data.qpos[:] = C.DEFAULT_QPOS
            data.qpos[2] = height
            data.qpos[3:7] = quat
            mujoco.mj_forward(model, data)
            q = torch.zeros(1, 29)
            _, _, positions, _, rotations, _ = self.fk.forward(q, q, rp, rp, torch.tensor([[height]]), torch.tensor([[height]]))
            ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in C.LINK_JOINT_NAMES_29]
            np.testing.assert_allclose(positions[0].numpy(), data.xpos[ids], atol=2e-6)
            np.testing.assert_allclose(rotations[0].numpy(), data.xmat[ids].reshape(-1, 3, 3), atol=2e-6)
            soles = []
            for name, points in zip(foot_names, samples):
                geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
                body_id = model.geom_bodyid[geom_id]
                soles.append(points[:, :3].numpy() @ data.xmat[body_id].reshape(3, 3).T + data.xpos[body_id])
            self.assertAlmostEqual(float(np.concatenate(soles)[:, 2].min()), 0., places=6)

    def test_fk_metrics_exclude_failed_environment_and_report_all_failed(self):
        traj = self.trajectory(4)
        state = torch.zeros(2, state_dim)
        extract_state(state, "root_height")[:] = traj.qpos[0, 2]
        extract_state(state, "qpos")[1, 3] = 1.
        args = NS(key_qpos_joints=None, key_qvel_joints=None, use_estimated_root_height=True, use_actual_root_state=False)
        metrics = calculate_policy_metrics(args, NS(compute_fk_loss=self.fk.forward), state, traj, torch.tensor([2, 2]), [], np.zeros((2, 29)), np.zeros((2, 2)), "cpu")
        self.assertEqual(metrics["gl_pos"][0].item(), 0.)
        self.assertGreater(metrics["gl_pos"][1].item(), 0.1)
        reduced = train_policy.reduce_successful_metrics(metrics, [False, True], [1, 1])
        self.assertEqual(reduced["gl_pos"].item(), 0.)
        all_failed = train_policy.reduce_successful_metrics(metrics, [True, True], [1, 1])
        self.assertTrue(all(torch.isnan(value) for value in all_failed.values()))
        # A failed environment containing NaN must not contaminate a successful one.
        masked = train_policy.reduce_successful_metrics({"x": torch.tensor([6., float("nan")])}, [False, True], [3, 3])
        self.assertEqual(masked["x"].item(), 2.)

    def test_model_logs_match_weighted_sample_and_time_mean(self):
        class ConstantModel(torch.nn.Module):
            history_len, ensemble_num = 1, 1
            def __init__(self):
                super().__init__()
                self.value = torch.nn.Parameter(torch.tensor(0.))
            def forward_members(self, history_state, history_action, action):
                return self.value.expand(1, action.shape[0], 1)
            def loss_members(self, predicted, target):
                error = (predicted - target).square().mean()
                return {"qpos": error, "qvel": error + 10.}

        for rollout in (1, 3):
            batches = []
            for batch_size, target in ((1, 0.), (3, 2.)):
                states = torch.full((batch_size, rollout + 1, 1), target)
                batches.append((states, torch.zeros_like(states)))
            for initialize in (True, False):
                model = ConstantModel()
                loader = [(s, s, a) for s, a in batches] if initialize else batches
                fn = train_model.train_init_epoch if initialize else train_model.train_finetune_epoch
                losses = fn(loader, model, torch.optim.SGD(model.parameters(), lr=0.), {"qpos": 2., "qvel": 0.}, "target", False, 0.8, "cpu")
                self.assertEqual(losses["target/qpos"].item(), 6.)
                self.assertEqual(losses["target/qvel"].item(), 0.)
                self.assertTrue(all(not loss.requires_grad for loss in losses.values()))

    def test_full_evaluation_reports_failure_and_saves_instantaneous_velocity(self):
        traj = self.trajectory(6)
        raw = NS(
            root_gyro=np.zeros((2, 3)), root_quat=np.tile([1., 0., 0., 0.], (2, 1)),
            joint_qpos=np.tile(C.DEFAULT_QPOS[7:], (2, 1)) + 0.1,
            joint_qvel=np.full((2, 29), 2.), root_height=np.full((2, 1), 0.8),
        )
        data = NS(qpos=np.tile(C.DEFAULT_QPOS, (2, 1)))
        sim = NS(
            reset=lambda **kwargs: (data, raw), step=lambda *args: (data, raw),
            _info={"torque": np.zeros((2, 29)), "force": np.zeros((2, 2)), "fall": np.zeros(2, dtype=bool)},
        )
        model = NS(eval=lambda: None, compute_fk_loss=self.fk.forward)
        policy = build_torch_policy_network(148, C.actor_joint_num, [16])
        with tempfile.TemporaryDirectory() as tmp:
            args = NS(**(self.config["common"] | self.config["policy_training"]))
            args.exp, args.save_dir, args.num_envs = tmp, "eval", 2
            args.log_performance = False
            for failure in ("none", "low_height", "already_reset"):
                fallen = failure != "none"
                data.qpos[:, 2] = 0.1 if failure == "low_height" else 0.8
                sim._info["fall"][:] = failure == "already_reset"
                result = train_policy.evaluate_epoch(args, sim, policy, model, traj, None, C.actor_joint_ids, self.fk, "cpu")
                self.assertEqual(result["policy/success_rate"], 0. if fallen else 1.)
                self.assertEqual(result["policy/fall"], 1. if fallen else 0.)
                if fallen:
                    self.assertTrue(torch.isnan(result["policy/total_loss"]))
                else:
                    self.assertAlmostEqual(result["policy/qpos"].item(), 0.1, places=6)
                with np.load(Path(tmp) / "eval/clean_trajectory.npz") as saved:
                    np.testing.assert_allclose(extract_state(saved["state"], "qvel"), 2.)

    def test_model_skips_empty_round_then_initializes_and_finetunes(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.model_args()
            args.exp = tmp
            args.target = ["unused.pkl"]
            args.save_dir = "round1"
            args.init_num_epochs = args.finetune_num_epochs = 1
            args.rollout_length = 2
            args.mini_batch_size = args.mini_batch_num = 2
            args.model_lr_decay = 0.5
            with patch("train_model.prepare_replay_buffer", return_value=self.replay(3)), patch("train_model.ensure_wandb_run"):
                self.assertIsNone(train_model.train_model_init(args, self.fk))
            self.assertFalse((Path(tmp) / "round1").exists())
            with patch("train_model.prepare_replay_buffer", return_value=self.replay(8)), patch("train_model.ensure_wandb_run"):
                args.save_dir = "round2"
                args.model_path = train_model.train_model_init(args, self.fk)
                args.save_dir = "round3"
                path = train_model.train_model_finetune(args, self.fk)
            checkpoint = torch.load(Path(path) / "model.pth", map_location="cpu")
            self.assertEqual(checkpoint["num_updates"], 2)
            self.assertTrue(all(s["step"] == 4 for s in checkpoint["optimizer_state_dict"]["state"].values()))
            self.assertAlmostEqual(checkpoint["optimizer_state_dict"]["param_groups"][0]["lr"], args.model_learning_rate * 0.25)

    def test_policy_no_updates_does_not_evaluate_or_save(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_args = self.model_args()
            model = HistoryModelEnsemble(model_args, self.fk)
            torch.save({"model_state_dict": model.state_dict()}, Path(tmp) / "model.pth")
            model_args.target = ["unused.pkl"]
            (Path(tmp) / "args.json").write_text(json.dumps(vars(model_args)))
            args = NS(**(self.config["common"] | self.config["policy_training"]))
            args.exp, args.save_dir, args.model_path = tmp, "policy", tmp
            args.policy_hidden_layers = [16]
            args.log_performance = False
            args.eval_flag = True
            args.policy_path = args.original_policy_path = str(Path(tmp) / "seed.pth")
            policy = build_torch_policy_network(args.policy_num_obs, C.actor_joint_num, [16])
            torch.save(policy.state_dict(), args.policy_path)
            with patch("train_policy.ensure_wandb_run"), patch("train_policy.load_trajectory_torch", return_value=self.trajectory(8)), patch("train_policy.preprocess_trajectory", side_effect=lambda traj, *a: traj), patch("train_policy.prepare_replay_buffer", return_value=self.replay(3)), patch("train_policy.evaluate_epoch") as evaluate:
                self.assertIsNone(train_policy.train_policy(args, None, self.fk))
                evaluate.assert_not_called()
            self.assertFalse((Path(tmp) / "policy").exists())

    def test_actual_fk_policy_updates_for_both_ensemble_modes(self):
        from torch_optimizer import RAdam
        for aggregation in ("mean_state", "member_mean"):
            torch.manual_seed(7)
            np.random.seed(7)
            model = HistoryModelEnsemble(self.model_args(), self.fk).requires_grad_(False).eval()
            args = NS(**(self.config["common"] | self.config["policy_training"]))
            args.model_ensemble_loss_aggregation = aggregation
            args.mini_batch_num, args.mini_batch_size = 2, 2
            args.min_rollout_length, args.max_rollout_length = 2, 4
            args.eval_flag = args.log_performance = False
            args.loss_weights = {"qpos": 1., "rp": 1., "gl_pos": 1., "gl_rot": 1., "smoothness": 1.}
            policy = build_torch_policy_network(148, C.actor_joint_num, [16])
            original = copy.deepcopy(policy).requires_grad_(False)
            optimizer = RAdam(policy.parameters(), lr=1e-4)
            scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=1.)
            before = next(policy.parameters()).detach().clone()
            losses, updates = train_policy.train_epoch(args, self.trajectory(20), policy, original, model, self.replay(15), optimizer, scheduler, 2, args.loss_weights, C.actor_joint_ids, "cpu", 0)
            self.assertEqual(updates, 2)
            self.assertFalse(torch.equal(before, next(policy.parameters())))
            self.assertTrue(all(torch.isfinite(value) for value in losses.values()))
            self.assertTrue(all(torch.isfinite(p).all() and torch.isfinite(p.grad).all() for p in policy.parameters()))


if __name__ == "__main__":
    unittest.main()
