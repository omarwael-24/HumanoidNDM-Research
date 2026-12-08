import unittest

import jax.numpy as jnp
import numpy as np

from sim_mjx import ParallelSimG1TrackingMJX
from train_policy import deterministic_eval_context


class DynamicRandomizationTests(unittest.TestCase):
    def make_sim(self, enabled):
        return ParallelSimG1TrackingMJX(
            xml_path="storage/assets/unitree_g1/scene_mjx_track.xml",
            modified_items={"friction": 1.0},
            traj_path="storage/mocap/leg_balance.npz",
            num_envs=1,
            num_save_envs=1,
            headless=True,
            episode_length=20,
            enable_dynamic_dr=enabled,
        )

    def test_first_episode_and_deterministic_eval(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                sim = self.make_sim(enabled)
                runs = []
                for _ in range(2):
                    with deterministic_eval_context(sim):
                        data, state = sim.reset()
                        gains = {
                            name: np.array(sim._info[name], copy=True)
                            for name in (
                                "dr_kp_scale",
                                "dr_kd_scale",
                                "dr_rfi_lim_scale",
                            )
                        }
                        data, state = sim.step(data, state.ref_joint_qpos.copy())
                        runs.append((gains, state.joint_qpos.copy()))
                        self.assertTrue(np.isfinite(state.joint_qpos).all())
                for name, values in runs[0][0].items():
                    np.testing.assert_allclose(values, runs[1][0][name])
                    neutral = 0.0 if name == "dr_rfi_lim_scale" else 1.0
                    if enabled:
                        self.assertFalse(np.allclose(values, neutral))
                    else:
                        np.testing.assert_allclose(values, neutral)
                np.testing.assert_allclose(runs[0][1], runs[1][1])

    def test_explicit_reset_resamples_gains(self):
        sim = self.make_sim(True)
        sim.reset()
        before = np.array(sim._info["dr_kp_scale"], copy=True)
        sim.reset_to_traj_steps([3])
        self.assertFalse(np.allclose(before, sim._info["dr_kp_scale"]))

    def test_vectorized_randomization_updates_all_environments(self):
        # Exercise MJX gain sampling without compiling an entire physics rollout.
        sim = self.make_sim(True)
        sim.use_cpu_mujoco = False
        sim.num_envs = 2
        sim._info["dr_kp_scale"] = jnp.ones((2, sim.joint_num))
        sim._info["dr_kd_scale"] = jnp.ones((2, sim.joint_num))
        sim._info["dr_rfi_lim_scale"] = jnp.zeros((2, sim.joint_num))
        sim._reset_dynamic_dr()
        for env in range(2):
            self.assertFalse(np.allclose(sim._info["dr_kp_scale"][env], 1.0))
            self.assertFalse(np.allclose(sim._info["dr_kd_scale"][env], 1.0))
            self.assertTrue(
                np.all(np.asarray(sim._info["dr_rfi_lim_scale"][env]) > 0.0)
            )


if __name__ == "__main__":
    unittest.main()
