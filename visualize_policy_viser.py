import argparse
import time
from pathlib import Path

import mujoco
import numpy as np
import viser

from sim_mjx import ParallelSimG1TrackingMJX
from utils import g1_tracking_constants as consts
from utils.network.policy import PolicyTracking

XML_PATH = Path(__file__).parent / "storage/assets/unitree_g1/scene_mjx_track.xml"


def add_robot(server, model, data):
    handles = []
    for geom_id in range(model.ngeom):
        if model.geom_type[geom_id] != mujoco.mjtGeom.mjGEOM_MESH:
            continue

        mesh_id = model.geom_dataid[geom_id]
        vert_start = model.mesh_vertadr[mesh_id]
        face_start = model.mesh_faceadr[mesh_id]
        rgba = model.geom_rgba[geom_id]
        handle = server.scene.add_mesh_simple(
            f"/robot/geom_{geom_id}",
            vertices=model.mesh_vert[
                vert_start : vert_start + model.mesh_vertnum[mesh_id]
            ],
            faces=model.mesh_face[
                face_start : face_start + model.mesh_facenum[mesh_id]
            ],
            color=tuple((rgba[:3] * 255).astype(np.uint8)),
            side="double",
        )
        handles.append((geom_id, handle))

    update_robot(server, data, handles)
    return handles


def update_robot(server, data, handles):
    quat = np.empty(4)
    with server.atomic():
        for geom_id, handle in handles:
            mujoco.mju_mat2Quat(quat, data.geom_xmat[geom_id])
            handle.position = data.geom_xpos[geom_id]
            handle.wxyz = quat.copy()


def main(policy_path, npz_path):
    policy_path = Path(policy_path).resolve()
    npz_path = Path(npz_path).resolve()
    if not policy_path.is_file():
        raise FileNotFoundError(f"Policy not found: {policy_path}")
    if not npz_path.is_file():
        raise FileNotFoundError(f"Trajectory not found: {npz_path}")

    sim = ParallelSimG1TrackingMJX(
        xml_path=str(XML_PATH),
        modified_items={"KPs": np.asarray(consts.KPs).tolist()},
        traj_path=str(npz_path),
        num_envs=1,
        num_save_envs=0,
        headless=True,
    )
    data, state = sim.reset()
    policy = PolicyTracking(str(policy_path), num_envs=1)
    last_action = np.zeros((1, len(policy.actor_joint_ids)), dtype=np.float32)

    server = viser.ViserServer()
    server.scene.set_up_direction("+z")
    server.scene.add_grid("/floor", width=20.0, height=20.0)
    handles = add_robot(server, sim.mj_model, sim.mj_data)

    print("Open http://localhost:8080 (Ctrl+C to stop)")
    try:
        while True:
            start = time.perf_counter()
            _, _, motor_targets, action = policy.infer(
                state,
                last_action,
                sim._info["steps"],
                num_noisy_envs=0,
                obs_noise=0.0,
            )
            data, state = sim.step(data, motor_targets)
            last_action = np.where(
                np.asarray(sim._info["steps"])[:, None] == 1,
                0.0,
                action,
            )
            update_robot(server, sim.mj_data, handles)
            time.sleep(max(0.0, sim.ctrl_dt - (time.perf_counter() - start)))
    except KeyboardInterrupt:
        server.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize an ONNX policy with Viser.")
    parser.add_argument("policy_path")
    parser.add_argument("npz_path")
    args = parser.parse_args()
    main(args.policy_path, args.npz_path)
