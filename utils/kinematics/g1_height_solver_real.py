import numpy as np
import mujoco

from .g1_fk_optimized import G1FKFast
from .g1_height_solver import (
    G1HeightSolver,
    make_homogeneous_points,
    reduce_support_points,
    solve_root_height_batch,
)


LEFT_FOOT_BODY_NAME = "left_ankle_roll_link"
RIGHT_FOOT_BODY_NAME = "right_ankle_roll_link"

__all__ = [
    "G1HeightSolverReal",
    "LEFT_FOOT_BODY_NAME",
    "RIGHT_FOOT_BODY_NAME",
    "get_foot_sole_samples",
    "solve_root_height_batch",
]


def _quat_to_matrix(quat):
    mat = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(mat, np.asarray(quat, dtype=np.float64))
    return mat.reshape(3, 3).astype(np.float32)


def _find_mesh_geom_id(model, body_name, mesh_name):
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
        raise ValueError(f"Body '{body_name}' not found.")

    mesh_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, mesh_name)
    if mesh_id < 0:
        raise ValueError(f"Mesh '{mesh_name}' not found.")

    for geom_id in range(model.ngeom):
        if model.geom_bodyid[geom_id] != body_id:
            continue
        if int(model.geom_type[geom_id]) != int(mujoco.mjtGeom.mjGEOM_MESH):
            continue
        if model.geom_dataid[geom_id] == mesh_id:
            return geom_id, mesh_id

    raise ValueError(f"Mesh geom for body '{body_name}' and mesh '{mesh_name}' not found.")


def _body_local_mesh_vertices(model, body_name, mesh_name):
    geom_id, mesh_id = _find_mesh_geom_id(model, body_name, mesh_name)
    vert_begin = model.mesh_vertadr[mesh_id]
    vert_end = vert_begin + model.mesh_vertnum[mesh_id]
    vertices = np.asarray(model.mesh_vert[vert_begin:vert_end], dtype=np.float32)

    mesh_rot = _quat_to_matrix(model.mesh_quat[mesh_id])
    geom_rot = _quat_to_matrix(model.geom_quat[geom_id])

    vertices = (mesh_rot @ vertices.T).T + np.asarray(model.mesh_pos[mesh_id], dtype=np.float32)
    vertices = (geom_rot @ vertices.T).T + np.asarray(model.geom_pos[geom_id], dtype=np.float32)
    return vertices


def get_foot_sole_samples(model, body_name, threshold=0.002, max_points=None):
    vertices = _body_local_mesh_vertices(model, body_name, body_name)
    min_z = float(np.min(vertices[:, 2]))
    sole_vertices = vertices[vertices[:, 2] <= (min_z + threshold)]
    if len(sole_vertices) == 0:
        raise ValueError(f"No sole vertices found for body '{body_name}'.")

    sole_vertices = reduce_support_points(sole_vertices, max_points=max_points)
    return make_homogeneous_points(sole_vertices)


class G1HeightSolverReal(G1HeightSolver):
    @classmethod
    def from_model(cls, model, device="cpu", threshold=0.002, max_points=None):
        fk_solver = G1FKFast(device=device)
        left_foot_samples = get_foot_sole_samples(
            model, LEFT_FOOT_BODY_NAME, threshold=threshold, max_points=max_points
        )
        right_foot_samples = get_foot_sole_samples(
            model, RIGHT_FOOT_BODY_NAME, threshold=threshold, max_points=max_points
        )
        return cls(fk_solver, left_foot_samples, right_foot_samples, device=device)

    @classmethod
    def from_xml_path(cls, xml_path, device="cpu", threshold=0.002, max_points=None):
        return cls.from_model(
            mujoco.MjModel.from_xml_path(xml_path),
            device=device,
            threshold=threshold,
            max_points=max_points,
        )
