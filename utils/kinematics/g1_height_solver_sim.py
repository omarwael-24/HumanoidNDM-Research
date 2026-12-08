import numpy as np
import mujoco

from .g1_fk_optimized import G1FKFast
from .g1_height_solver import G1HeightSolver, make_homogeneous_points, solve_root_height_batch


LEFT_FOOT_BOX_GEOM_NAME = "left_foot_box_collision"
RIGHT_FOOT_BOX_GEOM_NAME = "right_foot_box_collision"

__all__ = [
    "G1HeightSolverSim",
    "LEFT_FOOT_BOX_GEOM_NAME",
    "RIGHT_FOOT_BOX_GEOM_NAME",
    "get_foot_sole_samples",
    "solve_root_height_batch",
]


def _quat_to_matrix(quat):
    mat = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(mat, np.asarray(quat, dtype=np.float64))
    return mat.reshape(3, 3).astype(np.float32)


def get_foot_sole_samples(model, geom_name):
    geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
    if geom_id < 0:
        raise ValueError(f"Geom '{geom_name}' not found.")
    if int(model.geom_type[geom_id]) != int(mujoco.mjtGeom.mjGEOM_BOX):
        raise ValueError(f"Geom '{geom_name}' is not a box geom.")

    size = np.asarray(model.geom_size[geom_id], dtype=np.float32)
    pos = np.asarray(model.geom_pos[geom_id], dtype=np.float32)
    rot = _quat_to_matrix(model.geom_quat[geom_id])

    x_min, x_max = -size[0], size[0]
    y_min, y_max = -size[1], size[1]
    sole_z = -size[2]

    local_points = np.array([
        [x_min, y_min, sole_z],
        [x_min, y_max, sole_z],
        [x_max, y_min, sole_z],
        [x_max, y_max, sole_z],
        [0.0, 0.0, sole_z],
        [0.0, y_min, sole_z],
        [0.0, y_max, sole_z],
        [x_min, 0.0, sole_z],
        [x_max, 0.0, sole_z],
    ], dtype=np.float32)

    body_local_points = (rot @ local_points.T).T + pos
    return make_homogeneous_points(body_local_points)


class G1HeightSolverSim(G1HeightSolver):
    @classmethod
    def from_model(cls, model, device="cpu"):
        fk_solver = G1FKFast(device=device)
        left_foot_samples = get_foot_sole_samples(model, LEFT_FOOT_BOX_GEOM_NAME)
        right_foot_samples = get_foot_sole_samples(model, RIGHT_FOOT_BOX_GEOM_NAME)
        return cls(fk_solver, left_foot_samples, right_foot_samples, device=device)

    @classmethod
    def from_xml_path(cls, xml_path, device="cpu"):
        return cls.from_model(mujoco.MjModel.from_xml_path(xml_path), device=device)
