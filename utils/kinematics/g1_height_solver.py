import numpy as np
import torch

from utils.g1_tracking_constants import DEFAULT_QPOS
from utils.math import roll_pitch_to_matrix


ROOT_POS_DEFAULT_Z = 0.793


def make_homogeneous_points(points):
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Expected points with shape (N, 3).")

    ones = np.ones((points.shape[0], 1), dtype=np.float32)
    return torch.from_numpy(np.concatenate([points, ones], axis=1))


def reduce_support_points(points, max_points=None):
    points = np.asarray(points, dtype=np.float32)
    if max_points is None or len(points) <= max_points:
        return points

    angles = np.linspace(0.0, 2.0 * np.pi, num=max_points, endpoint=False, dtype=np.float32)
    directions = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    scores = points[:, :2] @ directions.T

    selected_indices = []
    for direction_idx in range(scores.shape[1]):
        point_idx = int(np.argmax(scores[:, direction_idx]))
        if point_idx not in selected_indices:
            selected_indices.append(point_idx)

    if len(selected_indices) < max_points:
        for point_idx in np.argsort(points[:, 2], kind="stable"):
            point_idx = int(point_idx)
            if point_idx not in selected_indices:
                selected_indices.append(point_idx)
            if len(selected_indices) >= max_points:
                break

    return points[selected_indices]


def solve_root_height_batch(
    fk_solver,
    qpos_diff_numpy,
    rp_numpy,
    l_foot_samples,
    r_foot_samples,
    device="cpu",
    *,
    pelvis_mjcf_z=ROOT_POS_DEFAULT_Z,
    default_qpos_joints=None,
):
    """Compute the minimum pelvis height that keeps the sampled sole points on the ground."""
    device = torch.device(device)
    q_diff = torch.as_tensor(qpos_diff_numpy, dtype=torch.float32, device=device)
    rp = torch.as_tensor(rp_numpy, dtype=torch.float32, device=device)
    l_foot_samples = torch.as_tensor(l_foot_samples, dtype=torch.float32, device=device)
    r_foot_samples = torch.as_tensor(r_foot_samples, dtype=torch.float32, device=device)

    if q_diff.ndim != 2 or q_diff.shape[1] != len(DEFAULT_QPOS[7:]):
        raise ValueError("Expected qpos_diff_numpy with shape (B, 29).")
    if rp.ndim != 2 or rp.shape[1] != 2:
        raise ValueError("Expected rp_numpy with shape (B, 2).")

    if default_qpos_joints is None:
        default_qpos_joints = torch.as_tensor(DEFAULT_QPOS[7:], dtype=torch.float32, device=device)
    else:
        default_qpos_joints = torch.as_tensor(default_qpos_joints, dtype=torch.float32, device=device)

    pelvis_origin = torch.tensor([0.0, 0.0, pelvis_mjcf_z], dtype=torch.float32, device=device).view(1, 1, 3)

    with torch.no_grad():
        fk_output = fk_solver.forward(q_diff + default_qpos_joints)
        t_l_ankle = fk_output["left_ankle_roll_link"].get_matrix()
        t_r_ankle = fk_output["right_ankle_roll_link"].get_matrix()

        p_l_pts_mjcf = torch.matmul(t_l_ankle, l_foot_samples.T).transpose(1, 2)[:, :, :3]
        p_r_pts_mjcf = torch.matmul(t_r_ankle, r_foot_samples.T).transpose(1, 2)[:, :, :3]

        v_l = pelvis_origin - p_l_pts_mjcf
        v_r = pelvis_origin - p_r_pts_mjcf

        r_root = roll_pitch_to_matrix(rp)

        v_l_rot = torch.matmul(r_root.unsqueeze(1), v_l.unsqueeze(-1)).squeeze(-1)
        v_r_rot = torch.matmul(r_root.unsqueeze(1), v_r.unsqueeze(-1)).squeeze(-1)

        h_l = torch.max(v_l_rot[:, :, 2], dim=1).values
        h_r = torch.max(v_r_rot[:, :, 2], dim=1).values
        calc_h = torch.max(h_l, h_r)

    return calc_h.cpu().numpy()


class G1HeightSolver:
    def __init__(self, fk_solver, left_foot_samples, right_foot_samples, device="cpu"):
        self.device = torch.device(device)
        self.fk_solver = fk_solver
        self.left_foot_samples = torch.as_tensor(left_foot_samples, dtype=torch.float32, device=self.device)
        self.right_foot_samples = torch.as_tensor(right_foot_samples, dtype=torch.float32, device=self.device)
        self.default_qpos_joints = torch.as_tensor(DEFAULT_QPOS[7:], dtype=torch.float32, device=self.device)

    def solve(self, qpos_diff_numpy, rp_numpy):
        return solve_root_height_batch(
            self.fk_solver,
            qpos_diff_numpy,
            rp_numpy,
            self.left_foot_samples,
            self.right_foot_samples,
            device=self.device,
            default_qpos_joints=self.default_qpos_joints,
        )
