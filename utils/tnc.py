import torch

from utils.network.model import original_state_info


QPOS_START, QPOS_END = original_state_info["qpos"]
ANCHOR_SEED = 0
ANCHOR_EPS = 1e-12


def _build_direction_anchors(direction_bin_count, point_dim, device, dtype):
    generator = torch.Generator(device="cpu")
    generator.manual_seed(ANCHOR_SEED)
    anchors = torch.randn(direction_bin_count, point_dim, generator=generator, dtype=torch.float32)
    anchors = anchors / torch.clamp(torch.norm(anchors, dim=-1, keepdim=True), min=ANCHOR_EPS)
    return anchors.to(device=device, dtype=dtype)


def compute_tnc_curve(
    clean_states,
    clean_actions,
    buffer_states,
    buffer_actions,
    radius,
    radius_bin_count,
    direction_bin_count,
    device,
):
    if radius <= 0:
        raise ValueError(f"radius must be positive, got {radius}")
    if radius_bin_count <= 0:
        raise ValueError(f"radius_bin_count must be positive, got {radius_bin_count}")
    if direction_bin_count <= 0:
        raise ValueError(f"direction_bin_count must be positive, got {direction_bin_count}")

    clean_qpos = clean_states[..., QPOS_START:QPOS_END].to(device)
    buffer_qpos = buffer_states[..., QPOS_START:QPOS_END].to(device)
    clean_actions = clean_actions.to(device=device, dtype=clean_qpos.dtype)
    buffer_actions = buffer_actions.to(device=device, dtype=buffer_qpos.dtype)

    if clean_actions.shape[:2] != clean_qpos.shape[:2]:
        raise ValueError(
            f"clean_actions leading dimensions must match clean_states, "
            f"got {clean_actions.shape[:2]} vs {clean_qpos.shape[:2]}"
        )
    if buffer_actions.shape[0] != buffer_qpos.shape[0]:
        raise ValueError(
            f"buffer_actions length must match buffer_states, got {buffer_actions.shape[0]} vs {buffer_qpos.shape[0]}"
        )

    # TNC distance is computed directly in the raw qpos+action space.
    clean_points = torch.cat([clean_qpos, clean_actions], dim=-1)
    buffer_points = torch.cat([buffer_qpos, buffer_actions], dim=-1)
    direction_anchors = _build_direction_anchors(
        direction_bin_count,
        clean_points.shape[-1],
        device,
        clean_points.dtype,
    )

    tnc_values = []
    for step in range(clean_points.shape[0]):
        centers = clean_points[step]
        step_buffer_points = buffer_points
        query_scores = []
        for center in centers:
            deltas = step_buffer_points - center.unsqueeze(0)
            distances = torch.norm(deltas, dim=-1)
            within_radius_mask = distances <= radius

            occupancy = torch.zeros(
                radius_bin_count,
                direction_bin_count,
                dtype=torch.bool,
                device=device,
            )
            if torch.any(within_radius_mask):
                valid_deltas = deltas[within_radius_mask]
                valid_distances = distances[within_radius_mask]
                radial_idx = torch.clamp(
                    torch.floor(valid_distances / radius * radius_bin_count).long(),
                    max=radius_bin_count - 1,
                )

                normalized_deltas = valid_deltas / torch.clamp(valid_distances.unsqueeze(-1), min=ANCHOR_EPS)
                direction_idx = torch.matmul(normalized_deltas, direction_anchors.T).argmax(dim=-1)
                occupancy[radial_idx, direction_idx] = True

            query_scores.append(occupancy.float().mean())

        tnc_values.append(torch.stack(query_scores).mean())

    tnc_curve = torch.stack(tnc_values)
    tnc_mean = tnc_curve.mean()
    return tnc_curve, tnc_mean


def clip_tnc_step_weights(step_weights, lower_percentile=10.0, upper_percentile=90.0):
    if not 0.0 <= lower_percentile <= 100.0:
        raise ValueError(f"lower_percentile must be in [0, 100], got {lower_percentile}")
    if not 0.0 <= upper_percentile <= 100.0:
        raise ValueError(f"upper_percentile must be in [0, 100], got {upper_percentile}")
    if lower_percentile > upper_percentile:
        raise ValueError(
            f"lower_percentile must be <= upper_percentile, got {lower_percentile} > {upper_percentile}"
        )

    weights = step_weights.reshape(-1)
    if weights.numel() == 0:
        raise ValueError("step_weights must not be empty")

    lower = torch.quantile(weights, lower_percentile / 100.0)
    upper = torch.quantile(weights, upper_percentile / 100.0)
    return torch.clamp(weights, min=lower, max=upper)


def compute_weighted_tnc_mean(
    tnc_curve,
    step_weights,
    lower_percentile=10.0,
    upper_percentile=90.0,
):
    weights = step_weights.to(device=tnc_curve.device, dtype=tnc_curve.dtype).reshape(-1)
    if weights.shape[0] != tnc_curve.shape[0]:
        raise ValueError(
            f"step_weights length must match tnc_curve length, got {weights.shape[0]} vs {tnc_curve.shape[0]}"
        )

    clipped_weights = clip_tnc_step_weights(weights, lower_percentile, upper_percentile)
    weight_sum = clipped_weights.sum()
    if weight_sum <= ANCHOR_EPS:
        return tnc_curve.mean(), clipped_weights

    weighted_mean = torch.sum(tnc_curve.reshape(-1) * clipped_weights) / weight_sum
    return weighted_mean, clipped_weights
