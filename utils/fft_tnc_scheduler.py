import json
import math
import os

import numpy as np
import torch

from utils.replay_buffer import prepare_replay_buffer, select_recent_state_action_points
from utils.tnc import compute_tnc_curve, compute_weighted_tnc_mean
from utils.wandb_utils import log_metrics


def get_fft_scheduler_bootstrap_rounds(args):
    tnc = args.tnc
    return len(tnc["fft_scheduler_levels"]) * int(tnc["fft_scheduler_bootstrap_samples_per_level"])


def build_fft_scheduler_bootstrap_schedule(levels, samples_per_level):
    descending_levels = list(reversed(levels))
    schedule = []
    for sample_idx in range(samples_per_level):
        schedule.extend(descending_levels if sample_idx % 2 == 0 else levels)
    return schedule


def get_buffer_fft_level(buffer_path):
    args_path = os.path.join(os.path.dirname(buffer_path), "args.json")
    if not os.path.exists(args_path):
        return None

    with open(args_path, "r") as f:
        buffer_args = json.load(f)

    freq_noise_scale_range = buffer_args["freq_noise_scale_range"]
    if len(freq_noise_scale_range) != 2:
        return None
    if not math.isclose(float(freq_noise_scale_range[0]), float(freq_noise_scale_range[1])):
        return None
    return float(freq_noise_scale_range[0])


def group_buffer_paths_by_fft(buffer_paths, levels):
    grouped_paths = {level: [] for level in levels}
    for buffer_path in buffer_paths:
        fft_level = get_buffer_fft_level(buffer_path)
        if fft_level is None:
            continue
        for level in levels:
            if math.isclose(fft_level, level):
                grouped_paths[level].append(buffer_path)
                break
    return grouped_paths


def compute_tnc_from_clean_trajectory(args, clean_trajectory_path, buffer_paths):
    tnc = args.tnc
    clean_npz = np.load(clean_trajectory_path)
    clean_states = torch.from_numpy(clean_npz["state"]).float()
    clean_actions = torch.from_numpy(clean_npz["action"]).float()
    step_weights = torch.from_numpy(clean_npz["gl_pos_error"]).float()

    replay_buffer = prepare_replay_buffer(buffer_paths, "target")
    buffer_state_points, buffer_action_points, _ = select_recent_state_action_points(
        replay_buffer,
        tnc["recent_buffer_size"],
    )

    tnc_curve, tnc_mean = compute_tnc_curve(
        clean_states,
        clean_actions,
        torch.from_numpy(buffer_state_points).float(),
        torch.from_numpy(buffer_action_points).float(),
        tnc["radius"],
        tnc["radius_bin_count"],
        tnc["direction_bin_count"],
        torch.device("cpu"),
    )
    weighted_mean, weights = compute_weighted_tnc_mean(
        tnc_curve,
        step_weights,
        lower_percentile=10.0,
        upper_percentile=90.0,
    )

    return {
        "weighted_tnc": float(weighted_mean.item()),
        "unweighted_tnc": float(tnc_mean.item()),
        "weight_mean": float(weights.mean().item()),
    }


class FftTncScheduler:
    def __init__(self, args):
        tnc = args.tnc
        self.enabled = tnc["use_freq_scheduler"]
        self.levels = [float(level) for level in tnc["fft_scheduler_levels"]]
        self.bootstrap_samples_per_level = int(tnc["fft_scheduler_bootstrap_samples_per_level"])
        self.beta = float(tnc["fft_scheduler_beta"])
        self.switch_margin = float(tnc["fft_scheduler_switch_margin"])
        self.lower_noise_tolerance = float(tnc["fft_scheduler_lower_noise_tolerance"])
        self.score_window = int(tnc["fft_scheduler_score_window"])
        if not self.levels:
            raise ValueError("fft_scheduler_levels must not be empty")
        if self.levels != sorted(set(self.levels)):
            raise ValueError("fft_scheduler_levels must be strictly increasing")
        if self.bootstrap_samples_per_level <= 0:
            raise ValueError("fft_scheduler_bootstrap_samples_per_level must be positive")
        if self.score_window <= 0:
            raise ValueError("fft_scheduler_score_window must be positive")
        if self.score_window > self.bootstrap_samples_per_level:
            raise ValueError(
                "fft_scheduler_score_window must not exceed "
                "fft_scheduler_bootstrap_samples_per_level"
            )
        if self.beta < 0.0:
            raise ValueError("fft_scheduler_beta must be non-negative")
        if self.switch_margin < 0.0:
            raise ValueError("fft_scheduler_switch_margin must be non-negative")
        if self.lower_noise_tolerance < 0.0:
            raise ValueError("fft_scheduler_lower_noise_tolerance must be non-negative")
        self.bootstrap_schedule = build_fft_scheduler_bootstrap_schedule(
            self.levels,
            self.bootstrap_samples_per_level,
        )
        self.scores = {level: 0.0 for level in self.levels}
        self.counts = {level: 0 for level in self.levels}
        self.data_counts = {level: 0 for level in self.levels}
        self.raw_scores = {level: 0.0 for level in self.levels}
        self.weighted_tncs = {level: 0.0 for level in self.levels}
        self.current_fft = self.bootstrap_schedule[0]
        self.next_fft = self.current_fft
        self.latest_clean_trajectory_path = None

    def begin_iteration(
        self,
        iteration,
        data_collection_args,
        data_collection_sim,
        mjx_data,
    ):
        if not self.enabled:
            return data_collection_args.freq_noise_scale_range[0]

        if iteration <= len(self.bootstrap_schedule):
            self.current_fft = self.bootstrap_schedule[iteration - 1]
        else:
            self.current_fft = self.next_fft

        freq_noise_scale_range = [self.current_fft, self.current_fft]
        data_collection_args.freq_noise_scale_range = freq_noise_scale_range
        data_collection_sim.apply_freq_noise_scale_range(freq_noise_scale_range, mjx_data)
        # UCB counts arm pulls, not repeated evaluations of an arm's score.
        self.counts[self.current_fft] += 1
        return self.current_fft

    def update_after_iteration(self, iteration, args, clean_trajectory_path, buffer_paths):
        if not self.enabled:
            return self.current_fft

        has_current_eval = args.eval_flag and os.path.exists(clean_trajectory_path)
        if has_current_eval:
            self.latest_clean_trajectory_path = clean_trajectory_path
        if self.latest_clean_trajectory_path is None:
            return self.current_fft

        grouped_buffer_paths = group_buffer_paths_by_fft(buffer_paths, self.levels)
        for level in self.levels:
            self.data_counts[level] = min(len(grouped_buffer_paths[level]), self.score_window)

        levels_to_update = self.levels if has_current_eval else [self.current_fft]
        updated_results = {}
        for level in levels_to_update:
            tnc_result = self.update_score_for_level(
                args,
                level,
                self.latest_clean_trajectory_path,
                grouped_buffer_paths[level],
            )
            if tnc_result is not None:
                updated_results[level] = tnc_result

        ucbs = self.compute_ucb()
        selected_fft = self.select_next_fft(iteration, ucbs)
        self.next_fft = selected_fft

        metrics = {
            "fft_scheduler/current_fft": self.current_fft,
            "fft_scheduler/selected_fft": selected_fft,
            "fft_scheduler/updated_fft_count": len(updated_results),
        }
        current_result = updated_results.get(self.current_fft)
        if current_result is not None:
            metrics["fft_scheduler/weighted_tnc"] = current_result["weighted_tnc"]
            metrics["fft_scheduler/unweighted_tnc"] = current_result["unweighted_tnc"]
            metrics["fft_scheduler/weight_mean"] = current_result["weight_mean"]
            metrics["fft_scheduler/raw_score"] = current_result["raw_score"]
        for level in self.levels:
            suffix = self.level_name(level)
            metrics[f"fft_scheduler/score_{suffix}"] = self.scores[level]
            metrics[f"fft_scheduler/ucb_{suffix}"] = ucbs[level]
            metrics[f"fft_scheduler/count_{suffix}"] = self.counts[level]
            metrics[f"fft_scheduler/data_count_{suffix}"] = self.data_counts[level]
            metrics[f"fft_scheduler/raw_score_{suffix}"] = self.raw_scores[level]
            metrics[f"fft_scheduler/weighted_tnc_{suffix}"] = self.weighted_tncs[level]
        log_metrics(metrics, step=iteration)
        self.save_state(args.exp)

        current_tnc = self.weighted_tncs[self.current_fft]
        print(
            f"[Round {iteration}] FFT scheduler: current={self.current_fft:g}, "
            f"tnc={current_tnc:.6f}, next={selected_fft:g}"
        )
        return selected_fft

    def update_score_for_level(self, args, level, clean_trajectory_path, buffer_paths):
        recent_buffer_paths = buffer_paths[-self.score_window:]
        data_count = len(recent_buffer_paths)
        self.data_counts[level] = data_count
        if data_count == 0:
            return None

        tnc_result = compute_tnc_from_clean_trajectory(
            args,
            clean_trajectory_path,
            recent_buffer_paths,
        )
        raw_score = min(tnc_result["weighted_tnc"] * self.score_window / data_count, 1.0)
        self.scores[level] = raw_score
        self.raw_scores[level] = raw_score
        self.weighted_tncs[level] = tnc_result["weighted_tnc"]

        tnc_result["raw_score"] = raw_score
        tnc_result["data_count"] = data_count
        return tnc_result

    def compute_ucb(self):
        total_count = sum(self.counts.values())
        ucbs = {}
        for level in self.levels:
            if self.data_counts[level] == 0:
                ucbs[level] = -1.0
                continue
            exploration = self.beta * math.sqrt(math.log(total_count + 1.0) / (self.counts[level] + 1.0))
            ucbs[level] = self.scores[level] + exploration
        return ucbs

    def select_next_fft(self, iteration, ucbs):
        if iteration < len(self.bootstrap_schedule):
            return self.bootstrap_schedule[iteration]

        current_idx = self.levels.index(self.current_fft)
        allowed_indices = [idx for idx in [current_idx - 1, current_idx, current_idx + 1] if 0 <= idx < len(self.levels)]
        allowed_levels = [self.levels[idx] for idx in allowed_indices]

        allowed_levels = [level for level in allowed_levels if self.data_counts[level] > 0]
        if not allowed_levels:
            return self.current_fft
        best_level = max(allowed_levels, key=lambda level: ucbs[level])
        if self.data_counts[self.current_fft] == 0:
            return best_level

        best_score = max(self.scores[level] for level in allowed_levels)
        sufficient_levels = [
            level
            for level in allowed_levels
            if self.scores[level] >= best_score - self.lower_noise_tolerance
        ]
        preferred_level = min(sufficient_levels)
        if preferred_level < self.current_fft:
            return preferred_level
        if self.current_fft in sufficient_levels:
            return self.current_fft

        if ucbs[best_level] > ucbs[self.current_fft] + self.switch_margin:
            return best_level
        return self.current_fft

    def save_state(self, exp):
        save_dir = os.path.join("storage/logs", exp)
        os.makedirs(save_dir, exist_ok=True)
        state_path = os.path.join(save_dir, "fft_scheduler_state.json")
        state = {
            "levels": self.levels,
            "bootstrap_samples_per_level": self.bootstrap_samples_per_level,
            "bootstrap_rounds": len(self.bootstrap_schedule),
            "scores": {self.level_name(level): self.scores[level] for level in self.levels},
            "counts": {self.level_name(level): self.counts[level] for level in self.levels},
            "data_counts": {self.level_name(level): self.data_counts[level] for level in self.levels},
            "raw_scores": {self.level_name(level): self.raw_scores[level] for level in self.levels},
            "weighted_tncs": {self.level_name(level): self.weighted_tncs[level] for level in self.levels},
            "current_fft": self.current_fft,
            "next_fft": self.next_fft,
            "latest_clean_trajectory_path": self.latest_clean_trajectory_path,
            "lower_noise_tolerance": self.lower_noise_tolerance,
        }
        with open(state_path, "w") as f:
            json.dump(state, f, indent=4)

    @staticmethod
    def level_name(level):
        return str(int(level)) if float(level).is_integer() else str(level).replace(".", "p")
