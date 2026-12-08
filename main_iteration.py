import copy
import argparse
import json
import os
import warnings
warnings.filterwarnings("ignore")

from play_tracking_parallel import play
from train_model import train_model_finetune, train_model_init
from train_policy import train_policy
from sim_mjx import ParallelSimG1TrackingMJX
from utils.fft_tnc_scheduler import FftTncScheduler, get_fft_scheduler_bootstrap_rounds
from utils.kinematics.g1_kinematics import G1Kinematics
from utils.g1_tracking_constants import LINK_JOINT_NAMES_29
from utils.wandb_utils import ensure_wandb_run, finish_wandb_run
import torch

def deep_merge(target, source, depth=0):
    MAX_DEEP_MERGE_DEPTH = 1

    for key, value in source.items():
        if key not in target:
            raise KeyError(
                f"Configuration key '{key}' from source not found in target. "
            )
        if depth <= MAX_DEEP_MERGE_DEPTH:
            if isinstance(target[key], dict) and isinstance(value, dict):
                deep_merge(target[key], value, depth + 1)
            else:
                target[key] = value
        else:
            target[key] = value
    return target


def process_config(main_args, base_config_dict, task_config_dict):
    # overwrite base config with task config
    base_config_dict = deep_merge(base_config_dict, task_config_dict)

    # convert base config to args
    common_args = argparse.Namespace(**base_config_dict["common"])
    base_data_collection_args = argparse.Namespace(**base_config_dict["data_collection"])
    base_model_training_args = argparse.Namespace(**base_config_dict["model_training"])
    base_policy_training_args = argparse.Namespace(**base_config_dict["policy_training"])

    # overwrite common args with main args
    common_args.exp = main_args.exp

    # copy common args to data_collection, model_training and policy_training
    for attr_name, attr_value in vars(common_args).items():
        copied_value = copy.deepcopy(attr_value)
        setattr(base_data_collection_args, attr_name, copied_value)
        setattr(base_model_training_args, attr_name, copied_value)
        setattr(base_policy_training_args, attr_name, copied_value)

    return base_data_collection_args, base_model_training_args, base_policy_training_args


def modify_data_collection_args(base_data_collection_args, iteration, onnx_path):
    data_collection_args = copy.deepcopy(base_data_collection_args)
    data_collection_args.save_dir = base_data_collection_args.save_dir + "/round" + str(iteration)
    data_collection_args.onnx_path = onnx_path

    return data_collection_args


def modify_model_training_args(base_model_training_args, base_data_collection_args, iteration, model_path):
    model_training_args = copy.deepcopy(base_model_training_args)

    data_dir = os.path.join("storage/logs", base_data_collection_args.exp, base_data_collection_args.save_dir)
    first_buffer_round = max(1, iteration - base_model_training_args.buffer_episodes + 1)
    buffer_rounds = range(first_buffer_round, iteration + 1)
    traj_paths = [
        os.path.join(data_dir, f"round{round_idx}", "trajectory.pkl")
        for round_idx in buffer_rounds
    ]
    model_training_args.target = traj_paths
    model_training_args.model_path = model_path
    model_training_args.save_dir = base_model_training_args.save_dir + "/round" + str(iteration)

    return model_training_args


def modify_policy_training_args(base_policy_training_args, iteration, model_path, policy_path, policy_update_idx):
    policy_training_args = copy.deepcopy(base_policy_training_args)
    policy_training_args.model_path = model_path
    policy_training_args.policy_path = policy_path
    policy_training_args.save_dir = base_policy_training_args.save_dir + "/round" + str(iteration)
    regular_eval = (policy_update_idx - 1) % base_policy_training_args.eval_interval == 0
    bootstrap_end_eval = (
        base_policy_training_args.tnc["use_freq_scheduler"]
        and iteration == get_fft_scheduler_bootstrap_rounds(base_policy_training_args)
    )
    policy_training_args.eval_flag = regular_eval or bootstrap_end_eval

    return policy_training_args


def get_clean_trajectory_path(policy_training_args):
    return os.path.join("storage/logs", policy_training_args.exp, policy_training_args.save_dir, "clean_trajectory.npz")


def get_saved_traj_paths(base_data_collection_args, iteration):
    data_dir = os.path.join("storage/logs", base_data_collection_args.exp, base_data_collection_args.save_dir)
    return [
        os.path.join(data_dir, f"round{i}", "trajectory.pkl")
        for i in range(1, iteration + 1)
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", type=str, required=True, help="Experiment name")
    parser.add_argument("--base_config_file", type=str, default="config/iteration/base.json", help="Base config")
    parser.add_argument("--config_file", type=str, default="config/iteration/one_leg_dance-friction03_qpos.json", help="Overwrite base config")
    parser.add_argument("--iteration_num", type=int, default=201, help="Number of iteration rounds")
    args = parser.parse_args()

    with open(args.base_config_file, 'r') as f:
        base_config_dict = json.load(f)
    with open(args.config_file, 'r') as f:
        task_config_dict = json.load(f)
    base_data_collection_args, base_model_training_args, base_policy_training_args = process_config(args, base_config_dict, task_config_dict)

    ensure_wandb_run(base_model_training_args)
    try:
        g1_kinematics = G1Kinematics(LINK_JOINT_NAMES_29, device="cuda" if torch.cuda.is_available() else "cpu")
        # separate simulator initialization to save time
        data_collection_sim = ParallelSimG1TrackingMJX(
            xml_path=base_data_collection_args.xml_path,
            modified_items=base_data_collection_args.modified_items,
            traj_path=base_data_collection_args.traj_path,
            num_envs=base_data_collection_args.num_envs,
            num_save_envs = base_data_collection_args.num_save_envs,
            episode_length=base_data_collection_args.episode_length,
            headless=base_data_collection_args.headless,
            enable_dynamic_dr=base_data_collection_args.enable_dynamic_dr,
            rp_termination_threshold=base_data_collection_args.rp_termination_threshold,
            random_reset=base_data_collection_args.random_reset,
            reset_noise=base_data_collection_args.reset_noise,
            dynamic_noise=base_data_collection_args.dynamic_noise,
            freq_noise_scale_range=base_data_collection_args.freq_noise_scale_range,
            low_freq_cutoff_hz=base_data_collection_args.low_freq_cutoff_hz
        )
        policy_training_sim = ParallelSimG1TrackingMJX(
            xml_path=base_policy_training_args.xml_path,
            modified_items=base_policy_training_args.modified_items,
            traj_path=base_policy_training_args.traj_path,
            num_envs=base_policy_training_args.num_envs,
            num_save_envs = base_policy_training_args.num_envs,
            headless=base_policy_training_args.headless,
            enable_dynamic_dr=base_policy_training_args.enable_dynamic_dr,
            rp_termination_threshold=10,
            dynamic_noise=base_policy_training_args.dynamic_noise,
        ) if base_policy_training_args.num_envs > 0 else None

        fft_scheduler = FftTncScheduler(base_policy_training_args)
        mjx_data, state = data_collection_sim.reset(interval_start=True, max_start=data_collection_sim.traj_length - 1)
        iteration_num = args.iteration_num
        model_path = base_model_training_args.model_path if base_model_training_args.train_with_base_model else None
        policy_path = base_policy_training_args.policy_path
        onnx_path = base_data_collection_args.onnx_path
        policy_updates = 0
        # start iteration
        for it in range(1, iteration_num + 1):
            print(f"--- Starting Iteration Round {it}/{iteration_num} ---")

            # 1. Data Collection
            print(f"[Round {it}] Step 1/3: Starting Data Collection (play)...")
            data_collection_args = modify_data_collection_args(base_data_collection_args, it, onnx_path)
            if base_policy_training_args.tnc["use_freq_scheduler"]:
                fft_scheduler.begin_iteration(
                    it,
                    data_collection_args,
                    data_collection_sim,
                    mjx_data,
                )
            print(
                f"[Round {it}] Data Collection freq_noise_scale_range: "
                f"{data_collection_args.freq_noise_scale_range}"
            )
            mjx_data = play(data_collection_args, data_collection_sim, mjx_data, g1_kinematics)
            print(f"[Round {it}] Step 1/3: Data Collection completed.")

            # 2. Model Training
            print(f"[Round {it}] Step 2/3: Starting Model Training (train_model)...")
            model_training_args = modify_model_training_args(base_model_training_args, base_data_collection_args, it, model_path)
            if model_path is None:
                if int(model_training_args.init_num_epochs) <= 0:
                    model_training_args.init_num_epochs = int(model_training_args.finetune_num_epochs)
                trained_model_path = train_model_init(model_training_args, g1_kinematics)
            else:
                trained_model_path = train_model_finetune(model_training_args, g1_kinematics)
            if trained_model_path is None:
                print(f"[Round {it}] Training skipped; continue collecting data. Latest trained parameters retained.")
                continue
            model_path = trained_model_path
            print(f"[Round {it}] Step 2/3: Model Training completed.")

            # 3. Policy Training
            if it > base_policy_training_args.warmup_episodes:
                print(f"[Round {it}] Step 3/3: Starting Policy Training (train_policy)...")
                policy_training_args = modify_policy_training_args(
                    base_policy_training_args, it, model_path, policy_path, policy_updates + 1,
                )
                trained_policy_paths = train_policy(policy_training_args, policy_training_sim, g1_kinematics)
                if trained_policy_paths is None:
                    print(f"[Round {it}] Policy training skipped; latest trained policy retained.")
                    continue
                policy_path, onnx_path = trained_policy_paths
                policy_updates += 1
                if base_policy_training_args.tnc["use_freq_scheduler"]:
                    clean_trajectory_path = get_clean_trajectory_path(policy_training_args)
                    buffer_paths = get_saved_traj_paths(base_data_collection_args, it)
                    fft_scheduler.update_after_iteration(
                        it,
                        policy_training_args,
                        clean_trajectory_path,
                        buffer_paths,
                    )
                print(f"[Round {it}] Step 3/3: Policy Training completed.")

            print(f"--- Iteration Round {it}/{iteration_num} Finished ---\n")
    finally:
        finish_wandb_run()
