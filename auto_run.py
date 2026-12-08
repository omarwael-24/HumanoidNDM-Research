import os
import subprocess
import csv
import time
import argparse
from datetime import datetime
import concurrent.futures
import queue
import threading

# ================= 基础配置 =================
GPU_IDS = [0, 1, 2, 3, 4, 5, 6]  # 限制使用的GPU编号
NUM_SEEDS = 5  # 每个实验运行次数
CONFIG_DIR = "config/iteration"  # 配置文件目录

# 15个配置文件列表
CONFIG_FILES = [
    "leg_balance-hip_kphard.json", "side_leg-torso_weight.json", "swing_arm-arm_weight.json",
    "walk_turn-waist_yaw_kpzero.json", "squat_up-arm_weight.json", "swing_arm-friction.json",
    "walk_turn-torso_weight.json", "leg_balance-right_knee_weight.json", "side_leg-friction.json",
    "squat_up-friction.json", "swing_arm-shoulder_kpsoft.json", "leg_balance-friction.json",
    "side_leg-left_hip_roll_kpsoft.json", "squat_up-hip_kpsoft.json", "walk_turn-friction.json"
]

# 全局锁和队列
csv_lock = threading.Lock()
log_lock = threading.Lock()
gpu_queue = queue.Queue()

for gpu_id in GPU_IDS:
    gpu_queue.put(gpu_id)


def get_args():
    parser = argparse.ArgumentParser(description="Multi-GPU Experiment Scheduler")
    parser.add_argument(
        "--logdir",
        type=str,
        default="experiment_logs",
        help="相对路径，用于存储CSV结果和报错日志"
    )
    return parser.parse_args()


def init_files(log_dir):
    """初始化目录及结果记录表格和报错日志"""
    # 如果目录不存在则创建
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
        print(f"📂 Created directory: {log_dir}")

    results_path = os.path.join(log_dir, "experiment_results.csv")
    error_log_path = os.path.join(log_dir, "experiment_errors.log")

    # 初始化CSV
    with open(results_path, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["Config File", "Run ID", "Status", "End Time"])

    # 初始化Log
    with open(error_log_path, mode='w', encoding='utf-8') as f:
        f.write(f"Experiment Error Log - Initialized at {datetime.now()}\n{'=' * 50}\n")

    return results_path, error_log_path


def log_result(path, config, run_id, status):
    with csv_lock:
        with open(path, mode='a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([config, run_id, status, datetime.now().strftime("%Y-%m-%d %H:%M:%S")])


def log_error(path, config, run_id, error_msg):
    with log_lock:
        with open(path, mode='a', encoding='utf-8') as f:
            f.write(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Config: {config}, Run: {run_id}\n")
            f.write(f"Error Details:\n{error_msg}\n")
            f.write("-" * 50 + "\n")


def run_experiment(task, results_path, error_log_path):
    config_file, run_id = task
    config_path = os.path.join(CONFIG_DIR, config_file)

    while True:
        gpu_id = gpu_queue.get()
        exp_name = f"{config_file.split('.')[0]}_scheduling_run{run_id}"
        cmd = f"CUDA_VISIBLE_DEVICES={gpu_id} python main_iteration.py --config_file {config_path} --exp {exp_name}"

        print(f"🚀 [START] {config_file} (Run {run_id}) on GPU {gpu_id}...")

        try:
            result = subprocess.run(cmd, shell=True, capture_output=True, text=True)

            if result.returncode == 0:
                print(f"✅ [SUCCESS] {config_file} (Run {run_id}) finished.")
                log_result(results_path, config_file, run_id, "Success")
                gpu_queue.put(gpu_id)
                break
            else:
                print(f"❌ [FAILED] {config_file} (Run {run_id}). Retrying...")
                error_msg = f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
                log_error(error_log_path, config_file, run_id, error_msg)
                gpu_queue.put(gpu_id)
                time.sleep(5)

        except Exception as e:
            log_error(error_log_path, config_file, run_id, str(e))
            gpu_queue.put(gpu_id)
            time.sleep(5)


def main():
    args = get_args()
    # 初始化并获取完整的文件路径
    results_path, error_log_path = init_files(args.logdir)

    tasks = []
    for config in CONFIG_FILES:
        for run_id in range(1, NUM_SEEDS + 1):
            tasks.append((config, run_id))

    print(f"Total tasks: {len(tasks)} | Log Directory: {args.logdir}")
    print("=" * 50)

    # 使用 partial 或 lambda 传递路径参数
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(GPU_IDS)) as executor:
        futures = [executor.submit(run_experiment, task, results_path, error_log_path) for task in tasks]
        concurrent.futures.wait(futures)

    print("=" * 50)
    print("🎉 All experiments completed!")
    print(f"📊 Results: {os.path.abspath(results_path)}")
    print(f"📝 Errors:  {os.path.abspath(error_log_path)}")


if __name__ == '__main__':
    main()
