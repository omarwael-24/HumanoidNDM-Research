import numpy as np
import torch

noise_config = {
    "gyro": 0.2,
    "gvec": 0.002,
    "rp": 0.002,
    "qpos": 0.006,
    "qvel": 0.6,
    "root_height": 0.002,
}


def state2noise(clean_state, noise_scale, num_noisy_envs=None):
    noisy_components = {key: arr.copy() for key, arr in clean_state.items()}

    for key, std_dev in noise_config.items():
        if key not in noisy_components:
            # 如果配置中的key不存在于我们的数据中，可以选择警告或跳过
            # print(f"Warning: Noise config key '{key}' not found in state components. Skipping.")
            continue

        # 获取当前数据部分
        component_data = noisy_components[key]

        # 计算最终的噪声标准差
        effective_std = std_dev * noise_scale
        # 生成并添加噪声
        noise = np.random.normal(loc=0.0, scale=effective_std, size=component_data.shape)
        if num_noisy_envs:
            noisy_components[key][:num_noisy_envs, ...] += noise[:num_noisy_envs, ...]
        else:
            noisy_components[key] += noise

    return noisy_components
