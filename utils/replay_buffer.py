import numpy as np
import torch

from utils.trajectory import load_data


class ReplayBuffer(object):
    def __init__(self, keys, max_size):
        self.max_size = int(max_size)
        self.content = {}
        for key in keys:
            self.content[key] = CycleNdQueue(self.max_size)
        self.content['termination'] = CycleNdQueue(self.max_size)

    def load(self, dict_to_load) -> None:
        for key in self.content.keys():
            if key != 'dr_param':
                self.content[key].append(dict_to_load[key])
            else:
                dr = np.asarray(dict_to_load['dr_param'])
                num_envs, dr_dim = dr.shape
                num_steps = dict_to_load['termination'].shape[1]
                dr = np.broadcast_to(dr[:, None, :], (num_envs, num_steps, dr_dim))
                self.content['dr_param'].append(dr)

    def generate_data_loader(self, name_list: list, rollout_length: int, mini_batch_size: int, mini_batch_num: int):
        """
        Args:
            name_list (list): 要从 buffer 中提取的数据的键列表 (e.g., ['state', 'action']).
            rollout_length (int): 每个采样轨迹的长度.
            mini_batch_size (int): 每个批次中轨迹的数量.
            mini_batch_num (int): 要生成的批次总数.
        Returns:
            torch.utils.data.DataLoader: 包含采样数据的 DataLoader.
        """
        done_content = self.content['termination'].content
        if done_content is None:
            raise ValueError("Replay buffer is empty. Please load data first.")

        # 计算所有可行索引 (全局索引)
        feasible_indices = calculate_feasible_index(done_content, rollout_length, self.content['traj_step'].content)

        # 检查是否有足够的可行索引来满足采样需求
        total_rollouts_to_sample = mini_batch_size * mini_batch_num
        if len(feasible_indices) == 0:
            return None

        # 采样 rollout 的起始索引
        sampled_indices = sample_rollout(
            feasible_indices,
            total_rollouts_to_sample,
            rollout_length
        )

        res_tensors = []
        for name in name_list:
            # 使用采样到的索引从 cycle_nd_queue 中获取数据
            data_np = self.content[name][sampled_indices]
            res_tensors.append(torch.from_numpy(data_np).float())  # 转换为 PyTorch Tensor

        dataset = torch.utils.data.TensorDataset(*res_tensors)
        data_loader = torch.utils.data.DataLoader(
            dataset,
            mini_batch_size,
            shuffle=False  # 保持采样顺序，因为是rollout
        )

        return data_loader

    def generate_variable_length_data_loader(
        self,
        name_list: list,
        min_rollout_length: int,
        max_rollout_length: int,
        rollout_prefix_length: int,
        mini_batch_size: int,
        mini_batch_num: int,
    ):
        """
        Args:
            name_list (list): 要从 buffer 中提取的数据的键列表 (e.g., ['state', 'action']).
            min_rollout_length (int): 训练 rollout 的最短长度，不包含 prefix。
            max_rollout_length (int): 训练 rollout 的最长长度，不包含 prefix。
            rollout_prefix_length (int): 为每个样本额外采样的前缀长度。
            mini_batch_size (int): 每个批次中轨迹的数量。
            mini_batch_num (int): 要生成的批次总数。
        Returns:
            torch.utils.data.DataLoader: 包含采样数据的 DataLoader，最后一个 tensor 为每个样本的 rollout 长度。
        """
        if min_rollout_length <= 0:
            raise ValueError(f"min_rollout_length must be positive, got {min_rollout_length}")
        if max_rollout_length < min_rollout_length:
            raise ValueError(
                f"max_rollout_length must be >= min_rollout_length, got {max_rollout_length} < {min_rollout_length}"
            )

        done_content = self.content['termination'].content
        if done_content is None:
            raise ValueError("Replay buffer is empty. Please load data first.")

        traj_steps_content = self.content['traj_step'].content if 'traj_step' in self.content else None

        feasible_indices_by_rollout_length = {}
        available_rollout_lengths = []
        for rollout_length in range(min_rollout_length, max_rollout_length + 1):
            total_sequence_length = rollout_length + rollout_prefix_length
            feasible_indices = calculate_feasible_index(done_content, total_sequence_length, traj_steps_content)
            if len(feasible_indices) == 0:
                continue
            feasible_indices_by_rollout_length[rollout_length] = feasible_indices
            available_rollout_lengths.append(rollout_length)

        if not available_rollout_lengths:
            return None

        total_rollouts_to_sample = mini_batch_size * mini_batch_num
        sampled_rollout_lengths = np.random.choice(
            np.asarray(available_rollout_lengths, dtype=np.int32),
            size=total_rollouts_to_sample,
            replace=True,
        )
        max_sequence_length = max_rollout_length + rollout_prefix_length
        sampled_indices = sample_variable_length_rollout(
            feasible_indices_by_rollout_length,
            sampled_rollout_lengths,
            rollout_prefix_length,
            max_sequence_length,
        )

        res_tensors = []
        for name in name_list:
            data_np = self.content[name][sampled_indices]
            res_tensors.append(torch.from_numpy(data_np).float())
        res_tensors.append(torch.from_numpy(sampled_rollout_lengths.astype(np.int64)))

        dataset = torch.utils.data.TensorDataset(*res_tensors)
        data_loader = torch.utils.data.DataLoader(
            dataset,
            mini_batch_size,
            shuffle=False,
        )

        return data_loader


def sample_rollout(feasible_index, batch_size, rollout_length):
    """generate index for rollout sampling

    Args:
        feasible_index (np.ndarray): shape (N, 2), containing (env, time) tuples.
        batch_size (int): total number of rollouts to sample
        rollout_length (int): length of each rollout
    """
    # feasible_index 是一个 (N, 2) 数组，包含所有可行的起始索引 (env, time)
    # 随机选择 batch_size 个起始索引
    indices = np.random.choice(len(feasible_index), size=batch_size, replace=True)
    begin_indices = feasible_index[indices]  # shape: (batch_size, 2)

    # 构造 rollouts
    # rollouts shape: (batch_size, rollout_length, 2)
    rollouts = np.zeros((batch_size, rollout_length, 2), dtype=np.int32)
    rollouts[:, :, 0] = begin_indices[:, 0, np.newaxis]  # Broadcast env_idx
    rollouts[:, :, 1] = begin_indices[:, 1, np.newaxis] + np.arange(rollout_length)

    return rollouts


def sample_variable_length_rollout(
    feasible_indices_by_rollout_length,
    rollout_lengths,
    rollout_prefix_length,
    max_sequence_length,
):
    """Generate padded indices for variable-length rollout sampling."""
    batch_size = len(rollout_lengths)
    rollouts = np.zeros((batch_size, max_sequence_length, 2), dtype=np.int32)

    unique_rollout_lengths = np.unique(rollout_lengths)
    for rollout_length in unique_rollout_lengths:
        sample_ids = np.where(rollout_lengths == rollout_length)[0]
        feasible_indices = feasible_indices_by_rollout_length[int(rollout_length)]
        sampled_feasible_ids = np.random.choice(len(feasible_indices), size=len(sample_ids), replace=True)
        begin_indices = feasible_indices[sampled_feasible_ids]

        sequence_length = int(rollout_length) + rollout_prefix_length
        step_offsets = np.arange(sequence_length, dtype=np.int32)

        rollouts[sample_ids, :sequence_length, 0] = begin_indices[:, 0, np.newaxis]
        rollouts[sample_ids, :sequence_length, 1] = begin_indices[:, 1, np.newaxis] + step_offsets

        if sequence_length < max_sequence_length:
            last_time_indices = begin_indices[:, 1] + sequence_length - 1
            rollouts[sample_ids, sequence_length:, 0] = begin_indices[:, 0, np.newaxis]
            rollouts[sample_ids, sequence_length:, 1] = last_time_indices[:, np.newaxis]

    return rollouts


def calculate_feasible_index(done_flag, rollout_length, traj_steps=None):
    """
    计算可以开始一个长度为 rollout_length 的轨迹的起始索引。
    Args:
        done_flag (np.ndarray): (num_envs, T, 1) 数组，非零值表示终止。
        rollout_length (int): 轨迹长度。
        traj_steps (np.ndarray): (num_envs, T, 1) 数组，记录每个step对应的traj_step。
        init_traj_step_range (tuple): (min, max) for traj_step filtering.
    Returns:
        np.ndarray: 可行的起始索引数组, shape (N, 2) for (env, time) pairs.
    """
    done_flag = done_flag.squeeze(axis=-1)  # (num_envs, T)
    num_envs, T = done_flag.shape

    feasible_indices_list = []
    for e in range(num_envs):
        res_flag_env = np.ones(T, dtype=int)

        if T < rollout_length:
            continue

        # 1. 排除超出总缓冲区容量的轨迹
        res_flag_env[T - rollout_length + 1:] = 0

        # 2. 排除包含终止的轨迹
        terminate_idx = np.where(done_flag[e] != 0)[0]
        if len(terminate_idx) > 0:
            bias = np.arange(rollout_length).reshape(1, -1)
            invalid_indices_due_to_done = (terminate_idx.reshape(-1, 1) - bias).flatten()
            invalid_indices_due_to_done = invalid_indices_due_to_done[
                (invalid_indices_due_to_done >= 0) & (invalid_indices_due_to_done < T)]
            res_flag_env[invalid_indices_due_to_done] = 0

        env_feasible_indices = np.where(res_flag_env)[0]

        # 3. 根据 traj_step 范围进行过滤
        if traj_steps is not None and len(env_feasible_indices) > 0:
            steps_for_feasible = traj_steps[e, env_feasible_indices, 0]
            # Important: the force recording of the beginning 2 steps is not accurate!
            condition_mask = (steps_for_feasible >= 3)
            env_feasible_indices = env_feasible_indices[condition_mask]

        if len(env_feasible_indices) > 0:
            # Combine env index with time indices
            feasible_indices_list.append(np.stack([np.full(len(env_feasible_indices), e), env_feasible_indices], axis=1))

    if not feasible_indices_list:
        print("Warning: No feasible indices available for sampling.")
        return np.array([])

    return np.concatenate(feasible_indices_list, axis=0)


class CycleNdQueue():
    def __init__(self, total_capacity) -> None:
        self.total_capacity = total_capacity
        self.content = None
        self.num_envs = None
        self.timesteps_per_env = None
        self.current_timesteps = 0

    def append(self, item: np.ndarray) -> None:
        if self.num_envs is None:
            self.num_envs = item.shape[0]
            if self.total_capacity % self.num_envs != 0:
                raise ValueError("Total capacity must be divisible by the number of environments.")
            self.timesteps_per_env = self.total_capacity // self.num_envs

        num_steps = item.shape[1]

        if self.content is None:
            shape = (self.num_envs, self.timesteps_per_env) + item.shape[2:]
            self.content = np.ones(shape, dtype=item.dtype) * -1
            self.current_timesteps = 0

        if self.current_timesteps + num_steps > self.timesteps_per_env:
            raise ValueError("Item is too big for the buffer's remaining capacity.")

        self.content[:, self.current_timesteps:self.current_timesteps + num_steps] = item
        self.current_timesteps += num_steps

    def __getitem__(self, idx):
        # idx is a numpy array of shape (batch_size, rollout_length, 2)
        # containing (env, time) coordinates.
        if not isinstance(idx, np.ndarray) or idx.ndim != 3 or idx.shape[-1] != 2:
            raise ValueError("Index must be a (batch_size, rollout_length, 2) numpy array.")

        env_indices = idx[:, :, 0]
        time_indices = idx[:, :, 1]

        return self.content[env_indices, time_indices]


def process_target_data(loaded_data):
    termination = loaded_data["termination"]

    # Attention: set termination to False after one termination will cause init few timesteps have very little sampling probability!
    # loaded_data["termination"] = np.expand_dims(np.maximum.accumulate(termination.squeeze(axis=2), axis=1), axis=2)

    keys_to_keep = ['state', 'clean_state', 'action', 'last_action', 'termination', 'fall', 'traj_step', 'torque', 'sound', 'force']
    processed_data = {k: loaded_data[k] for k in keys_to_keep if k in loaded_data}

    return processed_data


def prepare_replay_buffer(data_list, process_data_func_type):
    if process_data_func_type != "target":
        raise ValueError("Model training now only supports target replay data collected during iteration.")
    process_data_func = process_target_data
    first_data_dict = process_data_func(load_data(data_list[0]))
    buffer_keys = list(first_data_dict.keys())
    collected_data = {k: [first_data_dict[k]] for k in buffer_keys}
    total_size = first_data_dict['state'].shape[0] * first_data_dict['state'].shape[1]

    for path in data_list[1:]:
        data_dict = process_data_func(load_data(path))

        if set(data_dict.keys()) != set(buffer_keys):
            print("Error: Data keys are not consistent across files.")
            return None
        for k in buffer_keys:
            collected_data[k].append(data_dict[k])
        total_size += data_dict['state'].shape[0] * data_dict['state'].shape[1]

    replay_buffer = ReplayBuffer(keys=buffer_keys, max_size=total_size)

    for i in range(len(collected_data[buffer_keys[0]])):
        traj_data = {k: collected_data[k][i] for k in buffer_keys}
        # force = traj_data["force"]
        # force = np.sum(force, axis=-1, keepdims=True)  # 两个脚的力相加
        # force = np.clip(force - 400, a_min=0, a_max=200)  # 小于200的会变成0
        # force = force / 100
        # squre_force = np.square(force)
        # traj_data["force"] = squre_force
        replay_buffer.load(traj_data)

    return replay_buffer


def select_recent_state_action_points(replay_buffer, recent_point_num, env_idx=None):
    state = replay_buffer.content["state"].content
    action = replay_buffer.content["action"].content
    traj_step = replay_buffer.content["traj_step"].content

    if env_idx is not None:
        if env_idx < 0 or env_idx >= state.shape[0]:
            raise ValueError(f"env_idx {env_idx} is out of range for replay buffer with {state.shape[0]} envs")
        state = state[env_idx : env_idx + 1]
        action = action[env_idx : env_idx + 1]
        traj_step = traj_step[env_idx : env_idx + 1]

    state_points = np.transpose(state, (1, 0, 2)).reshape(-1, state.shape[-1])
    action_points = np.transpose(action, (1, 0, 2)).reshape(-1, action.shape[-1])
    traj_step_points = np.transpose(traj_step, (1, 0, 2)).reshape(-1)

    if recent_point_num is not None:
        state_points = state_points[-recent_point_num:]
        action_points = action_points[-recent_point_num:]
        traj_step_points = traj_step_points[-recent_point_num:]

    return state_points, action_points, traj_step_points
