import argparse
import json
import os
from argparse import Namespace

import torch
from torch_optimizer import RAdam

from utils.kinematics.g1_kinematics import G1Kinematics
from utils.g1_tracking_constants import LINK_JOINT_NAMES_29
from utils.network.model import (
    HistoryModelEnsemble,
    append_history_action,
    append_history_state,
)
from utils.replay_buffer import prepare_replay_buffer
from utils.wandb_utils import ensure_wandb_run, finish_wandb_run, log_metrics


def sample_member_bootstrap_mask(network, batch_size, device, use_ensemble_bootstrap, bootstrap_prob):
    if network.ensemble_num <= 1 or batch_size <= 0 or not use_ensemble_bootstrap:
        return None

    sample_mask = torch.rand((network.ensemble_num, batch_size), device=device) < bootstrap_prob

    empty_member_mask = sample_mask.sum(dim=-1) == 0
    if torch.any(empty_member_mask):
        empty_member_ids = torch.nonzero(empty_member_mask, as_tuple=False).squeeze(-1)
        sampled_batch_ids = torch.randint(batch_size, (empty_member_ids.numel(),), device=device)
        sample_mask[empty_member_ids, sampled_batch_ids] = True

    return sample_mask


def compute_member_bootstrap_loss(network, pred_states, true_state, sample_mask):
    if sample_mask is None:
        return network.loss_members(pred_states, true_state)
    if pred_states.dim() != 3:
        raise ValueError(f"Expected pred_states to have shape [ensemble, batch, dim], got {tuple(pred_states.shape)}")

    ensemble_num, batch_size, _ = pred_states.shape
    if sample_mask.shape != (ensemble_num, batch_size):
        raise ValueError(
            f"Expected sample_mask to have shape {(ensemble_num, batch_size)}, got {tuple(sample_mask.shape)}"
        )

    valid_member_ids = torch.nonzero(sample_mask.sum(dim=-1) > 0, as_tuple=False).squeeze(-1)
    if valid_member_ids.numel() == 0:
        raise ValueError("All ensemble members received empty bootstrap samples.")

    aggregated_loss_dict = None
    for member_idx in valid_member_ids.tolist():
        member_mask = sample_mask[member_idx]
        member_loss_dict = network.loss(
            pred_states[member_idx, member_mask, :],
            true_state[member_mask, :],
        )
        if aggregated_loss_dict is None:
            aggregated_loss_dict = {key: value for key, value in member_loss_dict.items()}
        else:
            for key, value in member_loss_dict.items():
                aggregated_loss_dict[key] = aggregated_loss_dict[key] + value

    valid_member_count = float(valid_member_ids.numel())
    return {key: value / valid_member_count for key, value in aggregated_loss_dict.items()}


def rollout_history_model(
    network,
    history_state,
    history_action,
    actions,
):
    rollout_length = actions.shape[1] - network.history_len
    if rollout_length <= 0:
        raise ValueError(
            f"Actions sequence is too short for history_len={network.history_len}: shape={tuple(actions.shape)}"
        )

    pred_states = []
    current_history_state = history_state
    current_history_action = history_action
    for step in range(rollout_length):
        action_idx = network.history_len - 1 + step
        current_action = actions[:, action_idx, :]
        pred_next_state = network.forward_members(
            current_history_state,
            current_history_action,
            current_action,
        )
        pred_states.append(pred_next_state)
        current_history_state = append_history_state(current_history_state, pred_next_state)
        current_history_action = append_history_action(current_history_action, current_action)
    return pred_states


def train_init_epoch(
    data_loader, network, optimizer, loss_weights, domain_name,
    use_ensemble_bootstrap, bootstrap_prob, device,
    w_qdot=None, lambda_curv=None, lambda_stab=None,
):
    network.train()
    eff_w_qdot = float(getattr(network, "w_qdot", 0.0)) if w_qdot is None else float(w_qdot)
    eff_lambda_curv = float(getattr(network, "lambda_curv", 0.0)) if lambda_curv is None else float(lambda_curv)
    eff_lambda_stab = float(getattr(network, "lambda_stab", 0.0)) if lambda_stab is None else float(lambda_stab)

    loss_sums = {domain_name + "/" + key: torch.tensor(0.0, device=device) for key in loss_weights}
    sample_count = 0
    for states, clean_states, actions in data_loader:
        states, clean_states, actions = states.to(device), clean_states.to(device), actions.to(device)
        rollout_length = states.shape[1] - network.history_len
        if rollout_length <= 0:
            raise ValueError(f"Need at least history_len + 1 states, got {tuple(states.shape)}")

        pred_states = rollout_history_model(
            network, states[:, :network.history_len], actions[:, :network.history_len - 1], actions,
        )
        member_sample_mask = sample_member_bootstrap_mask(
            network, states.shape[0], device, use_ensemble_bootstrap, bootstrap_prob,
        )
        loss_dict = {domain_name + "/" + key: torch.tensor(0.0, device=device) for key in loss_weights}
        for step, pred_next_state in enumerate(pred_states):
            step_losses = compute_member_bootstrap_loss(
                network, pred_next_state, clean_states[:, network.history_len + step], member_sample_mask,
            )
            for key, weight in loss_weights.items():
                loss_dict[domain_name + "/" + key] += step_losses[key] * weight / rollout_length
            if eff_w_qdot > 0.0 and "qdot_phase" in step_losses:
                qdot_key = domain_name + "/qdot_phase"
                if qdot_key not in loss_dict:
                    loss_dict[qdot_key] = torch.tensor(0.0, device=device)
                loss_dict[qdot_key] = loss_dict[qdot_key] + step_losses["qdot_phase"] * eff_w_qdot / rollout_length

        if (eff_lambda_curv > 0.0 or eff_lambda_stab > 0.0) and hasattr(
            network, "compute_regularization_losses"
        ):
            reg_losses = network.compute_regularization_losses(
                states[:, :network.history_len],
                actions[:, :network.history_len - 1],
                actions[:, network.history_len - 1],
                lambda_curv=eff_lambda_curv,
                lambda_stab=eff_lambda_stab,
            )
            if eff_lambda_curv > 0.0:
                loss_dict[domain_name + "/curv"] = reg_losses["curv"] * eff_lambda_curv
                loss_dict[domain_name + "/act_curv"] = reg_losses["act_curv"] * eff_lambda_curv
            if eff_lambda_stab > 0.0:
                loss_dict[domain_name + "/stab"] = reg_losses["stab"] * eff_lambda_stab

        optimizer.zero_grad()
        sum(loss_dict.values()).backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 1, error_if_nonfinite=False)
        optimizer.step()

        batch_size = states.shape[0]
        for key, loss in loss_dict.items():
            if key not in loss_sums:
                loss_sums[key] = torch.tensor(0.0, device=device)
            loss_sums[key] += loss.detach() * batch_size
        sample_count += batch_size

    return {key: loss / sample_count for key, loss in loss_sums.items()} if sample_count else {}


def train_finetune_epoch(
    data_loader, network, optimizer, loss_weights, domain_name,
    use_ensemble_bootstrap, bootstrap_prob, device,
    w_qdot=None, lambda_curv=None, lambda_stab=None,
):
    return train_init_epoch(
        ((states, states, actions) for states, actions in data_loader),
        network, optimizer, loss_weights, domain_name, use_ensemble_bootstrap, bootstrap_prob, device,
        w_qdot=w_qdot, lambda_curv=lambda_curv, lambda_stab=lambda_stab,
    )


def train_model_init(args, g1_kinematics):
    return _train_model(args, g1_kinematics, initialize=True)


def train_model_finetune(args, g1_kinematics):
    return _train_model(args, g1_kinematics, initialize=False)


def _train_model(args, g1_kinematics, initialize):
    if not args.target:
        raise ValueError("Model training requires target replay data collected during iteration.")
    ensure_wandb_run(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    replay_buffer = prepare_replay_buffer(args.target, "target")
    model = HistoryModelEnsemble(args, g1_kinematics=g1_kinematics).to(device)
    optimizer = RAdam(model.parameters(), lr=args.model_learning_rate, betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=args.model_lr_decay)
    if not initialize:
        checkpoint = torch.load(os.path.join(args.model_path, "model.pth"), map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    num_updates = 0
    epochs = args.init_num_epochs if initialize else args.finetune_num_epochs
    for _ in range(epochs):
        data_loader = replay_buffer.generate_data_loader(
            name_list=["state", "clean_state", "action"] if initialize else ["state", "action"],
            rollout_length=args.rollout_length + model.history_len,
            mini_batch_size=args.mini_batch_size,
            mini_batch_num=args.mini_batch_num,
        )
        if data_loader is None:
            print(f"Model training skipped: no valid sequence of {args.rollout_length + model.history_len} frames.")
            break
        train_epoch = train_init_epoch if initialize else train_finetune_epoch
        losses = train_epoch(
            data_loader, model, optimizer, args.loss_weights, "target",
            args.use_ensemble_bootstrap, args.ensemble_bootstrap_prob, device,
            w_qdot=getattr(args, "w_qdot", None),
            lambda_curv=getattr(args, "lambda_curv", None),
            lambda_stab=getattr(args, "lambda_stab", None),
        )
        if not losses:
            break
        num_updates += len(data_loader)
        if optimizer.param_groups[0]["lr"] > args.model_lr_final:
            scheduler.step()
        if args.log_performance:
            log_metrics({
                **losses,
                "target/total_loss": sum(losses.values()),
                "train/model_learning_rate": optimizer.param_groups[0]["lr"],
                "train/model_updates": len(data_loader),
            })

    if num_updates == 0:
        print("Model training skipped: 0 optimizer updates; no checkpoint saved.")
        return None

    save_dir = os.path.join("storage/logs", args.exp, args.save_dir)
    os.makedirs(save_dir, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "num_updates": num_updates,
    }, os.path.join(save_dir, "model.pth"))
    with open(os.path.join(save_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=4)
    print(f"Model saved to {save_dir} ({num_updates} optimizer updates)")
    return save_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Load arguments from a JSON config file.")
    parser.add_argument("--config_file", type=str, required=True, help="Path to the JSON configuration file.")
    parser.add_argument("--exp", type=str, help="Experiment name.")
    parser.add_argument("--target", type=str, nargs="+", help="Path to target domain data.")
    parser.add_argument("--finetune", action="store_true", help="Finetune the model")
    cmd_args = parser.parse_args()

    with open(cmd_args.config_file, "r") as f:
        config_dict = json.load(f)

    if cmd_args.exp:
        config_dict["exp"] = cmd_args.exp
    if cmd_args.target:
        config_dict["target"] = cmd_args.target

    args = Namespace(**config_dict)
    os.makedirs(args.save_dir, exist_ok=True)

    g1_kinematics = G1Kinematics(LINK_JOINT_NAMES_29, device="cuda" if torch.cuda.is_available() else "cpu")
    started_run = ensure_wandb_run(args)
    try:
        if cmd_args.finetune:
            train_model_finetune(args, g1_kinematics)
        else:
            train_model_init(args, g1_kinematics)
    finally:
        if started_run:
            finish_wandb_run()
