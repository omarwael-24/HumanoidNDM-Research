import os
import re
import tempfile

import wandb


_DEFINED_METRICS = set()
_METRIC_STEPS = {}
_LOGGING_ENABLED = False


def _metric_step_name(metric_name):
    metric_name = metric_name.replace("/", "__")
    return "_metric_step/" + re.sub(r"[^A-Za-z0-9_.-]+", "_", metric_name)


def resolve_policy_eval_log_step(args, metric_name=None):
    save_dir = str(args.save_dir).replace("\\", "/").rstrip("/")
    match = re.search(r"(?:^|/)round(\d+)$", save_dir)
    if match is not None:
        return int(match.group(1))
    if metric_name is None:
        return None
    return 1 + _METRIC_STEPS.get(metric_name, 0) * int(args.eval_interval)


def ensure_wandb_run(args, project="mbpf"):
    global _LOGGING_ENABLED
    _LOGGING_ENABLED = bool(args.log_performance)
    if not _LOGGING_ENABLED or wandb.run is not None:
        return False

    paths = {
        "WANDB_DIR": os.path.join(os.getcwd(), "wandb"),
        "WANDB_CACHE_DIR": os.path.join(tempfile.gettempdir(), "wandb-cache"),
        "WANDB_DATA_DIR": os.path.join(tempfile.gettempdir(), "wandb-data"),
    }
    for env_name, default_path in paths.items():
        path = os.environ.setdefault(env_name, default_path)
        os.makedirs(path, exist_ok=True)

    _DEFINED_METRICS.clear()
    _METRIC_STEPS.clear()
    wandb.init(project=project, name=args.exp, config=vars(args).copy())
    return True


def log_metrics(metrics, step=None):
    if not _LOGGING_ENABLED or not metrics:
        return
    if wandb.run is None:
        raise RuntimeError("wandb run is not initialized")

    payload = {}
    for metric_name, value in metrics.items():
        step_metric = _metric_step_name(metric_name)
        if metric_name not in _DEFINED_METRICS:
            wandb.define_metric(step_metric, hidden=True, summary="none")
            wandb.define_metric(metric_name, step_metric=step_metric, step_sync=False)
            _DEFINED_METRICS.add(metric_name)

        metric_step = _METRIC_STEPS.get(metric_name, 0) + 1 if step is None else int(step)
        _METRIC_STEPS[metric_name] = max(_METRIC_STEPS.get(metric_name, 0), metric_step)
        payload[step_metric] = metric_step
        payload[metric_name] = value.item() if hasattr(value, "item") else value

    wandb.log(payload)


def finish_wandb_run():
    global _LOGGING_ENABLED
    if wandb.run is not None:
        wandb.finish()
    _LOGGING_ENABLED = False
    _DEFINED_METRICS.clear()
    _METRIC_STEPS.clear()
