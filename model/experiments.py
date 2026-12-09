"""Reproducible hyperparameter experiments for the detection model.

The supplied train_fn must be compatible with the actual detection model and
return a history dictionary containing validation mAP (preferred), validation
F1, or validation loss. This module does not assume that a classification
training function is compatible with object-detection targets.
"""

import copy
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed=42):
    """Set Python, NumPy, and PyTorch seeds for repeatable experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def default_experiment_configs():
    """A modest search space for learning rate and weight decay."""
    return [
        {"lr": 0.001, "weight_decay": 0.0005},
        {"lr": 0.003, "weight_decay": 0.0005},
        {"lr": 0.01, "weight_decay": 0.0005},
        {"lr": 0.003, "weight_decay": 0.0001},
    ]


def _last_value(history, key):
    values = history.get(key)
    if values is None:
        return None
    if isinstance(values, (list, tuple)):
        return float(values[-1]) if values else None
    return float(values)


def _selection_value(history):
    """Choose the final validation metric; higher is better except loss."""
    for key in ("val_map50", "val_map", "val_f1", "val_loss"):
        value = _last_value(history, key)
        if value is not None:
            return key, value, key == "val_loss"
    raise ValueError(
        "train_fn history must include val_map50, val_map, val_f1, or val_loss"
    )


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def save_experiment_results(results, json_path=None, csv_path=None):
    """Save trial summaries to JSON and/or CSV."""
    if json_path is not None:
        path = Path(json_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as file:
            json.dump(_json_safe(results), file, indent=2)

    if csv_path is not None:
        path = Path(csv_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        for record in results.get("results", []):
            row = {key: value for key, value in record.items() if key != "history"}
            history = record.get("history", {})
            for metric in ("train_loss", "val_loss", "train_map50", "val_map50",
                           "train_map", "val_map", "train_f1", "val_f1"):
                value = _last_value(history, metric)
                if value is not None:
                    row[metric] = value
            rows.append(row)
        if rows:
            fieldnames = list(dict.fromkeys(k for row in rows for k in row))
            with path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)


def save_best_model(model, config, metric_name, metric_value, path):
    """Save model weights and experiment metadata as a checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "best_config": dict(config),
        "selection_metric": metric_name,
        "selection_value": float(metric_value),
    }, path)


def run_hyperparameter_experiments(
    model_factory,
    train_loader,
    val_loader,
    train_fn,
    configs=None,
    epochs=5,
    device=None,
    seed=42,
    results_path=None,
    csv_path=None,
    checkpoint_path=None,
):
    """Train a fresh model per config and select the best using validation data.

    train_fn contract:
        train_fn(model, train_loader, val_loader, lr=..., weight_decay=...,
                 epochs=..., device=...) -> history dictionary

    History must contain a list or scalar named val_map50, val_map, val_f1,
    or val_loss. The test loader is intentionally not accepted.
    """
    if train_fn is None:
        raise ValueError("A detection-compatible train_fn is required")
    if device is None:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    device = torch.device(device)
    configs = configs if configs is not None else default_experiment_configs()
    if not configs:
        raise ValueError("configs must contain at least one configuration")

    results = []
    best_model = best_history = best_config = None
    best_value = metric_name = None
    lower_is_better = False

    for trial, config in enumerate(configs):
        if "lr" not in config or "weight_decay" not in config:
            raise ValueError("Each config must include lr and weight_decay")
        set_seed(seed + trial)
        model = model_factory().to(device)
        history = train_fn(
            model, train_loader, val_loader,
            lr=float(config["lr"]),
            weight_decay=float(config["weight_decay"]),
            epochs=int(epochs),
            device=device,
        )
        metric, value, is_loss = _selection_value(history)
        if metric_name is None:
            metric_name, lower_is_better = metric, is_loss
        elif metric != metric_name:
            raise ValueError("All trials must report the same validation metric")

        record = {
            "trial": trial + 1,
            "lr": float(config["lr"]),
            "weight_decay": float(config["weight_decay"]),
            "selection_metric": metric,
            "selection_value": value,
            "history": _json_safe(history),
        }
        results.append(record)
        is_better = best_value is None or (
            value < best_value if lower_is_better else value > best_value
        )
        if is_better:
            best_value = value
            best_config = dict(config)
            best_history = copy.deepcopy(history)
            best_model = model
        print(f"Trial {trial + 1}/{len(configs)}: {config} | {metric}={value:.5f}")

    summary = {
        "best_config": best_config,
        "best_metric": metric_name,
        "best_value": best_value,
        "results": results,
    }
    if checkpoint_path is not None:
        save_best_model(best_model, best_config, metric_name, best_value, checkpoint_path)
    if results_path is not None or csv_path is not None:
        save_experiment_results(summary, json_path=results_path, csv_path=csv_path)

    return {
        **summary,
        "best_history": best_history,
        "best_model": best_model,
        "device": str(device),
    }


def compare_condition_metrics(clean_metrics, altered_metrics):
    """Compare clean-image metrics against one altered-image condition."""
    keys = ("accuracy", "precision", "recall", "f1", "map", "map50")
    comparison = {}
    for key in keys:
        if key in clean_metrics and key in altered_metrics:
            clean = float(clean_metrics[key])
            altered = float(altered_metrics[key])
            comparison[key] = {
                "clean": clean,
                "altered": altered,
                "change": altered - clean,
            }
    return comparison


def compare_multiple_conditions(condition_metrics, reference="clean"):
    """Compare each condition's metrics with a reference condition."""
    if reference not in condition_metrics:
        raise KeyError(f"Reference condition {reference!r} is missing")
    return {
        condition: compare_condition_metrics(condition_metrics[reference], metrics)
        for condition, metrics in condition_metrics.items()
        if condition != reference
    }


def plot_learning_curves(history, output_dir=None, show=False):
    """Plot available loss and validation detection metric histories."""
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir) if output_dir is not None else None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)

    plot_groups = [
        ("loss", ("train_loss", "val_loss"), "Loss"),
        ("map", ("train_map50", "val_map50", "train_map", "val_map"), "mAP"),
        ("f1", ("train_f1", "val_f1"), "F1 score"),
    ]
    generated = []
    for filename, keys, ylabel in plot_groups:
        available = [(key, history[key]) for key in keys if key in history and history[key]]
        if not available:
            continue
        plt.figure()
        for key, values in available:
            plt.plot(range(1, len(values) + 1), values, label=key.replace("_", " "))
        plt.xlabel("Epoch")
        plt.ylabel(ylabel)
        plt.title(f"Training and validation {ylabel}")
        plt.legend()
        plt.tight_layout()
        if output_dir is not None:
            path = output_dir / f"{filename}_curves.png"
            plt.savefig(path, dpi=150)
            generated.append(str(path))
        if show:
            plt.show()
        plt.close()
    return generated
