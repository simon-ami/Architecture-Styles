from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path
from statistics import median
from typing import Any

import matplotlib
import pandas as pd
import yaml

from archstyle.config import DatasetConfig, load_dataset_config
from archstyle.experiments import load_yaml
from archstyle.train_resnet import run_resnet_training
from archstyle.train_swin import run_swin_training

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

MODEL_RUN_DIRS = {"resnet18": "resnet18", "swin_tiny": "swin_tiny"}
CONFUSION_PAIRS = (
    ("Gothic architecture", "Romanesque architecture"),
    ("Bauhaus architecture", "International style"),
)


def config_fingerprint(config: dict[str, Any]) -> str:
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def with_seed(config: dict[str, Any], seed: int) -> dict[str, Any]:
    resolved = deepcopy(config)
    resolved["training"]["seed"] = int(seed)
    return resolved


def selected_finetune_epoch(selection: dict[str, Any]) -> int:
    best = selection["best"]
    return int(best["stage_epoch"]) if best["stage"] == "finetune" else 0


def median_finetune_epoch(values: list[int]) -> int:
    if not values:
        raise ValueError("At least one selected epoch is required.")
    return int(median(values))


def find_matching_run(model_dir: Path, expected_config: dict[str, Any]) -> Path | None:
    expected = config_fingerprint(expected_config)
    if not model_dir.is_dir():
        return None
    for candidate in sorted(model_dir.iterdir(), reverse=True):
        if not candidate.is_dir():
            continue
        config_path = candidate / "config.yaml"
        required = (
            candidate / "metrics.json",
            candidate / "per_class_metrics.csv",
            candidate / "predictions.csv",
            candidate / "checkpoint_selection.json",
        )
        if not config_path.is_file() or not all(path.is_file() for path in required):
            continue
        loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if config_fingerprint(loaded) == expected:
            return candidate
    return None


def _load_run(
    model: str, seed: int, run_dir: Path
) -> tuple[dict[str, Any], pd.DataFrame, list[dict[str, Any]]]:
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    selection = json.loads((run_dir / "checkpoint_selection.json").read_text(encoding="utf-8"))
    per_class = pd.read_csv(run_dir / "per_class_metrics.csv")
    predictions = pd.read_csv(run_dir / "predictions.csv")
    row = {
        "model": model,
        "seed": seed,
        "run_id": run_dir.name,
        "accuracy": float(metrics["accuracy"]),
        "macro_f1": float(metrics["macro_f1"]),
        "selected_epoch": int(selection["best"]["epoch"]),
        "selected_stage": selection["best"]["stage"],
        "selected_finetune_epoch": selected_finetune_epoch(selection),
    }
    for first, second in CONFUSION_PAIRS:
        slug = _pair_slug(first, second)
        row[f"{slug}_errors"] = int(
            (predictions["true_class"].eq(first) & predictions["predicted_class"].eq(second)).sum()
            + (
                predictions["true_class"].eq(second) & predictions["predicted_class"].eq(first)
            ).sum()
        )
    class_rows = [
        {
            "model": model,
            "seed": seed,
            "run_id": run_dir.name,
            "class": record["class"],
            "precision": float(record["precision"]),
            "recall": float(record["recall"]),
            "f1": float(record["f1"]),
            "support": int(record["support"]),
        }
        for record in per_class.to_dict(orient="records")
    ]
    return row, per_class, class_rows


def _aggregate(
    frame: pd.DataFrame, group_columns: list[str], value_columns: list[str]
) -> pd.DataFrame:
    return (
        frame.groupby(group_columns, sort=False)[value_columns]
        .agg(["mean", "std", "min", "max"])
        .fillna(0.0)
        .reset_index()
        .set_axis(
            group_columns
            + [
                f"{column}_{stat}"
                for column, stat in frame.groupby(group_columns, sort=False)[value_columns]
                .agg(["mean", "std", "min", "max"])
                .columns
            ],
            axis=1,
        )
    )


def aggregate_robustness(
    run_rows: list[dict[str, Any]], class_rows: list[dict[str, Any]]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    runs = pd.DataFrame(run_rows).sort_values(["model", "seed"]).reset_index(drop=True)
    classes = (
        pd.DataFrame(class_rows).sort_values(["model", "class", "seed"]).reset_index(drop=True)
    )
    summary = _aggregate(
        runs,
        ["model"],
        ["accuracy", "macro_f1", "selected_epoch", "selected_finetune_epoch"],
    )
    pair_columns = [column for column in runs if column.endswith("_errors")]
    pairs = _aggregate(runs, ["model"], pair_columns)
    class_summary = _aggregate(classes, ["model", "class"], ["precision", "recall", "f1"])
    return summary, class_summary, pairs


def run_robustness(config_path: str | Path, dataset_config: str | Path) -> dict[str, Any]:
    data_config = load_dataset_config(dataset_config)
    _, config = load_yaml(config_path)
    seeds = [int(seed) for seed in config["seeds"]]
    if seeds != [42, 43, 44]:
        raise ValueError("Robustness seeds must be exactly [42, 43, 44].")

    run_rows: list[dict[str, Any]] = []
    class_rows: list[dict[str, Any]] = []
    run_manifest: dict[str, dict[str, str]] = {}
    for model in ("resnet18", "swin_tiny"):
        model_config_path = _project_path(data_config, config["models"][model]["config"])
        _, base_config = load_yaml(model_config_path)
        run_manifest[model] = {}
        for seed in seeds:
            expected = with_seed(base_config, seed)
            pinned = config["models"][model].get("runs", {}).get(str(seed))
            if pinned:
                run_dir = data_config.project_root / "models" / MODEL_RUN_DIRS[model] / pinned
                if not run_dir.is_dir():
                    raise FileNotFoundError(f"Pinned robustness run does not exist: {run_dir}")
                loaded = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
                if config_fingerprint(loaded) != config_fingerprint(expected):
                    raise ValueError(
                        f"Pinned run {pinned} does not match the seed-{seed} configuration."
                    )
            else:
                model_dir = data_config.project_root / "models" / MODEL_RUN_DIRS[model]
                run_dir = find_matching_run(model_dir, expected)
                if run_dir is None:
                    runner = run_resnet_training if model == "resnet18" else run_swin_training
                    summary = runner(
                        model_config_path,
                        dataset_config,
                        seed_override=seed,
                        publish_report_figures=False,
                    )
                    run_dir = Path(str(summary["output_dir"]))
            run_manifest[model][str(seed)] = run_dir.name
            row, _, loaded_class_rows = _load_run(model, seed, run_dir)
            run_rows.append(row)
            class_rows.extend(loaded_class_rows)

    runs = pd.DataFrame(run_rows).sort_values(["model", "seed"]).reset_index(drop=True)
    classes = (
        pd.DataFrame(class_rows).sort_values(["model", "class", "seed"]).reset_index(drop=True)
    )
    summary, class_summary, pairs = aggregate_robustness(run_rows, class_rows)
    report_dir = data_config.project_root / "reports" / "tables"
    report_dir.mkdir(parents=True, exist_ok=True)
    runs.to_csv(report_dir / "robustness_runs.csv", index=False)
    classes.to_csv(report_dir / "robustness_per_class_runs.csv", index=False)
    summary.to_csv(report_dir / "robustness_summary.csv", index=False)
    class_summary.to_csv(report_dir / "robustness_per_class_summary.csv", index=False)
    pairs.to_csv(report_dir / "robustness_confusion_pairs.csv", index=False)
    _plot_summary(
        summary, data_config.project_root / "reports" / "figures" / "robustness_macro_f1.png"
    )

    output_dir = data_config.project_root / "models" / "robustness"
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "seeds": seeds,
        "runs": run_manifest,
        "config_fingerprint": config_fingerprint(config),
        "validation_summary": summary.to_dict(orient="records"),
        "confusion_pair_summary": pairs.to_dict(orient="records"),
        "test_evaluated": False,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return payload


def _plot_summary(summary: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    model_labels = {"resnet18": "ResNet18", "swin_tiny": "Swin-Tiny"}
    colors = {"resnet18": "#15496B", "swin_tiny": "#74A3BD"}
    labels = [model_labels[model] for model in summary["model"]]
    values = summary["macro_f1_mean"].to_numpy()
    deviations = summary["macro_f1_std"].to_numpy()
    figure, axis = plt.subplots(figsize=(7.2, 4.6))
    bars = axis.bar(
        labels,
        values,
        yerr=deviations,
        capsize=6,
        width=0.55,
        color=[colors[model] for model in summary["model"]],
    )
    for bar, mean, deviation in zip(bars, values, deviations, strict=True):
        value = f"{mean:.3f} ± {deviation:.3f}".replace(".", ",")
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            mean + deviation + 0.035,
            value,
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold",
        )
    axis.set(ylabel="Macro-F1", ylim=(0, 1), title="Validierung mit drei Seeds")
    axis.title.set_fontsize(18)
    axis.yaxis.label.set_fontsize(14)
    axis.tick_params(axis="both", labelsize=13)
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#D8E1E7", linewidth=0.8)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout(pad=1.0)
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _pair_slug(first: str, second: str) -> str:
    def slug(value: str) -> str:
        return "_".join(value.lower().replace(" architecture", "").split())

    return f"{slug(first)}_vs_{slug(second)}"


def _project_path(config: DatasetConfig, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else config.project_root / path
