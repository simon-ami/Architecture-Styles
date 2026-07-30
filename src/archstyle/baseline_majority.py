from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from archstyle.config import load_dataset_config, project_relative
from archstyle.dataset import load_splits
from archstyle.evaluate import evaluate_predictions, save_evaluation
from archstyle.experiments import (
    append_experiment_log,
    create_run_id,
    write_latest_pointer,
)


def select_majority_class(labels: list[str], classes: tuple[str, ...]) -> str:
    counts = {class_name: labels.count(class_name) for class_name in classes}
    return max(classes, key=lambda class_name: (counts[class_name], -classes.index(class_name)))


def run_majority_baseline(dataset_config: str | Path) -> dict[str, object]:
    config = load_dataset_config(dataset_config)
    splits = load_splits(config, requested_splits=("train", "val"))
    train = splits[splits["split"].eq("train")].reset_index(drop=True)
    val = splits[splits["split"].eq("val")].reset_index(drop=True)
    majority_class = select_majority_class(train["class"].tolist(), config.classes)
    predictions = np.repeat(majority_class, len(val))
    scores = np.zeros((len(val), len(config.classes)), dtype=float)
    scores[:, config.classes.index(majority_class)] = 1.0
    metrics, per_class, prediction_frame = evaluate_predictions(
        val, predictions, config.classes, scores=scores
    )

    run_id = create_run_id("majority")
    model_dir = config.project_root / "models" / "majority"
    output_dir = model_dir / run_id
    figure_path = config.project_root / "reports" / "figures" / "majority_val_confusion_matrix.png"
    save_evaluation(
        output_dir,
        metrics,
        per_class,
        prediction_frame,
        project_root=config.project_root,
        figure_path=figure_path,
        title="Mehrheitsbaseline · Validierung",
    )
    (output_dir / "model.json").write_text(
        json.dumps(
            {
                "model": "majority",
                "majority_class": majority_class,
                "class_order": list(config.classes),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    write_latest_pointer(model_dir, run_id)
    append_experiment_log(
        config.project_root / "reports" / "experiment_log.csv",
        run_id=run_id,
        model="majority",
        config=project_relative(config.config_path, config.project_root),
        train_size=len(train),
        val_macro_f1=float(metrics["macro_f1"]),
        notes=f"predicts {majority_class}; validation only",
    )
    return {
        "run_id": run_id,
        "majority_class": majority_class,
        "train_images": len(train),
        "validation_images": len(val),
        "validation_accuracy": metrics["accuracy"],
        "validation_macro_f1": metrics["macro_f1"],
        "output_dir": str(output_dir),
        "test_evaluated": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the majority-class validation baseline.")
    parser.add_argument("--dataset-config", default="configs/dataset.yaml")
    args = parser.parse_args(argv)
    print(json.dumps(run_majority_baseline(args.dataset_config), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
