from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import yaml
from sklearn.svm import LinearSVC

from archstyle.config import load_dataset_config, project_relative
from archstyle.dataset import load_splits
from archstyle.evaluate import evaluate_predictions, save_evaluation
from archstyle.experiments import (
    append_experiment_log,
    create_run_id,
    load_yaml,
    write_latest_pointer,
)
from archstyle.features_hog import load_or_extract_hog, validate_hog_config


def select_best_candidate(candidates: list[dict[str, float]]) -> dict[str, float]:
    if not candidates:
        raise ValueError("No HOG+SVM candidates were evaluated.")
    return max(
        candidates,
        key=lambda item: (item["macro_f1"], item["accuracy"], -item["C"]),
    )


def reorder_decision_scores(
    scores: np.ndarray,
    model_classes: np.ndarray,
    classes: tuple[str, ...],
) -> np.ndarray:
    score_array = np.asarray(scores)
    if score_array.ndim == 1 and len(model_classes) == 2:
        score_array = np.column_stack((-score_array, score_array))
    indices = [int(np.where(model_classes == class_name)[0][0]) for class_name in classes]
    return score_array[:, indices]


def run_hog_training(
    experiment_config: str | Path,
    dataset_config: str | Path,
) -> dict[str, object]:
    data_config = load_dataset_config(dataset_config)
    experiment_path, experiment = load_yaml(experiment_config)
    feature_config = validate_hog_config(experiment)
    model_config = _validate_model_config(experiment)
    splits = load_splits(data_config, requested_splits=("train", "val"))
    train = splits[splits["split"].eq("train")].reset_index(drop=True)
    val = splits[splits["split"].eq("val")].reset_index(drop=True)

    model_dir = data_config.project_root / "models" / "hog_svm"
    cache_dir = model_dir / "cache"
    train_features, train_labels, train_cache, train_cache_hit = load_or_extract_hog(
        train, feature_config, cache_dir
    )
    val_features, val_labels, val_cache, val_cache_hit = load_or_extract_hog(
        val, feature_config, cache_dir
    )

    candidates: list[dict[str, float]] = []
    fitted_models: dict[float, LinearSVC] = {}
    for c_value in (float(value) for value in model_config["C_values"]):
        model = LinearSVC(
            C=c_value,
            class_weight=model_config["class_weight"],
            max_iter=int(model_config["max_iter"]),
            random_state=data_config.split_seed,
        )
        model.fit(train_features, train_labels)
        candidate_metrics, _, _ = evaluate_predictions(
            val,
            model.predict(val_features),
            data_config.classes,
        )
        candidates.append(
            {
                "C": c_value,
                "macro_f1": float(candidate_metrics["macro_f1"]),
                "accuracy": float(candidate_metrics["accuracy"]),
            }
        )
        fitted_models[c_value] = model

    best = select_best_candidate(candidates)
    selected_model = fitted_models[best["C"]]
    predictions = selected_model.predict(val_features)
    scores = reorder_decision_scores(
        selected_model.decision_function(val_features),
        selected_model.classes_,
        data_config.classes,
    )
    metrics, per_class, prediction_frame = evaluate_predictions(
        val,
        predictions,
        data_config.classes,
        scores=scores,
    )

    run_id = create_run_id("hog_svm")
    output_dir = model_dir / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_path = (
        data_config.project_root / "reports" / "figures" / "hog_svm_val_confusion_matrix.png"
    )
    save_evaluation(
        output_dir,
        metrics,
        per_class,
        prediction_frame,
        project_root=data_config.project_root,
        figure_path=figure_path,
        title="HOG + SVM · Validierung",
    )
    joblib.dump(selected_model, output_dir / "model.joblib")
    (output_dir / "config.yaml").write_text(
        yaml.safe_dump(experiment, sort_keys=False),
        encoding="utf-8",
    )
    (output_dir / "label_mapping.json").write_text(
        json.dumps(
            {str(index): class_name for index, class_name in enumerate(data_config.classes)},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (output_dir / "model_selection.json").write_text(
        json.dumps({"selected": best, "candidates": candidates}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_latest_pointer(model_dir, run_id)
    append_experiment_log(
        data_config.project_root / "reports" / "experiment_log.csv",
        run_id=run_id,
        model="hog_svm",
        config=project_relative(experiment_path, data_config.project_root),
        train_size=len(train),
        val_macro_f1=float(metrics["macro_f1"]),
        notes=f"selected C={best['C']:g}; validation only",
    )
    return {
        "run_id": run_id,
        "selected_C": best["C"],
        "candidates": candidates,
        "feature_dimensions": int(train_features.shape[1]),
        "train_images": len(train),
        "validation_images": len(val),
        "validation_accuracy": metrics["accuracy"],
        "validation_macro_f1": metrics["macro_f1"],
        "train_cache": str(train_cache),
        "train_cache_hit": train_cache_hit,
        "validation_cache": str(val_cache),
        "validation_cache_hit": val_cache_hit,
        "output_dir": str(output_dir),
        "test_evaluated": False,
    }


def _validate_model_config(experiment: dict[str, Any]) -> dict[str, Any]:
    model = experiment.get("model")
    if not isinstance(model, dict):
        raise ValueError("HOG config requires a 'model' mapping.")
    if model.get("type") != "LinearSVC":
        raise ValueError("HOG training supports model.type=LinearSVC only.")
    c_values = model.get("C_values")
    if not isinstance(c_values, list) or not c_values:
        raise ValueError("model.C_values must be a non-empty list.")
    if any(float(value) <= 0 for value in c_values):
        raise ValueError("All model.C_values must be greater than zero.")
    return model


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train and validate the HOG+LinearSVC baseline.")
    parser.add_argument("--config", default="configs/hog_svm.yaml")
    parser.add_argument("--dataset-config", default="configs/dataset.yaml")
    args = parser.parse_args(argv)
    summary = run_hog_training(args.config, args.dataset_config)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
