from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import time
from collections.abc import Callable
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.svm import LinearSVC
from torch import nn
from torch.amp import GradScaler

from archstyle.baseline_majority import select_majority_class
from archstyle.config import DatasetConfig, load_dataset_config, project_relative
from archstyle.dataset import load_splits
from archstyle.deep_learning import (
    balanced_class_weights,
    build_evaluation_loader,
    build_optimizer,
    build_resnet18,
    build_training_loader,
    freeze_backbone,
    seed_everything,
    set_training_mode,
    unfreeze_model,
    validate_resnet_config,
)
from archstyle.evaluate import evaluate_predictions, save_evaluation
from archstyle.experiments import load_yaml
from archstyle.features_hog import load_or_extract_hog, validate_hog_config
from archstyle.robustness import config_fingerprint, median_finetune_epoch
from archstyle.swin import (
    build_swin_optimizer,
    build_swin_tiny,
    freeze_swin_backbone,
    set_swin_training_mode,
    validate_swin_config,
)
from archstyle.train_hog_svm import reorder_decision_scores
from archstyle.training import predict_probabilities, train_one_epoch

FINAL_CONFIRMATION = "FINAL_TEST"
FINAL_MODELS = ("majority", "hog_svm", "resnet18", "swin_tiny")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def authorize_final_test(
    *, final: bool, confirmation: str, marker_path: Path, results_path: Path
) -> None:
    if not final or confirmation != FINAL_CONFIRMATION:
        raise PermissionError("Final test access requires --final and --confirmation FINAL_TEST.")
    if marker_path.exists() or results_path.exists():
        raise FileExistsError(
            "Final test access has already started or results already exist; reruns are blocked."
        )


def freeze_final_configuration(
    dataset_config: str | Path = "configs/dataset.yaml",
    robustness_config: str | Path = "configs/robustness.yaml",
    hog_config: str | Path = "configs/hog_svm.yaml",
    resnet_config: str | Path = "configs/resnet18.yaml",
    swin_config: str | Path = "configs/swin_tiny.yaml",
    output_path: str | Path = "reports/final_model_manifest.json",
) -> dict[str, Any]:
    data_config = load_dataset_config(dataset_config)
    robustness_path = data_config.project_root / "models" / "robustness" / "summary.json"
    if not robustness_path.is_file():
        raise FileNotFoundError("Run `make robustness-run` before freezing final configuration.")
    robustness = json.loads(robustness_path.read_text(encoding="utf-8"))
    if robustness.get("seeds") != [42, 43, 44] or robustness.get("test_evaluated") is not False:
        raise ValueError("Robustness summary is incomplete or invalid.")

    config_paths = {
        "dataset": Path(dataset_config).resolve(),
        "robustness": Path(robustness_config).resolve(),
        "hog_svm": Path(hog_config).resolve(),
        "resnet18": Path(resnet_config).resolve(),
        "swin_tiny": Path(swin_config).resolve(),
    }
    _, hog = load_yaml(config_paths["hog_svm"])
    _, resnet = load_yaml(config_paths["resnet18"])
    _, swin = load_yaml(config_paths["swin_tiny"])
    validate_hog_config(hog)
    validate_resnet_config(resnet)
    validate_swin_config(swin)
    _, robustness_config_data = load_yaml(config_paths["robustness"])
    if robustness["config_fingerprint"] != config_fingerprint(robustness_config_data):
        raise ValueError("Robustness outputs do not match configs/robustness.yaml.")
    if 0.1 not in [float(value) for value in hog["model"]["C_values"]]:
        raise ValueError("Frozen HOG C=0.1 is absent from the HOG configuration.")

    epochs: dict[str, dict[str, Any]] = {}
    for model in ("resnet18", "swin_tiny"):
        selected: list[int] = []
        for seed in (42, 43, 44):
            run_id = robustness["runs"][model][str(seed)]
            selection_path = (
                data_config.project_root / "models" / model / run_id / "checkpoint_selection.json"
            )
            selection = json.loads(selection_path.read_text(encoding="utf-8"))
            best = selection["best"]
            selected.append(int(best["stage_epoch"]) if best["stage"] == "finetune" else 0)
        model_config = resnet if model == "resnet18" else swin
        epochs[model] = {
            "warmup": int(model_config["training"]["warmup_epochs"]),
            "finetune": median_finetune_epoch(selected),
            "selected_finetune_epochs": selected,
        }

    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(UTC).isoformat(),
        "protocol": "train_plus_validation_then_one_time_test",
        "final_seed": 42,
        "class_order": list(data_config.classes),
        "split": {
            "path": project_relative(data_config.splits_path, data_config.project_root),
            "sha256": file_sha256(data_config.splits_path),
        },
        "configs": {
            name: {
                "path": project_relative(path, data_config.project_root),
                "sha256": file_sha256(path),
            }
            for name, path in config_paths.items()
        },
        "models": {
            "majority": {"strategy": "most_frequent_train_plus_validation_class"},
            "hog_svm": {"C": 0.1, "class_weight": "balanced"},
            "resnet18": epochs["resnet18"],
            "swin_tiny": epochs["swin_tiny"],
        },
        "robustness": robustness,
        "versions": {
            "python": platform.python_version(),
            **{
                package: importlib.metadata.version(package)
                for package in ("numpy", "pandas", "scikit-learn", "torch", "torchvision", "timm")
            },
        },
        "test_evaluated": False,
    }
    target = Path(output_path).resolve()
    if target.exists():
        existing = json.loads(target.read_text(encoding="utf-8"))
        comparable_existing = {key: value for key, value in existing.items() if key != "created_at"}
        comparable_new = {key: value for key, value in manifest.items() if key != "created_at"}
        if comparable_existing != comparable_new:
            raise FileExistsError(f"A different frozen manifest already exists: {target}")
        return existing
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def verify_manifest(manifest: dict[str, Any], data_config: DatasetConfig) -> None:
    if manifest.get("test_evaluated") is not False:
        raise ValueError("Frozen manifest must predate test evaluation.")
    if tuple(manifest["class_order"]) != data_config.classes:
        raise ValueError("Frozen class order no longer matches the dataset configuration.")
    if file_sha256(data_config.splits_path) != manifest["split"]["sha256"]:
        raise ValueError("splits.csv differs from the frozen manifest.")
    for details in manifest["configs"].values():
        path = data_config.project_root / details["path"]
        if not path.is_file() or file_sha256(path) != details["sha256"]:
            raise ValueError(f"Frozen configuration differs or is missing: {path}")


def _train_deep_model(
    model_name: str,
    rows: pd.DataFrame,
    classes: tuple[str, ...],
    experiment: dict[str, Any],
    epochs: dict[str, Any],
    output_dir: Path,
    device: torch.device,
) -> Path:
    resolved = deepcopy(experiment)
    resolved["training"]["seed"] = 42
    resolved["training"]["warmup_epochs"] = int(epochs["warmup"])
    resolved["training"]["finetune_epochs"] = int(epochs["finetune"])
    seed_everything(42)
    loader = build_training_loader(rows, classes, resolved, device=device)
    if model_name == "resnet18":
        model = build_resnet18(len(classes), pretrained=True).to(device)
        freeze = freeze_backbone
        optimizer_builder = build_optimizer
        mode = set_training_mode
    else:
        model = build_swin_tiny(len(classes), pretrained=True).to(device)
        freeze = freeze_swin_backbone
        optimizer_builder = build_swin_optimizer
        mode = set_swin_training_mode
    weights = balanced_class_weights(rows["class"].tolist(), classes, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    amp_enabled = bool(resolved["training"]["amp"]) and device.type == "cuda"
    scaler = GradScaler(device.type, enabled=amp_enabled)
    history: list[dict[str, Any]] = []
    global_epoch = 0
    for stage, count, head_only in (
        ("warmup", int(epochs["warmup"]), True),
        ("finetune", int(epochs["finetune"]), False),
    ):
        if count == 0:
            continue
        freeze(model) if head_only else unfreeze_model(model)
        optimizer = optimizer_builder(model, resolved, head_only=head_only)
        for stage_epoch in range(1, count + 1):
            global_epoch += 1
            loss = train_one_epoch(
                model,
                loader,
                criterion,
                optimizer,
                scaler,
                device,
                amp_enabled=amp_enabled,
                set_mode=lambda current, head_only=head_only: mode(current, head_only=head_only),
            )
            history.append(
                {
                    "epoch": global_epoch,
                    "stage": stage,
                    "stage_epoch": stage_epoch,
                    "train_loss": loss,
                }
            )
            print(
                f"final model={model_name} epoch={global_epoch:02d} stage={stage} "
                f"train_loss={loss:.4f}"
            )
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "checkpoint.pt"
    torch.save({"model_state": model.state_dict(), "class_order": list(classes)}, checkpoint)
    pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)
    (output_dir / "config.yaml").write_text(
        yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8"
    )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return checkpoint


def _load_final_deep_model(
    model_name: str, checkpoint: Path, classes: tuple[str, ...], device: torch.device
) -> nn.Module:
    model = (
        build_resnet18(len(classes), pretrained=False)
        if model_name == "resnet18"
        else build_swin_tiny(len(classes), pretrained=False)
    )
    payload = torch.load(checkpoint, map_location=device, weights_only=True)
    if tuple(payload["class_order"]) != classes:
        raise ValueError(f"Final {model_name} checkpoint class order mismatch.")
    model.load_state_dict(payload["model_state"])
    return model.to(device)


def validate_probability_matrix(
    probabilities: np.ndarray, expected_rows: int, number_of_classes: int
) -> None:
    values = np.asarray(probabilities)
    if values.shape != (expected_rows, number_of_classes):
        raise ValueError(
            f"Expected probability shape {(expected_rows, number_of_classes)}, got {values.shape}."
        )
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Probabilities must be finite and non-negative.")
    if not np.allclose(values.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("Each probability row must sum to one.")


def validate_final_prediction_frame(predictions: pd.DataFrame, test: pd.DataFrame) -> None:
    if len(predictions) != len(test):
        raise ValueError("Final predictions must contain exactly one row per test image.")
    if predictions["image_id"].nunique() != len(test):
        raise ValueError("Final predictions contain missing or duplicate image IDs.")
    if not predictions["split"].eq("test").all():
        raise ValueError("Final predictions contain non-test rows.")


def run_final_evaluation(
    *,
    dataset_config: str | Path = "configs/dataset.yaml",
    manifest_path: str | Path = "reports/final_model_manifest.json",
    final: bool = False,
    confirmation: str = "",
    device_override: torch.device | None = None,
    deep_trainer: Callable[..., Path] | None = None,
    deep_probability_provider: Callable[..., np.ndarray] | None = None,
) -> dict[str, Any]:
    data_config = load_dataset_config(dataset_config)
    manifest_file = Path(manifest_path).resolve()
    if not manifest_file.is_file():
        raise FileNotFoundError("Freeze and commit reports/final_model_manifest.json first.")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    verify_manifest(manifest, data_config)
    final_dir = data_config.project_root / "models" / "final"
    marker = final_dir / "test_access_started.json"
    results_path = data_config.project_root / "reports" / "tables" / "final_test_metrics.csv"
    authorize_final_test(
        final=final, confirmation=confirmation, marker_path=marker, results_path=results_path
    )

    train_val = load_splits(data_config, requested_splits=("train", "val"))
    if set(train_val["split"]) != {"train", "val"}:
        raise ValueError("Final fitting must use exactly train and validation rows.")
    device = device_override or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    majority_class = select_majority_class(train_val["class"].tolist(), data_config.classes)

    hog_details = manifest["configs"]["hog_svm"]
    _, hog_config = load_yaml(data_config.project_root / hog_details["path"])
    feature_config = validate_hog_config(hog_config)
    hog_features, hog_labels, _, _ = load_or_extract_hog(
        train_val, feature_config, final_dir / "hog_svm" / "cache"
    )
    hog_model = LinearSVC(
        C=float(manifest["models"]["hog_svm"]["C"]),
        class_weight="balanced",
        max_iter=int(hog_config["model"]["max_iter"]),
        random_state=int(manifest["final_seed"]),
    )
    hog_model.fit(hog_features, hog_labels)
    (final_dir / "hog_svm").mkdir(parents=True, exist_ok=True)
    joblib.dump(hog_model, final_dir / "hog_svm" / "model.joblib")

    trainer = deep_trainer or _train_deep_model
    checkpoints: dict[str, Path] = {}
    for model_name in ("resnet18", "swin_tiny"):
        config_path = data_config.project_root / manifest["configs"][model_name]["path"]
        _, experiment = load_yaml(config_path)
        checkpoints[model_name] = trainer(
            model_name,
            train_val,
            data_config.classes,
            experiment,
            manifest["models"][model_name],
            final_dir / model_name,
            device,
        )

    final_dir.mkdir(parents=True, exist_ok=True)
    marker.write_text(
        json.dumps(
            {
                "started_at": datetime.now(UTC).isoformat(),
                "manifest_sha256": file_sha256(manifest_file),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    test = load_splits(data_config, requested_splits=("test",), allow_test=True)
    evaluations: dict[str, tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]] = {}

    majority_predictions = np.repeat(majority_class, len(test))
    majority_scores = np.zeros((len(test), len(data_config.classes)), dtype=float)
    majority_scores[:, data_config.classes.index(majority_class)] = 1.0
    evaluations["majority"] = evaluate_predictions(
        test, majority_predictions, data_config.classes, scores=majority_scores
    )

    test_hog, _, _, _ = load_or_extract_hog(test, feature_config, final_dir / "hog_svm" / "cache")
    hog_predictions = hog_model.predict(test_hog)
    hog_scores = reorder_decision_scores(
        hog_model.decision_function(test_hog), hog_model.classes_, data_config.classes
    )
    evaluations["hog_svm"] = evaluate_predictions(
        test, hog_predictions, data_config.classes, scores=hog_scores
    )

    for model_name in ("resnet18", "swin_tiny"):
        _, experiment = load_yaml(
            data_config.project_root / manifest["configs"][model_name]["path"]
        )
        experiment["training"]["seed"] = int(manifest["final_seed"])
        if deep_probability_provider is None:
            model = _load_final_deep_model(
                model_name, checkpoints[model_name], data_config.classes, device
            )
            loader = build_evaluation_loader(test, data_config.classes, experiment, device=device)
            probabilities = predict_probabilities(
                model,
                loader,
                device,
                number_of_classes=len(data_config.classes),
                amp_enabled=bool(experiment["training"]["amp"]) and device.type == "cuda",
            )
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        else:
            probabilities = deep_probability_provider(
                model_name, test, data_config.classes, experiment, checkpoints[model_name], device
            )
        validate_probability_matrix(probabilities, len(test), len(data_config.classes))
        predictions = np.asarray(data_config.classes)[probabilities.argmax(axis=1)]
        evaluations[model_name] = evaluate_predictions(
            test, predictions, data_config.classes, scores=probabilities, score_label="probability"
        )

    metrics_rows: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []
    figure_dir = data_config.project_root / "reports" / "figures"
    model_labels = {
        "majority": "Mehrheitsbaseline",
        "hog_svm": "HOG + SVM",
        "resnet18": "ResNet18",
        "swin_tiny": "Swin-Tiny",
    }
    for model_name in FINAL_MODELS:
        metrics, per_class, predictions = evaluations[model_name]
        validate_final_prediction_frame(predictions, test)
        output_dir = final_dir / "results" / model_name
        save_evaluation(
            output_dir,
            metrics,
            per_class,
            predictions,
            project_root=data_config.project_root,
            figure_path=figure_dir / f"final_{model_name}_test_confusion_matrix.png",
            title=f"{model_labels[model_name]} · Test",
        )
        metrics_rows.append(
            {
                "model": model_name,
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "images": metrics["images"],
            }
        )
        per_class_rows.extend(
            {"model": model_name, **row} for row in per_class.to_dict(orient="records")
        )

    results_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics_rows).to_csv(results_path, index=False)
    pd.DataFrame(per_class_rows).to_csv(
        results_path.with_name("final_test_per_class.csv"), index=False
    )
    summary = {
        "completed_at": datetime.now(UTC).isoformat(),
        "manifest_sha256": file_sha256(manifest_file),
        "train_validation_images": len(train_val),
        "test_images": len(test),
        "models": {
            row["model"]: {"accuracy": row["accuracy"], "macro_f1": row["macro_f1"]}
            for row in metrics_rows
        },
        "test_evaluated": True,
    }
    (data_config.project_root / "reports" / "final_test_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (final_dir / "completed.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Freeze or execute the one-time final evaluation.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    freeze = subparsers.add_parser("freeze")
    freeze.add_argument("--dataset-config", default="configs/dataset.yaml")
    freeze.add_argument("--robustness-config", default="configs/robustness.yaml")
    freeze.add_argument("--output", default="reports/final_model_manifest.json")
    run = subparsers.add_parser("run")
    run.add_argument("--dataset-config", default="configs/dataset.yaml")
    run.add_argument("--manifest", default="reports/final_model_manifest.json")
    run.add_argument("--final", action="store_true")
    run.add_argument("--confirmation", default="")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    if args.command == "freeze":
        result = freeze_final_configuration(
            args.dataset_config, args.robustness_config, output_path=args.output
        )
    else:
        result = run_final_evaluation(
            dataset_config=args.dataset_config,
            manifest_path=args.manifest,
            final=args.final,
            confirmation=args.confirmation,
        )
    result = {**result, "duration_seconds": time.perf_counter() - started}
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
