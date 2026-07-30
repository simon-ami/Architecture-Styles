from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.amp import GradScaler

from archstyle.config import load_dataset_config, project_relative
from archstyle.dataset import load_splits
from archstyle.deep_learning import (
    CheckpointScore,
    balanced_class_weights,
    build_dataloaders,
    is_better_checkpoint,
    seed_everything,
    should_stop_stage2,
    unfreeze_model,
)
from archstyle.evaluate import evaluate_predictions, save_evaluation
from archstyle.experiments import (
    append_experiment_log,
    create_run_id,
    load_yaml,
    write_latest_pointer,
)
from archstyle.swin import (
    build_swin_optimizer,
    build_swin_tiny,
    freeze_swin_backbone,
    set_swin_training_mode,
    validate_swin_config,
)
from archstyle.training import (
    evaluate_model,
    plot_training_history,
    predict_probabilities,
    train_one_epoch,
)


def run_swin_training(
    experiment_config: str | Path,
    dataset_config: str | Path,
    *,
    pretrained: bool | None = None,
    device_override: torch.device | None = None,
    seed_override: int | None = None,
    publish_report_figures: bool = True,
    model_factory: Callable[[int, bool], nn.Module] | None = None,
) -> dict[str, object]:
    data_config = load_dataset_config(dataset_config)
    experiment_path, experiment = load_yaml(experiment_config)
    validate_swin_config(experiment)
    training = experiment["training"]
    if seed_override is not None:
        training["seed"] = int(seed_override)
    seed_everything(int(training["seed"]))

    splits = load_splits(data_config, requested_splits=("train", "val"))
    train_rows = splits[splits["split"].eq("train")].reset_index(drop=True)
    val_rows = splits[splits["split"].eq("val")].reset_index(drop=True)
    device = device_override or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader = build_dataloaders(
        train_rows,
        val_rows,
        data_config.classes,
        experiment,
        device=device,
    )

    use_pretrained = (
        bool(experiment["model"].get("pretrained", True)) if pretrained is None else pretrained
    )
    factory = model_factory or (
        lambda number_of_classes, load_pretrained: build_swin_tiny(
            number_of_classes, pretrained=load_pretrained
        )
    )
    model = factory(len(data_config.classes), use_pretrained).to(device)
    class_weights = balanced_class_weights(
        train_rows["class"].tolist(), data_config.classes, device=device
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    amp_enabled = bool(training["amp"]) and device.type == "cuda"
    scaler = GradScaler(device.type, enabled=amp_enabled)

    run_id = create_run_id("swin_tiny")
    model_dir = data_config.project_root / "models" / "swin_tiny"
    output_dir = model_dir / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "best_checkpoint.pt"

    history: list[dict[str, object]] = []
    best_score: CheckpointScore | None = None
    best_metadata: dict[str, object] | None = None
    global_epoch = 0
    stage2_without_improvement = 0
    started = time.perf_counter()

    stages = (
        ("warmup", int(training["warmup_epochs"]), True),
        ("finetune", int(training["finetune_epochs"]), False),
    )
    for stage_name, epochs, head_only in stages:
        if head_only:
            freeze_swin_backbone(model)
        else:
            unfreeze_model(model)
        optimizer = build_swin_optimizer(model, experiment, head_only=head_only)

        for stage_epoch in range(1, epochs + 1):
            global_epoch += 1
            train_loss = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                scaler,
                device,
                amp_enabled=amp_enabled,
                set_mode=lambda current_model, head_only=head_only: set_swin_training_mode(
                    current_model, head_only=head_only
                ),
            )
            validation = evaluate_model(
                model,
                val_loader,
                criterion,
                device,
                number_of_classes=len(data_config.classes),
                amp_enabled=amp_enabled,
            )
            score = CheckpointScore(
                macro_f1=float(validation["macro_f1"]),
                accuracy=float(validation["accuracy"]),
                epoch=global_epoch,
            )
            improved = is_better_checkpoint(score, best_score)
            if improved:
                best_score = score
                best_metadata = {
                    "epoch": global_epoch,
                    "stage": stage_name,
                    "stage_epoch": stage_epoch,
                    "validation_loss": validation["loss"],
                    "validation_accuracy": score.accuracy,
                    "validation_macro_f1": score.macro_f1,
                }
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "class_order": list(data_config.classes),
                        "best": best_metadata,
                    },
                    checkpoint_path,
                )
                if stage_name == "finetune":
                    stage2_without_improvement = 0
            elif stage_name == "finetune":
                stage2_without_improvement += 1

            history.append(
                {
                    "epoch": global_epoch,
                    "stage": stage_name,
                    "stage_epoch": stage_epoch,
                    "train_loss": train_loss,
                    "validation_loss": validation["loss"],
                    "validation_accuracy": validation["accuracy"],
                    "validation_macro_f1": validation["macro_f1"],
                    "checkpoint_selected": improved,
                }
            )
            print(
                f"epoch={global_epoch:02d} stage={stage_name} "
                f"train_loss={train_loss:.4f} val_loss={validation['loss']:.4f} "
                f"val_accuracy={validation['accuracy']:.4f} "
                f"val_macro_f1={validation['macro_f1']:.4f}"
            )
            if stage_name == "finetune" and should_stop_stage2(
                stage2_without_improvement, int(training["early_stopping_patience"])
            ):
                break

    if best_metadata is None:
        raise RuntimeError("Training completed without selecting a checkpoint.")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    probabilities = predict_probabilities(
        model,
        val_loader,
        device,
        number_of_classes=len(data_config.classes),
        amp_enabled=amp_enabled,
    )
    predictions = np.asarray(data_config.classes)[probabilities.argmax(axis=1)]
    metrics, per_class, prediction_frame = evaluate_predictions(
        val_rows,
        predictions,
        data_config.classes,
        scores=probabilities,
        score_label="probability",
    )

    figure_dir = (
        data_config.project_root / "reports" / "figures" if publish_report_figures else output_dir
    )
    figure_suffix = "" if publish_report_figures else f"_seed{int(training['seed'])}"
    save_evaluation(
        output_dir,
        metrics,
        per_class,
        prediction_frame,
        project_root=data_config.project_root,
        figure_path=figure_dir / f"swin_tiny_val_confusion_matrix{figure_suffix}.png",
        title="Swin-Tiny · Validierung",
    )
    history_frame = pd.DataFrame(history)
    history_frame.to_csv(output_dir / "history.csv", index=False)
    plot_training_history(
        history_frame,
        figure_dir / f"swin_tiny_training_curves{figure_suffix}.png",
        model_label="Swin-Tiny",
    )
    (output_dir / "config.yaml").write_text(
        yaml.safe_dump(experiment, sort_keys=False), encoding="utf-8"
    )
    (output_dir / "label_mapping.json").write_text(
        json.dumps(
            {str(index): class_name for index, class_name in enumerate(data_config.classes)},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    selection = {
        "best": best_metadata,
        "epochs_completed": len(history),
        "early_stopped": len(history)
        < int(training["warmup_epochs"]) + int(training["finetune_epochs"]),
    }
    (output_dir / "checkpoint_selection.json").write_text(
        json.dumps(selection, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_latest_pointer(model_dir, run_id)
    append_experiment_log(
        data_config.project_root / "reports" / "experiment_log.csv",
        run_id=run_id,
        model="swin_tiny",
        config=project_relative(experiment_path, data_config.project_root),
        train_size=len(train_rows),
        val_macro_f1=float(metrics["macro_f1"]),
        notes=(
            f"two-stage transfer learning; seed={int(training['seed'])}; "
            f"best epoch={best_metadata['epoch']}; validation only"
        ),
    )
    return {
        "run_id": run_id,
        "device": str(device),
        "amp_enabled": amp_enabled,
        "seed": int(training["seed"]),
        "train_images": len(train_rows),
        "validation_images": len(val_rows),
        "epochs_completed": len(history),
        "best": best_metadata,
        "validation_accuracy": metrics["accuracy"],
        "validation_macro_f1": metrics["macro_f1"],
        "duration_seconds": time.perf_counter() - started,
        "output_dir": str(output_dir),
        "test_evaluated": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train and validate Swin-Tiny transfer learning.")
    parser.add_argument("--config", default="configs/swin_tiny.yaml")
    parser.add_argument("--dataset-config", default="configs/dataset.yaml")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)
    summary = run_swin_training(args.config, args.dataset_config, seed_override=args.seed)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
