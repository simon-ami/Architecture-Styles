from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    device: torch.device,
    *,
    amp_enabled: bool,
    set_mode: Callable[[nn.Module], None],
) -> float:
    set_mode(model)
    loss_sum = 0.0
    images_seen = 0
    for images, labels, _ in tqdm(loader, desc="train", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        context = autocast(device.type, enabled=amp_enabled) if amp_enabled else nullcontext()
        with context:
            logits = model(images)
            loss = criterion(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        loss_sum += float(loss.detach()) * len(images)
        images_seen += len(images)
    return loss_sum / images_seen


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    *,
    number_of_classes: int,
    amp_enabled: bool,
) -> dict[str, float]:
    model.eval()
    loss_sum = 0.0
    images_seen = 0
    labels_all: list[int] = []
    predictions_all: list[int] = []
    with torch.inference_mode():
        for images, labels, _ in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            context = autocast(device.type, enabled=amp_enabled) if amp_enabled else nullcontext()
            with context:
                logits = model(images)
                loss = criterion(logits, labels)
            predictions = logits.argmax(dim=1)
            loss_sum += float(loss) * len(images)
            images_seen += len(images)
            labels_all.extend(labels.cpu().tolist())
            predictions_all.extend(predictions.cpu().tolist())
    return {
        "loss": loss_sum / images_seen,
        "accuracy": float(accuracy_score(labels_all, predictions_all)),
        "macro_f1": float(
            f1_score(
                labels_all,
                predictions_all,
                labels=list(range(number_of_classes)),
                average="macro",
                zero_division=0,
            )
        ),
    }


def predict_probabilities(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    number_of_classes: int,
    amp_enabled: bool,
) -> np.ndarray:
    model.eval()
    output = np.empty((len(loader.dataset), number_of_classes), dtype=np.float32)
    with torch.inference_mode():
        for images, _, indices in loader:
            images = images.to(device, non_blocking=True)
            context = autocast(device.type, enabled=amp_enabled) if amp_enabled else nullcontext()
            with context:
                probabilities = torch.softmax(model(images), dim=1)
            output[indices.numpy()] = probabilities.cpu().numpy()
    return output


def plot_training_history(
    history: pd.DataFrame,
    output_path: Path,
    *,
    model_label: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(history["epoch"], history["train_loss"], label="Train loss")
    axes[0].plot(history["epoch"], history["validation_loss"], label="Validation loss")
    axes[0].set(xlabel="Epoch", ylabel="Loss", title=f"{model_label} loss")
    axes[0].legend()
    axes[1].plot(history["epoch"], history["validation_accuracy"], label="Accuracy")
    axes[1].plot(history["epoch"], history["validation_macro_f1"], label="Macro F1")
    axes[1].set(xlabel="Epoch", ylabel="Score", ylim=(0, 1), title="Validation metrics")
    axes[1].legend()
    stage_boundary = int((history["stage"] == "warmup").sum())
    for axis in axes:
        axis.axvline(stage_boundary + 0.5, color="gray", linestyle="--", linewidth=1)
        axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)
