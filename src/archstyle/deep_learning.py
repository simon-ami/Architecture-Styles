from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import InterpolationMode

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class SplitImageDataset(Dataset):
    def __init__(
        self,
        rows: pd.DataFrame,
        classes: Sequence[str],
        transform: Callable[[Image.Image], torch.Tensor],
    ) -> None:
        self.rows = rows.reset_index(drop=True).copy()
        self.classes = tuple(classes)
        self.class_to_index = {class_name: index for index, class_name in enumerate(self.classes)}
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        row = self.rows.iloc[index]
        with Image.open(row["image_path"]) as source:
            image = self.transform(source.convert("RGB"))
        return image, self.class_to_index[row["class"]], index


@dataclass(frozen=True)
class CheckpointScore:
    macro_f1: float
    accuracy: float
    epoch: int


def validate_resnet_config(config: dict[str, Any]) -> dict[str, Any]:
    model = config.get("model")
    training = config.get("training")
    augmentation = config.get("augmentation")
    if not isinstance(model, dict) or model.get("name") != "resnet18":
        raise ValueError("ResNet config requires model.name=resnet18.")
    if model.get("source") != "torchvision":
        raise ValueError("ResNet config requires model.source=torchvision.")
    if not isinstance(training, dict):
        raise ValueError("ResNet config requires a training mapping.")
    if not isinstance(augmentation, dict):
        raise ValueError("ResNet config requires an augmentation mapping.")

    required_training = (
        "image_size",
        "batch_size",
        "warmup_epochs",
        "finetune_epochs",
        "head_learning_rate",
        "backbone_learning_rate",
        "weight_decay",
        "optimizer",
        "early_stopping_patience",
        "class_weight",
        "num_workers",
        "amp",
        "seed",
    )
    missing = [key for key in required_training if key not in training]
    if missing:
        raise ValueError(f"ResNet training config is missing keys: {missing}")
    if training["optimizer"] != "adamw":
        raise ValueError("ResNet training supports training.optimizer=adamw only.")
    if training["class_weight"] != "balanced":
        raise ValueError("ResNet training supports training.class_weight=balanced only.")
    if min(int(training["warmup_epochs"]), int(training["finetune_epochs"])) < 1:
        raise ValueError("Warm-up and fine-tuning epochs must both be positive.")
    if min(float(training["head_learning_rate"]), float(training["backbone_learning_rate"])) <= 0:
        raise ValueError("Learning rates must be greater than zero.")
    if float(training["weight_decay"]) < 0:
        raise ValueError("Weight decay cannot be negative.")
    return config


def build_transforms(config: dict[str, Any]) -> tuple[transforms.Compose, transforms.Compose]:
    training = config["training"]
    augmentation = config["augmentation"]
    image_size = int(training["image_size"])
    jitter = augmentation["color_jitter"]
    interpolation = _interpolation_mode(config["model"].get("interpolation", "bilinear"))
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(
                image_size,
                scale=tuple(float(value) for value in augmentation["crop_scale"]),
                interpolation=interpolation,
            ),
            transforms.RandomHorizontalFlip(p=float(augmentation["horizontal_flip_probability"])),
            transforms.ColorJitter(
                brightness=float(jitter["brightness"]),
                contrast=float(jitter["contrast"]),
                saturation=float(jitter["saturation"]),
                hue=float(jitter["hue"]),
            ),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    validation_transform = transforms.Compose(
        [
            transforms.Resize(256, interpolation=interpolation),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return train_transform, validation_transform


def _interpolation_mode(value: str) -> InterpolationMode:
    modes = {
        "bilinear": InterpolationMode.BILINEAR,
        "bicubic": InterpolationMode.BICUBIC,
    }
    try:
        return modes[value]
    except KeyError as error:
        raise ValueError(f"Unsupported image interpolation: {value}") from error


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(worker_id: int) -> None:
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_training_loader(
    rows: pd.DataFrame,
    classes: Sequence[str],
    config: dict[str, Any],
    *,
    device: torch.device,
) -> DataLoader:
    train_transform, _ = build_transforms(config)
    training = config["training"]
    generator = torch.Generator().manual_seed(int(training["seed"]))
    return DataLoader(
        SplitImageDataset(rows, classes, train_transform),
        batch_size=int(training["batch_size"]),
        num_workers=int(training["num_workers"]),
        pin_memory=device.type == "cuda",
        worker_init_fn=seed_worker,
        shuffle=True,
        generator=generator,
    )


def build_evaluation_loader(
    rows: pd.DataFrame,
    classes: Sequence[str],
    config: dict[str, Any],
    *,
    device: torch.device,
) -> DataLoader:
    _, validation_transform = build_transforms(config)
    training = config["training"]
    return DataLoader(
        SplitImageDataset(rows, classes, validation_transform),
        batch_size=int(training["batch_size"]),
        num_workers=int(training["num_workers"]),
        pin_memory=device.type == "cuda",
        worker_init_fn=seed_worker,
        shuffle=False,
    )


def build_dataloaders(
    train_rows: pd.DataFrame,
    val_rows: pd.DataFrame,
    classes: Sequence[str],
    config: dict[str, Any],
    *,
    device: torch.device,
) -> tuple[DataLoader, DataLoader]:
    return (
        build_training_loader(train_rows, classes, config, device=device),
        build_evaluation_loader(val_rows, classes, config, device=device),
    )


def balanced_class_weights(
    labels: Sequence[str],
    classes: Sequence[str],
    *,
    device: torch.device | None = None,
) -> torch.Tensor:
    counts = pd.Series(labels).value_counts()
    missing = [class_name for class_name in classes if class_name not in counts]
    if missing:
        raise ValueError(f"Cannot calculate class weights; missing classes: {missing}")
    total = len(labels)
    weights = [total / (len(classes) * int(counts[class_name])) for class_name in classes]
    return torch.tensor(weights, dtype=torch.float32, device=device)


def build_resnet18(number_of_classes: int, *, pretrained: bool) -> nn.Module:
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, number_of_classes)
    return model


def freeze_backbone(model: nn.Module) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.fc.parameters():
        parameter.requires_grad = True


def unfreeze_model(model: nn.Module) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = True


def set_training_mode(model: nn.Module, *, head_only: bool) -> None:
    model.train()
    if head_only:
        for child_name, child in model.named_children():
            if child_name != "fc":
                child.eval()
        model.fc.train()


def build_optimizer(
    model: nn.Module,
    config: dict[str, Any],
    *,
    head_only: bool,
) -> torch.optim.AdamW:
    training = config["training"]
    weight_decay = float(training["weight_decay"])
    head_lr = float(training["head_learning_rate"])
    if head_only:
        return torch.optim.AdamW(model.fc.parameters(), lr=head_lr, weight_decay=weight_decay)
    backbone_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if not name.startswith("fc.") and parameter.requires_grad
    ]
    return torch.optim.AdamW(
        [
            {"params": backbone_parameters, "lr": float(training["backbone_learning_rate"])},
            {"params": model.fc.parameters(), "lr": head_lr},
        ],
        weight_decay=weight_decay,
    )


def is_better_checkpoint(candidate: CheckpointScore, current: CheckpointScore | None) -> bool:
    if current is None:
        return True
    return (candidate.macro_f1, candidate.accuracy, -candidate.epoch) > (
        current.macro_f1,
        current.accuracy,
        -current.epoch,
    )


def should_stop_stage2(epochs_without_improvement: int, patience: int) -> bool:
    return epochs_without_improvement >= patience
