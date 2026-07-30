from __future__ import annotations

from typing import Any

import timm
import torch
from torch import nn

SWIN_MODEL_NAME = "swin_tiny_patch4_window7_224.ms_in1k"


def validate_swin_config(config: dict[str, Any]) -> dict[str, Any]:
    model = config.get("model")
    training = config.get("training")
    augmentation = config.get("augmentation")
    if not isinstance(model, dict) or model.get("name") != SWIN_MODEL_NAME:
        raise ValueError(f"Swin config requires model.name={SWIN_MODEL_NAME}.")
    if model.get("source") != "timm":
        raise ValueError("Swin config requires model.source=timm.")
    if model.get("interpolation") != "bicubic":
        raise ValueError("Swin config requires model.interpolation=bicubic.")
    if not isinstance(training, dict):
        raise ValueError("Swin config requires a training mapping.")
    if not isinstance(augmentation, dict):
        raise ValueError("Swin config requires an augmentation mapping.")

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
        raise ValueError(f"Swin training config is missing keys: {missing}")
    if int(training["image_size"]) != 224:
        raise ValueError("Swin-Tiny requires training.image_size=224.")
    if training["optimizer"] != "adamw":
        raise ValueError("Swin-Tiny training supports training.optimizer=adamw only.")
    if training["class_weight"] != "balanced":
        raise ValueError("Swin-Tiny training supports training.class_weight=balanced only.")
    if min(int(training["warmup_epochs"]), int(training["finetune_epochs"])) < 1:
        raise ValueError("Warm-up and fine-tuning epochs must both be positive.")
    if min(float(training["head_learning_rate"]), float(training["backbone_learning_rate"])) <= 0:
        raise ValueError("Learning rates must be greater than zero.")
    if float(training["weight_decay"]) < 0:
        raise ValueError("Weight decay cannot be negative.")
    return config


def build_swin_tiny(number_of_classes: int, *, pretrained: bool) -> nn.Module:
    return timm.create_model(
        SWIN_MODEL_NAME,
        pretrained=pretrained,
        num_classes=number_of_classes,
    )


def swin_classifier(model: nn.Module) -> nn.Module:
    classifier = model.get_classifier()
    if not isinstance(classifier, nn.Module):
        raise TypeError("Swin model classifier must be a torch module.")
    return classifier


def freeze_swin_backbone(model: nn.Module) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in swin_classifier(model).parameters():
        parameter.requires_grad = True


def set_swin_training_mode(model: nn.Module, *, head_only: bool) -> None:
    if head_only:
        model.eval()
        swin_classifier(model).train()
    else:
        model.train()


def build_swin_optimizer(
    model: nn.Module,
    config: dict[str, Any],
    *,
    head_only: bool,
) -> torch.optim.AdamW:
    training = config["training"]
    classifier = swin_classifier(model)
    weight_decay = float(training["weight_decay"])
    head_lr = float(training["head_learning_rate"])
    if head_only:
        return torch.optim.AdamW(classifier.parameters(), lr=head_lr, weight_decay=weight_decay)

    classifier_parameter_ids = {id(parameter) for parameter in classifier.parameters()}
    backbone_parameters = [
        parameter
        for parameter in model.parameters()
        if id(parameter) not in classifier_parameter_ids and parameter.requires_grad
    ]
    return torch.optim.AdamW(
        [
            {"params": backbone_parameters, "lr": float(training["backbone_learning_rate"])},
            {"params": classifier.parameters(), "lr": head_lr},
        ],
        weight_decay=weight_decay,
    )
