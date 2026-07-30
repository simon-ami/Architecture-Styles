from __future__ import annotations

import random
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn

from archstyle.activation_image import (
    FourierMagnitudePrior,
    create_fourier_parameters,
    create_phase_parameters,
    fourier_to_rgb,
    image_regularization,
    imagenet_denormalize,
    imagenet_normalize,
    phase_to_rgb,
    stable_seed,
    transformation_robustness,
)
from archstyle.config import project_relative
from archstyle.deep_learning import build_transforms
from archstyle.interpretability import CLASS_DISPLAY_NAMES, LoadedModel


@dataclass(frozen=True)
class ClassOptimizationResult:
    class_index: int
    class_name: str
    restart: int
    seed: int
    initial_target_logit: float
    final_target_logit: float
    initial_margin: float
    final_margin: float
    final_probability: float
    final_prediction_index: int
    final_prediction: str
    total_variation: float
    l2_distance: float
    image: torch.Tensor


def validate_class_output_config(settings: dict[str, Any]) -> None:
    if settings.get("objective") != "target_logit_minus_logsumexp_other_logits":
        raise ValueError(
            "Class-output objective must be target_logit_minus_logsumexp_other_logits."
        )
    parameterization = settings.get("parameterization")
    if parameterization not in {"fourier", "fixed_train_magnitude_phase_only"}:
        raise ValueError(
            "Class-output parameterization must be fourier or fixed_train_magnitude_phase_only."
        )
    positive_integers = (
        "fourier_resolution",
        "steps",
        "checkpoint_interval",
        "restarts",
        "anchors_per_class",
    )
    invalid_integers = [key for key in positive_integers if int(settings.get(key, 0)) < 1]
    if invalid_integers:
        raise ValueError(f"Class-output values must be positive: {invalid_integers}")
    if int(settings["checkpoint_interval"]) > int(settings["steps"]):
        raise ValueError("Class-output checkpoint_interval cannot exceed steps.")
    if float(settings.get("learning_rate", 0)) <= 0:
        raise ValueError("Class-output learning_rate must be positive.")
    if parameterization == "fourier":
        if float(settings.get("initialization_std", 0)) <= 0:
            raise ValueError("Class-output initialization_std must be positive.")
        if float(settings.get("frequency_decay_power", 0)) <= 0:
            raise ValueError("Class-output frequency_decay_power must be positive.")
    if not isinstance(settings.get("cosine_schedule", False), bool):
        raise ValueError("Class-output cosine_schedule must be boolean.")
    if int(settings.get("jitter_pixels", -1)) < 0:
        raise ValueError("Class-output jitter_pixels cannot be negative.")
    scale_factors = settings.get("scale_factors")
    if (
        not isinstance(scale_factors, list)
        or not scale_factors
        or any(float(value) <= 0 for value in scale_factors)
        or 1.0 not in scale_factors
    ):
        raise ValueError("Class-output scale_factors must be positive and include 1.0.")
    for key in ("total_variation_weight", "l2_weight"):
        if float(settings.get(key, -1)) < 0:
            raise ValueError(f"Class-output {key} cannot be negative.")


def class_margin(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    if logits.ndim != 2 or logits.shape[1] < 2:
        raise ValueError(f"Class-margin logits must have shape (N, C>=2), got {logits.shape}.")
    if targets.ndim != 1 or len(targets) != len(logits):
        raise ValueError("Class-margin targets must contain one class index per logit row.")
    if targets.numel() and (int(targets.min()) < 0 or int(targets.max()) >= logits.shape[1]):
        raise ValueError(f"Class-margin target index is outside [0, {logits.shape[1] - 1}].")
    target_logits = logits.gather(1, targets[:, None]).squeeze(1)
    other_mask = torch.ones_like(logits, dtype=torch.bool)
    other_mask.scatter_(1, targets[:, None], False)
    other_logits = logits.masked_fill(~other_mask, float("-inf"))
    return target_logits - torch.logsumexp(other_logits, dim=1)


def _validate_logits(logits: torch.Tensor, batch_size: int, class_count: int) -> None:
    if logits.shape != (batch_size, class_count):
        raise ValueError(
            f"Model must return logits with shape {(batch_size, class_count)}, got {logits.shape}."
        )
    if not torch.isfinite(logits).all():
        raise ValueError("Class-output optimization produced non-finite logits.")


def _restore_module_modes(training_states: Sequence[tuple[nn.Module, bool]]) -> None:
    for module, training in training_states:
        module.training = training


def maximize_class_outputs(
    model: nn.Module,
    classes: Sequence[str],
    *,
    model_name: str,
    image_size: int,
    fourier_resolution: int,
    initialization_std: float,
    frequency_decay_power: float,
    steps: int,
    checkpoint_interval: int,
    restarts: int,
    learning_rate: float,
    jitter_pixels: int,
    scale_factors: Sequence[float],
    total_variation_weight: float,
    l2_weight: float,
    seed: int,
    device: torch.device,
    phase_only_prior: FourierMagnitudePrior | None = None,
    cosine_schedule: bool = False,
) -> tuple[ClassOptimizationResult, ...]:
    classes = tuple(classes)
    if len(classes) < 2:
        raise ValueError("Class-output optimization requires at least two classes.")
    if fourier_resolution != image_size:
        raise ValueError("Fourier resolution must equal the model input size.")
    if min(steps, restarts) < 1 or learning_rate <= 0:
        raise ValueError("Steps, restarts, and learning rate must be positive.")

    target_indices = [index for index in range(len(classes)) for _ in range(restarts)]
    restart_indices = [restart for _ in classes for restart in range(restarts)]
    restart_seeds = [
        (
            stable_seed(
                seed,
                "fixed_magnitude_phase_only",
                model_name,
                class_name,
                restart,
            )
            if phase_only_prior is not None
            else stable_seed(seed, model_name, class_name, restart)
        )
        for class_name in classes
        for restart in range(restarts)
    ]
    parameters = (
        create_fourier_parameters(
            restart_seeds,
            resolution=fourier_resolution,
            initialization_std=initialization_std,
            device=device,
        )
        if phase_only_prior is None
        else create_phase_parameters(
            restart_seeds,
            resolution=fourier_resolution,
            device=device,
        )
    )
    if phase_only_prior is not None and phase_only_prior.resolution != fourier_resolution:
        raise ValueError("Phase-only prior resolution must equal the Fourier resolution.")
    targets = torch.tensor(target_indices, dtype=torch.long, device=device)
    optimizer = torch.optim.Adam([parameters], lr=learning_rate)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=0.0)
        if cosine_schedule
        else None
    )
    jitter_rngs = [random.Random(value) for value in restart_seeds]
    state_snapshot = {
        name: value.detach().to(device="cpu", copy=True)
        for name, value in model.state_dict().items()
    }
    parameter_states = [(parameter, parameter.requires_grad) for parameter in model.parameters()]
    training_states = [(module, module.training) for module in model.modules()]
    model.eval()
    for parameter, _ in parameter_states:
        parameter.requires_grad_(False)

    def rgb_images() -> torch.Tensor:
        return (
            fourier_to_rgb(
                parameters,
                resolution=fourier_resolution,
                decay_power=frequency_decay_power,
            )
            if phase_only_prior is None
            else phase_to_rgb(parameters, phase_only_prior)
        )

    def logits_for(images: torch.Tensor) -> torch.Tensor:
        logits = model(imagenet_normalize(images))
        if not isinstance(logits, torch.Tensor):
            raise TypeError(f"Model returned {type(logits).__name__}, expected torch.Tensor.")
        _validate_logits(logits, len(targets), len(classes))
        return logits

    try:
        with torch.no_grad():
            initial_images = rgb_images()
            initial_logits = logits_for(initial_images).detach()
            initial_margins = class_margin(initial_logits, targets)
            best_images = initial_images.detach().clone()
            best_logits = initial_logits.clone()
            best_margins = initial_margins.clone()
        for step in range(1, steps + 1):
            optimizer.zero_grad(set_to_none=True)
            images = rgb_images()
            transformed = torch.cat(
                [
                    transformation_robustness(
                        images[index : index + 1],
                        jitter_pixels=jitter_pixels,
                        scale_factors=scale_factors,
                        rng=rng,
                    )
                    for index, rng in enumerate(jitter_rngs)
                ]
            )
            logits = logits_for(transformed)
            margins = class_margin(logits, targets)
            total_variation, l2_distance = image_regularization(images)
            losses = -margins + total_variation_weight * total_variation + l2_weight * l2_distance
            if not torch.isfinite(losses).all():
                raise ValueError("Class-output optimization produced a non-finite loss.")
            losses.mean().backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            if step % checkpoint_interval == 0 or step == steps:
                with torch.no_grad():
                    candidate_images = rgb_images()
                    candidate_logits = logits_for(candidate_images).detach()
                    candidate_margins = class_margin(candidate_logits, targets)
                    improved = candidate_margins > best_margins
                    best_margins = torch.where(improved, candidate_margins, best_margins)
                    best_logits = torch.where(improved[:, None], candidate_logits, best_logits)
                    best_images = torch.where(
                        improved[:, None, None, None], candidate_images, best_images
                    )
        with torch.no_grad():
            images = best_images
            final_logits = best_logits
            final_margins = best_margins
            probabilities = final_logits.softmax(dim=1)
            final_predictions = final_logits.argmax(dim=1)
            total_variation, l2_distance = image_regularization(images)
    finally:
        model.load_state_dict(state_snapshot, strict=True)
        for parameter, requires_grad in parameter_states:
            parameter.requires_grad_(requires_grad)
        _restore_module_modes(training_states)

    metrics = (
        initial_margins,
        final_margins,
        probabilities,
        total_variation,
        l2_distance,
        images,
    )
    if any(not torch.isfinite(value).all() for value in metrics):
        raise ValueError("Class-output optimization produced non-finite results.")
    if float(images.min()) < 0 or float(images.max()) > 1:
        raise ValueError("Class-output optimization produced RGB values outside [0, 1].")
    margin_gains = final_margins - initial_margins
    if (margin_gains <= 0).any():
        failed = torch.nonzero(margin_gains <= 0).flatten().tolist()
        raise ValueError(f"Class margin did not improve for optimization rows {failed}.")
    if not torch.equal(final_predictions, targets):
        failed = torch.nonzero(final_predictions != targets).flatten().tolist()
        raise ValueError(f"Final synthetic images missed their target class in rows {failed}.")

    return tuple(
        ClassOptimizationResult(
            class_index=class_index,
            class_name=classes[class_index],
            restart=restart,
            seed=restart_seed,
            initial_target_logit=float(initial_logits[index, class_index].cpu()),
            final_target_logit=float(final_logits[index, class_index].cpu()),
            initial_margin=float(initial_margins[index].cpu()),
            final_margin=float(final_margins[index].cpu()),
            final_probability=float(probabilities[index, class_index].cpu()),
            final_prediction_index=int(final_predictions[index].cpu()),
            final_prediction=classes[int(final_predictions[index].cpu())],
            total_variation=float(total_variation[index].cpu()),
            l2_distance=float(l2_distance[index].cpu()),
            image=images[index].detach().cpu(),
        )
        for index, (class_index, restart, restart_seed) in enumerate(
            zip(target_indices, restart_indices, restart_seeds, strict=True)
        )
    )


def select_class_anchors(
    predictions: pd.DataFrame,
    classes: Sequence[str],
    *,
    model_name: str,
    model_run: str,
    anchors_per_class: int,
) -> pd.DataFrame:
    required = {
        "image_id",
        "image_path",
        "true_class",
        "split",
        "predicted_class",
        "prediction_probability",
    }
    missing = sorted(required - set(predictions))
    if missing:
        raise ValueError(f"Anchor selection is missing prediction columns: {missing}.")
    if anchors_per_class < 1:
        raise ValueError("Anchor count must be positive.")
    if not predictions["split"].eq("val").all():
        raise ValueError("Class anchors may be selected from validation predictions only.")

    rows: list[dict[str, Any]] = []
    for class_index, class_name in enumerate(classes):
        correct = predictions[
            predictions["true_class"].eq(class_name) & predictions["predicted_class"].eq(class_name)
        ].copy()
        correct["prediction_probability"] = pd.to_numeric(
            correct["prediction_probability"], errors="raise"
        )
        if not torch.isfinite(torch.tensor(correct["prediction_probability"].to_numpy())).all():
            raise ValueError(f"Class {class_name!r} contains non-finite anchor probabilities.")
        correct = correct.sort_values(
            ["prediction_probability", "image_id"],
            ascending=[False, True],
            kind="stable",
        )
        if len(correct) < anchors_per_class:
            raise ValueError(
                f"{model_name} has only {len(correct)} correctly classified validation images "
                f"for {class_name!r}; {anchors_per_class} are required."
            )
        for anchor_rank, row in enumerate(correct.head(anchors_per_class).itertuples(), start=1):
            rows.append(
                {
                    "model": model_name,
                    "model_run": model_run,
                    "class_index": class_index,
                    "class_name": class_name,
                    "anchor_rank": anchor_rank,
                    "image_id": row.image_id,
                    "image_path": row.image_path,
                    "true_class": row.true_class,
                    "predicted_class": row.predicted_class,
                    "prediction_probability": float(row.prediction_probability),
                    "split": row.split,
                }
            )
    return pd.DataFrame(rows)


def class_slug(class_name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", class_name.lower()).strip("_")


def _save_rgb_image(path: Path, image: torch.Tensor) -> None:
    if not torch.isfinite(image).all() or float(image.min()) < 0 or float(image.max()) > 1:
        raise ValueError(f"Cannot save invalid RGB values to {path}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    array = image.permute(1, 2, 0).mul(255).round().to(torch.uint8).numpy()
    Image.fromarray(np.asarray(array), mode="RGB").save(path)


def create_class_output_artifacts(
    loaded: LoadedModel,
    classes: Sequence[str],
    settings: dict[str, Any],
    *,
    base_seed: int,
    device: torch.device,
    output_dir: Path,
    project_root: Path,
    phase_only_prior: FourierMagnitudePrior | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    optimization_rows = []
    image_size = int(loaded.config["training"]["image_size"])
    results = maximize_class_outputs(
        loaded.model,
        classes,
        model_name=loaded.name,
        image_size=image_size,
        fourier_resolution=int(settings["fourier_resolution"]),
        initialization_std=float(settings.get("initialization_std", 1.0)),
        frequency_decay_power=float(settings.get("frequency_decay_power", 1.0)),
        steps=int(settings["steps"]),
        checkpoint_interval=int(settings["checkpoint_interval"]),
        restarts=int(settings["restarts"]),
        learning_rate=float(settings["learning_rate"]),
        jitter_pixels=int(settings["jitter_pixels"]),
        scale_factors=settings["scale_factors"],
        total_variation_weight=float(settings["total_variation_weight"]),
        l2_weight=float(settings["l2_weight"]),
        seed=base_seed,
        device=device,
        phase_only_prior=phase_only_prior,
        cosine_schedule=bool(settings.get("cosine_schedule", False)),
    )
    for result in results:
        image_path = (
            Path("images")
            / "class_output"
            / str(settings.get("parameterization", "fourier"))
            / loaded.name
            / class_slug(result.class_name)
            / f"restart_{result.restart:02d}.png"
        )
        _save_rgb_image(output_dir / image_path, result.image)
        optimization_rows.append(
            {
                "model": loaded.name,
                "model_run": loaded.run_id,
                "parameterization": str(settings.get("parameterization", "fourier")),
                "fourier_resolution": int(settings["fourier_resolution"]),
                "class_index": result.class_index,
                "class_name": result.class_name,
                "restart": result.restart,
                "seed": result.seed,
                "initial_target_logit": result.initial_target_logit,
                "final_target_logit": result.final_target_logit,
                "target_logit_gain": result.final_target_logit - result.initial_target_logit,
                "initial_class_margin": result.initial_margin,
                "final_class_margin": result.final_margin,
                "class_margin_gain": result.final_margin - result.initial_margin,
                "final_target_probability": result.final_probability,
                "final_prediction_index": result.final_prediction_index,
                "final_prediction": result.final_prediction,
                "total_variation": result.total_variation,
                "l2_distance": result.l2_distance,
                "image_path": image_path.as_posix(),
            }
        )
    anchors = select_class_anchors(
        loaded.predictions,
        classes,
        model_name=loaded.name,
        model_run=loaded.run_id,
        anchors_per_class=int(settings["anchors_per_class"]),
    )
    anchors["image_path"] = anchors["image_path"].map(
        lambda value: project_relative(Path(value), project_root)
    )
    return pd.DataFrame(optimization_rows), anchors


def _validation_rgb(path: Path, loaded: LoadedModel) -> torch.Tensor:
    _, validation_transform = build_transforms(loaded.config)
    with Image.open(path) as source:
        normalized = validation_transform(source.convert("RGB"))
    image = imagenet_denormalize(normalized)
    if not torch.isfinite(image).all() or float(image.min()) < 0 or float(image.max()) > 1:
        raise ValueError(f"Validation preprocessing produced invalid RGB values for {path}.")
    return image


def generate_class_comparison_figure(
    optimizations: pd.DataFrame,
    anchors: pd.DataFrame,
    *,
    loaded: LoadedModel,
    classes: Sequence[str],
    output_dir: Path,
    project_root: Path,
    path: Path,
) -> None:
    model_optimizations = optimizations[optimizations["model"].eq(loaded.name)]
    model_anchors = anchors[anchors["model"].eq(loaded.name)]
    restart_count = int(model_optimizations["restart"].nunique())
    anchors_per_class = int(model_anchors["anchor_rank"].nunique())
    figure, axes = plt.subplots(
        len(classes),
        restart_count + anchors_per_class,
        figsize=(2.45 * (restart_count + anchors_per_class), 2.7 * len(classes)),
        squeeze=False,
    )
    for class_index, class_name in enumerate(classes):
        synthetic_rows = model_optimizations[
            model_optimizations["class_name"].eq(class_name)
        ].sort_values("restart", kind="stable")
        anchor_rows = model_anchors[model_anchors["class_name"].eq(class_name)].sort_values(
            "anchor_rank", kind="stable"
        )
        if len(synthetic_rows) != restart_count or len(anchor_rows) != anchors_per_class:
            raise ValueError(f"Incomplete class comparison rows for {loaded.name} / {class_name}.")
        for column, row in enumerate(synthetic_rows.itertuples(index=False)):
            with Image.open(output_dir / row.image_path) as source:
                axes[class_index, column].imshow(source.convert("RGB"))
            if class_index == 0:
                axes[class_index, column].set_title(
                    f"Synthese {row.restart + 1}", fontsize=11, pad=6
                )
        for anchor_offset, row in enumerate(anchor_rows.itertuples(index=False)):
            column = restart_count + anchor_offset
            anchor_path = Path(row.image_path)
            if not anchor_path.is_absolute():
                anchor_path = project_root / anchor_path
            image = _validation_rgb(anchor_path, loaded)
            axes[class_index, column].imshow(image.permute(1, 2, 0).numpy())
            if class_index == 0:
                axes[class_index, column].set_title(
                    f"Referenz {row.anchor_rank}", fontsize=11, pad=6
                )
        axes[class_index, 0].set_ylabel(
            CLASS_DISPLAY_NAMES.get(class_name, class_name), fontsize=11
        )
        for axis in axes[class_index]:
            axis.set_xticks([])
            axis.set_yticks([])
    label = "ResNet18" if loaded.name == "resnet18" else "Swin-Tiny"
    figure.suptitle(
        f"{label}: Activation Maximization für Baustile und reale Referenzbilder",
        fontsize=15,
        y=0.995,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.98), h_pad=0.7, w_pad=0.6)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)
