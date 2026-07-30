from __future__ import annotations

import copy
import json
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from torch import nn

from archstyle.activation_image import (
    FourierMagnitudePrior,
    create_fourier_parameters,
    create_phase_parameters,
    fourier_to_rgb,
    image_regularization,
    imagenet_normalize,
    phase_to_rgb,
    stable_seed,
    transformation_robustness,
)
from archstyle.activation_prior import (
    compute_class_balanced_fourier_prior,
    fourier_prior_digest,
)
from archstyle.class_activation_maximization import (
    create_class_output_artifacts,
    generate_class_comparison_figure,
    validate_class_output_config,
)
from archstyle.config import load_dataset_config, project_relative
from archstyle.dataset import load_splits
from archstyle.deep_learning import build_evaluation_loader, build_transforms
from archstyle.experiments import create_run_id, load_yaml, write_latest_pointer
from archstyle.interpretability import LoadedModel, load_trained_model

MODEL_NAMES = ("resnet18", "swin_tiny")
EXPECTED_LAYERS = {
    "resnet18": {
        "early": "layer1[-1]",
        "middle": "layer3[-1]",
        "late": "layer4[-1]",
    },
    "swin_tiny": {
        "early": "layers[0].blocks[-1].norm1",
        "middle": "layers[2].blocks[-1].norm1",
        "late": "layers[3].blocks[-1].norm1",
    },
}


@dataclass(frozen=True)
class LayerTarget:
    key: str
    path: str
    module: nn.Module
    channels_last: bool


@dataclass(frozen=True)
class LayerRanking:
    target: LayerTarget
    scores: np.ndarray
    activation_shape: tuple[int, ...]


@dataclass(frozen=True)
class OptimizationResult:
    channel: int
    restart: int
    seed: int
    initial_activation: float
    final_activation: float
    total_variation: float
    l2_distance: float
    image: torch.Tensor


def validate_activation_maximization_config(config: dict[str, Any]) -> dict[str, Any]:
    if tuple(config.get("models", {})) != MODEL_NAMES:
        raise ValueError(f"Activation-maximization models must be ordered as {MODEL_NAMES}.")
    section = config.get("activation_maximization")
    if not isinstance(section, dict):
        raise ValueError("Interpretability config is missing activation_maximization mapping.")
    if section.get("layers") != EXPECTED_LAYERS:
        raise ValueError(
            f"Activation-maximization layers must be {EXPECTED_LAYERS}, "
            f"found {section.get('layers')}."
        )

    positive_integer_keys = (
        "channels_per_layer",
        "selection_batch_size",
        "fourier_resolution",
        "steps",
        "checkpoint_interval",
        "restarts",
    )
    invalid_integers = [key for key in positive_integer_keys if int(section.get(key, 0)) < 1]
    if invalid_integers:
        raise ValueError(f"Activation-maximization values must be positive: {invalid_integers}")
    if int(section["checkpoint_interval"]) > int(section["steps"]):
        raise ValueError("Activation-maximization checkpoint_interval cannot exceed steps.")

    if section.get("selection_score") != "mean_spatial_max":
        raise ValueError("Activation-maximization selection_score must be mean_spatial_max.")
    parameterization = section.get("parameterization")
    if parameterization not in {"fourier", "fixed_train_magnitude_phase_only"}:
        raise ValueError(
            "Activation-maximization parameterization must be fourier or "
            "fixed_train_magnitude_phase_only."
        )
    if float(section.get("learning_rate", 0)) <= 0:
        raise ValueError("Activation-maximization learning_rate must be positive.")
    if parameterization == "fourier":
        if float(section.get("initialization_std", 0)) <= 0:
            raise ValueError("Activation-maximization initialization_std must be positive.")
        if float(section.get("frequency_decay_power", 0)) <= 0:
            raise ValueError("Activation-maximization frequency_decay_power must be positive.")
    else:
        prior = section.get("prior")
        if (
            not isinstance(prior, dict)
            or prior.get("split") != "train"
            or prior.get("class_balanced") is not True
            or prior.get("pixel_space") != "rgb_logit"
        ):
            raise ValueError(
                "Phase-only activation maximization requires a class-balanced RGB-logit "
                "prior from train."
            )
        if not 0 < float(prior.get("logit_epsilon", 0)) < 0.5:
            raise ValueError("Activation-maximization prior logit_epsilon must be in (0, 0.5).")
    if not isinstance(section.get("cosine_schedule", False), bool):
        raise ValueError("Activation-maximization cosine_schedule must be boolean.")
    if int(section.get("jitter_pixels", -1)) < 0:
        raise ValueError("Activation-maximization jitter_pixels cannot be negative.")
    scale_factors = section.get("scale_factors")
    if (
        not isinstance(scale_factors, list)
        or not scale_factors
        or any(float(value) <= 0 for value in scale_factors)
        or 1.0 not in scale_factors
    ):
        raise ValueError("Activation-maximization scale_factors must be positive and include 1.0.")
    for key in ("total_variation_weight", "l2_weight"):
        if float(section.get(key, -1)) < 0:
            raise ValueError(f"Activation-maximization {key} cannot be negative.")
    int(section["seed"])

    class_output = section.get("class_output")
    if not isinstance(class_output, dict):
        raise ValueError("Activation-maximization config is missing class_output mapping.")
    validate_class_output_config(class_output)
    if class_output.get("parameterization") != parameterization:
        raise ValueError("Hidden-channel and class-output parameterizations must match.")

    output = section.get("output")
    if not isinstance(output, dict) or not output.get("model_dir") or not output.get("figure_dir"):
        raise ValueError("Activation-maximization output requires model_dir and figure_dir.")
    return config


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable.")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested but is unavailable.")
    if device.type not in {"cpu", "cuda", "mps"}:
        raise ValueError(f"Unsupported activation-maximization device: {device}")
    return device


def layer_targets(loaded: LoadedModel) -> tuple[LayerTarget, ...]:
    model = loaded.model
    if loaded.name == "resnet18":
        return (
            LayerTarget("early", EXPECTED_LAYERS[loaded.name]["early"], model.layer1[-1], False),
            LayerTarget("middle", EXPECTED_LAYERS[loaded.name]["middle"], model.layer3[-1], False),
            LayerTarget("late", EXPECTED_LAYERS[loaded.name]["late"], model.layer4[-1], False),
        )
    if loaded.name == "swin_tiny":
        return (
            LayerTarget(
                "early",
                EXPECTED_LAYERS[loaded.name]["early"],
                model.layers[0].blocks[-1].norm1,
                True,
            ),
            LayerTarget(
                "middle",
                EXPECTED_LAYERS[loaded.name]["middle"],
                model.layers[2].blocks[-1].norm1,
                True,
            ),
            LayerTarget(
                "late",
                EXPECTED_LAYERS[loaded.name]["late"],
                model.layers[3].blocks[-1].norm1,
                True,
            ),
        )
    raise ValueError(f"Unsupported activation-maximization model: {loaded.name}")


def _capture_output(storage: dict[str, torch.Tensor], key: str):
    def hook(_module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        if not isinstance(output, torch.Tensor):
            raise TypeError(f"Layer {key!r} produced non-tensor output: {type(output).__name__}")
        storage[key] = output

    return hook


def _spatial_max(activation: torch.Tensor, *, channels_last: bool) -> torch.Tensor:
    if activation.ndim != 4:
        raise ValueError(f"Expected four-dimensional layer activation, got {activation.shape}.")
    return activation.amax(dim=(1, 2)) if channels_last else activation.amax(dim=(2, 3))


def _channel_means(
    activation: torch.Tensor, channels: torch.Tensor, *, channels_last: bool
) -> torch.Tensor:
    if activation.ndim != 4:
        raise ValueError(f"Expected four-dimensional layer activation, got {activation.shape}.")
    if channels.ndim != 1 or len(channels) != activation.shape[0]:
        raise ValueError("Each optimized image must have exactly one target channel.")
    channel_count = activation.shape[-1] if channels_last else activation.shape[1]
    if channels.numel() and (int(channels.min()) < 0 or int(channels.max()) >= channel_count):
        raise ValueError(
            f"Target channels must be between 0 and {channel_count - 1}, found {channels.tolist()}."
        )
    batch_indices = torch.arange(activation.shape[0], device=activation.device)
    selected = (
        activation[batch_indices, :, :, channels]
        if channels_last
        else activation[batch_indices, channels, :, :]
    )
    return selected.mean(dim=(1, 2))


def rank_channels(
    model: nn.Module,
    targets: Sequence[LayerTarget],
    batches: Iterable[Sequence[torch.Tensor]],
    *,
    device: torch.device,
) -> tuple[LayerRanking, ...]:
    captured: dict[str, torch.Tensor] = {}
    handles = [
        target.module.register_forward_hook(_capture_output(captured, target.key))
        for target in targets
    ]
    score_sums: dict[str, torch.Tensor] = {}
    activation_shapes: dict[str, tuple[int, ...]] = {}
    image_count = 0
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for batch in batches:
                images = batch[0].to(device)
                captured.clear()
                model(images)
                if set(captured) != {target.key for target in targets}:
                    raise RuntimeError("Not all configured activation layers produced output.")
                for target in targets:
                    activation = captured[target.key]
                    maxima = _spatial_max(activation, channels_last=target.channels_last)
                    values = maxima.detach().cpu().to(dtype=torch.float64).sum(dim=0)
                    score_sums[target.key] = (
                        score_sums.get(target.key, torch.zeros_like(values)) + values
                    )
                    activation_shapes[target.key] = tuple(activation.shape[1:])
                image_count += len(images)
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)
    if image_count == 0:
        raise ValueError("Cannot rank channels without validation images.")

    rankings = []
    for target in targets:
        scores = (score_sums[target.key] / image_count).numpy()
        if not np.isfinite(scores).all():
            raise ValueError(f"Layer {target.path} produced non-finite channel scores.")
        rankings.append(
            LayerRanking(
                target=target,
                scores=scores,
                activation_shape=activation_shapes[target.key],
            )
        )
    return tuple(rankings)


def ordered_channels(scores: np.ndarray) -> list[int]:
    return sorted(range(len(scores)), key=lambda channel: (-float(scores[channel]), channel))


def maximize_channels(
    model: nn.Module,
    target: LayerTarget,
    channels: Sequence[int],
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
) -> tuple[OptimizationResult, ...]:
    if not channels:
        raise ValueError("At least one channel is required for activation maximization.")
    if fourier_resolution != image_size:
        raise ValueError("Fourier resolution must equal the model input size.")
    expanded_channels = [channel for channel in channels for _ in range(restarts)]
    restart_indices = [restart for _ in channels for restart in range(restarts)]
    targets = torch.tensor(expanded_channels, dtype=torch.long, device=device)
    restart_seeds = [
        (
            stable_seed(
                seed,
                "fixed_magnitude_phase_only",
                model_name,
                target.key,
                channel,
                restart,
            )
            if phase_only_prior is not None
            else stable_seed(seed, model_name, target.key, channel, restart)
        )
        for channel, restart in zip(expanded_channels, restart_indices, strict=True)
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
    optimizer = torch.optim.Adam([parameters], lr=learning_rate)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=0.0)
        if cosine_schedule
        else None
    )
    transform_rngs = [random.Random(value) for value in restart_seeds]
    captured: dict[str, torch.Tensor] = {}
    handle = target.module.register_forward_hook(_capture_output(captured, target.key))
    state_snapshot = {
        name: value.detach().to(device="cpu", copy=True)
        for name, value in model.state_dict().items()
    }
    parameter_states = [(parameter, parameter.requires_grad) for parameter in model.parameters()]
    training_states = [(module, module.training) for module in model.modules()]
    model.eval()
    for parameter, _ in parameter_states:
        parameter.requires_grad_(False)

    def activations_for(images: torch.Tensor) -> torch.Tensor:
        captured.clear()
        model(imagenet_normalize(images))
        if target.key not in captured:
            raise RuntimeError(f"Activation layer {target.path} did not produce output.")
        return _channel_means(captured[target.key], targets, channels_last=target.channels_last)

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

    try:
        with torch.no_grad():
            initial_images = rgb_images()
            initial = activations_for(initial_images).detach()
            best_images = initial_images.detach().clone()
            best_activations = initial.clone()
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
                    for index, rng in enumerate(transform_rngs)
                ]
            )
            activations = activations_for(transformed)
            total_variation, l2_distance = image_regularization(images)
            losses = (
                -activations + total_variation_weight * total_variation + l2_weight * l2_distance
            )
            if not torch.isfinite(losses).all():
                raise ValueError(f"Layer {target.path} produced a non-finite loss.")
            losses.mean().backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            if step % checkpoint_interval == 0 or step == steps:
                with torch.no_grad():
                    candidate_images = rgb_images()
                    candidate_activations = activations_for(candidate_images).detach()
                    improved = candidate_activations > best_activations
                    best_activations = torch.where(
                        improved, candidate_activations, best_activations
                    )
                    best_images = torch.where(
                        improved[:, None, None, None], candidate_images, best_images
                    )
        with torch.no_grad():
            images = best_images
            final = best_activations
            total_variation, l2_distance = image_regularization(images)
    finally:
        handle.remove()
        model.load_state_dict(state_snapshot, strict=True)
        for parameter, requires_grad in parameter_states:
            parameter.requires_grad_(requires_grad)
        for module, training in training_states:
            module.training = training

    metrics = (initial, final, total_variation, l2_distance, images)
    if any(not torch.isfinite(value).all() for value in metrics):
        raise ValueError(f"Layer {target.path} produced non-finite optimization results.")
    if float(images.min()) < 0 or float(images.max()) > 1:
        raise ValueError(f"Layer {target.path} produced RGB values outside [0, 1].")
    activation_gains = final - initial
    if (activation_gains <= 0).any():
        failed = torch.nonzero(activation_gains <= 0).flatten().tolist()
        raise ValueError(f"Layer {target.path} activation did not improve for rows {failed}.")
    return tuple(
        OptimizationResult(
            channel=channel,
            restart=restart,
            seed=restart_seed,
            initial_activation=float(initial[index].cpu()),
            final_activation=float(final[index].cpu()),
            total_variation=float(total_variation[index].cpu()),
            l2_distance=float(l2_distance[index].cpu()),
            image=images[index].detach().cpu(),
        )
        for index, (channel, restart, restart_seed) in enumerate(
            zip(expanded_channels, restart_indices, restart_seeds, strict=True)
        )
    )


def _save_image(path: Path, image: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = image.clamp(0, 1).permute(1, 2, 0).mul(255).round().to(torch.uint8).numpy()
    Image.fromarray(array, mode="RGB").save(path)


def _best_results(frame: pd.DataFrame) -> pd.DataFrame:
    return (
        frame.sort_values(
            ["model", "layer_order", "channel_rank", "final_activation", "restart"],
            ascending=[True, True, True, False, True],
            kind="stable",
        )
        .groupby(["model", "layer_key", "channel"], sort=False, as_index=False)
        .head(1)
        .reset_index(drop=True)
    )


def _generate_summary_figure(
    selected: pd.DataFrame, output_dir: Path, model_name: str, path: Path
) -> None:
    rows = selected[selected["model"].eq(model_name)].sort_values(
        ["layer_order", "channel_rank"], kind="stable"
    )
    layer_keys = rows["layer_key"].drop_duplicates().tolist()
    channels_per_layer = min(2, int(rows.groupby("layer_key").size().max()))
    figure, axes = plt.subplots(
        len(layer_keys),
        channels_per_layer,
        figsize=(3.5 * channels_per_layer, 3.45 * len(layer_keys)),
        squeeze=False,
    )
    layer_labels = {"early": "Früh", "middle": "Mittel", "late": "Spät"}
    for row_index, layer_key in enumerate(layer_keys):
        layer_rows = rows[rows["layer_key"].eq(layer_key)].head(channels_per_layer)
        for column_index, row in enumerate(layer_rows.itertuples(index=False)):
            with Image.open(output_dir / row.image_path) as image:
                axes[row_index, column_index].imshow(image.convert("RGB"))
            axes[row_index, column_index].set_title(
                f"{layer_labels.get(layer_key, layer_key)} · Kanal {row.channel}",
                fontsize=14,
                pad=8,
            )
        for axis in axes[row_index]:
            axis.axis("off")
    label = "ResNet18" if model_name == "resnet18" else "Swin-Tiny"
    figure.suptitle(
        f"{label}: Activation Maximization",
        fontsize=18,
        y=0.995,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.97), h_pad=1.6, w_pad=1.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _write_resolved_config(
    path: Path, config: dict[str, Any], loaded_models: dict[str, LoadedModel]
) -> None:
    resolved = copy.deepcopy(config)
    for model_name, loaded in loaded_models.items():
        resolved["models"][model_name]["run"] = loaded.run_id
    path.write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")


def create_activation_maximization_run(
    config_path: str | Path,
    dataset_config_path: str | Path,
    *,
    requested_device: str = "auto",
) -> dict[str, Any]:
    dataset_config = load_dataset_config(dataset_config_path)
    _, config = load_yaml(config_path)
    validate_activation_maximization_config(config)
    settings = config["activation_maximization"]
    class_settings = settings["class_output"]
    device = resolve_device(requested_device)
    validation = load_splits(dataset_config, requested_splits=("val",))
    training = (
        load_splits(dataset_config, requested_splits=("train",))
        if settings["parameterization"] == "fixed_train_magnitude_phase_only"
        else None
    )
    loaded_models = {
        name: load_trained_model(
            dataset_config,
            name,
            str(config["models"][name]["run"]),
            device=device,
        )
        for name in MODEL_NAMES
    }

    model_dir = dataset_config.project_root / settings["output"]["model_dir"]
    run_id = create_run_id("activation_maximization")
    output_dir = model_dir / run_id
    output_dir.mkdir(parents=True, exist_ok=False)
    ranking_rows: list[dict[str, Any]] = []
    optimization_rows: list[dict[str, Any]] = []
    class_optimization_frames: list[pd.DataFrame] = []
    class_anchor_frames: list[pd.DataFrame] = []
    prior_rows: list[dict[str, Any]] = []

    for model_name in MODEL_NAMES:
        loaded = loaded_models[model_name]
        phase_only_prior = None
        prior_hash = ""
        if training is not None:
            _, validation_transform = build_transforms(loaded.config)
            phase_only_prior, class_counts = compute_class_balanced_fourier_prior(
                training,
                dataset_config.classes,
                validation_transform=validation_transform,
                resolution=int(loaded.config["training"]["image_size"]),
                logit_epsilon=float(settings["prior"]["logit_epsilon"]),
            )
            prior_hash = fourier_prior_digest(phase_only_prior)
            prior_path = Path("priors") / f"{model_name}_train_class_balanced.pt"
            (output_dir / prior_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "magnitude": phase_only_prior.magnitude,
                    "logit_mean": phase_only_prior.logit_mean,
                    "classes": dataset_config.classes,
                    "class_counts": class_counts,
                    "split": "train",
                },
                output_dir / prior_path,
            )
            for class_name in dataset_config.classes:
                prior_rows.append(
                    {
                        "model": model_name,
                        "class_name": class_name,
                        "training_images": class_counts[class_name],
                        "resolution": phase_only_prior.resolution,
                        "logit_epsilon": float(settings["prior"]["logit_epsilon"]),
                        "magnitude_sha256": prior_hash,
                        "prior_path": prior_path.as_posix(),
                    }
                )
        loader_config = copy.deepcopy(loaded.config)
        loader_config["training"]["batch_size"] = int(settings["selection_batch_size"])
        loader_config["training"]["num_workers"] = 0
        loader = build_evaluation_loader(
            validation,
            dataset_config.classes,
            loader_config,
            device=device,
        )
        targets = layer_targets(loaded)
        rankings = rank_channels(loaded.model, targets, loader, device=device)
        image_size = int(loaded.config["training"]["image_size"])
        for layer_order, ranking in enumerate(rankings):
            channel_order = ordered_channels(ranking.scores)
            requested_channels = int(settings["channels_per_layer"])
            if requested_channels > len(channel_order):
                raise ValueError(
                    f"Requested {requested_channels} channels from {ranking.target.path}, "
                    f"which only exposes {len(channel_order)} channels."
                )
            for channel_rank, channel in enumerate(channel_order, start=1):
                ranking_rows.append(
                    {
                        "model": model_name,
                        "layer_key": ranking.target.key,
                        "layer_order": layer_order,
                        "layer_path": ranking.target.path,
                        "activation_shape": "x".join(map(str, ranking.activation_shape)),
                        "channel": channel,
                        "channel_rank": channel_rank,
                        "selection_score": float(ranking.scores[channel]),
                    }
                )
            selected_channels = channel_order[:requested_channels]
            results = maximize_channels(
                loaded.model,
                ranking.target,
                selected_channels,
                model_name=model_name,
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
                seed=int(settings["seed"]),
                device=device,
                phase_only_prior=phase_only_prior,
                cosine_schedule=bool(settings.get("cosine_schedule", False)),
            )
            ranks = {channel: index + 1 for index, channel in enumerate(selected_channels)}
            for result in results:
                image_path = (
                    Path("images")
                    / model_name
                    / ranking.target.key
                    / f"channel_{result.channel:04d}_restart_{result.restart:02d}.png"
                )
                _save_image(output_dir / image_path, result.image)
                optimization_rows.append(
                    {
                        "model": model_name,
                        "model_run": loaded.run_id,
                        "parameterization": settings["parameterization"],
                        "prior_sha256": prior_hash,
                        "layer_key": ranking.target.key,
                        "layer_order": layer_order,
                        "layer_path": ranking.target.path,
                        "activation_shape": "x".join(map(str, ranking.activation_shape)),
                        "channel": result.channel,
                        "channel_rank": ranks[result.channel],
                        "selection_score": float(ranking.scores[result.channel]),
                        "restart": result.restart,
                        "seed": result.seed,
                        "initial_activation": result.initial_activation,
                        "final_activation": result.final_activation,
                        "activation_gain": result.final_activation - result.initial_activation,
                        "total_variation": result.total_variation,
                        "l2_distance": result.l2_distance,
                        "image_path": image_path.as_posix(),
                    }
                )

        class_optimizations, class_anchors = create_class_output_artifacts(
            loaded,
            dataset_config.classes,
            class_settings,
            base_seed=int(settings["seed"]),
            device=device,
            output_dir=output_dir,
            project_root=dataset_config.project_root,
            phase_only_prior=phase_only_prior,
        )
        class_optimization_frames.append(class_optimizations)
        class_anchor_frames.append(class_anchors)

    rankings_frame = pd.DataFrame(ranking_rows)
    optimizations_frame = pd.DataFrame(optimization_rows)
    selected_frame = _best_results(optimizations_frame)
    class_optimizations_frame = pd.concat(class_optimization_frames, ignore_index=True)
    class_anchors_frame = pd.concat(class_anchor_frames, ignore_index=True)
    rankings_frame.to_csv(output_dir / "channel_rankings.csv", index=False)
    optimizations_frame.to_csv(output_dir / "optimization_runs.csv", index=False)
    selected_frame.to_csv(output_dir / "selected_channels.csv", index=False)
    class_optimizations_frame.to_csv(output_dir / "class_optimization_runs.csv", index=False)
    class_anchors_frame.to_csv(output_dir / "class_anchor_manifest.csv", index=False)
    if prior_rows:
        pd.DataFrame(prior_rows).to_csv(output_dir / "prior_manifest.csv", index=False)
    _write_resolved_config(output_dir / "config.yaml", config, loaded_models)

    figure_dir = dataset_config.project_root / settings["output"]["figure_dir"]
    figures = {}
    class_figures = {}
    for model_name in MODEL_NAMES:
        figure_path = figure_dir / f"activation_maximization_{model_name}.png"
        _generate_summary_figure(selected_frame, output_dir, model_name, figure_path)
        figures[model_name] = project_relative(figure_path, dataset_config.project_root)
        class_figure_path = figure_dir / f"class_activation_maximization_{model_name}_fourier.png"
        generate_class_comparison_figure(
            class_optimizations_frame,
            class_anchors_frame,
            loaded=loaded_models[model_name],
            classes=dataset_config.classes,
            output_dir=output_dir,
            project_root=dataset_config.project_root,
            path=class_figure_path,
        )
        class_figures[model_name] = project_relative(class_figure_path, dataset_config.project_root)

    summary = {
        "run_id": run_id,
        "device": str(device),
        "validation_images": len(validation),
        "models": {name: loaded.run_id for name, loaded in loaded_models.items()},
        "layers_per_model": len(EXPECTED_LAYERS[MODEL_NAMES[0]]),
        "channels_per_layer": int(settings["channels_per_layer"]),
        "restarts": int(settings["restarts"]),
        "parameterization": {
            "type": settings["parameterization"],
            "resolution": int(settings["fourier_resolution"]),
            "prior": (
                {
                    "split": settings["prior"]["split"],
                    "class_balanced": bool(settings["prior"]["class_balanced"]),
                    "pixel_space": settings["prior"]["pixel_space"],
                    "training_images": len(training),
                    "model_specific_validation_preprocessing": True,
                }
                if training is not None
                else None
            ),
        },
        "transformations": {
            "translation_jitter_pixels": int(settings["jitter_pixels"]),
            "scale_factors": [float(value) for value in settings["scale_factors"]],
            "rotation_degrees": 0,
        },
        "steps": int(settings["steps"]),
        "checkpoint_interval": int(settings["checkpoint_interval"]),
        "cosine_schedule": bool(settings.get("cosine_schedule", False)),
        "optimization_images": len(optimizations_frame),
        "selected_images": len(selected_frame),
        "figures": figures,
        "class_output": {
            "objective": class_settings["objective"],
            "parameterization": class_settings["parameterization"],
            "fourier_resolution": int(class_settings["fourier_resolution"]),
            "transformations": {
                "translation_jitter_pixels": int(class_settings["jitter_pixels"]),
                "scale_factors": [float(value) for value in class_settings["scale_factors"]],
                "rotation_degrees": 0,
            },
            "steps": int(class_settings["steps"]),
            "checkpoint_interval": int(class_settings["checkpoint_interval"]),
            "cosine_schedule": bool(class_settings.get("cosine_schedule", False)),
            "restarts": int(class_settings["restarts"]),
            "optimization_images": len(class_optimizations_frame),
            "anchors_per_class": int(class_settings["anchors_per_class"]),
            "anchor_images": len(class_anchors_frame),
            "anchor_split": "val",
            "figures": class_figures,
        },
        "output_dir": project_relative(output_dir, dataset_config.project_root),
        "test_evaluated": False,
        "experiment_log_updated": False,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_latest_pointer(model_dir, run_id)
    return summary
