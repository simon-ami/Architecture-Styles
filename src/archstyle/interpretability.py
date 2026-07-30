from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torch import nn
from tqdm.auto import tqdm

from archstyle.config import DatasetConfig, load_dataset_config
from archstyle.dataset import load_splits
from archstyle.deep_learning import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_resnet18,
    build_transforms,
)
from archstyle.experiments import create_run_id, load_yaml, write_latest_pointer
from archstyle.features_hog import hog_visualization
from archstyle.swin import build_swin_tiny

MODEL_NAMES = ("resnet18", "swin_tiny")
EXPECTED_TARGET_LAYERS = {
    "resnet18": "layer4[-1]",
    "swin_tiny": "layers[-1].blocks[-1].norm1",
}
CLASS_DISPLAY_NAMES = {
    "Gothic architecture": "Gotik",
    "Romanesque architecture": "Romanik",
    "Baroque architecture": "Barock",
    "Bauhaus architecture": "Bauhaus",
    "International style": "International",
}
MODEL_DISPLAY_NAMES = {"resnet18": "ResNet18", "swin_tiny": "Swin-Tiny"}
SELECTION_DISPLAY_NAMES = {
    "shared_correct": "Beide korrekt",
    "disagreement": "Unterschied",
    "shared_error": "Beide falsch",
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_final_explainability_config(config: dict[str, Any]) -> dict[str, Any]:
    required = ("models", "grad_cam", "occlusion", "diagnostics", "qualitative", "output")
    missing = [key for key in required if not isinstance(config.get(key), dict)]
    if missing:
        raise ValueError(f"Final explainability config is missing mappings: {missing}")
    if tuple(config["models"]) != MODEL_NAMES:
        raise ValueError(f"Explainability models must be ordered as {MODEL_NAMES}.")
    target_layers = {name: config["models"][name].get("target_layer") for name in MODEL_NAMES}
    if target_layers != EXPECTED_TARGET_LAYERS:
        raise ValueError(
            f"Explainability target layers must be {EXPECTED_TARGET_LAYERS}, found {target_layers}."
        )
    if tuple(config["grad_cam"].get("targets", ())) != ("predicted_class", "true_class"):
        raise ValueError("Grad-CAM targets must be predicted_class followed by true_class.")
    if config["occlusion"].get("target") != "predicted_class":
        raise ValueError("Occlusion must target each model's predicted class.")
    dimensions = tuple(
        int(config["occlusion"][key]) for key in ("patch_size", "stride", "batch_size")
    )
    if min(dimensions) < 1:
        raise ValueError("Occlusion patch size, stride, and batch size must be positive.")
    if config["occlusion"].get("fill") != "imagenet_mean":
        raise ValueError("Occlusion fill must be imagenet_mean.")
    diagnostics = config["diagnostics"]
    fractions = tuple(
        float(diagnostics[key])
        for key in (
            "central_region_fraction",
            "strongest_edge_fraction",
            "hottest_attribution_fraction",
        )
    )
    if any(value <= 0 or value >= 1 for value in fractions):
        raise ValueError("Explainability diagnostic fractions must be between zero and one.")
    if int(diagnostics["bootstrap_samples"]) < 1:
        raise ValueError("diagnostics.bootstrap_samples must be positive.")
    qualitative = config["qualitative"]
    if int(qualitative["shared_correct_per_class"]) < 1:
        raise ValueError("qualitative.shared_correct_per_class must be positive.")
    if qualitative.get("include_all_disagreements") is not True:
        raise ValueError("All model disagreements must be included in qualitative candidates.")
    if qualitative.get("include_all_shared_errors") is not True:
        raise ValueError("All shared errors must be included in qualitative candidates.")
    return config


@dataclass(frozen=True)
class LoadedModel:
    name: str
    model: nn.Module
    config: dict[str, Any]
    run_id: str
    run_dir: Path
    predictions: pd.DataFrame


def resolve_run_dir(project_root: Path, model_name: str, requested_run: str) -> Path:
    model_dir = project_root / "models" / model_name
    if requested_run == "latest":
        pointer_path = model_dir / "latest.json"
        if not pointer_path.is_file():
            raise FileNotFoundError(f"Latest run pointer not found: {pointer_path}")
        requested_run = json.loads(pointer_path.read_text(encoding="utf-8"))["run_id"]
    run_dir = model_dir / requested_run
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Model run not found: {run_dir}")
    return run_dir


def load_trained_model(
    dataset_config: DatasetConfig,
    model_name: str,
    requested_run: str,
    *,
    device: torch.device,
) -> LoadedModel:
    run_dir = resolve_run_dir(dataset_config.project_root, model_name, requested_run)
    _, experiment = load_yaml(run_dir / "config.yaml")
    checkpoint = torch.load(run_dir / "best_checkpoint.pt", map_location=device, weights_only=True)
    checkpoint_classes = tuple(checkpoint.get("class_order", ()))
    if checkpoint_classes != dataset_config.classes:
        raise ValueError(
            f"{model_name} checkpoint class order does not match dataset config: "
            f"{checkpoint_classes} != {dataset_config.classes}"
        )
    if model_name == "resnet18":
        model = build_resnet18(len(dataset_config.classes), pretrained=False)
    elif model_name == "swin_tiny":
        model = build_swin_tiny(len(dataset_config.classes), pretrained=False)
    else:
        raise ValueError(f"Unsupported interpretation model: {model_name}")
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    predictions = pd.read_csv(run_dir / "predictions.csv", dtype={"image_id": str})
    _validate_predictions(predictions, dataset_config.classes, model_name)
    return LoadedModel(
        name=model_name,
        model=model,
        config=experiment,
        run_id=run_dir.name,
        run_dir=run_dir,
        predictions=predictions,
    )


def _validate_predictions(
    predictions: pd.DataFrame, classes: Sequence[str], model_name: str
) -> None:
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
        raise ValueError(f"{model_name} predictions are missing columns: {missing}")
    if not predictions["split"].eq("val").all():
        raise ValueError(f"{model_name} predictions contain rows outside the validation split.")
    if predictions["image_id"].duplicated().any():
        raise ValueError(f"{model_name} predictions contain duplicate image IDs.")
    unknown = sorted(
        (set(predictions["true_class"]) | set(predictions["predicted_class"])) - set(classes)
    )
    if unknown:
        raise ValueError(f"{model_name} predictions contain unknown classes: {unknown}")


def load_final_model(
    dataset_config: DatasetConfig,
    model_name: str,
    model_config: dict[str, Any],
    *,
    device: torch.device,
) -> tuple[LoadedModel, str]:
    checkpoint_path = dataset_config.project_root / str(model_config["checkpoint"])
    experiment_path = dataset_config.project_root / str(model_config["config"])
    predictions_path = dataset_config.project_root / str(model_config["predictions"])
    for path in (checkpoint_path, experiment_path, predictions_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required final {model_name} artifact not found: {path}")
    _, experiment = load_yaml(experiment_path)
    payload = torch.load(checkpoint_path, map_location=device, weights_only=True)
    checkpoint_classes = tuple(payload.get("class_order", ()))
    if checkpoint_classes != dataset_config.classes:
        raise ValueError(
            f"Final {model_name} checkpoint class order does not match dataset config: "
            f"{checkpoint_classes} != {dataset_config.classes}"
        )
    if model_name == "resnet18":
        model = build_resnet18(len(dataset_config.classes), pretrained=False)
    elif model_name == "swin_tiny":
        model = build_swin_tiny(len(dataset_config.classes), pretrained=False)
    else:
        raise ValueError(f"Unsupported final explanation model: {model_name}")
    model.load_state_dict(payload["model_state"])
    model.to(device).eval()
    predictions = pd.read_csv(predictions_path, dtype={"image_id": str})
    _validate_final_predictions(predictions, dataset_config.classes, model_name)
    return (
        LoadedModel(
            name=model_name,
            model=model,
            config=experiment,
            run_id="final",
            run_dir=checkpoint_path.parent,
            predictions=predictions,
        ),
        file_sha256(checkpoint_path),
    )


def _validate_final_predictions(
    predictions: pd.DataFrame, classes: Sequence[str], model_name: str
) -> None:
    required = {
        "image_id",
        "true_class",
        "split",
        "predicted_class",
        "prediction_probability",
    }
    missing = sorted(required - set(predictions))
    if missing:
        raise ValueError(f"Final {model_name} predictions are missing columns: {missing}")
    if len(predictions) != 200:
        raise ValueError(
            f"Final {model_name} predictions must contain 200 rows, got {len(predictions)}."
        )
    if not predictions["split"].eq("test").all():
        raise ValueError(f"Final {model_name} predictions contain rows outside the test split.")
    if predictions["image_id"].duplicated().any():
        raise ValueError(f"Final {model_name} predictions contain duplicate image IDs.")
    unknown = sorted(
        (set(predictions["true_class"]) | set(predictions["predicted_class"])) - set(classes)
    )
    if unknown:
        raise ValueError(f"Final {model_name} predictions contain unknown classes: {unknown}")
    class_counts = predictions["true_class"].value_counts().to_dict()
    expected_counts = {class_name: 40 for class_name in classes}
    if class_counts != expected_counts:
        raise ValueError(
            f"Final {model_name} predictions must contain 40 rows per class: "
            f"{class_counts} != {expected_counts}"
        )


def build_final_analysis_manifest(
    dataset_config: DatasetConfig,
    resnet_predictions: pd.DataFrame,
    swin_predictions: pd.DataFrame,
) -> pd.DataFrame:
    test_split = load_splits(dataset_config, requested_splits=("test",), allow_test=True).rename(
        columns={"class": "true_class"}
    )
    split_columns = ["image_id", "image_path", "true_class", "split", "duplicate_group_id"]
    prediction_columns = [
        "image_id",
        "true_class",
        "split",
        "predicted_class",
        "prediction_probability",
    ]
    manifest = test_split[split_columns].merge(
        resnet_predictions[prediction_columns],
        on=["image_id", "true_class", "split"],
        suffixes=(None, "_resnet18"),
        validate="one_to_one",
    )
    manifest = manifest.rename(
        columns={
            "predicted_class": "predicted_class_resnet18",
            "prediction_probability": "prediction_probability_resnet18",
        }
    )
    manifest = manifest.merge(
        swin_predictions[prediction_columns],
        on=["image_id", "true_class", "split"],
        validate="one_to_one",
    ).rename(
        columns={
            "predicted_class": "predicted_class_swin_tiny",
            "prediction_probability": "prediction_probability_swin_tiny",
        }
    )
    if len(manifest) != 200:
        raise ValueError(f"Final explanation manifest must contain 200 rows, got {len(manifest)}.")
    if set(manifest["image_id"]) != set(resnet_predictions["image_id"]) or set(
        manifest["image_id"]
    ) != set(swin_predictions["image_id"]):
        raise ValueError("Final predictions do not match the frozen test split image IDs.")
    missing_images = [
        str(dataset_config.project_root / path)
        for path in manifest["image_path"]
        if not (dataset_config.project_root / path).is_file()
    ]
    if missing_images:
        raise FileNotFoundError(
            f"Final test images are missing; first missing path: {missing_images[0]}"
        )
    manifest["image_path"] = manifest["image_path"].map(
        lambda value: (
            Path(value).resolve().relative_to(dataset_config.project_root.resolve()).as_posix()
        )
    )
    manifest["resnet_correct"] = manifest["predicted_class_resnet18"].eq(manifest["true_class"])
    manifest["swin_correct"] = manifest["predicted_class_swin_tiny"].eq(manifest["true_class"])
    manifest["predictions_agree"] = manifest["predicted_class_resnet18"].eq(
        manifest["predicted_class_swin_tiny"]
    )
    conditions = [
        manifest["resnet_correct"] & manifest["swin_correct"],
        manifest["resnet_correct"] & ~manifest["swin_correct"],
        ~manifest["resnet_correct"] & manifest["swin_correct"],
    ]
    manifest["outcome_group"] = np.select(
        conditions,
        ["both_correct", "resnet_only_correct", "swin_only_correct"],
        default="both_wrong",
    )
    return manifest.sort_values("image_id", kind="stable").reset_index(drop=True)


def build_qualitative_candidates(
    manifest: pd.DataFrame,
    classes: Sequence[str],
    qualitative_config: dict[str, Any],
) -> pd.DataFrame:
    chosen: list[pd.DataFrame] = []
    shared_correct_count = int(qualitative_config["shared_correct_per_class"])
    shared_correct = manifest[manifest["outcome_group"].eq("both_correct")].copy()
    shared_correct["minimum_probability"] = shared_correct[
        ["prediction_probability_resnet18", "prediction_probability_swin_tiny"]
    ].min(axis=1)
    for class_name in classes:
        candidates = shared_correct[shared_correct["true_class"].eq(class_name)].sort_values(
            ["minimum_probability", "image_id"], ascending=[False, True]
        )
        if len(candidates) < shared_correct_count:
            raise ValueError(f"Not enough shared-correct final test images for {class_name}.")
        selected = candidates.head(shared_correct_count).copy()
        selected["selection_group"] = "shared_correct"
        chosen.append(selected)
    disagreements = manifest[~manifest["predictions_agree"]].copy()
    disagreements["selection_group"] = "disagreement"
    chosen.append(disagreements)
    shared_errors = manifest[manifest["outcome_group"].eq("both_wrong")].copy()
    shared_errors["selection_group"] = "shared_error"
    chosen.append(shared_errors)
    candidates = pd.concat(chosen, ignore_index=True)
    if candidates["image_id"].duplicated().any():
        raise ValueError("Qualitative candidate groups must not overlap.")
    group_order = {"shared_correct": 0, "disagreement": 1, "shared_error": 2}
    class_order = {class_name: index for index, class_name in enumerate(classes)}
    candidates["_group_order"] = candidates["selection_group"].map(group_order)
    candidates["_class_order"] = candidates["true_class"].map(class_order)
    return (
        candidates.sort_values(["_group_order", "_class_order", "image_id"], kind="stable")
        .drop(columns=["_group_order", "_class_order", "minimum_probability"], errors="ignore")
        .reset_index(drop=True)
    )


def swin_reshape_transform(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim != 4:
        raise ValueError(f"Expected four-dimensional Swin activations, got {tuple(tensor.shape)}.")
    return tensor.permute(0, 3, 1, 2)


def grad_cam_target(model_name: str, model: nn.Module) -> tuple[nn.Module, Callable | None]:
    if model_name == "resnet18":
        return model.layer4[-1], None
    if model_name == "swin_tiny":
        return model.layers[-1].blocks[-1].norm1, swin_reshape_transform
    raise ValueError(f"Unsupported Grad-CAM model: {model_name}")


def prepare_image(
    image_path: str | Path, experiment_config: dict[str, Any]
) -> tuple[np.ndarray, torch.Tensor]:
    _, validation_transform = build_transforms(experiment_config)
    with Image.open(image_path) as source:
        tensor = validation_transform(source.convert("RGB"))
    mean = torch.tensor(IMAGENET_MEAN, dtype=tensor.dtype).view(3, 1, 1)
    standard_deviation = torch.tensor(IMAGENET_STD, dtype=tensor.dtype).view(3, 1, 1)
    display_image = (tensor * standard_deviation + mean).clamp(0, 1)
    return display_image.permute(1, 2, 0).numpy(), tensor


def generate_grad_cam(
    loaded: LoadedModel,
    image_tensor: torch.Tensor,
    display_image: np.ndarray,
    target_class: int,
    *,
    aug_smooth: bool,
    eigen_smooth: bool,
) -> tuple[np.ndarray, np.ndarray]:
    target_layer, reshape = grad_cam_target(loaded.name, loaded.model)
    with GradCAM(
        model=loaded.model,
        target_layers=[target_layer],
        reshape_transform=reshape,
    ) as cam:
        heatmap = cam(
            input_tensor=image_tensor,
            targets=[ClassifierOutputTarget(target_class)],
            aug_smooth=aug_smooth,
            eigen_smooth=eigen_smooth,
        )[0]
    overlay = show_cam_on_image(display_image, heatmap, use_rgb=True)
    return heatmap.astype(np.float32), overlay


def occlusion_sensitivity(
    model: nn.Module,
    image_tensor: torch.Tensor,
    target_class: int,
    *,
    patch_size: int,
    stride: int,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, float]:
    model.eval()
    image = image_tensor.detach().cpu()
    if image.ndim != 3:
        raise ValueError(f"Expected CHW image tensor, got shape {tuple(image.shape)}.")
    _, height, width = image.shape
    positions = _occlusion_positions(height, width, patch_size, stride)
    fill = torch.zeros((image.shape[0], 1, 1), dtype=image.dtype)
    with torch.inference_mode():
        baseline = torch.softmax(model(image.unsqueeze(0).to(device)), dim=1)[
            0, target_class
        ].item()
    score_sum = np.zeros((height, width), dtype=np.float32)
    score_count = np.zeros((height, width), dtype=np.float32)
    for start in range(0, len(positions), batch_size):
        batch_positions = positions[start : start + batch_size]
        variants = image.unsqueeze(0).repeat(len(batch_positions), 1, 1, 1)
        for index, (top, left, bottom, right) in enumerate(batch_positions):
            variants[index, :, top:bottom, left:right] = fill
        with torch.inference_mode():
            probabilities = torch.softmax(model(variants.to(device)), dim=1)[:, target_class]
        drops = baseline - probabilities.detach().cpu().numpy()
        for drop, (top, left, bottom, right) in zip(drops, batch_positions, strict=True):
            score_sum[top:bottom, left:right] += float(drop)
            score_count[top:bottom, left:right] += 1
    sensitivity = score_sum / np.maximum(score_count, 1)
    positive = np.maximum(sensitivity, 0)
    maximum = float(positive.max())
    normalized = positive / maximum if maximum > 0 else positive
    return normalized.astype(np.float32), baseline


def _occlusion_positions(
    height: int, width: int, patch_size: int, stride: int
) -> list[tuple[int, int, int, int]]:
    top_values = list(range(0, max(height - patch_size + 1, 1), stride))
    left_values = list(range(0, max(width - patch_size + 1, 1), stride))
    final_top = max(height - patch_size, 0)
    final_left = max(width - patch_size, 0)
    if final_top not in top_values:
        top_values.append(final_top)
    if final_left not in left_values:
        left_values.append(final_left)
    return [
        (top, left, min(top + patch_size, height), min(left + patch_size, width))
        for top in top_values
        for left in left_values
    ]


def save_heatmap(path: Path, heatmap: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path.with_suffix(".npy"), heatmap.astype(np.float32))
    cv2.imwrite(str(path), np.uint8(np.clip(heatmap, 0, 1) * 255))


def save_rgb(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(image, dtype=np.uint8), mode="RGB").save(path)


def attribution_location_metrics(
    source_image: np.ndarray,
    heatmap: np.ndarray,
    *,
    central_region_fraction: float,
    strongest_edge_fraction: float,
) -> dict[str, float]:
    if source_image.ndim != 3 or source_image.shape[2] != 3:
        raise ValueError(f"Expected an RGB source image, got shape {source_image.shape}.")
    if heatmap.shape != source_image.shape[:2]:
        raise ValueError(
            f"Heatmap shape {heatmap.shape} does not match image shape {source_image.shape[:2]}."
        )
    weights = _normalized_attribution(heatmap)
    height, width = heatmap.shape
    vertical_margin = round(height * (1 - central_region_fraction) / 2)
    horizontal_margin = round(width * (1 - central_region_fraction) / 2)
    central_mass = weights[
        vertical_margin : height - vertical_margin,
        horizontal_margin : width - horizontal_margin,
    ].sum()

    grayscale = (
        0.299 * source_image[..., 0] + 0.587 * source_image[..., 1] + 0.114 * source_image[..., 2]
    )
    gradient_y, gradient_x = np.gradient(grayscale)
    gradient_magnitude = np.hypot(gradient_x, gradient_y)
    edge_mask = _top_fraction_mask(gradient_magnitude, strongest_edge_fraction)
    edge_mass = weights[edge_mask].sum()
    edge_lift = edge_mass / edge_mask.mean()

    rows, columns = np.mgrid[0:height, 0:width]
    return {
        "central_attribution_mass": float(central_mass),
        "strongest_edge_attribution_mass": float(edge_mass),
        "strongest_edge_lift": float(edge_lift),
        "centroid_x": float((weights * columns).sum() / max(width - 1, 1)),
        "centroid_y": float((weights * rows).sum() / max(height - 1, 1)),
    }


def spatial_rank_correlation(first: np.ndarray, second: np.ndarray) -> float:
    if first.shape != second.shape:
        raise ValueError(f"Cannot compare attribution shapes {first.shape} and {second.shape}.")
    first_ranks = pd.Series(first.ravel()).rank(method="average").to_numpy()
    second_ranks = pd.Series(second.ravel()).rank(method="average").to_numpy()
    if np.std(first_ranks) == 0 or np.std(second_ranks) == 0:
        return float("nan")
    return float(np.corrcoef(first_ranks, second_ranks)[0, 1])


def hottest_region_iou(
    first: np.ndarray,
    second: np.ndarray,
    *,
    hottest_fraction: float,
) -> float:
    if first.shape != second.shape:
        raise ValueError(f"Cannot compare attribution shapes {first.shape} and {second.shape}.")
    first_mask = _top_fraction_mask(first, hottest_fraction)
    second_mask = _top_fraction_mask(second, hottest_fraction)
    union = np.logical_or(first_mask, second_mask).sum()
    return float(np.logical_and(first_mask, second_mask).sum() / union)


def _normalized_attribution(heatmap: np.ndarray) -> np.ndarray:
    values = np.maximum(np.asarray(heatmap, dtype=np.float64), 0)
    total = values.sum()
    if not np.isfinite(values).all() or total <= 0:
        raise ValueError("Attribution heatmap must contain finite positive mass.")
    return values / total


def _top_fraction_mask(values: np.ndarray, fraction: float) -> np.ndarray:
    flat = np.asarray(values).ravel()
    count = max(1, round(flat.size * fraction))
    selected = np.argpartition(flat, flat.size - count)[-count:]
    mask = np.zeros(flat.size, dtype=bool)
    mask[selected] = True
    return mask.reshape(values.shape)


def _map_record(
    maps: pd.DataFrame,
    *,
    image_id: str,
    model: str,
    method: str,
    target_type: str,
) -> pd.Series:
    matches = maps[
        maps["image_id"].eq(image_id)
        & maps["model"].eq(model)
        & maps["method"].eq(method)
        & maps["target_type"].eq(target_type)
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one {method}/{target_type} map for {model}/{image_id}, found {len(matches)}."
        )
    return matches.iloc[0]


def _load_map(output_dir: Path, record: pd.Series) -> np.ndarray:
    return np.load((output_dir / str(record["heatmap_path"])).with_suffix(".npy"))


def _bootstrap_paired_difference(
    first: np.ndarray,
    second: np.ndarray,
    *,
    samples: int,
    seed: int,
) -> dict[str, float | int]:
    valid = np.isfinite(first) & np.isfinite(second)
    differences = first[valid] - second[valid]
    if len(differences) == 0:
        return {
            "count": 0,
            "mean_difference_resnet_minus_swin": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
        }
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, len(differences), size=(samples, len(differences)))
    bootstrap_means = differences[indices].mean(axis=1)
    return {
        "count": int(len(differences)),
        "mean_difference_resnet_minus_swin": float(differences.mean()),
        "ci95_low": float(np.quantile(bootstrap_means, 0.025)),
        "ci95_high": float(np.quantile(bootstrap_means, 0.975)),
    }


def save_final_explanation_diagnostics(
    manifest: pd.DataFrame,
    maps: pd.DataFrame,
    output_dir: Path,
    diagnostics_config: dict[str, Any],
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    location_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    hottest_fraction = float(diagnostics_config["hottest_attribution_fraction"])
    for row in tqdm(
        manifest.itertuples(index=False),
        total=len(manifest),
        desc="Explanation diagnostics",
    ):
        with Image.open(output_dir / "source" / f"{row.image_id}.png") as source:
            source_image = np.asarray(source.convert("RGB"), dtype=np.float32) / 255.0
        predicted_cams: dict[str, np.ndarray] = {}
        true_cams: dict[str, np.ndarray] = {}
        occlusions: dict[str, np.ndarray] = {}
        for model_name in MODEL_NAMES:
            predicted_cams[model_name] = _load_map(
                output_dir,
                _map_record(
                    maps,
                    image_id=row.image_id,
                    model=model_name,
                    method="grad_cam",
                    target_type="predicted_class",
                ),
            )
            true_cams[model_name] = _load_map(
                output_dir,
                _map_record(
                    maps,
                    image_id=row.image_id,
                    model=model_name,
                    method="grad_cam",
                    target_type="true_class",
                ),
            )
            occlusions[model_name] = _load_map(
                output_dir,
                _map_record(
                    maps,
                    image_id=row.image_id,
                    model=model_name,
                    method="occlusion",
                    target_type="predicted_class",
                ),
            )
            metrics = attribution_location_metrics(
                source_image,
                predicted_cams[model_name],
                central_region_fraction=float(diagnostics_config["central_region_fraction"]),
                strongest_edge_fraction=float(diagnostics_config["strongest_edge_fraction"]),
            )
            location_rows.append(
                {
                    "image_id": row.image_id,
                    "image_path": row.image_path,
                    "true_class": row.true_class,
                    "outcome_group": row.outcome_group,
                    "predictions_agree": row.predictions_agree,
                    "model": model_name,
                    **metrics,
                    "grad_cam_occlusion_spearman": spatial_rank_correlation(
                        predicted_cams[model_name], occlusions[model_name]
                    ),
                    "grad_cam_occlusion_hottest_iou": hottest_region_iou(
                        predicted_cams[model_name],
                        occlusions[model_name],
                        hottest_fraction=hottest_fraction,
                    ),
                }
            )
        comparison_rows.append(
            {
                "image_id": row.image_id,
                "image_path": row.image_path,
                "true_class": row.true_class,
                "outcome_group": row.outcome_group,
                "predictions_agree": row.predictions_agree,
                "true_class_grad_cam_spearman": spatial_rank_correlation(
                    true_cams["resnet18"], true_cams["swin_tiny"]
                ),
                "true_class_grad_cam_hottest_iou": hottest_region_iou(
                    true_cams["resnet18"],
                    true_cams["swin_tiny"],
                    hottest_fraction=hottest_fraction,
                ),
                "agreed_prediction_grad_cam_spearman": (
                    spatial_rank_correlation(
                        predicted_cams["resnet18"], predicted_cams["swin_tiny"]
                    )
                    if row.predictions_agree
                    else float("nan")
                ),
                "agreed_prediction_grad_cam_hottest_iou": (
                    hottest_region_iou(
                        predicted_cams["resnet18"],
                        predicted_cams["swin_tiny"],
                        hottest_fraction=hottest_fraction,
                    )
                    if row.predictions_agree
                    else float("nan")
                ),
                "agreed_prediction_occlusion_spearman": (
                    spatial_rank_correlation(occlusions["resnet18"], occlusions["swin_tiny"])
                    if row.predictions_agree
                    else float("nan")
                ),
            }
        )

    location_frame = pd.DataFrame(location_rows)
    comparison_frame = pd.DataFrame(comparison_rows)
    location_frame.to_csv(output_dir / "explanation_diagnostics.csv", index=False)
    comparison_frame.to_csv(output_dir / "model_comparison_diagnostics.csv", index=False)
    model_values = {
        model_name: location_frame[location_frame["model"].eq(model_name)].reset_index(drop=True)
        for model_name in MODEL_NAMES
    }
    paired = {}
    for metric in ("grad_cam_occlusion_spearman", "grad_cam_occlusion_hottest_iou"):
        paired[metric] = _bootstrap_paired_difference(
            model_values["resnet18"][metric].to_numpy(dtype=float),
            model_values["swin_tiny"][metric].to_numpy(dtype=float),
            samples=int(diagnostics_config["bootstrap_samples"]),
            seed=int(diagnostics_config["bootstrap_seed"]),
        )
    summary = {
        "definitions": {
            "decision_target": "predicted_class",
            "aligned_cross_model_target": "true_class",
            "central_region_fraction": float(diagnostics_config["central_region_fraction"]),
            "strongest_edge_fraction": float(diagnostics_config["strongest_edge_fraction"]),
            "hottest_attribution_fraction": hottest_fraction,
            "bootstrap_samples": int(diagnostics_config["bootstrap_samples"]),
            "bootstrap_seed": int(diagnostics_config["bootstrap_seed"]),
        },
        "counts": {
            "test_images": int(len(manifest)),
            "predictions_agree": int(manifest["predictions_agree"].sum()),
            "predictions_disagree": int((~manifest["predictions_agree"]).sum()),
            "outcome_groups": {
                key: int(value) for key, value in manifest["outcome_group"].value_counts().items()
            },
        },
        "models": {
            model_name: {
                "images": int(len(frame)),
                "mean_central_attribution_mass": float(frame["central_attribution_mass"].mean()),
                "mean_strongest_edge_lift": float(frame["strongest_edge_lift"].mean()),
                "mean_grad_cam_occlusion_spearman": float(
                    frame["grad_cam_occlusion_spearman"].mean()
                ),
                "median_grad_cam_occlusion_spearman": float(
                    frame["grad_cam_occlusion_spearman"].median()
                ),
                "mean_grad_cam_occlusion_hottest_iou": float(
                    frame["grad_cam_occlusion_hottest_iou"].mean()
                ),
            }
            for model_name, frame in model_values.items()
        },
        "cross_model": {
            "true_class_images": int(len(comparison_frame)),
            "mean_true_class_grad_cam_spearman": float(
                comparison_frame["true_class_grad_cam_spearman"].mean()
            ),
            "mean_true_class_grad_cam_hottest_iou": float(
                comparison_frame["true_class_grad_cam_hottest_iou"].mean()
            ),
            "agreed_prediction_images": int(comparison_frame["predictions_agree"].sum()),
            "mean_agreed_prediction_grad_cam_spearman": float(
                comparison_frame["agreed_prediction_grad_cam_spearman"].mean()
            ),
            "mean_agreed_prediction_occlusion_spearman": float(
                comparison_frame["agreed_prediction_occlusion_spearman"].mean()
            ),
        },
        "paired_model_differences": paired,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary, location_frame, comparison_frame


def build_aggregate_diagnostics(location_frame: pd.DataFrame) -> pd.DataFrame:
    metrics = (
        "central_attribution_mass",
        "strongest_edge_lift",
        "grad_cam_occlusion_spearman",
        "grad_cam_occlusion_hottest_iou",
    )
    rows: list[dict[str, Any]] = []
    groupings = {
        "overall": [],
        "true_class": ["true_class"],
        "outcome_group": ["outcome_group"],
    }
    for group_type, columns in groupings.items():
        grouped = [("all", location_frame)] if not columns else location_frame.groupby(columns[0])
        for group_value, group in grouped:
            for model_name in MODEL_NAMES:
                model_group = group[group["model"].eq(model_name)]
                for metric in metrics:
                    values = model_group[metric].dropna()
                    rows.append(
                        {
                            "group_type": group_type,
                            "group_value": group_value,
                            "model": model_name,
                            "metric": metric,
                            "count": int(len(values)),
                            "mean": float(values.mean()),
                            "median": float(values.median()),
                            "standard_deviation": float(values.std(ddof=1)),
                        }
                    )
    return pd.DataFrame(rows)


def generate_final_overview_figure(
    location_frame: pd.DataFrame,
    output_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    labels = {"resnet18": "ResNet18", "swin_tiny": "Swin-Tiny"}
    colors = {"resnet18": "#15496B", "swin_tiny": "#74A3BD"}
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for axis, metric, title, ylabel in (
        (
            axes[0],
            "grad_cam_occlusion_spearman",
            "Grad-CAM ↔ Occlusion",
            "Spearman-ρ",
        ),
        (
            axes[1],
            "grad_cam_occlusion_hottest_iou",
            "Überlappung der Top-20%-Bereiche",
            "IoU",
        ),
    ):
        values = [
            location_frame.loc[location_frame["model"].eq(model), metric].dropna().to_numpy()
            for model in MODEL_NAMES
        ]
        box = axis.boxplot(
            values, tick_labels=[labels[model] for model in MODEL_NAMES], patch_artist=True
        )
        for patch, model in zip(box["boxes"], MODEL_NAMES, strict=True):
            patch.set_facecolor(colors[model])
        axis.set_title(title, fontsize=16)
        axis.set_ylabel(ylabel, fontsize=13)
        axis.set_ylim(-1 if metric.endswith("spearman") else 0, 1)
        axis.tick_params(axis="both", labelsize=12)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#D8E1E7", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout(pad=1.0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def generate_central_attribution_mass_figure(
    location_frame: pd.DataFrame,
    output_path: Path,
) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    outcome_order = (
        "both_correct",
        "resnet_only_correct",
        "swin_only_correct",
        "both_wrong",
    )
    outcome_labels = {
        "both_correct": "Beide richtig",
        "resnet_only_correct": "Nur ResNet18 richtig",
        "swin_only_correct": "Nur Swin-Tiny richtig",
        "both_wrong": "Beide falsch",
    }
    model_labels = {"resnet18": "ResNet18", "swin_tiny": "Swin-Tiny"}
    colors = {"resnet18": "#15496B", "swin_tiny": "#74A3BD"}

    if not location_frame["central_attribution_mass"].between(0, 1).all():
        raise ValueError("Central attribution mass must lie in [0, 1].")
    means = (
        location_frame.groupby(["outcome_group", "model"])["central_attribution_mass"]
        .mean()
        .unstack("model")
        .reindex(outcome_order)
    )
    counts = (
        location_frame.groupby(["outcome_group", "model"])
        .size()
        .unstack("model")
        .reindex(outcome_order)
    )
    if means.isna().any().any() or counts.isna().any().any():
        raise ValueError("Central-attribution plot is missing an outcome/model group.")
    if not counts.nunique(axis=1).eq(1).all():
        raise ValueError("Outcome groups must contain the same images for both models.")

    positions = np.arange(len(outcome_order))
    width = 0.34
    figure, axis = plt.subplots(figsize=(12, 6.2))
    for offset, model_name in zip((-width / 2, width / 2), MODEL_NAMES, strict=True):
        values = means[model_name].to_numpy()
        bars = axis.bar(
            positions + offset,
            values,
            width=width,
            color=colors[model_name],
            label=model_labels[model_name],
        )
        axis.bar_label(
            bars,
            labels=[f"{value * 100:.1f} %".replace(".", ",") for value in values],
            padding=4,
            fontsize=11,
        )

    uniform_reference = 0.6 * 0.6
    axis.axhline(
        uniform_reference,
        color="#6B747C",
        linewidth=1.2,
        linestyle="--",
        label="Gleichmäßige Verteilung (36 %)",
    )
    group_sizes = counts[MODEL_NAMES[0]].astype(int)
    axis.set_xticks(
        positions,
        [f"{outcome_labels[outcome]}\nn = {group_sizes.loc[outcome]}" for outcome in outcome_order],
    )
    axis.set_title("Grad-CAM-Masse im Bildzentrum nach Vorhersagefall", fontsize=18)
    axis.set_ylabel(
        "Mittlerer Anteil der Grad-CAM-Masse\nim mittleren 60 % × 60 %-Bildbereich",
        fontsize=12,
    )
    axis.set_ylim(0, 0.65)
    axis.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axis.tick_params(axis="both", labelsize=11)
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#D8E1E7", linewidth=0.8)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(loc="upper right", frameon=False, fontsize=10.5, ncols=3)
    figure.tight_layout(pad=1.0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def generate_hog_overview_figure(
    candidates: pd.DataFrame,
    project_root: Path,
    output_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    _, hog_config = load_yaml(project_root / "configs" / "hog_svm.yaml")
    rows = candidates[candidates["selection_group"].eq("shared_correct")]
    rows = rows.drop_duplicates("true_class").set_index("true_class")
    missing = [class_name for class_name in CLASS_DISPLAY_NAMES if class_name not in rows.index]
    if missing:
        raise ValueError(f"HOG overview is missing shared-correct examples: {missing}")
    rows = rows.loc[list(CLASS_DISPLAY_NAMES)]

    figure, axes = plt.subplots(2, len(rows), figsize=(14, 5.5), squeeze=False)
    for column, row in enumerate(rows.itertuples()):
        image_path = Path(row.image_path)
        if not image_path.is_absolute():
            image_path = project_root / image_path
        source, visualization = hog_visualization(image_path, hog_config["features"])
        axes[0, column].imshow(source, cmap="gray")
        axes[1, column].imshow(visualization, cmap="gray")
        axes[0, column].set_title(CLASS_DISPLAY_NAMES[row.Index], fontsize=14, pad=8)
        for axis in axes[:, column]:
            axis.axis("off")
    figure.suptitle(
        "Graubilder und daraus berechnete HOG-Merkmale",
        fontsize=18,
        y=0.995,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.96), h_pad=1.0, w_pad=0.8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def generate_candidate_sheets(
    candidates: pd.DataFrame,
    maps: pd.DataFrame,
    output_dir: Path,
    figure_dir: Path,
) -> list[str]:
    import matplotlib.pyplot as plt

    paths: list[str] = []
    chunk_size = 15
    for sheet_index, start in enumerate(range(0, len(candidates), chunk_size), start=1):
        chunk = candidates.iloc[start : start + chunk_size]
        figure, axes = plt.subplots(len(chunk), 3, figsize=(11, 2.3 * len(chunk)), squeeze=False)
        for index, row in enumerate(chunk.itertuples(index=False)):
            with Image.open(output_dir / "source" / f"{row.image_id}.png") as source:
                axes[index, 0].imshow(source.convert("RGB"))
            axes[index, 0].set_title(
                f"{SELECTION_DISPLAY_NAMES[row.selection_group]} · "
                f"Label: {CLASS_DISPLAY_NAMES[row.true_class]}"
            )
            for column, model_name in enumerate(MODEL_NAMES, start=1):
                record = _map_record(
                    maps,
                    image_id=row.image_id,
                    model=model_name,
                    method="grad_cam",
                    target_type="predicted_class",
                )
                with Image.open(output_dir / str(record["overlay_path"])) as overlay:
                    axes[index, column].imshow(overlay.convert("RGB"))
                probability = float(record["baseline_probability"])
                axes[index, column].set_title(
                    f"{MODEL_DISPLAY_NAMES[model_name]}: "
                    f"{CLASS_DISPLAY_NAMES[record['target_class']]}\np={probability:.3f}"
                )
            for axis in axes[index]:
                axis.axis("off")
        figure.tight_layout(pad=1.2, h_pad=1.5, w_pad=1.2)
        path = figure_dir / f"final_explainability_candidates_{sheet_index}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=140, bbox_inches="tight")
        plt.close(figure)
        paths.append(str(path))
    return paths


def create_final_explanation_run(
    config_path: str | Path,
    dataset_config_path: str | Path,
    *,
    device_override: torch.device | None = None,
) -> dict[str, Any]:
    dataset_config = load_dataset_config(dataset_config_path)
    _, config = load_yaml(config_path)
    validate_final_explainability_config(config)
    device = device_override or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded_models: dict[str, LoadedModel] = {}
    checkpoint_hashes: dict[str, str] = {}
    for model_name in MODEL_NAMES:
        loaded, checkpoint_hash = load_final_model(
            dataset_config,
            model_name,
            config["models"][model_name],
            device=device,
        )
        loaded_models[model_name] = loaded
        checkpoint_hashes[model_name] = checkpoint_hash
    manifest = build_final_analysis_manifest(
        dataset_config,
        loaded_models["resnet18"].predictions,
        loaded_models["swin_tiny"].predictions,
    )
    candidates = build_qualitative_candidates(
        manifest,
        dataset_config.classes,
        config["qualitative"],
    )
    model_dir = dataset_config.project_root / config["output"]["model_dir"]
    run_id = create_run_id("final_explainability")
    output_dir = model_dir / run_id
    output_dir.mkdir(parents=True, exist_ok=False)
    manifest.to_csv(output_dir / "analysis_manifest.csv", index=False)
    candidates.to_csv(output_dir / "qualitative_candidates.csv", index=False)
    resolved_config = dict(config)
    resolved_config["resolved"] = {
        "device": str(device),
        "checkpoint_sha256": checkpoint_hashes,
        "test_images": int(len(manifest)),
    }
    (output_dir / "config.yaml").write_text(
        yaml.safe_dump(resolved_config, sort_keys=False), encoding="utf-8"
    )

    class_to_index = {class_name: index for index, class_name in enumerate(dataset_config.classes)}
    records: list[dict[str, Any]] = []
    for row in tqdm(
        manifest.itertuples(index=False),
        total=len(manifest),
        desc="Final explanations",
    ):
        image_path = dataset_config.project_root / row.image_path
        source_image, _ = prepare_image(image_path, loaded_models["resnet18"].config)
        save_rgb(output_dir / "source" / f"{row.image_id}.png", np.uint8(source_image * 255))
        for model_name in MODEL_NAMES:
            loaded = loaded_models[model_name]
            display_image, tensor = prepare_image(image_path, loaded.config)
            predicted_class = getattr(row, f"predicted_class_{model_name}")
            saved_probability = float(getattr(row, f"prediction_probability_{model_name}"))
            with torch.inference_mode():
                probabilities = torch.softmax(loaded.model(tensor.unsqueeze(0).to(device)), dim=1)[
                    0
                ].cpu()
            reproduced_class = dataset_config.classes[int(probabilities.argmax())]
            if reproduced_class != predicted_class:
                raise ValueError(
                    f"Final {model_name} predicted class changed for {row.image_id}: "
                    f"{reproduced_class} != {predicted_class}"
                )
            reproduced_probability = float(probabilities[class_to_index[predicted_class]])
            if not np.isclose(reproduced_probability, saved_probability, rtol=2e-3, atol=2e-4):
                raise ValueError(
                    f"Final {model_name} prediction probability changed for {row.image_id}: "
                    f"{reproduced_probability} != {saved_probability}"
                )
            generated: dict[str, tuple[Path, Path]] = {}
            for target_type, target_class in (
                ("predicted_class", predicted_class),
                ("true_class", row.true_class),
            ):
                if target_class in generated:
                    heatmap_path, overlay_path = generated[target_class]
                else:
                    heatmap, overlay = generate_grad_cam(
                        loaded,
                        tensor.unsqueeze(0).to(device),
                        display_image,
                        class_to_index[target_class],
                        aug_smooth=bool(config["grad_cam"]["use_aug_smooth"]),
                        eigen_smooth=bool(config["grad_cam"]["use_eigen_smooth"]),
                    )
                    prefix = output_dir / "grad_cam" / target_type / model_name / row.image_id
                    heatmap_path = prefix.with_suffix(".png")
                    overlay_path = prefix.with_name(f"{row.image_id}_overlay.png")
                    save_heatmap(heatmap_path, heatmap)
                    save_rgb(overlay_path, overlay)
                    generated[target_class] = (heatmap_path, overlay_path)
                records.append(
                    {
                        "image_id": row.image_id,
                        "model": model_name,
                        "method": "grad_cam",
                        "target_type": target_type,
                        "target_class": target_class,
                        "baseline_probability": float(probabilities[class_to_index[target_class]]),
                        "heatmap_path": heatmap_path.relative_to(output_dir).as_posix(),
                        "overlay_path": overlay_path.relative_to(output_dir).as_posix(),
                    }
                )
            occlusion, baseline = occlusion_sensitivity(
                loaded.model,
                tensor,
                class_to_index[predicted_class],
                patch_size=int(config["occlusion"]["patch_size"]),
                stride=int(config["occlusion"]["stride"]),
                batch_size=int(config["occlusion"]["batch_size"]),
                device=device,
            )
            if not np.isclose(baseline, reproduced_probability, rtol=1e-6, atol=1e-7):
                raise ValueError(
                    f"Occlusion baseline changed for {model_name}/{row.image_id}: "
                    f"{baseline} != {reproduced_probability}"
                )
            occlusion_overlay = show_cam_on_image(display_image, occlusion, use_rgb=True)
            prefix = output_dir / "occlusion" / "predicted_class" / model_name / row.image_id
            heatmap_path = prefix.with_suffix(".png")
            overlay_path = prefix.with_name(f"{row.image_id}_overlay.png")
            save_heatmap(heatmap_path, occlusion)
            save_rgb(overlay_path, occlusion_overlay)
            records.append(
                {
                    "image_id": row.image_id,
                    "model": model_name,
                    "method": "occlusion",
                    "target_type": "predicted_class",
                    "target_class": predicted_class,
                    "baseline_probability": baseline,
                    "heatmap_path": heatmap_path.relative_to(output_dir).as_posix(),
                    "overlay_path": overlay_path.relative_to(output_dir).as_posix(),
                }
            )

    maps = pd.DataFrame(records)
    maps.to_csv(output_dir / "explanation_maps.csv", index=False)
    summary, location_frame, comparison_frame = save_final_explanation_diagnostics(
        manifest,
        maps,
        output_dir,
        config["diagnostics"],
    )
    aggregate = build_aggregate_diagnostics(location_frame)
    aggregate.to_csv(output_dir / "aggregate_diagnostics.csv", index=False)
    table_dir = dataset_config.project_root / config["output"]["table_dir"]
    table_dir.mkdir(parents=True, exist_ok=True)
    location_frame.to_csv(table_dir / "final_explainability_metrics.csv", index=False)
    comparison_frame.to_csv(table_dir / "final_explainability_model_comparison.csv", index=False)
    aggregate.to_csv(table_dir / "final_explainability_aggregates.csv", index=False)
    (table_dir / "final_explainability_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    figure_dir = dataset_config.project_root / config["output"]["figure_dir"]
    generate_final_overview_figure(location_frame, figure_dir / "final_explainability_overview.png")
    generate_central_attribution_mass_figure(
        location_frame,
        figure_dir / "final_grad_cam_central_mass_by_outcome.png",
    )
    generate_hog_overview_figure(
        candidates,
        dataset_config.project_root,
        figure_dir / "hog_examples.png",
    )
    candidate_sheets = generate_candidate_sheets(
        candidates,
        maps,
        output_dir,
        figure_dir,
    )
    write_latest_pointer(model_dir, run_id)
    return {
        "run_id": run_id,
        "device": str(device),
        "test_images": int(len(manifest)),
        "qualitative_candidates": int(len(candidates)),
        "grad_cam_records": int(maps["method"].eq("grad_cam").sum()),
        "occlusion_records": int(maps["method"].eq("occlusion").sum()),
        "checkpoint_sha256": checkpoint_hashes,
        "diagnostics": summary,
        "candidate_sheets": candidate_sheets,
        "output_dir": str(output_dir),
        "test_evaluated": True,
        "models_modified": False,
    }
