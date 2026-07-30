from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class DatasetConfig:
    project_root: Path
    config_path: Path
    raw_dir: Path
    metadata_dir: Path
    classes: tuple[str, ...]
    split_ratios: dict[str, float]
    split_seed: int
    split_strategy: str
    imbalance_ratio_threshold: float
    validation_per_class: int
    test_per_class: int
    reserve_per_split_per_class: int
    random_train_per_class: int
    embedding_outliers_per_class: int
    minimum_width: int
    minimum_height: int
    perceptual_hash_distance: int

    @property
    def audit_path(self) -> Path:
        return self.metadata_dir / "audit.csv"

    @property
    def review_path(self) -> Path:
        return self.metadata_dir / "cleaned_images.csv"

    @property
    def splits_path(self) -> Path:
        return self.metadata_dir / "splits.csv"


def load_dataset_config(path: str | Path = "configs/dataset.yaml") -> DatasetConfig:
    config_path = Path(path).resolve()
    with config_path.open(encoding="utf-8") as handle:
        raw_config: dict[str, Any] = yaml.safe_load(handle)

    project_root = config_path.parent.parent
    dataset = raw_config["dataset"]
    split = raw_config["split"]
    review = raw_config.get("review", {})
    cleaning = raw_config["cleaning"]
    ratios = {name: float(split[name]) for name in ("train", "val", "test")}

    if abs(sum(ratios.values()) - 1.0) > 1e-9:
        raise ValueError(f"Split ratios must sum to 1.0, got {sum(ratios.values()):.6f}.")
    if any(value <= 0 for value in ratios.values()):
        raise ValueError("All split ratios must be greater than zero.")

    classes = tuple(raw_config["classes"])
    if len(classes) != len(set(classes)):
        raise ValueError("Dataset classes must be unique.")

    return DatasetConfig(
        project_root=project_root,
        config_path=config_path,
        raw_dir=_resolve_project_path(project_root, dataset["raw_dir"]),
        metadata_dir=_resolve_project_path(project_root, dataset["metadata_dir"]),
        classes=classes,
        split_ratios=ratios,
        split_seed=int(split["seed"]),
        split_strategy=str(split.get("strategy", "keep_all")),
        imbalance_ratio_threshold=float(split.get("imbalance_ratio_threshold", 1.5)),
        validation_per_class=int(review.get("validation_per_class", 20)),
        test_per_class=int(review.get("test_per_class", 40)),
        reserve_per_split_per_class=int(review.get("reserve_per_split_per_class", 5)),
        random_train_per_class=int(review.get("random_train_per_class", 10)),
        embedding_outliers_per_class=int(review.get("embedding_outliers_per_class", 15)),
        minimum_width=int(cleaning.get("minimum_width", 128)),
        minimum_height=int(cleaning.get("minimum_height", 128)),
        perceptual_hash_distance=int(cleaning.get("perceptual_hash_distance", 5)),
    )


def project_relative(path: Path, project_root: Path) -> str:
    return path.resolve().relative_to(project_root.resolve()).as_posix()


def _resolve_project_path(project_root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project_root / path
