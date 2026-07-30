from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from skimage.feature import hog
from tqdm import tqdm


def validate_hog_config(config: dict[str, Any]) -> dict[str, Any]:
    features = config.get("features")
    if not isinstance(features, dict):
        raise ValueError("HOG config requires a 'features' mapping.")
    required = (
        "image_size",
        "grayscale",
        "orientations",
        "pixels_per_cell",
        "cells_per_block",
        "block_norm",
    )
    missing = [key for key in required if key not in features]
    if missing:
        raise ValueError(f"HOG feature config is missing keys: {missing}")
    if not features["grayscale"]:
        raise ValueError("HOG extraction requires features.grayscale=true.")
    return features


def hog_cache_key(metadata: pd.DataFrame, feature_config: dict[str, Any]) -> str:
    payload = {
        "features": feature_config,
        "rows": metadata[
            ["image_id", "image_path", "class", "split", "duplicate_group_id"]
        ].to_dict(orient="records"),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()[:16]


def load_or_extract_hog(
    metadata: pd.DataFrame,
    feature_config: dict[str, Any],
    cache_dir: Path,
) -> tuple[np.ndarray, np.ndarray, Path, bool]:
    key = hog_cache_key(metadata, feature_config)
    split_names = "-".join(metadata["split"].drop_duplicates())
    cache_path = cache_dir / f"hog_{split_names}_{key}.npz"
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as cached:
            if cached["image_ids"].tolist() == metadata["image_id"].tolist():
                return cached["features"], cached["labels"], cache_path, True

    feature_rows = [
        extract_hog(Path(row.image_path), feature_config)
        for row in tqdm(
            metadata.itertuples(index=False),
            total=len(metadata),
            desc=f"HOG {split_names}",
        )
    ]
    features = np.asarray(feature_rows, dtype=np.float32)
    labels = metadata["class"].to_numpy(dtype=str)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        features=features,
        labels=labels,
        image_ids=metadata["image_id"].to_numpy(dtype=str),
    )
    return features, labels, cache_path, False


def extract_hog(image_path: Path, feature_config: dict[str, Any]) -> np.ndarray:
    width, height = (int(value) for value in feature_config["image_size"])
    with Image.open(image_path) as source:
        image = source.convert("L").resize((width, height), Image.Resampling.BILINEAR)
        array = np.asarray(image, dtype=np.float32) / 255.0
    return hog(
        array,
        orientations=int(feature_config["orientations"]),
        pixels_per_cell=tuple(int(value) for value in feature_config["pixels_per_cell"]),
        cells_per_block=tuple(int(value) for value in feature_config["cells_per_block"]),
        block_norm=str(feature_config["block_norm"]),
        feature_vector=True,
    ).astype(np.float32)


def hog_visualization(
    image_path: Path, feature_config: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    width, height = (int(value) for value in feature_config["image_size"])
    with Image.open(image_path) as source:
        image = source.convert("L").resize((width, height), Image.Resampling.BILINEAR)
        array = np.asarray(image, dtype=np.float32) / 255.0
    _, visualization = hog(
        array,
        orientations=int(feature_config["orientations"]),
        pixels_per_cell=tuple(int(value) for value in feature_config["pixels_per_cell"]),
        cells_per_block=tuple(int(value) for value in feature_config["cells_per_block"]),
        block_norm=str(feature_config["block_norm"]),
        visualize=True,
        feature_vector=True,
    )
    return array, visualization
