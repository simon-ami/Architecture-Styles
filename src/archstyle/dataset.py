from __future__ import annotations

from pathlib import Path

import pandas as pd

from archstyle.config import DatasetConfig

SPLIT_COLUMNS = ("image_id", "image_path", "class", "split", "duplicate_group_id")
ALLOWED_SPLITS = frozenset({"train", "val", "test"})


def load_splits(
    config: DatasetConfig,
    *,
    requested_splits: tuple[str, ...] | list[str] | None = None,
    allow_test: bool = False,
) -> pd.DataFrame:
    if not config.splits_path.is_file():
        raise FileNotFoundError(f"Frozen split metadata not found: {config.splits_path}")

    frame = pd.read_csv(config.splits_path, dtype=str, keep_default_na=False)
    missing_columns = sorted(set(SPLIT_COLUMNS) - set(frame.columns))
    if missing_columns:
        raise ValueError(f"splits.csv is missing required columns: {missing_columns}")
    if frame.empty:
        raise ValueError("splits.csv is empty.")
    if frame[list(SPLIT_COLUMNS)].eq("").any().any():
        raise ValueError("splits.csv contains blank required values.")
    if frame["image_id"].duplicated().any():
        raise ValueError("splits.csv contains duplicate image_id values.")
    if frame["image_path"].duplicated().any():
        raise ValueError("splits.csv contains duplicate image paths.")

    unknown_splits = sorted(set(frame["split"]) - ALLOWED_SPLITS)
    if unknown_splits:
        raise ValueError(f"splits.csv contains unknown split values: {unknown_splits}")
    unknown_classes = sorted(set(frame["class"]) - set(config.classes))
    if unknown_classes:
        raise ValueError(
            f"splits.csv contains classes absent from dataset config: {unknown_classes}"
        )

    missing_classes = sorted(set(config.classes) - set(frame["class"]))
    if missing_classes:
        raise ValueError(f"splits.csv is missing configured classes: {missing_classes}")

    requested = tuple(requested_splits or ("train", "val"))
    invalid_requested = sorted(set(requested) - ALLOWED_SPLITS)
    if invalid_requested:
        raise ValueError(f"Unknown requested split values: {invalid_requested}")
    if "test" in requested and not allow_test:
        raise ValueError(
            "Test split access is reserved for final evaluation. "
            "Use a final-evaluation interface with explicit authorization."
        )

    selected = frame[frame["split"].isin(requested)].copy()
    missing_requested = sorted(set(requested) - set(selected["split"]))
    if missing_requested:
        raise ValueError(f"No rows found for requested splits: {missing_requested}")

    coverage = selected.groupby("split")["class"].agg(set)
    incomplete = {
        split_name: sorted(set(config.classes) - coverage[split_name])
        for split_name in requested
        if set(config.classes) - coverage[split_name]
    }
    if incomplete:
        raise ValueError(f"Requested splits are missing class coverage: {incomplete}")

    selected["image_path"] = selected["image_path"].map(
        lambda value: _resolve_image_path(config.project_root, value)
    )
    missing_files = selected.loc[
        ~selected["image_path"].map(lambda value: Path(value).is_file()), "image_path"
    ].tolist()
    if missing_files:
        preview = ", ".join(missing_files[:3])
        suffix = "" if len(missing_files) <= 3 else f" (+{len(missing_files) - 3} more)"
        raise FileNotFoundError(f"Split metadata references missing images: {preview}{suffix}")

    class_order = {class_name: index for index, class_name in enumerate(config.classes)}
    split_order = {split_name: index for index, split_name in enumerate(requested)}
    selected["_class_order"] = selected["class"].map(class_order)
    selected["_split_order"] = selected["split"].map(split_order)
    selected = selected.sort_values(
        ["_split_order", "_class_order", "image_id"], kind="stable"
    ).drop(columns=["_class_order", "_split_order"])
    return selected.reset_index(drop=True)


def _resolve_image_path(project_root: Path, value: str) -> str:
    path = Path(value)
    resolved = path if path.is_absolute() else project_root / path
    return str(resolved.resolve())
