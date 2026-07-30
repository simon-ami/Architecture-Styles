from __future__ import annotations

from pathlib import Path

import pandas as pd

from archstyle.config import DatasetConfig
from archstyle.review import read_csv_text, validate_review

SPLIT_COLUMNS = [
    "image_id",
    "image_path",
    "class",
    "split",
    "duplicate_group_id",
]


def create_splits(
    config: DatasetConfig,
    *,
    allow_imbalance: bool = False,
    force: bool = False,
) -> tuple[pd.DataFrame, dict[str, object]]:
    validate_review(config.review_path, config.audit_path)
    if config.split_strategy != "curated_evaluation":
        raise ValueError(f"Unsupported split strategy: {config.split_strategy!r}.")
    if _has_finalized_splits(config.splits_path) and not force:
        raise FileExistsError(
            f"Finalized split file already exists: {config.splits_path}. Use --force to replace it."
        )

    audit = read_csv_text(config.audit_path)
    review = read_csv_text(config.review_path)
    accepted = review[review["keep"].eq("1")].copy()
    duplicate_groups = audit.set_index("image_id")["near_duplicate_group"]
    accepted["near_duplicate_group"] = accepted["image_id"].map(duplicate_groups).fillna("")
    accepted["duplicate_group_id"] = accepted["near_duplicate_group"].where(
        accepted["near_duplicate_group"].ne(""),
        accepted["image_id"].map(lambda value: f"single_{value}"),
    )
    _reject_cross_class_groups(accepted)

    accepted["split"] = "train"
    for class_name in config.classes:
        class_rows = accepted[accepted["class"].eq(class_name)]
        _select_evaluation(accepted, class_rows, class_name, "test", config.test_per_class)
        _select_evaluation(accepted, class_rows, class_name, "val", config.validation_per_class)

    counts = accepted.groupby("class").size().reindex(config.classes, fill_value=0)
    missing_classes = counts[counts.eq(0)].index.tolist()
    if missing_classes:
        raise ValueError(f"No accepted images remain for classes: {', '.join(missing_classes)}")
    imbalance_ratio = float(counts.max() / counts.min())
    if imbalance_ratio > config.imbalance_ratio_threshold and not allow_imbalance:
        raise ValueError(
            f"Accepted class imbalance ratio is {imbalance_ratio:.2f}, above the configured "
            f"threshold {config.imbalance_ratio_threshold:.2f}. Inspect the counts and rerun with "
            "--allow-imbalance after explicitly accepting this training-set imbalance."
        )

    splits = accepted[SPLIT_COLUMNS].sort_values(["split", "class", "image_path"], kind="stable")
    _validate_split_invariants(splits, config)
    config.splits_path.parent.mkdir(parents=True, exist_ok=True)
    splits.to_csv(config.splits_path, index=False)

    table = splits.groupby(["class", "split"]).size().unstack(fill_value=0)
    summary: dict[str, object] = {
        "images": int(len(splits)),
        "class_counts": counts.to_dict(),
        "imbalance_ratio": round(imbalance_ratio, 4),
        "counts_by_class_and_split": table.to_dict(orient="index"),
        "duplicate_groups": int(splits["duplicate_group_id"].nunique()),
        "seed": config.split_seed,
    }
    return splits.reset_index(drop=True), summary


def _select_evaluation(
    accepted: pd.DataFrame,
    class_rows: pd.DataFrame,
    class_name: str,
    split_name: str,
    target: int,
) -> None:
    candidates = class_rows[class_rows["candidate_split"].eq(split_name)].copy()
    candidates["rank"] = pd.to_numeric(candidates["candidate_rank"], errors="coerce")
    selected = candidates.sort_values("rank").head(target)
    if len(selected) < target:
        raise ValueError(
            f"Class {class_name!r} has only {len(selected)} accepted {split_name} candidates; "
            f"{target} are required. Review or replenish the candidate queue."
        )
    accepted.loc[accepted["image_id"].isin(selected["image_id"]), "split"] = split_name


def _reject_cross_class_groups(kept: pd.DataFrame) -> None:
    class_counts = kept.groupby("duplicate_group_id")["class"].nunique()
    conflicts = class_counts[class_counts.gt(1)].index.tolist()
    if conflicts:
        preview = ", ".join(conflicts[:5])
        raise ValueError(
            "Kept images contain cross-class near-duplicate groups. Remove or resolve all but one "
            f"class in each conflicting group before splitting. Conflicts: {preview}"
        )


def _validate_split_invariants(splits: pd.DataFrame, config: DatasetConfig) -> None:
    if splits["image_id"].duplicated().any() or splits["image_path"].duplicated().any():
        raise AssertionError("Each image must occur exactly once in splits.csv.")
    if set(splits["split"]) != {"train", "val", "test"}:
        raise AssertionError("Train, validation, and test splits must all be present.")

    group_leakage = splits.groupby("duplicate_group_id")["split"].nunique()
    if group_leakage.gt(1).any():
        raise AssertionError("A duplicate group was assigned to multiple splits.")

    coverage = splits.groupby("class")["split"].nunique().reindex(config.classes, fill_value=0)
    if coverage.lt(3).any():
        raise AssertionError("Every class must be represented in every split.")


def _has_finalized_splits(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        return not read_csv_text(path).empty
    except pd.errors.EmptyDataError:
        return False


def summarize_existing_splits(config: DatasetConfig) -> dict[str, object]:
    if not _has_finalized_splits(config.splits_path):
        return {"finalized": False}
    splits = read_csv_text(config.splits_path)
    leakage = splits.groupby("duplicate_group_id")["split"].nunique().gt(1).sum()
    return {
        "finalized": True,
        "images": int(len(splits)),
        "counts_by_split": splits.groupby("split").size().to_dict(),
        "duplicate_group_leaks": int(leakage),
    }
