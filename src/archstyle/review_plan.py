from __future__ import annotations

import hashlib
import random

import pandas as pd

from archstyle.config import DatasetConfig
from archstyle.review import _write_csv_atomic, read_csv_text, synchronize_review_file


def prepare_review_plan(config: DatasetConfig) -> tuple[pd.DataFrame, dict[str, object]]:
    audit = read_csv_text(config.audit_path)
    synchronize_review_file(audit, config.review_path)
    review = read_csv_text(config.review_path)
    if audit.empty or review.empty:
        raise ValueError("Run `make audit` before preparing the review plan.")
    if set(audit["image_id"]) != set(review["image_id"]):
        raise ValueError("Audit and review metadata differ. Run `make audit` again.")

    review = review.copy()
    review["review_required"] = "0"
    review["review_reasons"] = ""
    review["candidate_split"] = "train"
    review["candidate_rank"] = ""

    readable = audit.set_index("image_id")["file_status"].eq("readable")
    manually_decided = review["review_state"].isin(["reviewed", "auto_removed"])
    weak_mask = review["image_id"].map(readable).fillna(False) & ~manually_decided
    review.loc[weak_mask, "keep"] = "1"
    review.loc[weak_mask, "reason_removed"] = ""
    review.loc[weak_mask, "review_state"] = "weakly_accepted"

    audit_by_id = audit.set_index("image_id")
    for class_name in config.classes:
        class_rows = review[review["class"].eq(class_name)].copy()
        candidate_ids = _evaluation_candidates(class_rows, audit_by_id, config.split_seed)
        required_candidates = (
            config.test_per_class
            + config.validation_per_class
            + 2 * config.reserve_per_split_per_class
        )
        if len(candidate_ids) < required_candidates:
            raise ValueError(
                f"Class {class_name!r} has only {len(candidate_ids)} clean independent evaluation "
                f"candidates; {required_candidates} are required."
            )

        test_count = config.test_per_class + config.reserve_per_split_per_class
        test_ids = candidate_ids[:test_count]
        val_ids = candidate_ids[test_count:required_candidates]
        _assign_candidates(review, test_ids, "test", "evaluation_candidate")
        _assign_candidates(review, val_ids, "val", "evaluation_candidate")

    flagged_mask = review["audit_flags"].ne("")
    conflict_mask = review["duplicate_conflict"].eq("true")
    _require(review, review.loc[flagged_mask, "image_id"], "audit_flag")
    _require(review, review.loc[conflict_mask, "image_id"], "cross_class_duplicate")

    for class_name in config.classes:
        available = review[
            review["class"].eq(class_name)
            & review["candidate_split"].eq("train")
            & review["review_required"].eq("0")
            & review["review_state"].ne("auto_removed")
        ]["image_id"].tolist()
        rng = random.Random(_class_seed(config.split_seed, class_name, "spot-check"))
        rng.shuffle(available)
        _require(review, available[: config.random_train_per_class], "random_train_check")

    required = review["review_required"].eq("1")
    reset_required = required & review["review_state"].eq("weakly_accepted")
    review.loc[reset_required, "keep"] = ""
    review.loc[reset_required, "review_state"] = "pending"
    _write_csv_atomic(review, config.review_path)

    reason_counts = _reason_counts(review.loc[required, "review_reasons"])
    summary = {
        "images": int(len(review)),
        "required_review": int(required.sum()),
        "weakly_accepted_training": int(review["review_state"].eq("weakly_accepted").sum()),
        "required_by_reason": reason_counts,
        "evaluation_candidates_by_class": (
            review[review["candidate_split"].isin(["val", "test"])]
            .groupby(["class", "candidate_split"])
            .size()
            .unstack(fill_value=0)
            .to_dict(orient="index")
        ),
        "next_manual_step": "Open notebooks/01_dataset_audit.ipynb in VS Code and run all cells.",
    }
    return review, summary


def replenish_evaluation_candidates(
    config: DatasetConfig,
) -> tuple[pd.DataFrame, dict[str, object]]:
    audit = read_csv_text(config.audit_path)
    review = read_csv_text(config.review_path).copy()
    audit_by_id = audit.set_index("image_id")
    added: dict[str, dict[str, int]] = {}

    for class_name in config.classes:
        class_rows = review[review["class"].eq(class_name)].copy()
        ordered_ids = _evaluation_candidates(class_rows, audit_by_id, config.split_seed)
        assigned = set(
            class_rows.loc[class_rows["candidate_split"].isin(["test", "val"]), "image_id"]
        )
        available = [image_id for image_id in ordered_ids if image_id not in assigned]
        added[class_name] = {}

        for split_name, target in (
            ("test", config.test_per_class),
            ("val", config.validation_per_class),
        ):
            candidates = class_rows[class_rows["candidate_split"].eq(split_name)]
            accepted = candidates[candidates["keep"].eq("1")]
            shortage = max(0, target - len(accepted))
            selected = available[:shortage]
            available = available[shortage:]
            if len(selected) < shortage:
                raise ValueError(
                    f"Class {class_name!r} needs {shortage} additional {split_name} candidates, "
                    f"but only {len(selected)} eligible images remain."
                )
            current_ranks = pd.to_numeric(candidates["candidate_rank"], errors="coerce")
            next_rank = int(current_ranks.max()) + 1 if current_ranks.notna().any() else 1
            for offset, image_id in enumerate(selected):
                mask = review["image_id"].eq(image_id)
                review.loc[mask, "candidate_split"] = split_name
                review.loc[mask, "candidate_rank"] = str(next_rank + offset)
            _require(review, selected, "evaluation_candidate")
            added[class_name][split_name] = len(selected)

    reset = review["review_required"].eq("1") & review["review_state"].eq("weakly_accepted")
    review.loc[reset, "keep"] = ""
    review.loc[reset, "review_state"] = "pending"
    _write_csv_atomic(review, config.review_path)
    return review, {
        "added_candidates": added,
        "new_pending": int(reset.sum()),
        "next_manual_step": (
            "Open notebooks/01_dataset_audit.ipynb in VS Code and review Required pending."
        ),
    }


def add_embedding_outliers(
    config: DatasetConfig, scores: pd.Series
) -> tuple[pd.DataFrame, dict[str, int]]:
    review = read_csv_text(config.review_path)
    score_map = scores.astype(float).to_dict()
    review["embedding_outlier_score"] = review["image_id"].map(score_map).fillna("")
    selected: dict[str, int] = {}
    for class_name in config.classes:
        candidates = review[
            review["class"].eq(class_name)
            & review["candidate_split"].eq("train")
            & review["image_id"].isin(score_map)
        ].copy()
        candidates["score"] = candidates["image_id"].map(score_map)
        ids = candidates.nlargest(config.embedding_outliers_per_class, "score")["image_id"]
        _require(review, ids, "embedding_outlier")
        selected[class_name] = int(len(ids))

    reset = review["review_required"].eq("1") & review["review_state"].eq("weakly_accepted")
    review.loc[reset, "keep"] = ""
    review.loc[reset, "review_state"] = "pending"
    _write_csv_atomic(review, config.review_path)
    return review, selected


def _evaluation_candidates(
    class_rows: pd.DataFrame, audit_by_id: pd.DataFrame, seed: int
) -> list[str]:
    details = audit_by_id.loc[class_rows["image_id"]]
    eligible = details[
        details["file_status"].eq("readable")
        & details["near_duplicate_group"].eq("")
        & details["audit_flags"].eq("")
        & ~details["duplicate_conflict"].astype(str).str.lower().eq("true")
    ].index.tolist()
    rng = random.Random(_class_seed(seed, class_rows.iloc[0]["class"], "evaluation"))
    rng.shuffle(eligible)
    return eligible


def _assign_candidates(review: pd.DataFrame, image_ids: list[str], split: str, reason: str) -> None:
    for rank, image_id in enumerate(image_ids, start=1):
        mask = review["image_id"].eq(image_id)
        review.loc[mask, "candidate_split"] = split
        review.loc[mask, "candidate_rank"] = str(rank)
    _require(review, image_ids, reason)


def _require(review: pd.DataFrame, image_ids, reason: str) -> None:
    image_ids = set(image_ids)
    if not image_ids:
        return
    mask = review["image_id"].isin(image_ids)
    review.loc[mask, "review_required"] = "1"
    for index in review.index[mask]:
        reasons = set(filter(None, review.at[index, "review_reasons"].split(";")))
        reasons.add(reason)
        review.at[index, "review_reasons"] = ";".join(sorted(reasons))


def _class_seed(seed: int, class_name: str, purpose: str) -> int:
    digest = hashlib.sha256(f"{class_name}:{purpose}".encode()).hexdigest()[:8]
    return seed + int(digest, 16)


def _reason_counts(values: pd.Series) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        for reason in filter(None, value.split(";")):
            counts[reason] = counts.get(reason, 0) + 1
    return dict(sorted(counts.items()))
