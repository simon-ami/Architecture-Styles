from __future__ import annotations

import argparse
import json

from archstyle.audit import audit_dataset, validate_raw_structure
from archstyle.config import DatasetConfig, load_dataset_config
from archstyle.import_data import import_selected_classes
from archstyle.outliers import rank_embedding_outliers
from archstyle.review import validate_review
from archstyle.review_plan import prepare_review_plan, replenish_evaluation_candidates
from archstyle.split import create_splits, summarize_existing_splits


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audit and split the architecture dataset.")
    parser.add_argument("--config", default="configs/dataset.yaml", help="Dataset YAML config.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("audit", help="Inventory images and refresh audit/review metadata.")
    import_parser = subparsers.add_parser("import", help="Copy selected classes from an extract.")
    import_parser.add_argument(
        "--source", required=True, help="Extracted Kaggle dataset directory."
    )
    subparsers.add_parser("prepare-review", help="Create the selective manual review queue.")
    outlier_parser = subparsers.add_parser(
        "rank-outliers", help="Prioritize training images using ResNet18 embeddings."
    )
    outlier_parser.add_argument("--batch-size", type=int, default=32)
    subparsers.add_parser(
        "replenish-review", help="Queue replacements for rejected evaluation candidates."
    )
    subparsers.add_parser("validate-review", help="Validate the selective review queue.")
    subparsers.add_parser("check", help="Report current dataset workflow state.")

    split_parser = subparsers.add_parser("split", help="Create deterministic leakage-aware splits.")
    split_parser.add_argument(
        "--allow-imbalance",
        action="store_true",
        help="Accept cleaned class imbalance above the configured threshold.",
    )
    split_parser.add_argument(
        "--force", action="store_true", help="Replace a non-empty finalized splits.csv."
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_dataset_config(args.config)

    if args.command == "audit":
        _, summary = audit_dataset(config)
    elif args.command == "import":
        summary = import_selected_classes(config, args.source)
    elif args.command == "prepare-review":
        _, summary = prepare_review_plan(config)
    elif args.command == "rank-outliers":
        summary = rank_embedding_outliers(config, batch_size=args.batch_size)
    elif args.command == "replenish-review":
        _, summary = replenish_evaluation_candidates(config)
    elif args.command == "validate-review":
        summary = validate_review(config.review_path, config.audit_path)
    elif args.command == "split":
        _, summary = create_splits(
            config,
            allow_imbalance=args.allow_imbalance,
            force=args.force,
        )
    else:
        summary = dataset_status(config)

    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def dataset_status(config: DatasetConfig) -> dict[str, object]:
    missing, unexpected = validate_raw_structure(config)
    status: dict[str, object] = {
        "raw_dir": str(config.raw_dir),
        "missing_class_directories": missing,
        "unexpected_directories": unexpected,
        "audit_exists": config.audit_path.exists(),
        "review_exists": config.review_path.exists(),
        "splits": summarize_existing_splits(config),
    }
    if config.audit_path.exists() and config.review_path.exists():
        try:
            status["review"] = validate_review(config.review_path, config.audit_path)
            status["review_complete"] = True
        except (FileNotFoundError, ValueError) as error:
            status["review_complete"] = False
            status["review_error"] = str(error)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
