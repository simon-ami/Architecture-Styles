from __future__ import annotations

import argparse
import json

from archstyle.interpretability import create_final_explanation_run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Explain the fixed final ResNet18 and Swin-Tiny models on all test images."
    )
    parser.add_argument("--config", default="configs/explainability.yaml")
    parser.add_argument("--dataset-config", default="configs/dataset.yaml")
    args = parser.parse_args(argv)
    summary = create_final_explanation_run(args.config, args.dataset_config)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
