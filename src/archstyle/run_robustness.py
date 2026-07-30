from __future__ import annotations

import argparse
import json

from archstyle.robustness import run_robustness


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run fixed three-seed validation robustness checks."
    )
    parser.add_argument("--config", default="configs/robustness.yaml")
    parser.add_argument("--dataset-config", default="configs/dataset.yaml")
    args = parser.parse_args(argv)
    print(json.dumps(run_robustness(args.config, args.dataset_config), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
