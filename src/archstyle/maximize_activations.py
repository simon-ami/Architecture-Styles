from __future__ import annotations

import argparse
import json

from archstyle.activation_maximization import create_activation_maximization_run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Generate hidden-channel and class-targeted activation-maximization visualizations."
        )
    )
    parser.add_argument("--config", default="configs/activation_maximization.yaml")
    parser.add_argument("--dataset-config", default="configs/dataset.yaml")
    parser.add_argument(
        "--device",
        default="auto",
        help="Optimization device: auto, cpu, cuda, or mps. Auto prefers CUDA, then CPU.",
    )
    args = parser.parse_args(argv)
    summary = create_activation_maximization_run(
        args.config,
        args.dataset_config,
        requested_device=args.device,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
