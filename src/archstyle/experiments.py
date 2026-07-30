from __future__ import annotations

import csv
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> tuple[Path, dict[str, Any]]:
    config_path = Path(path).resolve()
    with config_path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {config_path}.")
    return config_path, config


def create_run_id(model_name: str) -> str:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    return f"{timestamp}_{model_name}"


def write_latest_pointer(model_dir: Path, run_id: str) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "latest.json").write_text(
        json.dumps({"run_id": run_id}, indent=2) + "\n",
        encoding="utf-8",
    )


def append_experiment_log(
    log_path: Path,
    *,
    run_id: str,
    model: str,
    config: str,
    train_size: int,
    val_macro_f1: float,
    notes: str,
) -> None:
    columns = (
        "run_id",
        "date",
        "model",
        "config",
        "train_size",
        "val_macro_f1",
        "test_macro_f1",
        "notes",
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = log_path.is_file() and log_path.stat().st_size > 0
    with log_path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        if not file_exists:
            writer.writeheader()
        writer.writerow(
            {
                "run_id": run_id,
                "date": datetime.now(UTC).date().isoformat(),
                "model": model,
                "config": config,
                "train_size": train_size,
                "val_macro_f1": f"{val_macro_f1:.6f}",
                "test_macro_f1": "",
                "notes": notes,
            }
        )
