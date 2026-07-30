from __future__ import annotations

import shutil
from pathlib import Path

from archstyle.config import DatasetConfig


def import_selected_classes(config: DatasetConfig, source: str | Path) -> dict[str, object]:
    source = Path(source).expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"Extracted dataset directory does not exist: {source}")

    class_root = find_class_root(source, config.classes)
    existing = [name for name in config.classes if (config.raw_dir / name).exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing raw class directories: " + ", ".join(existing)
        )

    config.raw_dir.mkdir(parents=True, exist_ok=True)
    copied_counts: dict[str, int] = {}
    for class_name in config.classes:
        source_dir = class_root / class_name
        destination = config.raw_dir / class_name
        shutil.copytree(source_dir, destination)
        copied_counts[class_name] = sum(path.is_file() for path in destination.rglob("*"))

    return {
        "source_class_root": str(class_root),
        "destination": str(config.raw_dir),
        "copied_files_by_class": copied_counts,
        "next_manual_command": "make audit",
    }


def find_class_root(source: Path, classes: tuple[str, ...]) -> Path:
    candidates = []
    for directory in [source, *(path for path in source.rglob("*") if path.is_dir())]:
        if all((directory / class_name).is_dir() for class_name in classes):
            candidates.append(directory)

    if not candidates:
        expected = ", ".join(classes)
        raise FileNotFoundError(
            f"Could not find one extracted directory containing all required classes: {expected}"
        )
    candidates.sort(key=lambda path: (len(path.relative_to(source).parts), path.as_posix()))
    return candidates[0]
