from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from PIL import Image, UnidentifiedImageError

from archstyle.config import DatasetConfig, project_relative
from archstyle.review import synchronize_review_file

SUPPORTED_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
AUDIT_COLUMNS = [
    "image_id",
    "image_path",
    "class",
    "width",
    "height",
    "format",
    "file_size_bytes",
    "file_status",
    "audit_flags",
    "sha256",
    "perceptual_hash",
    "exact_duplicate_group",
    "near_duplicate_group",
    "duplicate_conflict",
]


@dataclass
class _UnionFind:
    parent: dict[str, str]

    @classmethod
    def create(cls, values: Iterable[str]) -> _UnionFind:
        return cls({value: value for value in values})

    def find(self, value: str) -> str:
        root = value
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[value] != value:
            value, self.parent[value] = self.parent[value], root
        return root

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self.parent[max(left_root, right_root)] = min(left_root, right_root)


class _BKTree:
    def __init__(self) -> None:
        self.root: tuple[int, dict[int, tuple]] | None = None

    def add(self, value: int) -> None:
        if self.root is None:
            self.root = (value, {})
            return
        node = self.root
        while True:
            distance = _hamming_distance(value, node[0])
            child = node[1].get(distance)
            if child is None:
                node[1][distance] = (value, {})
                return
            node = child

    def search(self, value: int, maximum_distance: int) -> list[int]:
        if self.root is None:
            return []
        matches: list[int] = []
        pending = [self.root]
        while pending:
            node_value, children = pending.pop()
            distance = _hamming_distance(value, node_value)
            if distance <= maximum_distance:
                matches.append(node_value)
            lower = distance - maximum_distance
            upper = distance + maximum_distance
            pending.extend(child for edge, child in children.items() if lower <= edge <= upper)
        return matches


def audit_dataset(config: DatasetConfig) -> tuple[pd.DataFrame, dict[str, object]]:
    missing, unexpected = validate_raw_structure(config)
    if missing:
        missing_text = ", ".join(missing)
        raise FileNotFoundError(
            f"Missing required class directories under {config.raw_dir}: {missing_text}\n\n"
            "MANUAL STEP REQUIRED:\n"
            "1. Authenticate once with: make kaggle-login\n"
            "2. Download and import with: make download-data\n"
            "3. Run the audit again with: make audit\n"
            "The login step requires your Kaggle account authorization."
        )

    records = [_inspect_image(path, class_name, config) for class_name, path in inventory(config)]
    audit = pd.DataFrame(records, columns=AUDIT_COLUMNS)
    if audit.empty:
        raise ValueError(f"No supported images found under {config.raw_dir}.")

    audit = _assign_duplicate_groups(audit, config.perceptual_hash_distance)
    audit = audit.sort_values(["class", "image_path"], kind="stable").reset_index(drop=True)
    config.metadata_dir.mkdir(parents=True, exist_ok=True)
    audit.to_csv(config.audit_path, index=False)
    synchronize_review_file(audit, config.review_path)

    readable = audit["file_status"].eq("readable")
    summary: dict[str, object] = {
        "images": int(len(audit)),
        "readable_images": int(readable.sum()),
        "unreadable_images": int((~readable).sum()),
        "class_counts": audit.groupby("class").size().to_dict(),
        "exact_duplicate_groups": int(
            audit.loc[audit["exact_duplicate_group"].ne(""), "exact_duplicate_group"].nunique()
        ),
        "near_duplicate_groups": int(
            audit.loc[audit["near_duplicate_group"].ne(""), "near_duplicate_group"].nunique()
        ),
        "cross_class_duplicate_images": int(audit["duplicate_conflict"].sum()),
        "unexpected_directories": unexpected,
        "next_step": "Run `make prepare-review` to create the selective review queue.",
    }
    return audit, summary


def validate_raw_structure(config: DatasetConfig) -> tuple[list[str], list[str]]:
    if not config.raw_dir.exists():
        return list(config.classes), []
    directories = sorted(path.name for path in config.raw_dir.iterdir() if path.is_dir())
    missing = sorted(set(config.classes) - set(directories))
    unexpected = sorted(set(directories) - set(config.classes))
    return missing, unexpected


def inventory(config: DatasetConfig) -> list[tuple[str, Path]]:
    images: list[tuple[str, Path]] = []
    for class_name in config.classes:
        class_dir = config.raw_dir / class_name
        if not class_dir.is_dir():
            continue
        images.extend(
            (class_name, path)
            for path in class_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        )
    return sorted(images, key=lambda item: project_relative(item[1], config.project_root))


def _inspect_image(path: Path, class_name: str, config: DatasetConfig) -> dict[str, object]:
    relative_path = project_relative(path, config.project_root)
    image_id = hashlib.sha256(relative_path.encode("utf-8")).hexdigest()[:16]
    record: dict[str, object] = {
        "image_id": image_id,
        "image_path": relative_path,
        "class": class_name,
        "width": "",
        "height": "",
        "format": "",
        "file_size_bytes": path.stat().st_size,
        "file_status": "readable",
        "audit_flags": "",
        "sha256": _file_sha256(path),
        "perceptual_hash": "",
        "exact_duplicate_group": "",
        "near_duplicate_group": "",
        "duplicate_conflict": False,
    }
    flags: list[str] = []
    try:
        with Image.open(path) as image:
            image.load()
            width, height = image.size
            record["width"] = width
            record["height"] = height
            record["format"] = image.format or ""
            record["perceptual_hash"] = _difference_hash(image)
            if width < config.minimum_width or height < config.minimum_height:
                flags.append("unusually_small")
    except (OSError, ValueError, UnidentifiedImageError) as error:
        record["file_status"] = "unreadable"
        flags.append(f"unreadable:{type(error).__name__}")
    record["audit_flags"] = ";".join(flags)
    return record


def _assign_duplicate_groups(audit: pd.DataFrame, threshold: int) -> pd.DataFrame:
    audit = audit.copy()
    readable = audit[audit["file_status"].eq("readable")]
    union_find = _UnionFind.create(readable["image_id"])

    for _, group in readable.groupby("sha256", sort=True):
        ids = group["image_id"].tolist()
        for image_id in ids[1:]:
            union_find.union(ids[0], image_id)

    hash_to_ids: dict[int, list[str]] = defaultdict(list)
    for row in readable.itertuples(index=False):
        hash_to_ids[int(row.perceptual_hash, 16)].append(row.image_id)

    for image_ids in hash_to_ids.values():
        for image_id in image_ids[1:]:
            union_find.union(image_ids[0], image_id)

    tree = _BKTree()
    for hash_value in sorted(hash_to_ids):
        for match in tree.search(hash_value, threshold):
            union_find.union(hash_to_ids[hash_value][0], hash_to_ids[match][0])
        tree.add(hash_value)

    exact_mapping = _group_mapping(
        {row.image_id: row.sha256 for row in readable.itertuples(index=False)},
        prefix="exact",
    )
    near_components: dict[str, list[str]] = defaultdict(list)
    for image_id in readable["image_id"]:
        near_components[union_find.find(image_id)].append(image_id)
    near_mapping = _component_mapping(near_components.values(), prefix="near")

    audit["exact_duplicate_group"] = audit["image_id"].map(exact_mapping).fillna("")
    audit["near_duplicate_group"] = audit["image_id"].map(near_mapping).fillna("")

    group_classes = (
        audit.loc[audit["near_duplicate_group"].ne("")]
        .groupby("near_duplicate_group")["class"]
        .nunique()
    )
    conflict_groups = set(group_classes[group_classes.gt(1)].index)
    audit["duplicate_conflict"] = audit["near_duplicate_group"].isin(conflict_groups)
    return audit


def _group_mapping(values: dict[str, str], prefix: str) -> dict[str, str]:
    grouped: dict[str, list[str]] = defaultdict(list)
    for image_id, value in values.items():
        grouped[value].append(image_id)
    return _component_mapping(grouped.values(), prefix)


def _component_mapping(components: Iterable[list[str]], prefix: str) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for members in components:
        if len(members) < 2:
            continue
        sorted_members = sorted(members)
        digest = hashlib.sha256("|".join(sorted_members).encode("utf-8")).hexdigest()[:12]
        group_id = f"{prefix}_{digest}"
        mapping.update(dict.fromkeys(sorted_members, group_id))
    return mapping


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _difference_hash(image: Image.Image) -> str:
    grayscale = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = list(grayscale.get_flattened_data())
    bits = 0
    for row in range(8):
        offset = row * 9
        for column in range(8):
            bits = (bits << 1) | int(pixels[offset + column] > pixels[offset + column + 1])
    return f"{bits:016x}"


def _hamming_distance(left: int, right: int) -> int:
    return (left ^ right).bit_count()
