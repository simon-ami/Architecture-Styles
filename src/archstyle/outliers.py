from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as functional
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18

from archstyle.config import DatasetConfig
from archstyle.review import read_csv_text
from archstyle.review_plan import add_embedding_outliers


class _ImageDataset(Dataset):
    def __init__(self, project_root: Path, rows: pd.DataFrame, transform) -> None:
        self.project_root = project_root
        self.rows = rows.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows.iloc[index]
        with Image.open(self.project_root / row["image_path"]) as image:
            tensor = self.transform(image.convert("RGB"))
        return row["image_id"], row["class"], tensor


def rank_embedding_outliers(config: DatasetConfig, batch_size: int = 32) -> dict[str, object]:
    audit = read_csv_text(config.audit_path)
    review = read_csv_text(config.review_path)
    if not review["review_required"].isin(["0", "1"]).all():
        raise ValueError("Run `make prepare-review` before ranking embedding outliers.")

    rows = review.merge(audit[["image_id", "file_status"]], on="image_id", validate="one_to_one")
    rows = rows[rows["file_status"].eq("readable")]
    weights = ResNet18_Weights.DEFAULT
    dataset = _ImageDataset(config.project_root, rows, weights.transforms())
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = resnet18(weights=weights)
    model.fc = torch.nn.Identity()
    model.to(device).eval()

    image_ids: list[str] = []
    classes: list[str] = []
    embeddings: list[torch.Tensor] = []
    with torch.inference_mode():
        for batch_ids, batch_classes, images in loader:
            features = functional.normalize(model(images.to(device)), dim=1)
            image_ids.extend(batch_ids)
            classes.extend(batch_classes)
            embeddings.append(features.cpu())

    matrix = torch.cat(embeddings)
    scores = pd.Series(index=image_ids, dtype=float)
    for class_name in config.classes:
        positions = [index for index, value in enumerate(classes) if value == class_name]
        class_embeddings = matrix[positions]
        centroid = functional.normalize(class_embeddings.mean(dim=0, keepdim=True), dim=1)
        distances = 1.0 - class_embeddings @ centroid.T
        for position, score in zip(positions, distances.squeeze(1).tolist(), strict=True):
            scores.loc[image_ids[position]] = score

    _, selected = add_embedding_outliers(config, scores)
    return {
        "device": str(device),
        "embedded_images": int(len(scores)),
        "selected_outliers_by_class": selected,
        "next_manual_step": (
            "Open notebooks/01_dataset_audit.ipynb in VS Code and review the queue."
        ),
    }
