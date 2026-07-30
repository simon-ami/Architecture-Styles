from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd
import torch
from PIL import Image

from archstyle.activation_image import FourierMagnitudePrior, imagenet_denormalize


def fourier_prior_digest(prior: FourierMagnitudePrior) -> str:
    digest = hashlib.sha256()
    digest.update(prior.magnitude.detach().cpu().contiguous().numpy().tobytes())
    digest.update(prior.logit_mean.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def compute_class_balanced_fourier_prior(
    training: pd.DataFrame,
    classes: Sequence[str],
    *,
    validation_transform: Callable[[Image.Image], torch.Tensor],
    resolution: int,
    logit_epsilon: float = 1.0 / 255.0,
) -> tuple[FourierMagnitudePrior, dict[str, int]]:
    required_columns = {"image_path", "class", "split"}
    missing = sorted(required_columns - set(training.columns))
    if missing:
        raise ValueError(f"Fourier-prior input is missing columns: {missing}.")
    if training.empty:
        raise ValueError("Fourier-prior input cannot be empty.")
    if not training["split"].eq("train").all():
        raise ValueError("Fourier magnitude priors may use the training split only.")
    classes = tuple(classes)
    if not classes or len(set(classes)) != len(classes):
        raise ValueError("Fourier-prior classes must be unique and non-empty.")
    if set(training["class"]) != set(classes):
        raise ValueError("Fourier-prior input must contain exactly the configured classes.")
    if resolution < 2:
        raise ValueError("Fourier-prior resolution must be at least 2.")
    if not 0 < logit_epsilon < 0.5:
        raise ValueError("Fourier-prior logit epsilon must be between 0 and 0.5.")

    class_magnitudes = []
    class_logit_means = []
    class_counts: dict[str, int] = {}
    for class_name in classes:
        rows = training[training["class"].eq(class_name)]
        if rows.empty:
            raise ValueError(f"Fourier-prior class {class_name!r} has no training images.")
        magnitude_sum = torch.zeros(3, resolution, resolution // 2 + 1, dtype=torch.float64)
        logit_mean_sum = torch.zeros(3, dtype=torch.float64)
        for row in rows.itertuples(index=False):
            path = Path(row.image_path)
            with Image.open(path) as source:
                normalized = validation_transform(source.convert("RGB"))
            rgb = imagenet_denormalize(normalized).to(dtype=torch.float64)
            if rgb.shape != (3, resolution, resolution):
                raise ValueError(
                    f"Fourier-prior preprocessing produced {tuple(rgb.shape)} for {path}; "
                    f"expected {(3, resolution, resolution)}."
                )
            if not torch.isfinite(rgb).all() or float(rgb.min()) < 0 or float(rgb.max()) > 1:
                raise ValueError(f"Fourier-prior preprocessing produced invalid RGB for {path}.")
            logits = torch.logit(rgb.clamp(logit_epsilon, 1.0 - logit_epsilon))
            channel_mean = logits.mean(dim=(1, 2))
            centered = logits - channel_mean[:, None, None]
            magnitude_sum += torch.fft.rfft2(centered, norm="backward").abs()
            logit_mean_sum += channel_mean
        class_count = len(rows)
        class_counts[class_name] = class_count
        class_magnitudes.append(magnitude_sum / class_count)
        class_logit_means.append(logit_mean_sum / class_count)

    magnitude = torch.stack(class_magnitudes).mean(dim=0).to(dtype=torch.float32)
    logit_mean = torch.stack(class_logit_means).mean(dim=0).to(dtype=torch.float32)
    magnitude[:, 0, 0] = 0
    return FourierMagnitudePrior(magnitude=magnitude, logit_mean=logit_mean), class_counts
