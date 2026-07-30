from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from archstyle.deep_learning import IMAGENET_MEAN, IMAGENET_STD


@dataclass(frozen=True)
class FourierMagnitudePrior:
    magnitude: torch.Tensor
    logit_mean: torch.Tensor

    def __post_init__(self) -> None:
        if self.magnitude.ndim != 3 or self.magnitude.shape[0] != 3:
            raise ValueError(
                "Fourier magnitude prior must have shape (3, H, W//2+1), "
                f"got {tuple(self.magnitude.shape)}."
            )
        height, half_width = self.magnitude.shape[-2:]
        if half_width != height // 2 + 1:
            raise ValueError("Fourier magnitude prior must describe a square real FFT.")
        if self.logit_mean.shape != (3,):
            raise ValueError(
                f"Fourier logit mean must have shape (3,), got {tuple(self.logit_mean.shape)}."
            )
        if not torch.isfinite(self.magnitude).all() or (self.magnitude < 0).any():
            raise ValueError("Fourier magnitude prior must be finite and non-negative.")
        if not torch.isfinite(self.logit_mean).all():
            raise ValueError("Fourier logit mean must be finite.")

    @property
    def resolution(self) -> int:
        return int(self.magnitude.shape[-2])


def imagenet_normalize(images: torch.Tensor) -> torch.Tensor:
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(f"Expected NCHW RGB images, got {tuple(images.shape)}.")
    mean = images.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = images.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (images - mean) / std


def imagenet_denormalize(images: torch.Tensor) -> torch.Tensor:
    if images.ndim not in {3, 4}:
        raise ValueError(f"Expected CHW or NCHW images, got {tuple(images.shape)}.")
    if images.shape[-3] != 3:
        raise ValueError(f"Expected RGB images, got {tuple(images.shape)}.")
    shape = (3, 1, 1) if images.ndim == 3 else (1, 3, 1, 1)
    mean = images.new_tensor(IMAGENET_MEAN).view(shape)
    std = images.new_tensor(IMAGENET_STD).view(shape)
    return images * std + mean


def translation_jitter(
    images: torch.Tensor,
    pixels: int,
    rng: random.Random,
) -> torch.Tensor:
    if pixels < 0:
        raise ValueError("Translation jitter cannot be negative.")
    if pixels == 0:
        return images
    height, width = images.shape[-2:]
    if pixels >= min(height, width):
        raise ValueError("Translation jitter must be smaller than both image dimensions.")
    padded = F.pad(images, (pixels, pixels, pixels, pixels), mode="reflect")
    top = rng.randrange(2 * pixels + 1)
    left = rng.randrange(2 * pixels + 1)
    return padded[:, :, top : top + height, left : left + width]


def create_fourier_parameters(
    seeds: Sequence[int],
    *,
    resolution: int,
    initialization_std: float,
    device: torch.device,
) -> torch.Tensor:
    if not seeds:
        raise ValueError("Fourier parameterization requires at least one seed.")
    if resolution < 2:
        raise ValueError("Fourier resolution must be at least 2.")
    if initialization_std <= 0:
        raise ValueError("Fourier initialization standard deviation must be positive.")
    spectra = []
    for seed in seeds:
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        spectra.append(
            torch.randn(
                1,
                3,
                resolution,
                resolution // 2 + 1,
                2,
                generator=generator,
            ).mul(initialization_std)
        )
    return torch.cat(spectra).to(device).requires_grad_(True)


def create_phase_parameters(
    seeds: Sequence[int],
    *,
    resolution: int,
    device: torch.device,
) -> torch.Tensor:
    if not seeds:
        raise ValueError("Phase-only parameterization requires at least one seed.")
    if resolution < 2:
        raise ValueError("Phase-only resolution must be at least 2.")
    phases = []
    for seed in seeds:
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        phases.append(
            torch.rand(
                1,
                3,
                resolution,
                resolution // 2 + 1,
                generator=generator,
            )
            .mul(2 * math.pi)
            .sub(math.pi)
        )
    return torch.cat(phases).to(device).requires_grad_(True)


def phase_to_rgb(
    phases: torch.Tensor,
    prior: FourierMagnitudePrior,
) -> torch.Tensor:
    resolution = prior.resolution
    expected_shape = (3, resolution, resolution // 2 + 1)
    if phases.ndim != 4 or tuple(phases.shape[1:]) != expected_shape:
        raise ValueError(
            f"Fourier phases must have shape (N, {expected_shape}), got {tuple(phases.shape)}."
        )
    magnitude = prior.magnitude.to(device=phases.device, dtype=phases.dtype)
    logit_mean = prior.logit_mean.to(device=phases.device, dtype=phases.dtype)
    spectrum = torch.polar(magnitude.unsqueeze(0).expand_as(phases), phases)
    spatial_logits = torch.fft.irfft2(
        spectrum,
        s=(resolution, resolution),
        norm="backward",
    )
    return torch.sigmoid(spatial_logits + logit_mean.view(1, 3, 1, 1))


def fourier_to_rgb(
    parameters: torch.Tensor,
    *,
    resolution: int,
    decay_power: float,
) -> torch.Tensor:
    expected_shape = (3, resolution, resolution // 2 + 1, 2)
    if parameters.ndim != 5 or tuple(parameters.shape[1:]) != expected_shape:
        raise ValueError(
            "Fourier parameters must have shape "
            f"(N, {expected_shape}), got {tuple(parameters.shape)}."
        )
    if decay_power <= 0:
        raise ValueError("Fourier frequency-decay power must be positive.")

    vertical = torch.fft.fftfreq(resolution, device=parameters.device)
    horizontal = torch.fft.rfftfreq(resolution, device=parameters.device)
    frequencies = torch.sqrt(vertical[:, None].square() + horizontal[None, :].square())
    minimum_frequency = 1.0 / resolution
    spectrum_scale = frequencies.clamp_min(minimum_frequency).pow(-decay_power)
    spectrum_scale = spectrum_scale.mul(math.sqrt(resolution * resolution)).view(
        1, 1, resolution, resolution // 2 + 1
    )
    spectrum = torch.view_as_complex(parameters.contiguous()) * spectrum_scale
    spatial = torch.fft.irfft2(spectrum, s=(resolution, resolution), norm="backward")
    return torch.sigmoid(spatial / 4.0)


def transformation_robustness(
    images: torch.Tensor,
    *,
    jitter_pixels: int,
    scale_factors: Sequence[float],
    rng: random.Random,
) -> torch.Tensor:
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(f"Expected NCHW RGB images, got {tuple(images.shape)}.")
    scales = tuple(float(value) for value in scale_factors)
    if not scales or any(value <= 0 for value in scales):
        raise ValueError("Transformation scale factors must be positive and non-empty.")
    scale = rng.choice(scales)
    if scale != 1.0:
        height, width = images.shape[-2:]
        scaled_height = max(2, round(height * scale))
        scaled_width = max(2, round(width * scale))
        images = F.interpolate(
            images,
            size=(scaled_height, scaled_width),
            mode="bilinear",
            align_corners=False,
        )
        if scaled_height >= height and scaled_width >= width:
            top = (scaled_height - height) // 2
            left = (scaled_width - width) // 2
            images = images[:, :, top : top + height, left : left + width]
        else:
            vertical_padding = height - scaled_height
            horizontal_padding = width - scaled_width
            images = F.pad(
                images,
                (
                    horizontal_padding // 2,
                    horizontal_padding - horizontal_padding // 2,
                    vertical_padding // 2,
                    vertical_padding - vertical_padding // 2,
                ),
                mode="reflect",
            )
    return translation_jitter(images, jitter_pixels, rng)


def image_regularization(images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if images.ndim != 4 or min(images.shape[-2:]) < 2:
        raise ValueError(
            f"Regularization requires NCHW images of at least 2x2, got {images.shape}."
        )
    vertical = (images[:, :, 1:, :] - images[:, :, :-1, :]).abs().mean(dim=(1, 2, 3))
    horizontal = (images[:, :, :, 1:] - images[:, :, :, :-1]).abs().mean(dim=(1, 2, 3))
    total_variation = vertical + horizontal
    l2_distance = (images - 0.5).square().mean(dim=(1, 2, 3))
    return total_variation, l2_distance


def stable_seed(base_seed: int, *parts: object) -> int:
    digest = hashlib.sha256(":".join(map(str, parts)).encode()).digest()
    return int(base_seed) + int.from_bytes(digest[:4], "big")
