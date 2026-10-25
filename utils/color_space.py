"""Differentiable sRGB/CIE-Lab conversion utilities.

Tensor format is (B, C, H, W). RGB uses [0, 1]. Raw Lab uses L in
[0, 100] and a/b near [-128, 128]. Network Lab uses L in [0, 1] and
a/b in [-1, 1].
"""

import torch
from torch import Tensor


def _srgb_to_linear(rgb: Tensor) -> Tensor:
    """Convert sRGB [0, 1] to linear RGB via gamma decoding."""

    return torch.where(
        rgb <= 0.04045,
        rgb / 12.92,
        ((rgb + 0.055) / 1.055).clamp_min(1e-8).pow(2.4),
    )


def _linear_to_srgb(linear: Tensor) -> Tensor:
    """Convert linear RGB to sRGB [0, 1] via gamma encoding."""

    srgb = torch.where(
        linear <= 0.0031308,
        linear * 12.92,
        1.055 * linear.clamp_min(1e-8).pow(1.0 / 2.4) - 0.055,
    )
    return srgb.clamp(0.0, 1.0)


def rgb_to_lab(rgb: Tensor) -> Tensor:
    """Convert an sRGB tensor in [0, 1] to CIE-Lab (D65)."""

    if rgb.ndim != 4 or rgb.shape[1] != 3:
        raise ValueError(f"Expected RGB shape (B, 3, H, W), got {tuple(rgb.shape)}")
    linear = _srgb_to_linear(rgb)
    red, green, blue = linear[:, 0:1], linear[:, 1:2], linear[:, 2:3]
    x = 0.4124564 * red + 0.3575761 * green + 0.1804375 * blue
    y = 0.2126729 * red + 0.7151522 * green + 0.0721750 * blue
    z = 0.0193339 * red + 0.1191920 * green + 0.9503041 * blue
    x, y, z = x / 0.95047, y, z / 1.08883

    delta = 6.0 / 29.0
    threshold = delta**3

    def transform(value: Tensor) -> Tensor:
        return torch.where(
            value > threshold,
            value.clamp_min(1e-8).pow(1.0 / 3.0),
            value / (3.0 * delta**2) + 4.0 / 29.0,
        )

    fx, fy, fz = transform(x), transform(y), transform(z)
    lightness = 116.0 * fy - 16.0
    a_star = 500.0 * (fx - fy)
    b_star = 200.0 * (fy - fz)
    return torch.cat([lightness, a_star, b_star], dim=1)


def lab_to_rgb(lab: Tensor) -> Tensor:
    """Convert a raw CIE-Lab tensor to sRGB in [0, 1]."""

    if lab.ndim != 4 or lab.shape[1] != 3:
        raise ValueError(f"Expected Lab shape (B, 3, H, W), got {tuple(lab.shape)}")
    lightness, a_star, b_star = lab[:, 0:1], lab[:, 1:2], lab[:, 2:3]
    fy = (lightness + 16.0) / 116.0
    fx = a_star / 500.0 + fy
    fz = fy - b_star / 200.0
    delta = 6.0 / 29.0

    def inverse_transform(value: Tensor) -> Tensor:
        return torch.where(
            value > delta,
            value.pow(3),
            3.0 * delta**2 * (value - 4.0 / 29.0),
        )

    x = 0.95047 * inverse_transform(fx)
    y = inverse_transform(fy)
    z = 1.08883 * inverse_transform(fz)
    red = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z
    green = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z
    blue = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z
    return _linear_to_srgb(torch.cat([red, green, blue], dim=1).clamp(0.0, 1.0))


def normalize_lab(lab: Tensor) -> Tensor:
    """Map raw Lab to L in [0, 1] and a/b near [-1, 1]."""

    return torch.cat(
        [lab[:, 0:1] / 100.0, lab[:, 1:2] / 128.0, lab[:, 2:3] / 128.0],
        dim=1,
    )


def denormalize_lab(lab_norm: Tensor) -> Tensor:
    """Map network Lab back to physical Lab units."""

    return torch.cat(
        [
            lab_norm[:, 0:1] * 100.0,
            lab_norm[:, 1:2] * 128.0,
            lab_norm[:, 2:3] * 128.0,
        ],
        dim=1,
    )


def compute_lab_statistics(images: Tensor) -> dict[str, Tensor]:
    """Compute per-channel mean/std over a batch of normalized Lab images."""

    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(f"Expected Lab shape (B, 3, H, W), got {tuple(images.shape)}")
    flat = images.permute(1, 0, 2, 3).reshape(3, -1)
    return {
        "mean": flat.mean(dim=1),
        "std": flat.std(dim=1, unbiased=False),
    }
