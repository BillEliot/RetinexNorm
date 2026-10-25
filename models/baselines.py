"""Leakage-safe classical Lab normalization baselines."""

import torch
from torch import Tensor, nn


def _clamp_normalized_lab(image: Tensor) -> Tensor:
    return torch.cat(
        [image[:, 0:1].clamp(0.0, 1.0), image[:, 1:3].clamp(-1.0, 1.0)],
        dim=1,
    )


class IdentityBaseline(nn.Module):
    def forward(self, image: Tensor) -> dict[str, Tensor]:
        return {"normalized": image}


class GlobalLabAffineBaseline(nn.Module):
    """Map source-train Lab moments to target-train moments."""

    def __init__(
        self,
        source_mean: Tensor,
        source_std: Tensor,
        target_mean: Tensor,
        target_std: Tensor,
        mask_min_l: float = 5.0,
    ) -> None:
        super().__init__()
        self.register_buffer("source_mean", source_mean.view(1, 3, 1, 1))
        self.register_buffer("source_std", source_std.clamp_min(1e-6).view(1, 3, 1, 1))
        self.register_buffer("target_mean", target_mean.view(1, 3, 1, 1))
        self.register_buffer("target_std", target_std.clamp_min(1e-6).view(1, 3, 1, 1))
        self.mask_min_l_norm = float(mask_min_l) / 100.0

    def forward(self, image: Tensor) -> dict[str, Tensor]:
        mapped = (image - self.source_mean) / self.source_std * self.target_std + self.target_mean
        mapped = _clamp_normalized_lab(mapped)
        mask = (image[:, 0:1] > self.mask_min_l_norm).to(image.dtype)
        return {"normalized": mapped * mask + image * (1.0 - mask)}


class LabQuantileBaseline(nn.Module):
    """Apply a monotonic source-train to target-train quantile mapping."""

    def __init__(
        self,
        source_quantiles: Tensor,
        target_quantiles: Tensor,
        mask_min_l: float = 5.0,
    ) -> None:
        super().__init__()
        if source_quantiles.shape != target_quantiles.shape or source_quantiles.shape[0] != 3:
            raise ValueError("Quantiles must both have shape (3, Q)")
        self.register_buffer("source_quantiles", source_quantiles)
        self.register_buffer("target_quantiles", target_quantiles)
        self.mask_min_l_norm = float(mask_min_l) / 100.0

    def forward(self, image: Tensor) -> dict[str, Tensor]:
        mapped_channels = []
        for channel in range(3):
            values = image[:, channel].contiguous()
            source = self.source_quantiles[channel]
            target = self.target_quantiles[channel]
            indices = torch.searchsorted(source, values).clamp(1, source.numel() - 1)
            source_low = source[indices - 1]
            source_high = source[indices]
            target_low = target[indices - 1]
            target_high = target[indices]
            fraction = ((values - source_low) / (source_high - source_low).clamp_min(1e-6)).clamp(0.0, 1.0)
            mapped_channels.append((target_low + fraction * (target_high - target_low)).unsqueeze(1))
        mapped = _clamp_normalized_lab(torch.cat(mapped_channels, dim=1))
        mask = (image[:, 0:1] > self.mask_min_l_norm).to(image.dtype)
        return {"normalized": mapped * mask + image * (1.0 - mask)}
