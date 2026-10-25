"""PatchGAN discriminator for adversarial training.

Distinguishes normalized phone images from real standard device images.
Uses a 70x70 receptive field PatchGAN architecture with spectral
normalization for training stability.
"""

import torch.nn as nn
from torch import Tensor
from torch.nn.utils import spectral_norm


class PatchGANDiscriminator(nn.Module):
    """70x70 PatchGAN discriminator.

    Classifies overlapping 70x70 patches as real/fake rather than
    the full image, encouraging high-frequency correctness.

    Architecture (n_layers=3):
        C64 → C128 → C256 → C512 → 1ch output
    Each layer: Conv4x4(stride=2) → InstanceNorm → LeakyReLU(0.2)
    Last layer has stride=1.

    Args:
        in_channels: Number of input image channels.
        base_channels: Base feature channels (doubles each layer).
        n_layers: Number of downsampling layers (3 → 70x70 receptive field).
        use_spectral_norm: Apply spectral normalization for stability.
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 64,
        n_layers: int = 3,
        use_spectral_norm: bool = True,
    ) -> None:
        super().__init__()

        def maybe_sn(layer: nn.Module) -> nn.Module:
            """Apply spectral norm if enabled."""

            if use_spectral_norm:
                return spectral_norm(layer)
            return layer
    
        # First layer: no normalization
        layers: list[nn.Module] = [
            maybe_sn(nn.Conv2d(in_channels, base_channels, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
        ]

        # Intermediate layers with increasing channels
        ch_prev = base_channels
        for i in range(1, n_layers):
            ch_curr = min(base_channels * (2 ** i), 512)
            layers.extend([
                maybe_sn(nn.Conv2d(ch_prev, ch_curr, 4, stride=2, padding=1, bias=False)),
                nn.InstanceNorm2d(ch_curr, affine=True),
                nn.LeakyReLU(0.2, inplace=True),
            ])
            ch_prev = ch_curr

        # Penultimate layer: stride=1
        ch_curr = min(base_channels * (2 ** n_layers), 512)
        layers.extend([
            maybe_sn(nn.Conv2d(ch_prev, ch_curr, 4, stride=1, padding=1, bias=False)),
            nn.InstanceNorm2d(ch_curr, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
        ])

        # Output layer: 1 channel prediction map
        layers.append(maybe_sn(nn.Conv2d(ch_curr, 1, 4, stride=1, padding=1)))

        self.model = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        """Compute patch-level real/fake predictions.

        Args:
            x: Input image tensor, shape (B, C, H, W).

        Returns:
            Patch predictions, shape (B, 1, H', W') where H', W' depend
            on input size and n_layers.
        """

        return self.model(x)
