"""Illumination estimation sub-network.

Lightweight convolutional network with residual connections that estimates
the illumination map L from the current estimate and original image.
Operates on the L channel (single-channel) with guidance from full image.
"""

import torch
import torch.nn as nn
from torch import Tensor



class ResBlock(nn.Module):
    """Residual block with two 3x3 convolutions and instance normalization."""

    def __init__(self, channels: int) -> None:
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.InstanceNorm2d(channels, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.InstanceNorm2d(channels, affine=True),
        )
        self.activation = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.activation(x + self.block(x))



class IlluminationNet(nn.Module):
    """Lightweight illumination estimation network.

    Takes current illumination estimate L_k and original image I as input,
    produces refined illumination estimate L_{k+1}.

    Architecture:
        - Input: concat(L_k, I) → (1 + in_channels) channels
        - 3x3 conv → base_channels
        - 2 ResBlocks
        - 3x3 conv → 1 channel (illumination map)
        - Sigmoid activation (L must be positive and bounded)

    Args:
        in_channels: Number of channels in the original image (3 for Lab).
        base_channels: Number of feature channels in hidden layers.
        num_res_blocks: Number of residual blocks.
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 32,
        num_res_blocks: int = 2
    ) -> None:
        super().__init__()

        # Input: current L estimate (1ch) + full image (3ch) = 4ch
        input_channels = 1 + in_channels

        self.head = nn.Sequential(
            nn.Conv2d(input_channels, base_channels, 3, padding=1, bias=False),
            nn.InstanceNorm2d(base_channels, affine=True),
            nn.LeakyReLU(0.2, inplace=True)
        )

        self.res_blocks = nn.Sequential(*[ResBlock(base_channels) for _ in range(num_res_blocks)])

        self.tail = nn.Sequential(
            nn.Conv2d(base_channels, base_channels // 2, 3, padding=1, bias=False),
            nn.InstanceNorm2d(base_channels // 2, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels // 2, 1, 3, padding=1, bias=True),
            nn.Sigmoid()  # Illumination must be in (0, 1) for normalized L
        )

    def forward(self, L_current: Tensor, image: Tensor) -> Tensor:
        """Estimate refined illumination.

        Args:
            L_current: Current illumination estimate, shape (B, 1, H, W).
            image: Original normalized Lab image, shape (B, 3, H, W).

        Returns:
            L_refined: Updated illumination map, shape (B, 1, H, W).
        """

        x = torch.cat([L_current, image], dim=1)  # (B, 4, H, W)
        x = self.head(x)
        x = self.res_blocks(x)
        x = self.tail(x)
        return x



class ProximalNet(nn.Module):
    """Learnable proximal operator network.

    Implements a learned proximal-style residual refinement network for
    the reflectance or illumination state. It provides a trainable
    regularization bias within the finite model-inspired update sequence;
    it is not asserted to be an exact proximal mapping or an ADMM step.

    Args:
        in_channels: Number of input channels.
        base_channels: Hidden feature channels.
    """

    def __init__(self, in_channels: int = 3, base_channels: int = 32) -> None:
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 3, padding=1, bias=False),
            nn.InstanceNorm2d(base_channels, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            ResBlock(base_channels),
            nn.Conv2d(base_channels, in_channels, 3, padding=1, bias=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Apply proximal-style residual refinement.

        Args:
            x: Input tensor, shape (B, C, H, W).

        Returns:
            Refined tensor with same shape.
        """
        
        return x + self.net(x)
