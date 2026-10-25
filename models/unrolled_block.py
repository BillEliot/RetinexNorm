import torch
import torch.nn as nn
from torch import Tensor

from models.illumination_net import IlluminationNet, ProximalNet



class UnrolledRetinexBlock(nn.Module):
    """One unrolled iteration of Retinex decomposition.

    Implements one model-inspired learned update block:
        L_{k+1} = IllumNet(L_k, I)
        R_data = I / (L_{k+1} + ε)
        R_{k+1/2} = R_k + alpha_k * (R_data - R_k)
        R_{k+1} = ProxStyleNet_R(R_{k+1/2})   [optional]
        L_{k+1} = ProxStyleNet_L(L_{k+1})     [optional]

    Args:
        in_channels: Image channels (3 for Lab).
        base_channels: Feature channels for sub-networks.
        epsilon: Small constant for numerical stability in division.
        use_proximal_net: Whether to use learned proximal-style refinement networks.
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 32,
        epsilon: float = 1e-4,
        use_proximal_net: bool = True
    ) -> None:
        super().__init__()

        self.epsilon = epsilon
        self.use_proximal_net = use_proximal_net

        # Illumination estimation network
        self.illum_net = IlluminationNet(
            in_channels=in_channels,
            base_channels=base_channels,
            num_res_blocks=2
        )

        # Keep the learned update step in (0, 1). An unconstrained step can
        # become negative or overshoot and breaks the unrolling interpretation.
        initial_step = torch.tensor(0.1)
        self.step_size_logit = nn.Parameter(torch.logit(initial_step))

        # Learned proximal-style refinement networks.
        if use_proximal_net:
            self.prox_reflectance = ProximalNet(in_channels=in_channels, base_channels=base_channels)
            self.prox_illumination = ProximalNet(in_channels=1, base_channels=base_channels // 2)

    def forward(
        self,
        image: Tensor,
        L_prev: Tensor,
        R_prev: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Perform one model-inspired learned update block.

        Args:
            image: Original normalized Lab image, shape (B, 3, H, W).
                   L channel is image[:, 0:1].
            L_prev: Previous illumination estimate, shape (B, 1, H, W).
            R_prev: Previous reflectance estimate, shape (B, 3, H, W).

        Returns:
            L_new: Updated illumination, shape (B, 1, H, W).
            R_new: Updated reflectance, shape (B, 3, H, W).
        """

        # Step 1: Estimate illumination update
        L_est = self.illum_net(L_prev, image)

        # Gradient-inspired update with learnable step size
        step_size = torch.sigmoid(self.step_size_logit)
        L_new = L_prev + step_size * (L_est - L_prev)
        L_new = L_new.clamp(self.epsilon, 1.0)

        # Step 2: Apply proximal-style refinement on illumination
        if self.use_proximal_net:
            L_new = self.prox_illumination(L_new)
            L_new = L_new.clamp(self.epsilon, 1.0)

        # Step 3: Extract reflectance via Retinex model
        # For Lab: L_channel / illumination gives normalized luminance
        # For a, b channels: keep them scaled by same illumination
        L_channel = image[:, 0:1]  # Original L channel
        a_channel = image[:, 1:2]  # a channel
        b_channel = image[:, 2:3]  # b channel

        # R = I / (L_illum + ε)
        R_L = L_channel / (L_new + self.epsilon)
        R_a = a_channel  # Chrominance channels are illumination-independent in theory
        R_b = b_channel  # but we let the proximal net refine them

        R_data = torch.cat([R_L, R_a, R_b], dim=1)

        # Relaxed proximal-gradient update. Propagating R_prev is essential:
        # otherwise every reflectance proximal operator except the final one is
        # disconnected from the model output and never receives a gradient.
        R_new = R_prev + step_size * (R_data - R_prev)

        # Step 4: Apply proximal-style refinement on reflectance
        if self.use_proximal_net:
            R_new = self.prox_reflectance(R_new)

        return L_new, R_new
