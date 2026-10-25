import torch
import torch.nn as nn
from torch import Tensor

from models.unrolled_block import UnrolledRetinexBlock



class RetinexNorm(nn.Module):
    """Physics-guided color normalization via model-inspired unrolling.

    Decomposes a tongue image (in normalized CIE-Lab space) into
    illumination L and reflectance R through K learned update blocks.
    R is a computational appearance component used for normalization;
    it is not guaranteed to be a physically exact or disease-invariant
    intrinsic-colour measurement.

    The normalized output recombines R with a canonical illumination
    (uniform) to produce the color-normalized result.

    Args:
        num_unroll_steps: K, number of learned update blocks.
        in_channels: Number of image channels (3 for Lab).
        base_channels: Base feature width for sub-networks.
        epsilon: Numerical stability constant.
        share_params: If True, share parameters across all K blocks.
        use_proximal_net: Use learned proximal-style refinement networks in each block.
    """

    def __init__(
        self,
        num_unroll_steps: int = 5,
        in_channels: int = 3,
        base_channels: int = 32,
        epsilon: float = 1e-4,
        share_params: bool = False,
        use_proximal_net: bool = True,
        preserve_background: bool = True,
        mask_min_l: float = 5.0,
    ) -> None:
        super().__init__()
        
        self.num_unroll_steps = num_unroll_steps
        self.in_channels = in_channels
        self.epsilon = epsilon
        self.share_params = share_params
        self.preserve_background = preserve_background
        self.mask_min_l_norm = float(mask_min_l) / 100.0

        # Build unrolled blocks
        if share_params:
            # Single block reused K times
            shared_block = UnrolledRetinexBlock(
                in_channels=in_channels,
                base_channels=base_channels,
                epsilon=epsilon,
                use_proximal_net=use_proximal_net
            )
            self.blocks = nn.ModuleList([shared_block] * num_unroll_steps)
        else:
            # Independent parameters for each step
            self.blocks = nn.ModuleList([
                UnrolledRetinexBlock(
                    in_channels=in_channels,
                    base_channels=base_channels,
                    epsilon=epsilon,
                    use_proximal_net=use_proximal_net
                )
                for _ in range(num_unroll_steps)
            ])

        # Output refinement: small network to produce final normalized image
        self.output_refine = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 3, padding=1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels, in_channels, 3, padding=1, bias=True),
        )
        self.refine_scale_logit = nn.Parameter(torch.logit(torch.tensor(0.3)))

        # Learnable canonical illumination level (target illumination)
        self.canonical_illum_logit = nn.Parameter(torch.logit(torch.tensor(0.6)))

    @property
    def canonical_illumination(self) -> Tensor:
        return torch.sigmoid(self.canonical_illum_logit)

    @property
    def refinement_scale(self) -> Tensor:
        return torch.sigmoid(self.refine_scale_logit)

    def _initialize_decomposition(self, image: Tensor) -> tuple[Tensor, Tensor]:
        """Initialize L and R estimates from input image.

        Uses the L channel (luminance) of the Lab image as initial
        illumination estimate, and computes initial reflectance.

        Args:
            image: Normalized Lab image, shape (B, 3, H, W).

        Returns:
            L_init: Initial illumination, shape (B, 1, H, W).
            R_init: Initial reflectance, shape (B, 3, H, W).
        """

        # Initialize illumination from the L channel (luminance)
        L_init = image[:, 0:1].clone()
        L_init = L_init.clamp(min=self.epsilon)

        # Initial reflectance: R = I / L
        R_L = image[:, 0:1] / (L_init + self.epsilon)
        R_a = image[:, 1:2]
        R_b = image[:, 2:3]
        R_init = torch.cat([R_L, R_a, R_b], dim=1)

        return L_init, R_init

    def forward(self, image: Tensor, return_intermediates: bool = False) -> dict[str, Tensor]:
        """Forward pass: decompose and normalize.

        Args:
            image: Normalized Lab image, shape (B, 3, H, W).
                   L ∈ [0,1], a ∈ [-1,1], b ∈ [-1,1].
            return_intermediates: If True, return all intermediate L, R.

        Returns:
            Dictionary with:
                - 'normalized': Color-normalized image (B, 3, H, W).
                - 'illumination': Final illumination map (B, 1, H, W).
                - 'reflectance': Final reflectance (B, 3, H, W).
                - 'reconstruction': L*R reconstruction (B, 3, H, W).
                - 'intermediates': List of (L_k, R_k) if requested.
        """

        B, C, H, W = image.shape
        assert C == self.in_channels, f"Expected {self.in_channels} channels, got {C}"

        # Initialize decomposition
        L_k, R_k = self._initialize_decomposition(image)

        intermediates: list[tuple[Tensor, Tensor]] = []
        if return_intermediates:
            intermediates.append((L_k.clone(), R_k.clone()))

        # Model-inspired learned update blocks.
        for block in self.blocks:
            L_k, R_k = block(image, L_k, R_k)
            if return_intermediates:
                intermediates.append((L_k.clone(), R_k.clone()))

        # Final reflectance is the illumination-invariant representation
        reflectance = R_k
        illumination = L_k

        # Reconstruct: should approximate original image
        recon_L = reflectance[:, 0:1] * illumination
        recon_a = reflectance[:, 1:2]
        recon_b = reflectance[:, 2:3]
        reconstruction = torch.cat([recon_L, recon_a, recon_b], dim=1)

        # Normalized output: apply canonical illumination to reflectance
        # This removes source-specific illumination variation
        canonical_illumination = self.canonical_illumination
        canon_L = reflectance[:, 0:1] * canonical_illumination
        norm_image = torch.cat([canon_L, reflectance[:, 1:2], reflectance[:, 2:3]], dim=1)

        # Apply output refinement for final quality.
        # Normalized Lab uses mixed ranges: L in [0, 1], a/b in [-1, 1].
        refine_delta = self.output_refine(norm_image)
        refinement_scale = self.refinement_scale
        refined = norm_image + refinement_scale * refine_delta
        normalized_L = refined[:, 0:1].clamp(0.0, 1.0)
        normalized_ab = refined[:, 1:3].clamp(-1.0, 1.0)
        normalized = torch.cat([normalized_L, normalized_ab], dim=1)

        if self.preserve_background:
            foreground = (image[:, 0:1] > self.mask_min_l_norm).to(image.dtype)
            normalized = normalized * foreground + image * (1.0 - foreground)

        output = {
            "normalized": normalized,
            "illumination": illumination,
            "reflectance": reflectance,
            "reconstruction": reconstruction,
            "canonical_illumination": canonical_illumination,
            "refinement_scale": refinement_scale,
        }

        if return_intermediates:
            output["intermediates"] = intermediates

        return output

    @torch.no_grad()
    def inference(self, image: Tensor) -> Tensor:
        """Simplified inference: returns only normalized image.

        Args:
            image: Normalized Lab image, shape (B, 3, H, W).

        Returns:
            Normalized image tensor, shape (B, 3, H, W).
        """

        self.eval()
        return self.forward(image, return_intermediates=False)["normalized"]
