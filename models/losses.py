import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
import torchvision.models as models

from typing import Optional


def masked_l1_loss(input_tensor: Tensor, target_tensor: Tensor, mask: Optional[Tensor]) -> Tensor:
    """L1 loss averaged over valid ROI pixels and channels."""

    if mask is None:
        return F.l1_loss(input_tensor, target_tensor)
    weights = mask.to(device=input_tensor.device, dtype=input_tensor.dtype)
    if weights.ndim == 3:
        weights = weights.unsqueeze(1)
    if weights.shape[1] == 1 and input_tensor.shape[1] != 1:
        weights = weights.expand(-1, input_tensor.shape[1], -1, -1)
    denominator = weights.sum().clamp_min(1.0)
    return (torch.abs(input_tensor - target_tensor) * weights).sum() / denominator


def image_balanced_masked_l1_loss(
    input_tensor: Tensor,
    target_tensor: Tensor,
    mask: Optional[Tensor],
) -> Tensor:
    """Masked L1 with equal contribution from every image in the batch."""

    if mask is None:
        return torch.abs(input_tensor - target_tensor).mean(dim=(1, 2, 3)).mean()
    weights = mask.to(device=input_tensor.device, dtype=input_tensor.dtype)
    if weights.ndim == 3:
        weights = weights.unsqueeze(1)
    if weights.shape[1] == 1 and input_tensor.shape[1] != 1:
        weights = weights.expand(-1, input_tensor.shape[1], -1, -1)
    numerator = (torch.abs(input_tensor - target_tensor) * weights).sum(dim=(1, 2, 3))
    denominator = weights.sum(dim=(1, 2, 3)).clamp_min(1.0)
    return (numerator / denominator).mean()


def masked_delta_e76(
    input_lab_norm: Tensor,
    target_lab_norm: Tensor,
    mask: Optional[Tensor],
) -> Tensor:
    """Mean CIE76 color difference in physical Lab units over the ROI."""

    scales = input_lab_norm.new_tensor([100.0, 128.0, 128.0]).view(1, 3, 1, 1)
    difference = (input_lab_norm - target_lab_norm) * scales
    delta_e = torch.linalg.vector_norm(difference, dim=1, keepdim=True)
    if mask is None:
        return delta_e.mean(dim=(1, 2, 3)).mean()
    weights = mask.to(device=input_lab_norm.device, dtype=input_lab_norm.dtype)
    if weights.ndim == 3:
        weights = weights.unsqueeze(1)
    numerator = (delta_e * weights).sum(dim=(1, 2, 3))
    denominator = weights.sum(dim=(1, 2, 3)).clamp_min(1.0)
    return (numerator / denominator).mean()


def masked_channel_statistics(image: Tensor, mask: Optional[Tensor]) -> tuple[Tensor, Tensor]:
    """Compute channel moments with equal weighting across images."""

    if mask is None:
        flat = image.flatten(start_dim=2)
        image_mean = flat.mean(dim=2)
        image_second_moment = flat.square().mean(dim=2)
        mean = image_mean.mean(dim=0)
        variance = image_second_moment.mean(dim=0) - mean.square()
        return mean, variance.clamp_min(1e-12).sqrt()

    weights = mask.to(device=image.device, dtype=image.dtype)
    if weights.ndim == 3:
        weights = weights.unsqueeze(1)
    denominator = weights.sum(dim=(2, 3)).clamp_min(1.0)
    image_mean = (image * weights).sum(dim=(2, 3)) / denominator
    image_second_moment = (image.square() * weights).sum(dim=(2, 3)) / denominator
    mean = image_mean.mean(dim=0)
    variance = image_second_moment.mean(dim=0) - mean.square()
    return mean, variance.clamp_min(1e-12).sqrt()

class ReconstructionLoss(nn.Module):
    """Retinex reconstruction loss: ||I - L ⊙ R||₁.

    Ensures the decomposition is self-consistent: the product of
    illumination and reflectance should reconstruct the original.
    """

    def forward(
        self,
        image: Tensor,
        reconstruction: Tensor,
        mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Compute reconstruction loss.

        Args:
            image: Original normalized Lab image, (B, 3, H, W).
            reconstruction: L * R product, (B, 3, H, W).

        Returns:
            Scalar loss value.
        """

        return masked_l1_loss(reconstruction, image, mask)



class SmoothnessLoss(nn.Module):
    """Total variation loss on illumination map.

    Enforces spatial smoothness on the estimated illumination,
    based on the Retinex assumption that illumination varies slowly.
    Uses anisotropic TV: ||∇_x L||₁ + ||∇_y L||₁.
    """

    def __init__(self, weight_x: float = 1.0, weight_y: float = 1.0) -> None:
        super().__init__()

        self.weight_x = weight_x
        self.weight_y = weight_y

    def forward(self, illumination: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        """Compute TV smoothness loss on illumination.

        Args:
            illumination: Illumination map, (B, 1, H, W).

        Returns:
            Scalar TV loss.
        """

        # Horizontal gradient
        grad_x = torch.abs(illumination[:, :, :, 1:] - illumination[:, :, :, :-1])
        # Vertical gradient
        grad_y = torch.abs(illumination[:, :, 1:, :] - illumination[:, :, :-1, :])

        if mask is None:
            loss = self.weight_x * grad_x.mean() + self.weight_y * grad_y.mean()
            return loss

        weights = mask.to(device=illumination.device, dtype=illumination.dtype)
        if weights.ndim == 3:
            weights = weights.unsqueeze(1)
        weight_x = weights[:, :, :, 1:] * weights[:, :, :, :-1]
        weight_y = weights[:, :, 1:, :] * weights[:, :, :-1, :]
        loss_x = (grad_x * weight_x).sum() / weight_x.sum().clamp_min(1.0)
        loss_y = (grad_y * weight_y).sum() / weight_y.sum().clamp_min(1.0)
        loss = self.weight_x * loss_x + self.weight_y * loss_y
        return loss



class ColorAlignmentLoss(nn.Module):
    """Statistical color alignment loss in Lab space.

    Matches first and second order statistics (mean, std) of the
    normalized output to the target domain distribution.
    This enables unpaired training by aligning color distributions
    without requiring pixel-level correspondence.

    Loss = Σ_c (|μ_out^c - μ_tgt^c| + |σ_out^c - σ_tgt^c|)
    """

    def __init__(
        self,
        channel_weights: Optional[list[float]] = None,
        mean_weight: float = 1.0,
        std_weight: float = 1.0,
    ) -> None:
        super().__init__()
        weights = channel_weights or [1.0, 1.0, 1.0]
        if len(weights) != 3 or any(weight < 0 for weight in weights):
            raise ValueError("channel_weights must contain three non-negative values")
        self.register_buffer("channel_weights", torch.tensor(weights, dtype=torch.float32))
        self.mean_weight = float(mean_weight)
        self.std_weight = float(std_weight)

    def forward(
        self,
        output: Tensor,
        target_mean: Tensor,
        target_std: Tensor,
        mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Compute color alignment loss.

        Args:
            output: Normalized output image, (B, 3, H, W).
            target_mean: Target domain channel means, (3,) or (B, 3).
            target_std: Target domain channel stds, (3,) or (B, 3).

        Returns:
            Scalar alignment loss.
        """

        out_mean, out_std = masked_channel_statistics(output, mask)
        weights = self.channel_weights.to(device=output.device, dtype=output.dtype)
        weight_sum = weights.sum().clamp_min(1e-12)
        mean_loss = (torch.abs(out_mean - target_mean) * weights).sum() / weight_sum
        std_loss = (torch.abs(out_std - target_std) * weights).sum() / weight_sum
        return self.mean_weight * mean_loss + self.std_weight * std_loss


class ColorDiversityPreservationLoss(nn.Module):
    """Preserve inter-image color-statistics diversity during normalization.

    The model should move the mobile domain toward the standard acquisition
    domain without making all patient tongues share the same Lab statistics.
    This loss preserves the pairwise distance structure of image-level Lab
    statistics between the input batch and normalized output batch.
    """

    def __init__(self, scale_weight: float = 0.5, min_scale_ratio: float = 0.25) -> None:
        super().__init__()
        self.scale_weight = float(scale_weight)
        if not 0.0 < min_scale_ratio <= 1.0:
            raise ValueError("min_scale_ratio must be in (0, 1]")
        self.min_scale_ratio = float(min_scale_ratio)

    def _image_stats(self, image: Tensor, mask: Optional[Tensor]) -> Tensor:
        if mask is None:
            flat = image.flatten(start_dim=2)
            return torch.cat([flat.mean(dim=2), flat.std(dim=2, unbiased=False)], dim=1)

        weights = mask.to(device=image.device, dtype=image.dtype)
        if weights.ndim == 3:
            weights = weights.unsqueeze(1)
        denominator = weights.sum(dim=(2, 3)).clamp_min(1.0)
        mean = (image * weights).sum(dim=(2, 3)) / denominator
        centered = image - mean.unsqueeze(-1).unsqueeze(-1)
        variance = (centered.square() * weights).sum(dim=(2, 3)) / denominator
        return torch.cat([mean, variance.clamp_min(1e-12).sqrt()], dim=1)

    def forward(
        self,
        input_image: Tensor,
        output_image: Tensor,
        mask: Optional[Tensor] = None,
    ) -> Tensor:
        if input_image.shape[0] < 2:
            return torch.zeros((), device=input_image.device, dtype=input_image.dtype)

        input_stats = self._image_stats(input_image, mask).detach()
        output_stats = self._image_stats(output_image, mask)

        input_dist = torch.cdist(input_stats, input_stats, p=2)
        output_dist = torch.cdist(output_stats, output_stats, p=2)

        pair_mask = torch.triu(
            torch.ones_like(input_dist, dtype=torch.bool), diagonal=1
        )
        input_pairs = input_dist[pair_mask]
        output_pairs = output_dist[pair_mask]
        input_scale = input_pairs.mean().clamp_min(1e-6)
        output_scale = output_pairs.mean().clamp_min(1e-6)

        # Preserve relative patient geometry while allowing the standardization
        # transform to contract device-driven dispersion. A one-sided barrier
        # prevents collapse without forcing source and target scales to match.
        geometry_loss = F.l1_loss(output_pairs / output_scale, input_pairs / input_scale)
        scale_ratio = output_scale / input_scale
        collapse_loss = torch.relu(
            torch.log(torch.as_tensor(self.min_scale_ratio, device=scale_ratio.device, dtype=scale_ratio.dtype))
            - torch.log(scale_ratio)
        )
        return geometry_loss + self.scale_weight * collapse_loss


class BackgroundPreservationLoss(nn.Module):
    """Keep zero-padded/segmentation background unchanged."""

    def forward(self, input_image: Tensor, output_image: Tensor, mask: Optional[Tensor]) -> Tensor:
        if mask is None:
            return torch.zeros((), device=input_image.device, dtype=input_image.dtype)
        return masked_l1_loss(output_image, input_image, 1.0 - mask)


class ChromaticGradientPreservationLoss(nn.Module):
    """Preserve local a/b transitions while allowing global color correction."""

    def forward(
        self,
        input_image: Tensor,
        output_image: Tensor,
        mask: Optional[Tensor],
    ) -> Tensor:
        input_chroma = input_image[:, 1:3]
        output_chroma = output_image[:, 1:3]
        input_dx = input_chroma[:, :, :, 1:] - input_chroma[:, :, :, :-1]
        output_dx = output_chroma[:, :, :, 1:] - output_chroma[:, :, :, :-1]
        input_dy = input_chroma[:, :, 1:, :] - input_chroma[:, :, :-1, :]
        output_dy = output_chroma[:, :, 1:, :] - output_chroma[:, :, :-1, :]
        if mask is None:
            return F.l1_loss(output_dx, input_dx) + F.l1_loss(output_dy, input_dy)

        weights = mask.to(device=input_image.device, dtype=input_image.dtype)
        if weights.ndim == 3:
            weights = weights.unsqueeze(1)
        weights_x = weights[:, :, :, 1:] * weights[:, :, :, :-1]
        weights_y = weights[:, :, 1:, :] * weights[:, :, :-1, :]
        loss_x = masked_l1_loss(output_dx, input_dx, weights_x)
        loss_y = masked_l1_loss(output_dy, input_dy, weights_y)
        return loss_x + loss_y



class PerceptualLoss(nn.Module):
    """VGG-based perceptual loss for content preservation.

    Computes L1 distance in VGG feature space to ensure semantic
    content is preserved during normalization.

    Uses features from relu1_2, relu2_2, relu3_3, relu4_3.
    """

    def __init__(
        self,
        layer_weights: Optional[list[float]] = None,
        structure_only: bool = True,
    ) -> None:
        super().__init__()
        self.structure_only = structure_only

        # Load pretrained VGG16 features
        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        features = vgg.features

        # Define feature extraction layers
        # relu1_2: 0-3, relu2_2: 4-8, relu3_3: 9-15, relu4_3: 16-22
        self.slice1 = nn.Sequential(*list(features[:4]))
        self.slice2 = nn.Sequential(*list(features[4:9]))
        self.slice3 = nn.Sequential(*list(features[9:16]))
        self.slice4 = nn.Sequential(*list(features[16:23]))

        # Freeze VGG parameters
        for param in self.parameters():
            param.requires_grad = False

        # Layer weights
        self.layer_weights = layer_weights or [1.0, 1.0, 1.0, 1.0]

        # ImageNet normalization (VGG expects this)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _normalize_vgg(self, x: Tensor) -> Tensor:
        """Normalize input for VGG (expects RGB in [0,1] with ImageNet stats)."""
        return (x - self.mean) / self.std

    def _structure_view(self, x: Tensor) -> Tensor:
        if not self.structure_only:
            return x
        weights = x.new_tensor([0.2126, 0.7152, 0.0722]).view(1, 3, 1, 1)
        gray = (x * weights).sum(dim=1, keepdim=True)
        mean = gray.mean(dim=(2, 3), keepdim=True)
        std = gray.std(dim=(2, 3), keepdim=True, unbiased=False).clamp_min(1e-6)
        # Per-image contrast normalization removes the intended global color/
        # illumination shift while retaining texture and anatomical edges.
        gray = ((gray - mean) / std).clamp(-3.0, 3.0) / 6.0 + 0.5
        return gray.expand(-1, 3, -1, -1)

    def _extract_features(self, x: Tensor) -> list[Tensor]:
        """Extract multi-scale VGG features."""

        x = self._normalize_vgg(self._structure_view(x))
        f1 = self.slice1(x)
        f2 = self.slice2(f1)
        f3 = self.slice3(f2)
        f4 = self.slice4(f3)
        
        return [f1, f2, f3, f4]

    def forward(self, output: Tensor, target: Tensor) -> Tensor:
        """Compute perceptual loss.

        Note: Inputs should be RGB images in [0, 1] for VGG.
        Convert from Lab to RGB before calling this loss.

        Args:
            output: Generated/normalized image in RGB [0, 1], (B, 3, H, W).
            target: Reference image in RGB [0, 1], (B, 3, H, W).

        Returns:
            Scalar perceptual loss.
        """

        out_feats = self._extract_features(output)
        tgt_feats = self._extract_features(target)

        loss = torch.tensor(0.0, device=output.device)
        for w, of, tf in zip(self.layer_weights, out_feats, tgt_feats):
            loss = loss + w * F.l1_loss(of, tf)

        return loss


class AdversarialLoss(nn.Module):
    """LSGAN adversarial loss.

    Least-squares GAN is more stable than vanilla GAN and provides
    smoother gradients for the generator.

    Generator: min E[(D(G(x)) - 1)²]
    Discriminator: min E[(D(real) - 1)²] + E[D(fake)²]
    """

    def __init__(self, target_real: float = 1.0, target_fake: float = 0.0) -> None:
        super().__init__()

        self.target_real = target_real
        self.target_fake = target_fake

    @staticmethod
    def _weighted_mse(prediction: Tensor, target: Tensor, mask: Optional[Tensor]) -> Tensor:
        error = (prediction - target).square()
        if mask is None:
            return error.mean()
        weights = mask.to(device=prediction.device, dtype=prediction.dtype)
        if weights.ndim == 3:
            weights = weights.unsqueeze(1)
        erosion_kernel = min(31, weights.shape[-2] // 2 * 2 - 1, weights.shape[-1] // 2 * 2 - 1)
        if erosion_kernel >= 3:
            eroded = 1.0 - F.max_pool2d(
                1.0 - weights,
                kernel_size=erosion_kernel,
                stride=1,
                padding=erosion_kernel // 2,
            )
            if eroded.sum() >= 1:
                weights = eroded
        soft_weights = F.interpolate(weights, size=prediction.shape[-2:], mode="area")
        # Boundary patches contain mixed foreground/background and are an easy
        # domain cue. Give the discriminator primarily tongue-interior patches.
        weights = (soft_weights >= 0.8).to(prediction.dtype)
        if weights.sum() < 1:
            weights = soft_weights
        return (error * weights).sum() / weights.sum().clamp_min(1.0)

    def generator_loss(self, fake_pred: Tensor, fake_mask: Optional[Tensor] = None) -> Tensor:
        """Generator wants discriminator to classify fakes as real.

        Args:
            fake_pred: Discriminator predictions on generated images.

        Returns:
            Scalar generator loss.
        """

        target = torch.full_like(fake_pred, self.target_real)
        return self._weighted_mse(fake_pred, target, fake_mask)

    def discriminator_loss(
        self,
        real_pred: Tensor,
        fake_pred: Tensor,
        real_mask: Optional[Tensor] = None,
        fake_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Discriminator loss: real→1, fake→0.

        Args:
            real_pred: Discriminator predictions on real images.
            fake_pred: Discriminator predictions on fake/generated images.

        Returns:
            Scalar discriminator loss.
        """

        real_target = torch.full_like(real_pred, self.target_real)
        fake_target = torch.full_like(fake_pred, self.target_fake)

        real_loss = self._weighted_mse(real_pred, real_target, real_mask)
        fake_loss = self._weighted_mse(fake_pred, fake_target, fake_mask)

        return (real_loss + fake_loss) * 0.5


class TotalLoss(nn.Module):
    """Weighted combination of all training losses.

    Aggregates:
        - Reconstruction loss (self-consistency)
        - Smoothness loss (illumination TV)
        - Color alignment loss (domain adaptation)
        - Perceptual loss (content preservation)
        - Identity loss on target-domain images
        - Color diversity preservation loss
        - Adversarial loss (distribution matching)

    Args:
        lambda_recon: Weight for reconstruction loss.
        lambda_smooth: Weight for smoothness loss.
        lambda_color: Weight for color alignment loss.
        lambda_perceptual: Weight for perceptual loss.
        lambda_identity: Weight for target-domain identity loss.
        lambda_diversity: Weight for preserving inter-image color diversity.
        lambda_adversarial: Weight for adversarial loss.
        use_adversarial: Whether to include adversarial loss.
    """

    def __init__(
        self,
        lambda_recon: float = 10.0,
        lambda_smooth: float = 5.0,
        lambda_color: float = 2.0,
        lambda_perceptual: float = 1.0,
        lambda_identity: float = 1.0,
        lambda_diversity: float = 1.0,
        lambda_background: float = 1.0,
        lambda_chroma_structure: float = 1.0,
        lambda_adversarial: float = 0.5,
        use_adversarial: bool = True,
        color_channel_weights: Optional[list[float]] = None,
        color_mean_weight: float = 1.0,
        color_std_weight: float = 1.0,
        diversity_scale_weight: float = 0.5,
        diversity_min_scale_ratio: float = 0.25,
        identity_delta_e76_weight: float = 1.0,
        perceptual_structure_only: bool = True,
    ) -> None:
        super().__init__()
        
        self.lambda_recon = lambda_recon
        self.lambda_smooth = lambda_smooth
        self.lambda_color = lambda_color
        self.lambda_perceptual = lambda_perceptual
        self.lambda_identity = lambda_identity
        self.lambda_diversity = lambda_diversity
        self.lambda_background = lambda_background
        self.lambda_chroma_structure = lambda_chroma_structure
        self.lambda_adversarial = lambda_adversarial
        self.use_adversarial = use_adversarial
        self.identity_delta_e76_weight = float(identity_delta_e76_weight)

        self.recon_loss = ReconstructionLoss()
        self.smooth_loss = SmoothnessLoss()
        self.color_loss = ColorAlignmentLoss(
            channel_weights=color_channel_weights,
            mean_weight=color_mean_weight,
            std_weight=color_std_weight,
        )
        self.diversity_loss = ColorDiversityPreservationLoss(
            scale_weight=diversity_scale_weight,
            min_scale_ratio=diversity_min_scale_ratio,
        )
        self.background_loss = BackgroundPreservationLoss()
        self.chroma_structure_loss = ChromaticGradientPreservationLoss()
        self.perceptual_loss = (
            PerceptualLoss(structure_only=perceptual_structure_only)
            if lambda_perceptual > 0
            else None
        )
        self.adversarial_loss = AdversarialLoss()

    def forward(
        self,
        image: Tensor,
        output: dict[str, Tensor],
        target_mean: Tensor,
        target_std: Tensor,
        output_rgb: Tensor,
        input_rgb: Tensor,
        identity_output: Optional[dict[str, Tensor]] = None,
        identity_target: Optional[Tensor] = None,
        source_mask: Optional[Tensor] = None,
        target_mask: Optional[Tensor] = None,
        fake_pred: Optional[Tensor] = None,
        adversarial_mask: Optional[Tensor] = None,
    ) -> dict[str, Tensor]:
        """Compute total weighted loss.

        Args:
            image: Original normalized Lab input, (B, 3, H, W).
            output: Dict from RetinexNorm forward pass.
            target_mean: Target domain Lab channel means, (3,).
            target_std: Target domain Lab channel stds, (3,).
            output_rgb: Normalized output converted to RGB, (B, 3, H, W).
            input_rgb: Input converted to RGB for perceptual loss, (B, 3, H, W).
            identity_output: Model output when target-domain images are used as input.
            identity_target: Original target-domain Lab input for identity preservation.
            fake_pred: Discriminator prediction on output (if adversarial).

        Returns:
            Dictionary with 'total' loss and individual components.
        """
        losses: dict[str, Tensor] = {}

        # Reconstruction loss
        losses["recon"] = self.recon_loss(image, output["reconstruction"], source_mask)

        # Illumination smoothness
        losses["smooth"] = self.smooth_loss(output["illumination"], source_mask)

        # Color alignment. Keep a zero-valued logging key when ablated, while
        # avoiding unnecessary statistics and autograd graph construction.
        if self.lambda_color > 0:
            losses["color"] = self.color_loss(
                output["normalized"], target_mean, target_std, source_mask
            )
        else:
            losses["color"] = torch.zeros((), device=image.device, dtype=image.dtype)

        # Perceptual loss (on RGB images)
        if self.perceptual_loss is not None:
            perceptual_mask = source_mask
            if perceptual_mask is not None:
                output_rgb_for_loss = output_rgb * perceptual_mask
                input_rgb_for_loss = input_rgb * perceptual_mask
            else:
                output_rgb_for_loss = output_rgb
                input_rgb_for_loss = input_rgb
            losses["perceptual"] = self.perceptual_loss(output_rgb_for_loss, input_rgb_for_loss)
        else:
            losses["perceptual"] = torch.zeros((), device=image.device, dtype=image.dtype)

        # Total generator loss
        total = self.lambda_recon * losses["recon"] + self.lambda_smooth * losses["smooth"] + self.lambda_color * losses["color"] + self.lambda_perceptual * losses["perceptual"]

        # Preserve inter-image color diversity to avoid average-color collapse.
        if self.lambda_diversity > 0:
            losses["diversity"] = self.diversity_loss(image, output["normalized"], source_mask)
            total = total + self.lambda_diversity * losses["diversity"]

        if self.lambda_background > 0:
            losses["background"] = self.background_loss(image, output["normalized"], source_mask)
            total = total + self.lambda_background * losses["background"]

        if self.lambda_chroma_structure > 0:
            losses["chroma_structure"] = self.chroma_structure_loss(
                image, output["normalized"], source_mask
            )
            total = total + self.lambda_chroma_structure * losses["chroma_structure"]

        # Identity loss: target-domain images should remain target-domain images.
        if identity_output is not None and identity_target is not None and self.lambda_identity > 0:
            losses["identity_l1"] = image_balanced_masked_l1_loss(
                identity_output["normalized"], identity_target, target_mask
            )
            losses["identity_delta_e76"] = masked_delta_e76(
                identity_output["normalized"], identity_target, target_mask
            )
            losses["identity"] = (
                losses["identity_l1"]
                + self.identity_delta_e76_weight * losses["identity_delta_e76"] / 100.0
            )
            total = total + self.lambda_identity * losses["identity"]

        # Adversarial loss
        if self.use_adversarial and fake_pred is not None:
            losses["adversarial"] = self.adversarial_loss.generator_loss(
                fake_pred, adversarial_mask
            )
            total = total + self.lambda_adversarial * losses["adversarial"]

        losses["total"] = total
        return losses
