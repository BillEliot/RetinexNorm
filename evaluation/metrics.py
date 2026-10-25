"""Evaluation metrics for color normalization quality.

Metrics:
  - Masked Delta E and SSIM for paired preservation checks
  - Lab distribution distances for unpaired calibration
  - Optional KID/FID as auxiliary natural-image metrics
"""

import numpy as np
import torch
import torchvision.models as models
from torch import Tensor
import torch.nn.functional as F
from skimage.metrics import structural_similarity as ssim_skimage
from skimage.color import deltaE_ciede2000
from scipy.linalg import sqrtm
from scipy.spatial.distance import cdist, jensenshannon
from scipy.stats import wasserstein_distance



def compute_masked_delta_e(
    img1_lab: np.ndarray,
    img2_lab: np.ndarray,
    mask: np.ndarray,
    method: str = "ciede2000",
) -> float:
    """Compute mean Delta E only over valid ROI pixels."""

    valid = np.asarray(mask).astype(bool).squeeze()
    if valid.shape != img1_lab.shape[:2] or not np.any(valid):
        return float("nan")
    img1 = img1_lab.astype(np.float64)
    img2 = img2_lab.astype(np.float64)
    if method.lower() in {"ciede2000", "cie2000", "de2000"}:
        delta = deltaE_ciede2000(img1, img2)
    elif method.lower() in {"cie76", "de76"}:
        delta = np.linalg.norm(img1 - img2, axis=-1)
    else:
        raise ValueError(f"Unsupported Delta E method: {method}")
    return float(np.mean(delta[valid]))


def compute_masked_ssim(img1: np.ndarray, img2: np.ndarray, mask: np.ndarray) -> float:
    """Compute luminance SSIM averaged only over tongue ROI pixels."""

    if img1.shape != img2.shape:
        raise ValueError("SSIM inputs must have identical shapes")
    valid = np.asarray(mask).astype(bool).squeeze()
    if valid.shape != img1.shape[:2] or not np.any(valid):
        return float("nan")

    if img1.ndim == 3:
        weights = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)
        gray1 = np.tensordot(img1, weights, axes=([-1], [0]))
        gray2 = np.tensordot(img2, weights, axes=([-1], [0]))
    else:
        gray1, gray2 = img1, img2

    data_range = 1.0 if max(float(gray1.max()), float(gray2.max())) <= 1.0 else 255.0
    _, score_map = ssim_skimage(gray1, gray2, data_range=data_range, full=True)
    return float(np.mean(score_map[valid]))


def sample_lab_pixels_by_image(
    lab: Tensor,
    max_pixels_per_image: int = 2048,
    mask_lab: Tensor | None = None,
    min_mask_l: float = 5.0,
) -> list[np.ndarray]:
    """Sample raw Lab pixels from a batch for unpaired color distribution metrics.

    Args:
        lab: Raw Lab tensor, (B, 3, H, W), with L in [0,100] and a/b around [-128,128].
        max_pixels_per_image: Maximum sampled pixels per image.
        mask_lab: Optional raw Lab tensor used to define valid tongue pixels.
        min_mask_l: Minimum L value in mask_lab for a pixel to be considered valid.

    Returns:
        Array of sampled Lab pixels, shape (N, 3).
    """

    B, C, H, W = lab.shape
    assert C == 3, f"Expected 3 Lab channels, got {C}"

    flat = lab.detach().cpu().permute(0, 2, 3, 1).reshape(B, H * W, 3)
    if mask_lab is not None:
        mask_flat = mask_lab.detach().cpu()[:, 0].reshape(B, H * W) > min_mask_l
    else:
        mask_flat = torch.ones(B, H * W, dtype=torch.bool)

    n_pixels = H * W
    samples = []

    for idx in range(B):
        valid = flat[idx][mask_flat[idx]]
        if valid.numel() == 0:
            valid = flat[idx]

        n_valid = valid.shape[0]
        n_sample = min(max_pixels_per_image, n_valid)
        if n_sample < n_valid:
            sample_indices = torch.linspace(0, n_valid - 1, steps=n_sample).long()
            valid = valid[sample_indices]
        samples.append(valid)

    return [sample.numpy() for sample in samples]


def compute_lab_image_features(
    lab: Tensor,
    mask_lab: Tensor | None = None,
    min_mask_l: float = 5.0,
) -> np.ndarray:
    """Compute image-level Lab statistics for distribution alignment.

    Each image is represented by [mean_L, mean_a, mean_b, std_L, std_a, std_b].
    These features are color-specific and more appropriate than Inception
    features for unpaired color standardization.
    """

    B, C, H, W = lab.shape
    assert C == 3, f"Expected 3 Lab channels, got {C}"

    flat = lab.detach().cpu().view(B, C, -1)
    if mask_lab is not None:
        mask_flat = mask_lab.detach().cpu()[:, 0].reshape(B, -1) > min_mask_l
    else:
        mask_flat = torch.ones(B, H * W, dtype=torch.bool)

    features = []
    for idx in range(B):
        valid = flat[idx, :, mask_flat[idx]]
        if valid.numel() == 0:
            valid = flat[idx]
        features.append(torch.cat([valid.mean(dim=1), valid.std(dim=1, unbiased=False)], dim=0))

    return torch.stack(features, dim=0).numpy()


def _frechet_distance(features_a: np.ndarray, features_b: np.ndarray) -> float:
    """Compute Frechet distance between two feature distributions."""

    if features_a.shape[0] < 2 or features_b.shape[0] < 2:
        return float("nan")

    mu_a = np.mean(features_a, axis=0)
    mu_b = np.mean(features_b, axis=0)
    sigma_a = np.atleast_2d(np.cov(features_a, rowvar=False))
    sigma_b = np.atleast_2d(np.cov(features_b, rowvar=False))

    diff = mu_a - mu_b
    cov_product = sigma_a @ sigma_b
    covmean = sqrtm(cov_product)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma_a.shape[0]) * 1e-6
        covmean = sqrtm((sigma_a + offset) @ (sigma_b + offset))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    value = float(diff @ diff + np.trace(sigma_a + sigma_b - 2 * covmean))
    return max(value, 0.0)


def compute_frechet_distance(features_a: np.ndarray, features_b: np.ndarray) -> float:
    """Public wrapper for Frechet distance on arbitrary feature arrays."""

    return _frechet_distance(features_a, features_b)


def compute_feature_energy_distance(features_a: np.ndarray, features_b: np.ndarray) -> float:
    """Joint-distribution energy distance on normalized Lab image statistics."""

    if features_a.shape[0] < 2 or features_b.shape[0] < 2:
        return float("nan")
    scale = np.array([100.0, 128.0, 128.0, 100.0, 128.0, 128.0])
    a = np.asarray(features_a, dtype=np.float64) / scale
    b = np.asarray(features_b, dtype=np.float64) / scale
    statistic = (
        2.0 * cdist(a, b).mean()
        - cdist(a, a).mean()
        - cdist(b, b).mean()
    )
    return float(np.sqrt(max(statistic, 0.0)))


def compute_unpaired_lab_distribution_metrics(
    output_pixels: np.ndarray,
    target_pixels: np.ndarray,
    output_image_features: np.ndarray,
    target_image_features: np.ndarray,
    num_hist_bins: int = 64
) -> dict[str, float]:
    """Compute unpaired Lab color-distribution metrics.

    These metrics are designed for unpaired mobile-to-standard tongue image
    normalization. They compare color distributions rather than pixelwise
    correspondence, so they are appropriate when no paired ground truth exists.
    """

    channel_names = ["L", "a", "b"]
    channel_ranges = [(0.0, 100.0), (-128.0, 128.0), (-128.0, 128.0)]
    eps = 1e-12

    results: dict[str, float] = {}

    out_mean = np.mean(output_pixels, axis=0)
    tgt_mean = np.mean(target_pixels, axis=0)
    out_std = np.std(output_pixels, axis=0)
    tgt_std = np.std(target_pixels, axis=0)

    for idx, name in enumerate(channel_names):
        results[f"lab_mean_output_{name}"] = float(out_mean[idx])
        results[f"lab_mean_target_{name}"] = float(tgt_mean[idx])
        results[f"lab_abs_mean_diff_{name}"] = float(abs(out_mean[idx] - tgt_mean[idx]))
        results[f"lab_abs_std_diff_{name}"] = float(abs(out_std[idx] - tgt_std[idx]))
        results[f"lab_wasserstein_{name}"] = float(
            wasserstein_distance(output_pixels[:, idx], target_pixels[:, idx])
        )

        hist_out, _ = np.histogram(
            output_pixels[:, idx],
            bins=num_hist_bins,
            range=channel_ranges[idx],
            density=False,
        )
        hist_tgt, _ = np.histogram(
            target_pixels[:, idx],
            bins=num_hist_bins,
            range=channel_ranges[idx],
            density=False,
        )
        prob_out = hist_out.astype(np.float64) + eps
        prob_tgt = hist_tgt.astype(np.float64) + eps
        prob_out /= prob_out.sum()
        prob_tgt /= prob_tgt.sum()
        results[f"lab_js_distance_{name}"] = float(jensenshannon(prob_out, prob_tgt, base=2.0))

    centroid_out = out_mean.reshape(1, 1, 3)
    centroid_target = tgt_mean.reshape(1, 1, 3)
    results["lab_centroid_delta_e00"] = float(
        deltaE_ciede2000(centroid_out, centroid_target).item()
    )
    results["lab_wasserstein_avg"] = float(
        np.mean([results[f"lab_wasserstein_{name}"] for name in channel_names])
    )
    results["lab_js_distance_avg"] = float(
        np.mean([results[f"lab_js_distance_{name}"] for name in channel_names])
    )
    results["lab_frechet_image_stats"] = _frechet_distance(output_image_features, target_image_features)
    results["lab_feature_energy_distance"] = compute_feature_energy_distance(
        output_image_features, target_image_features
    )

    # Variance ratio is not a "lower is better" score. It helps detect collapse:
    # ratios close to 1 indicate output diversity similar to the standard bank.
    out_feature_var = np.var(output_image_features, axis=0)
    tgt_feature_var = np.var(target_image_features, axis=0) + eps
    var_ratio = out_feature_var / tgt_feature_var
    for idx, name in enumerate(["mean_L", "mean_a", "mean_b", "std_L", "std_a", "std_b"]):
        results[f"lab_feature_variance_ratio_{name}"] = float(var_ratio[idx])

    results["lab_feature_variance_log_ratio_abs_avg"] = float(np.mean(np.abs(np.log(var_ratio + eps))))

    return results


def compute_fid(real_features: np.ndarray, fake_features: np.ndarray) -> float:
    """Compute Frechet Inception Distance (FID).

    Measures the distance between two multivariate Gaussian
    distributions fitted to Inception features.

    FID = ||mu_r - mu_f||^2 + Tr(C_r + C_f - 2*sqrt(C_r * C_f))

    Args:
        real_features: Inception features from real images, (N, D).
        fake_features: Inception features from generated images, (M, D).

    Returns:
        FID score. Lower is better.
    """

    return _frechet_distance(real_features, fake_features)


def compute_kid(
    real_features: np.ndarray,
    fake_features: np.ndarray,
    subset_size: int = 100,
    num_subsets: int = 100,
    seed: int = 42,
) -> tuple[float, float]:
    """Kernel Inception Distance with an unbiased polynomial-kernel MMD.

    KID is preferable to FID as an auxiliary natural-image metric when the
    reference bank is small because the estimator does not require an
    invertible 2048-dimensional covariance estimate.
    """

    real = np.asarray(real_features, dtype=np.float64)
    fake = np.asarray(fake_features, dtype=np.float64)
    max_subset = min(len(real), len(fake))
    subset_size = min(int(subset_size), max_subset)
    if subset_size < 2:
        return float("nan"), float("nan")

    rng = np.random.default_rng(seed)
    dimension = real.shape[1]
    estimates = []
    for _ in range(num_subsets):
        real_subset = real[rng.choice(len(real), subset_size, replace=False)]
        fake_subset = fake[rng.choice(len(fake), subset_size, replace=False)]
        kernel_rr = (real_subset @ real_subset.T / dimension + 1.0) ** 3
        kernel_ff = (fake_subset @ fake_subset.T / dimension + 1.0) ** 3
        kernel_rf = (real_subset @ fake_subset.T / dimension + 1.0) ** 3
        rr = (kernel_rr.sum() - np.trace(kernel_rr)) / (subset_size * (subset_size - 1))
        ff = (kernel_ff.sum() - np.trace(kernel_ff)) / (subset_size * (subset_size - 1))
        estimates.append(rr + ff - 2.0 * kernel_rf.mean())

    return float(np.mean(estimates)), float(np.std(estimates, ddof=1))


def build_inception_feature_extractor(device: str = "cuda") -> tuple[torch.nn.Module, Tensor, Tensor]:
    """Build an Inception-v3 feature extractor for optional auxiliary FID.

    Inception FID is not a color-specific metric. For tongue color
    normalization it should be reported only as an auxiliary distribution
    score, not as the primary evidence of color standardization.
    """

    inception = models.inception_v3(weights=models.Inception_V3_Weights.IMAGENET1K_V1, transform_input=False)
    inception.fc = torch.nn.Identity()
    inception = inception.to(device).eval()

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    return inception, mean, std


@torch.no_grad()
def extract_inception_features_batch(
    images: Tensor,
    inception: torch.nn.Module,
    mean: Tensor,
    std: Tensor,
    device: str = "cuda",
) -> np.ndarray:
    """Extract Inception-v3 features for one RGB batch in [0, 1]."""

    batch = images.to(device)
    batch = F.interpolate(batch, size=(299, 299), mode="bilinear", align_corners=False)
    batch = (batch - mean) / std
    feat = inception(batch)
    if isinstance(feat, tuple):
        feat = feat[0]
    return feat.detach().cpu().numpy()
