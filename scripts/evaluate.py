"""Compute quantitative RetinexNorm metrics; image export belongs to scripts/inference.py."""

import sys, argparse, csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from torch import nn
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance
from skimage.color import deltaE_ciede2000
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.dataset import SingleDomainDataset
from data.splitting import split_group_key
from evaluation.metrics import (
    build_inception_feature_extractor,
    compute_fid,
    compute_feature_energy_distance,
    compute_frechet_distance,
    compute_kid,
    compute_lab_image_features,
    compute_masked_delta_e,
    compute_masked_ssim,
    compute_unpaired_lab_distribution_metrics,
    extract_inception_features_batch,
    sample_lab_pixels_by_image,
)
from models.checkpoint import load_retinexnorm_model
from utils.color_space import denormalize_lab, lab_to_rgb
from utils.config import load_config, normalized_multiseed_config
from utils.reproducibility import canonical_json_hash, seed_everything, stable_sample_id, write_json


IMPROVEMENT_METRICS = (
    "lab_centroid_delta_e00",
    "lab_wasserstein_avg",
    "lab_js_distance_avg",
    "lab_frechet_image_stats",
    "lab_feature_energy_distance",
    "lab_feature_variance_log_ratio_abs_avg",
)

BOOTSTRAP_DISTRIBUTION_METRICS = (
    "lab_wasserstein_avg",
    "lab_js_distance_avg",
    "lab_centroid_delta_e00",
    "lab_frechet_image_stats",
    "lab_feature_variance_log_ratio_abs_avg",
    "lab_feature_energy_distance",
)

PAIRED_PERMUTATION_METRICS = BOOTSTRAP_DISTRIBUTION_METRICS

CHANNEL_NAMES = ("L", "a", "b")
CHANNEL_RANGES = ((0.0, 100.0), (-128.0, 128.0), (-128.0, 128.0))
LAB_IMAGE_FEATURE_NAMES = ("mean_L", "mean_a", "mean_b", "std_L", "std_a", "std_b")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate RetinexNorm without paired targets")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--source_dir", type=str, default=None)
    parser.add_argument("--target_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="outputs/eval_results")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test", "all"])
    parser.add_argument("--target_split", type=str, default=None, choices=["train", "val", "test", "all"])
    parser.add_argument("--max_pixels_per_image", type=int, default=2048)
    parser.add_argument("--min_mask_l", type=float, default=None)
    parser.add_argument("--bootstrap_samples", type=int, default=None)
    parser.add_argument("--bootstrap_seed", type=int, default=None)
    parser.add_argument("--permutation_samples", type=int, default=None)
    parser.add_argument("--include_paths", action="store_true", help="Include potentially identifying paths in CSV/manifest.")
    parser.add_argument(
        "--compute_fid",
        action="store_true",
        help="Extract Inception features for KID; compute FID only when covariance sample size is adequate.",
    )
    return parser.parse_args()




def _prefix_metrics(metrics: dict[str, float], prefix: str) -> dict[str, float]:
    return {f"{prefix}_{key}": value for key, value in metrics.items()}


def _add_before_after_improvements(
    results: dict[str, float],
    source_metrics: dict[str, float],
    output_metrics: dict[str, float],
) -> None:
    eps = 1e-12
    for key in IMPROVEMENT_METRICS:
        source_value = source_metrics.get(key)
        output_value = output_metrics.get(key)
        if source_value is None or output_value is None:
            continue
        if not np.isfinite(source_value) or not np.isfinite(output_value):
            continue
        delta = source_value - output_value
        results[f"improvement_{key}"] = float(delta)
        if abs(source_value) > eps:
            results[f"improvement_pct_{key}"] = float(delta / abs(source_value) * 100.0)


def _masked_l1_per_image(first: torch.Tensor, second: torch.Tensor, mask: torch.Tensor) -> np.ndarray:
    weights = mask.to(first.dtype)
    if weights.shape[1] == 1 and first.shape[1] > 1:
        weights = weights.expand(-1, first.shape[1], -1, -1)
    numerator = (torch.abs(first - second) * weights).sum(dim=(1, 2, 3))
    denominator = weights.sum(dim=(1, 2, 3)).clamp_min(1.0)
    return (numerator / denominator).detach().cpu().numpy()


def _masked_chroma_gradient_l1_per_image(
    first_lab: torch.Tensor,
    second_lab: torch.Tensor,
    mask: torch.Tensor,
) -> np.ndarray:
    first = first_lab[:, 1:3]
    second = second_lab[:, 1:3]
    first_dx, second_dx = first[:, :, :, 1:] - first[:, :, :, :-1], second[:, :, :, 1:] - second[:, :, :, :-1]
    first_dy, second_dy = first[:, :, 1:, :] - first[:, :, :-1, :], second[:, :, 1:, :] - second[:, :, :-1, :]
    weights_x = mask[:, :, :, 1:] * mask[:, :, :, :-1]
    weights_y = mask[:, :, 1:, :] * mask[:, :, :-1, :]
    weights_x = weights_x.expand(-1, 2, -1, -1)
    weights_y = weights_y.expand(-1, 2, -1, -1)
    loss_x = (torch.abs(first_dx - second_dx) * weights_x).sum(dim=(1, 2, 3)) / weights_x.sum(dim=(1, 2, 3)).clamp_min(1.0)
    loss_y = (torch.abs(first_dy - second_dy) * weights_y).sum(dim=(1, 2, 3)) / weights_y.sum(dim=(1, 2, 3)).clamp_min(1.0)
    return (loss_x + loss_y).detach().cpu().numpy()


def _histograms(pixel_sets: list[np.ndarray], bins: int = 64) -> np.ndarray:
    output = np.zeros((len(pixel_sets), 3, bins), dtype=np.float64)
    for image_index, pixels in enumerate(pixel_sets):
        for channel_index, value_range in enumerate(CHANNEL_RANGES):
            counts, _ = np.histogram(pixels[:, channel_index], bins=bins, range=value_range)
            output[image_index, channel_index] = counts / max(counts.sum(), 1)
    return output


def _histogram_distribution_metrics(
    candidate_histograms: np.ndarray,
    target_histograms: np.ndarray,
    candidate_features: np.ndarray,
    target_features: np.ndarray,
) -> dict[str, float]:
    candidate_probability = candidate_histograms.mean(axis=0)
    target_probability = target_histograms.mean(axis=0)
    eps = 1e-12
    candidate_mean = []
    target_mean = []
    candidate_std = []
    target_std = []
    results: dict[str, float] = {}

    for channel_index, (name, value_range) in enumerate(zip(CHANNEL_NAMES, CHANNEL_RANGES)):
        edges = np.linspace(value_range[0], value_range[1], candidate_histograms.shape[-1] + 1)
        centers = (edges[:-1] + edges[1:]) / 2.0
        p = candidate_probability[channel_index] + eps
        q = target_probability[channel_index] + eps
        p /= p.sum()
        q /= q.sum()
        mean_p = float(np.sum(p * centers))
        mean_q = float(np.sum(q * centers))
        std_p = float(np.sqrt(np.sum(p * (centers - mean_p) ** 2)))
        std_q = float(np.sqrt(np.sum(q * (centers - mean_q) ** 2)))
        candidate_mean.append(mean_p)
        target_mean.append(mean_q)
        candidate_std.append(std_p)
        target_std.append(std_q)
        results[f"lab_wasserstein_{name}"] = float(
            wasserstein_distance(centers, centers, u_weights=p, v_weights=q)
        )
        results[f"lab_js_distance_{name}"] = float(jensenshannon(p, q, base=2.0))

    candidate_mean_array = np.asarray(candidate_mean)
    target_mean_array = np.asarray(target_mean)
    results["lab_wasserstein_avg"] = float(np.mean([results[f"lab_wasserstein_{name}"] for name in CHANNEL_NAMES]))
    results["lab_js_distance_avg"] = float(np.mean([results[f"lab_js_distance_{name}"] for name in CHANNEL_NAMES]))
    results["lab_centroid_delta_e00"] = float(
        deltaE_ciede2000(candidate_mean_array.reshape(1, 1, 3), target_mean_array.reshape(1, 1, 3)).item()
    )
    results["lab_frechet_image_stats"] = compute_frechet_distance(candidate_features, target_features)
    candidate_variance = np.var(candidate_features, axis=0)
    target_variance = np.var(target_features, axis=0) + eps
    variance_ratio = candidate_variance / target_variance
    results["lab_feature_variance_log_ratio_abs_avg"] = float(np.mean(np.abs(np.log(variance_ratio + eps))))
    return results


def _group_distribution_metrics(
    candidate_histograms: np.ndarray,
    target_histograms: np.ndarray,
    candidate_features: np.ndarray,
    target_features: np.ndarray,
) -> dict[str, float]:
    results = _histogram_distribution_metrics(
        candidate_histograms,
        target_histograms,
        candidate_features,
        target_features,
    )
    results["lab_feature_energy_distance"] = compute_feature_energy_distance(
        candidate_features, target_features
    )
    return results


def _cluster_resample_indices(groups: list[str], rng: np.random.Generator) -> np.ndarray:
    group_to_indices: dict[str, list[int]] = {}
    for index, group in enumerate(groups):
        group_to_indices.setdefault(group, []).append(index)
    unique_groups = list(group_to_indices)
    sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
    return np.concatenate([np.asarray(group_to_indices[group], dtype=np.int64) for group in sampled_groups])


def _aggregate_by_group(values: np.ndarray, groups: list[str]) -> tuple[np.ndarray, list[str]]:
    group_to_indices: dict[str, list[int]] = {}
    for index, group in enumerate(groups):
        group_to_indices.setdefault(group, []).append(index)
    group_order = list(group_to_indices)
    aggregated = np.stack(
        [values[np.asarray(group_to_indices[group])].mean(axis=0) for group in group_order],
        axis=0,
    )
    return aggregated, group_order


def _hierarchical_feature_variance(
    features: np.ndarray,
    groups: list[str],
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return between-patient and mean within-patient feature variances."""

    group_to_indices: dict[str, list[int]] = {}
    for index, group in enumerate(groups):
        group_to_indices.setdefault(group, []).append(index)
    group_means = []
    within_variances = []
    for indices in group_to_indices.values():
        group_features = features[np.asarray(indices, dtype=np.int64)]
        group_means.append(group_features.mean(axis=0))
        if len(indices) > 1:
            within_variances.append(np.var(group_features, axis=0, ddof=1))
    between = np.var(np.stack(group_means), axis=0, ddof=1) if len(group_means) > 1 else np.zeros(features.shape[1])
    within = (
        np.mean(np.stack(within_variances), axis=0)
        if within_variances
        else np.full(features.shape[1], np.nan)
    )
    return between, within, len(within_variances)


def _add_hierarchical_variance_results(
    results: dict[str, float],
    source_features: np.ndarray,
    output_features: np.ndarray,
    target_features: np.ndarray,
    source_groups: list[str],
    target_groups: list[str],
) -> None:
    eps = 1e-12
    source_between, source_within, repeated_source_groups = _hierarchical_feature_variance(
        source_features, source_groups
    )
    output_between, output_within, _ = _hierarchical_feature_variance(output_features, source_groups)
    target_between, _, _ = _hierarchical_feature_variance(target_features, target_groups)
    correction_features = output_features - source_features
    _, correction_within, _ = _hierarchical_feature_variance(correction_features, source_groups)

    results["n_source_groups_with_repeated_images"] = float(repeated_source_groups)
    for index, name in enumerate(LAB_IMAGE_FEATURE_NAMES):
        results[f"source_between_group_feature_variance_{name}"] = float(source_between[index])
        results[f"output_between_group_feature_variance_{name}"] = float(output_between[index])
        results[f"target_between_group_feature_variance_{name}"] = float(target_between[index])
        if np.isfinite(source_within[index]):
            results[f"source_within_group_feature_variance_{name}"] = float(source_within[index])
            results[f"output_within_group_feature_variance_{name}"] = float(output_within[index])
            results[f"correction_within_group_feature_variance_{name}"] = float(correction_within[index])

    results["output_to_target_between_group_variance_log_ratio_abs_avg"] = float(
        np.mean(np.abs(np.log((output_between + eps) / (target_between + eps))))
    )
    results["source_to_target_between_group_variance_log_ratio_abs_avg"] = float(
        np.mean(np.abs(np.log((source_between + eps) / (target_between + eps))))
    )
    if np.all(np.isfinite(source_within)):
        results["output_to_source_within_group_variance_ratio_avg"] = float(
            np.mean((output_within + eps) / (source_within + eps))
        )
        results["correction_within_group_feature_variance_avg"] = float(np.mean(correction_within))


def _add_interval(results: dict[str, float], key: str, values: list[float]) -> None:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return
    results[f"{key}_ci95_low"] = float(np.quantile(finite, 0.025))
    results[f"{key}_ci95_high"] = float(np.quantile(finite, 0.975))


def add_cluster_bootstrap_intervals(
    results: dict[str, float],
    source_histograms: np.ndarray,
    output_histograms: np.ndarray,
    target_histograms: np.ndarray,
    source_features: np.ndarray,
    output_features: np.ndarray,
    target_features: np.ndarray,
    source_groups: list[str],
    target_groups: list[str],
    structural_values: dict[str, list[float]],
    identity_values: dict[str, list[float]],
    num_bootstrap: int,
    seed: int,
    metric_prefix: str = "",
) -> None:
    if num_bootstrap <= 0:
        return
    rng = np.random.default_rng(seed)
    collected: dict[str, list[float]] = {}

    for _ in tqdm(range(num_bootstrap), desc="Cluster bootstrap"):
        source_indices = _cluster_resample_indices(source_groups, rng)
        target_indices = _cluster_resample_indices(target_groups, rng)
        source_metrics = _group_distribution_metrics(
            source_histograms[source_indices], target_histograms[target_indices],
            source_features[source_indices], target_features[target_indices],
        )
        output_metrics = _group_distribution_metrics(
            output_histograms[source_indices], target_histograms[target_indices],
            output_features[source_indices], target_features[target_indices],
        )
        for metric in BOOTSTRAP_DISTRIBUTION_METRICS:
            source_value = source_metrics[metric]
            output_value = output_metrics[metric]
            labelled_metric = f"{metric_prefix}{metric}"
            collected.setdefault(f"source_to_target_{labelled_metric}", []).append(source_value)
            collected.setdefault(f"output_to_target_{labelled_metric}", []).append(output_value)
            collected.setdefault(f"improvement_{labelled_metric}", []).append(source_value - output_value)

        for name, values in structural_values.items():
            collected.setdefault(name, []).append(float(np.mean(np.asarray(values)[source_indices])))
        for name, values in identity_values.items():
            collected.setdefault(name, []).append(float(np.mean(np.asarray(values)[target_indices])))

    for key, values in collected.items():
        _add_interval(results, key, values)

    for metric in BOOTSTRAP_DISTRIBUTION_METRICS:
        labelled_metric = f"{metric_prefix}{metric}"
        improvements = np.asarray(collected[f"improvement_{labelled_metric}"])
        results[f"bootstrap_probability_no_improvement_{labelled_metric}"] = float(
            (1 + np.sum(improvements <= 0.0)) / (len(improvements) + 1)
        )


def add_paired_group_permutation_tests(
    results: dict[str, float],
    source_histograms: np.ndarray,
    output_histograms: np.ndarray,
    target_histograms: np.ndarray,
    source_features: np.ndarray,
    output_features: np.ndarray,
    target_features: np.ndarray,
    monte_carlo_samples: int,
    seed: int,
    max_exact_groups: int = 15,
) -> None:
    """Test paired source/output improvements by swapping labels within patients."""

    num_groups = len(source_histograms)
    if num_groups == 0:
        return
    exact = num_groups <= max_exact_groups
    num_permutations = 2 ** num_groups if exact else max(int(monte_carlo_samples), 1)
    rng = np.random.default_rng(seed)

    observed_source = _group_distribution_metrics(
        source_histograms, target_histograms, source_features, target_features
    )
    observed_output = _group_distribution_metrics(
        output_histograms, target_histograms, output_features, target_features
    )
    observed = {
        metric: observed_source[metric] - observed_output[metric]
        for metric in PAIRED_PERMUTATION_METRICS
    }
    null_improvements = {
        metric: np.empty(num_permutations, dtype=np.float64)
        for metric in PAIRED_PERMUTATION_METRICS
    }

    for permutation_index in tqdm(range(num_permutations), desc="Paired group permutation"):
        if exact:
            swap = np.asarray(
                [(permutation_index >> group_index) & 1 for group_index in range(num_groups)],
                dtype=bool,
            )
        else:
            swap = rng.integers(0, 2, size=num_groups, dtype=np.int8).astype(bool)
        histogram_selector = swap[:, None, None]
        feature_selector = swap[:, None]
        null_source_histograms = np.where(histogram_selector, output_histograms, source_histograms)
        null_output_histograms = np.where(histogram_selector, source_histograms, output_histograms)
        null_source_features = np.where(feature_selector, output_features, source_features)
        null_output_features = np.where(feature_selector, source_features, output_features)
        null_source = _group_distribution_metrics(
            null_source_histograms, target_histograms, null_source_features, target_features
        )
        null_output = _group_distribution_metrics(
            null_output_histograms, target_histograms, null_output_features, target_features
        )
        for metric in PAIRED_PERMUTATION_METRICS:
            null_improvements[metric][permutation_index] = null_source[metric] - null_output[metric]

    results["paired_group_permutation_exact"] = float(exact)
    results["paired_group_permutation_samples"] = float(num_permutations)
    for metric in PAIRED_PERMUTATION_METRICS:
        null_values = null_improvements[metric]
        tolerance = 1e-12
        one_sided_count = np.sum(null_values >= observed[metric] - tolerance)
        two_sided_count = np.sum(np.abs(null_values) >= abs(observed[metric]) - tolerance)
        if exact:
            one_sided_p = one_sided_count / num_permutations
            two_sided_p = two_sided_count / num_permutations
        else:
            one_sided_p = (one_sided_count + 1) / (num_permutations + 1)
            two_sided_p = (two_sided_count + 1) / (num_permutations + 1)
        results[f"paired_group_permutation_p_one_sided_group_balanced_{metric}"] = float(one_sided_p)
        results[f"paired_group_permutation_p_two_sided_group_balanced_{metric}"] = float(two_sided_p)


@torch.no_grad()
def run_evaluation(
    model: nn.Module,
    source_loader: DataLoader,
    target_loader: DataLoader,
    device: torch.device,
    output_dir: Path,
    split_unit: str,
    split_group_regex: str | None,
    max_pixels_per_image: int,
    min_mask_l: float,
    include_paths: bool,
    compute_fid_metric: bool,
    bootstrap_samples: int,
    bootstrap_seed: int,
    permutation_samples: int,
    target_split_unit: str | None = None,
    target_split_group_regex: str | None = None,
) -> dict[str, float]:
    """Compute unpaired metrics and statistical inference without exporting images."""

    source_pixel_sets: list[np.ndarray] = []
    output_pixel_sets: list[np.ndarray] = []
    target_pixel_sets: list[np.ndarray] = []
    source_image_features: list[np.ndarray] = []
    output_image_features: list[np.ndarray] = []
    target_image_features: list[np.ndarray] = []
    source_groups: list[str] = []
    target_groups: list[str] = []
    target_group_unit = target_split_unit or split_unit
    target_group_regex = split_group_regex if target_split_unit is None else target_split_group_regex
    per_image_rows: list[dict[str, str | float]] = []
    target_per_image_rows: list[dict[str, str | float]] = []

    structural_values: dict[str, list[float]] = {
        "input_output_masked_ssim": [],
        "input_output_masked_rgb_l1": [],
        "input_output_chroma_gradient_l1": [],
        "input_output_masked_delta_e00": [],
    }
    identity_values: dict[str, list[float]] = {
        "target_identity_masked_ssim": [],
        "target_identity_masked_rgb_l1": [],
        "target_identity_masked_lab_l1": [],
        "target_identity_masked_delta_e00": [],
    }

    source_fid_features: list[np.ndarray] = []
    output_fid_features: list[np.ndarray] = []
    target_fid_features: list[np.ndarray] = []
    inception = inception_mean = inception_std = None
    if compute_fid_metric:
        print("Building Inception-v3 for auxiliary FID/KID...")
        inception, inception_mean, inception_std = build_inception_feature_extractor(device=str(device))

    print("Computing held-out source/mobile evaluation metrics...")
    for batch in tqdm(source_loader):
        lab_input = batch["lab"].to(device)
        rgb_input = batch["rgb"].to(device)
        mask = batch["mask"].to(device)
        output = model(lab_input)
        normalized_lab = output["normalized"]
        source_lab_raw = denormalize_lab(lab_input)
        output_lab_raw = denormalize_lab(normalized_lab)
        output_rgb = lab_to_rgb(output_lab_raw).clamp(0, 1)

        source_pixel_sets.extend(sample_lab_pixels_by_image(source_lab_raw, max_pixels_per_image, source_lab_raw, min_mask_l))
        output_pixel_sets.extend(sample_lab_pixels_by_image(output_lab_raw, max_pixels_per_image, source_lab_raw, min_mask_l))
        source_features_batch = compute_lab_image_features(source_lab_raw, source_lab_raw, min_mask_l)
        output_features_batch = compute_lab_image_features(output_lab_raw, source_lab_raw, min_mask_l)
        source_image_features.append(source_features_batch)
        output_image_features.append(output_features_batch)

        masked_l1 = _masked_l1_per_image(output_rgb, rgb_input, mask)
        chroma_gradient_l1 = _masked_chroma_gradient_l1_per_image(normalized_lab, lab_input, mask)
        rgb_input_np = rgb_input.cpu().numpy().transpose(0, 2, 3, 1)
        output_rgb_np = output_rgb.cpu().numpy().transpose(0, 2, 3, 1)
        source_lab_np = source_lab_raw.cpu().numpy().transpose(0, 2, 3, 1)
        output_lab_np = output_lab_raw.cpu().numpy().transpose(0, 2, 3, 1)
        mask_np = mask.cpu().numpy()[:, 0]

        for index, path in enumerate(batch["path"]):
            relative_path = Path(path).relative_to(source_loader.dataset.image_dir)
            sample_id = stable_sample_id(relative_path)
            group = split_group_key(path, split_unit, split_group_regex)
            group_id = stable_sample_id(group)
            masked_ssim = compute_masked_ssim(rgb_input_np[index], output_rgb_np[index], mask_np[index])
            masked_delta_e00 = compute_masked_delta_e(
                source_lab_np[index], output_lab_np[index], mask_np[index], method="ciede2000"
            )
            structural_values["input_output_masked_ssim"].append(masked_ssim)
            structural_values["input_output_masked_rgb_l1"].append(float(masked_l1[index]))
            structural_values["input_output_chroma_gradient_l1"].append(float(chroma_gradient_l1[index]))
            structural_values["input_output_masked_delta_e00"].append(masked_delta_e00)
            source_groups.append(group_id)

            row: dict[str, str | float] = {
                "sample_id": sample_id,
                "group_id": group_id,
                "input_output_masked_ssim": masked_ssim,
                "input_output_masked_rgb_l1": float(masked_l1[index]),
                "input_output_chroma_gradient_l1": float(chroma_gradient_l1[index]),
                "input_output_masked_delta_e00": masked_delta_e00,
            }
            for feature_index, feature_name in enumerate(LAB_IMAGE_FEATURE_NAMES):
                row[f"source_{feature_name}"] = float(source_features_batch[index, feature_index])
                row[f"output_{feature_name}"] = float(output_features_batch[index, feature_index])
            if include_paths:
                row["path"] = str(path)
            per_image_rows.append(row)

        if compute_fid_metric and inception is not None:
            source_fid_features.append(extract_inception_features_batch(rgb_input, inception, inception_mean, inception_std, str(device)))
            output_fid_features.append(extract_inception_features_batch(output_rgb, inception, inception_mean, inception_std, str(device)))

    print("Collecting held-out target/standard statistics and identity metrics...")
    for batch in tqdm(target_loader):
        target_lab_norm = batch["lab"].to(device)
        target_rgb = batch["rgb"].to(device)
        target_mask = batch["mask"].to(device)
        target_lab_raw = denormalize_lab(target_lab_norm)
        target_output_norm = model(target_lab_norm)["normalized"]
        target_output_raw = denormalize_lab(target_output_norm)
        target_output_rgb = lab_to_rgb(target_output_raw).clamp(0, 1)

        target_pixel_sets.extend(sample_lab_pixels_by_image(target_lab_raw, max_pixels_per_image, target_lab_raw, min_mask_l))
        target_features_batch = compute_lab_image_features(target_lab_raw, target_lab_raw, min_mask_l)
        target_image_features.append(target_features_batch)
        identity_values["target_identity_masked_rgb_l1"].extend(
            _masked_l1_per_image(target_output_rgb, target_rgb, target_mask).tolist()
        )
        identity_values["target_identity_masked_lab_l1"].extend(
            _masked_l1_per_image(target_output_norm, target_lab_norm, target_mask).tolist()
        )

        target_rgb_np = target_rgb.cpu().numpy().transpose(0, 2, 3, 1)
        target_output_rgb_np = target_output_rgb.cpu().numpy().transpose(0, 2, 3, 1)
        target_lab_np = target_lab_raw.cpu().numpy().transpose(0, 2, 3, 1)
        target_output_lab_np = target_output_raw.cpu().numpy().transpose(0, 2, 3, 1)
        target_mask_np = target_mask.cpu().numpy()[:, 0]
        for index, path in enumerate(batch["path"]):
            group = split_group_key(path, target_group_unit, target_group_regex)
            group_id = stable_sample_id(group)
            target_groups.append(group_id)
            identity_values["target_identity_masked_ssim"].append(
                compute_masked_ssim(target_rgb_np[index], target_output_rgb_np[index], target_mask_np[index])
            )
            identity_values["target_identity_masked_delta_e00"].append(
                compute_masked_delta_e(
                    target_lab_np[index], target_output_lab_np[index], target_mask_np[index], method="ciede2000"
                )
            )

            relative_path = Path(path).relative_to(target_loader.dataset.image_dir)
            row: dict[str, str | float] = {
                "sample_id": stable_sample_id(relative_path),
                "group_id": group_id,
            }
            for feature_index, feature_name in enumerate(LAB_IMAGE_FEATURE_NAMES):
                row[f"target_{feature_name}"] = float(target_features_batch[index, feature_index])
            if include_paths:
                row["path"] = str(path)
            target_per_image_rows.append(row)

        if compute_fid_metric and inception is not None:
            target_fid_features.append(extract_inception_features_batch(target_rgb, inception, inception_mean, inception_std, str(device)))

    source_features = np.concatenate(source_image_features, axis=0)
    output_features = np.concatenate(output_image_features, axis=0)
    target_features = np.concatenate(target_image_features, axis=0)
    source_pixels = np.concatenate(source_pixel_sets, axis=0)
    output_pixels = np.concatenate(output_pixel_sets, axis=0)
    target_pixels = np.concatenate(target_pixel_sets, axis=0)

    source_metrics = compute_unpaired_lab_distribution_metrics(
        source_pixels, target_pixels, source_features, target_features
    )
    output_metrics = compute_unpaired_lab_distribution_metrics(
        output_pixels, target_pixels, output_features, target_features
    )
    results: dict[str, float] = {
        "n_source_images": len(source_groups),
        "n_source_groups": len(set(source_groups)),
        "n_target_images": len(target_groups),
        "n_target_groups": len(set(target_groups)),
        "bootstrap_histogram_bins": 64,
    }
    for name, values in structural_values.items():
        results[name] = float(np.nanmean(values))
    for name, values in identity_values.items():
        results[name] = float(np.nanmean(values))
    results.update(_prefix_metrics(source_metrics, "source_to_target"))
    results.update(_prefix_metrics(output_metrics, "output_to_target"))
    _add_before_after_improvements(results, source_metrics, output_metrics)

    source_histograms = _histograms(source_pixel_sets)
    output_histograms = _histograms(output_pixel_sets)
    target_histograms = _histograms(target_pixel_sets)
    add_cluster_bootstrap_intervals(
        results,
        source_histograms,
        output_histograms,
        target_histograms,
        source_features,
        output_features,
        target_features,
        source_groups,
        target_groups,
        structural_values,
        identity_values,
        bootstrap_samples,
        bootstrap_seed,
    )

    source_group_histograms, source_group_order = _aggregate_by_group(source_histograms, source_groups)
    output_group_histograms, _ = _aggregate_by_group(output_histograms, source_groups)
    target_group_histograms, target_group_order = _aggregate_by_group(target_histograms, target_groups)
    source_group_features, _ = _aggregate_by_group(source_features, source_groups)
    output_group_features, _ = _aggregate_by_group(output_features, source_groups)
    target_group_features, _ = _aggregate_by_group(target_features, target_groups)
    _add_hierarchical_variance_results(
        results,
        source_features,
        output_features,
        target_features,
        source_groups,
        target_groups,
    )
    source_group_metrics = _group_distribution_metrics(
        source_group_histograms, target_group_histograms, source_group_features, target_group_features
    )
    output_group_metrics = _group_distribution_metrics(
        output_group_histograms, target_group_histograms, output_group_features, target_group_features
    )
    for key, value in source_group_metrics.items():
        results[f"source_to_target_group_balanced_{key}"] = value
    for key, value in output_group_metrics.items():
        results[f"output_to_target_group_balanced_{key}"] = value
    for key in BOOTSTRAP_DISTRIBUTION_METRICS:
        results[f"improvement_group_balanced_{key}"] = source_group_metrics[key] - output_group_metrics[key]

    group_structural_values = {
        f"group_balanced_{name}": _aggregate_by_group(np.asarray(values), source_groups)[0].tolist()
        for name, values in structural_values.items()
    }
    group_identity_values = {
        f"group_balanced_{name}": _aggregate_by_group(np.asarray(values), target_groups)[0].tolist()
        for name, values in identity_values.items()
    }
    for name, values in group_structural_values.items():
        results[name] = float(np.nanmean(values))
    for name, values in group_identity_values.items():
        results[name] = float(np.nanmean(values))
    add_cluster_bootstrap_intervals(
        results,
        source_group_histograms,
        output_group_histograms,
        target_group_histograms,
        source_group_features,
        output_group_features,
        target_group_features,
        source_group_order,
        target_group_order,
        group_structural_values,
        group_identity_values,
        bootstrap_samples,
        bootstrap_seed + 1,
        metric_prefix="group_balanced_",
    )
    add_paired_group_permutation_tests(
        results,
        source_group_histograms,
        output_group_histograms,
        target_group_histograms,
        source_group_features,
        output_group_features,
        target_group_features,
        monte_carlo_samples=permutation_samples,
        seed=bootstrap_seed + 2,
    )

    if compute_fid_metric and target_fid_features:
        target_inception = np.concatenate(target_fid_features, axis=0)
        source_inception = np.concatenate(source_fid_features, axis=0)
        output_inception = np.concatenate(output_fid_features, axis=0)
        kid_subset = min(100, len(target_inception), len(source_inception))
        source_kid, source_kid_std = compute_kid(
            target_inception, source_inception, subset_size=kid_subset, seed=bootstrap_seed
        )
        output_kid, output_kid_std = compute_kid(
            target_inception, output_inception, subset_size=kid_subset, seed=bootstrap_seed
        )
        results["source_to_target_kid_inception_aux"] = source_kid
        results["source_to_target_kid_inception_aux_std"] = source_kid_std
        results["output_to_target_kid_inception_aux"] = output_kid
        results["output_to_target_kid_inception_aux_std"] = output_kid_std
        results["improvement_kid_inception_aux"] = source_kid - output_kid
        fid_minimum = target_inception.shape[1] + 1
        fid_eligible = min(len(target_inception), len(source_inception), len(output_inception)) >= fid_minimum
        results["fid_inception_aux_sample_size_eligible"] = float(fid_eligible)
        if fid_eligible:
            results["source_to_target_fid_inception_aux"] = compute_fid(target_inception, source_inception)
            results["output_to_target_fid_inception_aux"] = compute_fid(target_inception, output_inception)
            results["improvement_fid_inception_aux"] = (
                results["source_to_target_fid_inception_aux"] - results["output_to_target_fid_inception_aux"]
            )

    csv_path = output_dir / "per_image_metrics.csv"
    if per_image_rows:
        with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(per_image_rows[0]))
            writer.writeheader()
            writer.writerows(per_image_rows)
    target_csv_path = output_dir / "target_per_image_metrics.csv"
    if target_per_image_rows:
        with target_csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(target_per_image_rows[0]))
            writer.writeheader()
            writer.writerows(target_per_image_rows)
    return results


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    evaluation_cfg = config.get("evaluation", {})
    split_cfg = config["data"].get("split", {})
    bootstrap_samples = args.bootstrap_samples
    if bootstrap_samples is None:
        bootstrap_samples = int(evaluation_cfg.get("bootstrap_samples", 500))
    bootstrap_seed = args.bootstrap_seed
    if bootstrap_seed is None:
        bootstrap_seed = int(evaluation_cfg.get("bootstrap_seed", 2026))
    permutation_samples = args.permutation_samples
    if permutation_samples is None:
        permutation_samples = int(evaluation_cfg.get("permutation_samples", 10000))
    min_mask_l = args.min_mask_l
    if min_mask_l is None:
        min_mask_l = float(config["data"].get("mask_min_l", 5.0))

    seed_everything(bootstrap_seed, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating on: {device}")
    model, checkpoint = load_retinexnorm_model(config, args.checkpoint, device)

    source_dir = args.source_dir or config["data"]["source_dir"]
    target_dir = args.target_dir or config["data"]["target_dir"]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    split_ratios = tuple(split_cfg.get("ratios", [0.8, 0.1, 0.1]))
    split_seed = int(split_cfg.get("seed", 42))
    split_unit = split_cfg.get("unit", "file")
    split_group_regex = split_cfg.get("group_regex")
    target_split = args.target_split or split_cfg.get("target_eval_split", "test")
    target_train_split = split_cfg.get("target_train_split", "train")
    if target_split == "all" or target_train_split == "all" or target_split == target_train_split:
        print("WARNING: target evaluation overlaps the target training bank; use target_split=test for primary claims.")

    dataset_kwargs = {
        "image_size": config["data"]["image_size"],
        "split_ratios": split_ratios,
        "split_seed": split_seed,
        "split_unit": split_unit,
        "split_group_regex": split_group_regex,
        "resize_mode": config["data"].get("resize_mode", "letterbox"),
        "mask_min_l": min_mask_l,
        "background_rgb_threshold": config["data"].get("background_rgb_threshold", 5),
    }
    source_dataset = SingleDomainDataset(source_dir, split=args.split, **dataset_kwargs)
    target_dataset = SingleDomainDataset(target_dir, split=target_split, **dataset_kwargs)
    num_workers = int(config["training"].get("num_workers", 4))
    source_loader = DataLoader(source_dataset, batch_size=args.batch_size, shuffle=False, num_workers=num_workers)
    target_loader = DataLoader(target_dataset, batch_size=args.batch_size, shuffle=False, num_workers=num_workers)

    results = run_evaluation(
        model=model,
        source_loader=source_loader,
        target_loader=target_loader,
        device=device,
        output_dir=output_dir,
        split_unit=split_unit,
        split_group_regex=split_group_regex,
        max_pixels_per_image=args.max_pixels_per_image,
        min_mask_l=min_mask_l,
        include_paths=args.include_paths,
        compute_fid_metric=args.compute_fid,
        bootstrap_samples=bootstrap_samples,
        bootstrap_seed=bootstrap_seed,
        permutation_samples=permutation_samples,
    )
    write_json(output_dir / "metrics.json", results)
    checkpoint_config = checkpoint.get("config", config)
    experiment = checkpoint_config.get("experiment", config.get("experiment"))
    training_protocol_hash = canonical_json_hash(
        normalized_multiseed_config(checkpoint_config)
    )
    evaluation_protocol = {
        "source_split": args.split,
        "target_split": target_split,
        "split_seed": split_seed,
        "split_ratios": split_ratios,
        "split_unit": split_unit,
        "split_group_regex": split_group_regex,
        "bootstrap_samples": bootstrap_samples,
        "bootstrap_seed": bootstrap_seed,
        "permutation_samples": permutation_samples,
        "max_pixels_per_image": args.max_pixels_per_image,
        "min_mask_l": min_mask_l,
        "compute_fid": args.compute_fid,
    }
    manifest = {
        "config_hash": canonical_json_hash(config),
        "checkpoint_config_hash": checkpoint.get("config_hash"),
        "training_protocol_hash": training_protocol_hash,
        "evaluation_protocol_hash": canonical_json_hash(evaluation_protocol),
        "experiment": experiment,
        "training_seed": checkpoint_config.get("training", {}).get("seed"),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_schema_version": checkpoint.get("schema_version", 1),
        "source_split": args.split,
        "target_split": target_split,
        "split_seed": split_seed,
        "bootstrap_samples": bootstrap_samples,
        "bootstrap_seed": bootstrap_seed,
        "permutation_samples": permutation_samples,
        "source_sample_ids": [stable_sample_id(path.relative_to(source_dataset.image_dir)) for path in source_dataset.image_paths],
        "target_sample_ids": [stable_sample_id(path.relative_to(target_dataset.image_dir)) for path in target_dataset.image_paths],
    }
    if args.include_paths:
        manifest["source_paths"] = [str(path) for path in source_dataset.image_paths]
        manifest["target_paths"] = [str(path) for path in target_dataset.image_paths]
    manifest["manifest_hash"] = canonical_json_hash(manifest)
    write_json(output_dir / "evaluation_manifest.json", manifest)

    print("\n=== Evaluation Results ===")
    for key, value in results.items():
        print(f"  {key}: {value:.4f}")
    print(f"\nResults saved to: {output_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
