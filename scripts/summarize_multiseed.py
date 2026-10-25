"""Summarize independently trained seeds without pooling patient observations."""

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from scipy.stats import t

from utils.reproducibility import write_json


DEFAULT_METRICS = (
    "improvement_group_balanced_lab_wasserstein_avg",
    "output_to_target_group_balanced_lab_wasserstein_avg",
    "improvement_group_balanced_lab_js_distance_avg",
    "improvement_group_balanced_lab_centroid_delta_e00",
    "improvement_group_balanced_lab_frechet_image_stats",
    "improvement_group_balanced_lab_feature_energy_distance",
    "improvement_group_balanced_lab_feature_variance_log_ratio_abs_avg",
    "group_balanced_input_output_masked_ssim",
    "group_balanced_input_output_masked_delta_e00",
    "group_balanced_target_identity_masked_delta_e00",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize locked multi-seed evaluations")
    parser.add_argument("--metrics_files", nargs="+", required=True)
    parser.add_argument("--output_dir", default="outputs/multiseed_summary")
    parser.add_argument("--metrics", nargs="*", default=None)
    parser.add_argument(
        "--primary_metric",
        default="improvement_group_balanced_lab_wasserstein_avg",
    )
    parser.add_argument("--allow_missing_manifests", action="store_true")
    return parser.parse_args()


def summarize_records(
    records: list[dict[str, float]],
    metric_names: list[str] | tuple[str, ...],
) -> dict[str, dict[str, float]]:
    """Compute seed-level summaries; patient observations remain unpooled."""

    summary: dict[str, dict[str, float]] = {}
    for metric in metric_names:
        values = np.asarray([record[metric] for record in records if metric in record], dtype=np.float64)
        values = values[np.isfinite(values)]
        if values.size == 0:
            continue
        metric_summary = {
            "n_seeds": float(values.size),
            "mean": float(values.mean()),
            "median": float(np.median(values)),
            "min": float(values.min()),
            "max": float(values.max()),
        }
        if values.size > 1:
            standard_deviation = float(values.std(ddof=1))
            critical_value = float(t.ppf(0.975, df=values.size - 1))
            half_width = critical_value * standard_deviation / np.sqrt(values.size)
            metric_summary["std"] = standard_deviation
            metric_summary["seed_mean_ci95_low"] = float(values.mean() - half_width)
            metric_summary["seed_mean_ci95_high"] = float(values.mean() + half_width)
        summary[metric] = metric_summary
    return summary


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _validate_manifests(metrics_paths: list[Path], allow_missing: bool) -> list[dict]:
    manifests = []
    for metrics_path in metrics_paths:
        manifest_path = metrics_path.parent / "evaluation_manifest.json"
        if not manifest_path.exists():
            if allow_missing:
                continue
            raise FileNotFoundError(f"Missing evaluation manifest next to {metrics_path}")
        manifests.append(_load_json(manifest_path))
    if not manifests:
        return manifests
    reference = manifests[0]
    locked_fields = ("source_split", "target_split", "split_seed", "source_sample_ids", "target_sample_ids")
    for manifest in manifests[1:]:
        for field in locked_fields:
            if manifest.get(field) != reference.get(field):
                raise ValueError(f"Multi-seed evaluations differ in locked manifest field: {field}")
    optional_locked_fields = (
        "training_protocol_hash",
        "evaluation_protocol_hash",
        "experiment",
    )
    for field in optional_locked_fields:
        present = [field in manifest for manifest in manifests]
        if any(present) and not all(present):
            raise ValueError(f"Manifest field is only present for some seeds: {field}")
        if all(present):
            for manifest in manifests[1:]:
                if manifest[field] != reference[field]:
                    raise ValueError(f"Multi-seed evaluations differ in locked manifest field: {field}")
    seeds = [manifest.get("training_seed") for manifest in manifests]
    if any(seed is not None for seed in seeds):
        if any(seed is None for seed in seeds):
            raise ValueError("training_seed is missing from only some evaluation manifests")
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"Duplicate training seeds in multi-seed summary: {seeds}")
    return manifests


def main() -> None:
    args = parse_args()
    metrics_paths = [Path(path) for path in args.metrics_files]
    manifests = _validate_manifests(metrics_paths, args.allow_missing_manifests)
    records = [_load_json(path) for path in metrics_paths]
    metric_names = list(args.metrics or DEFAULT_METRICS)
    if args.primary_metric not in metric_names:
        metric_names.insert(0, args.primary_metric)
    summary = summarize_records(records, metric_names)
    if args.primary_metric not in summary:
        raise KeyError(f"Primary metric is missing from all runs: {args.primary_metric}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "primary_metric": args.primary_metric,
        "metrics_files": [str(path) for path in metrics_paths],
        "training_seeds": [manifest.get("training_seed") for manifest in manifests],
        "experiment": manifests[0].get("experiment") if manifests else None,
        "training_protocol_hash": (
            manifests[0].get("training_protocol_hash") if manifests else None
        ),
        "evaluation_protocol_hash": (
            manifests[0].get("evaluation_protocol_hash") if manifests else None
        ),
        "summary": summary,
    }
    write_json(output_dir / "multiseed_summary.json", payload)

    with (output_dir / "seed_metrics.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=["metrics_file", *metric_names])
        writer.writeheader()
        for path, record in zip(metrics_paths, records):
            writer.writerow({"metrics_file": str(path), **{name: record.get(name, "") for name in metric_names}})

    with (output_dir / "multiseed_summary.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        fields = [
            "metric", "n_seeds", "mean", "std", "median", "min", "max",
            "seed_mean_ci95_low", "seed_mean_ci95_high",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for metric, values in summary.items():
            writer.writerow({"metric": metric, **values})

    primary = summary[args.primary_metric]
    print(f"Seeds summarized: {int(primary['n_seeds'])}")
    print(f"Primary metric: {args.primary_metric}")
    print(f"Mean: {primary['mean']:.4f}")
    if "std" in primary:
        print(f"SD: {primary['std']:.4f}")
        print(
            "95% CI across seed means: "
            f"[{primary['seed_mean_ci95_low']:.4f}, {primary['seed_mean_ci95_high']:.4f}]"
        )
    print(f"Saved to: {output_dir}")


if __name__ == "__main__":
    main()
