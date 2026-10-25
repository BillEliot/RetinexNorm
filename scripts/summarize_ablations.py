"""Create a paired, seed-level comparison of full and ablated models."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from scipy.stats import t

from scripts.summarize_multiseed import DEFAULT_METRICS
from utils.reproducibility import write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare ablations with the full model by matched seed")
    parser.add_argument("--reference_summary", required=True)
    parser.add_argument(
        "--ablation_summaries",
        nargs="+",
        required=True,
        help="Entries formatted as ablation_id=path/to/multiseed_summary.json",
    )
    parser.add_argument("--metrics", nargs="*", default=None)
    parser.add_argument("--output_dir", default="outputs/ablations/comparison")
    return parser.parse_args()


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _seed_from_path(path: Path) -> int | None:
    match = re.search(r"seed[_-](\d+)", path.as_posix(), flags=re.IGNORECASE)
    return int(match.group(1)) if match else None


def _seed_records(summary_path: Path) -> tuple[dict[int, dict], dict[int, dict]]:
    summary = _load_json(summary_path)
    metrics_paths = [Path(path) for path in summary["metrics_files"]]
    metrics_by_seed: dict[int, dict] = {}
    manifests_by_seed: dict[int, dict] = {}
    for metrics_path in metrics_paths:
        manifest_path = metrics_path.parent / "evaluation_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing evaluation manifest: {manifest_path}")
        manifest = _load_json(manifest_path)
        seed = manifest.get("training_seed")
        if seed is None:
            seed = _seed_from_path(metrics_path)
        if seed is None:
            raise ValueError(f"Cannot identify training seed for {metrics_path}")
        seed = int(seed)
        if seed in metrics_by_seed:
            raise ValueError(f"Duplicate seed {seed} in {summary_path}")
        metrics_by_seed[seed] = _load_json(metrics_path)
        manifests_by_seed[seed] = manifest
    return metrics_by_seed, manifests_by_seed


def _paired_summary(values: np.ndarray) -> dict[str, float]:
    result = {
        "n_seeds": float(values.size),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
    }
    if values.size > 1:
        critical = float(t.ppf(0.975, df=values.size - 1))
        half_width = critical * result["std"] / np.sqrt(values.size)
        result["ci95_low"] = float(result["mean"] - half_width)
        result["ci95_high"] = float(result["mean"] + half_width)
    return result


def _validate_pairing(reference: dict[int, dict], candidate: dict[int, dict]) -> list[int]:
    if set(reference) != set(candidate):
        raise ValueError(
            f"Seed sets differ: full={sorted(reference)}, ablation={sorted(candidate)}"
        )
    for seed in reference:
        for field in (
            "source_split",
            "target_split",
            "split_seed",
            "source_sample_ids",
            "target_sample_ids",
            "evaluation_protocol_hash",
        ):
            if reference[seed].get(field) != candidate[seed].get(field):
                raise ValueError(f"Seed {seed} differs in locked evaluation field: {field}")
    return sorted(reference)


def main() -> None:
    args = parse_args()
    reference_metrics, reference_manifests = _seed_records(Path(args.reference_summary))
    metric_names = list(args.metrics or DEFAULT_METRICS)
    variants: dict[str, Path] = {}
    for entry in args.ablation_summaries:
        if "=" not in entry:
            raise ValueError(f"Expected ablation_id=summary_path, got: {entry}")
        name, raw_path = entry.split("=", 1)
        if not name or name in variants:
            raise ValueError(f"Invalid or duplicate ablation id: {name!r}")
        variants[name] = Path(raw_path)

    rows: list[dict] = []
    payload: dict[str, dict] = {}
    for variant, summary_path in variants.items():
        candidate_metrics, candidate_manifests = _seed_records(summary_path)
        seeds = _validate_pairing(reference_manifests, candidate_manifests)
        payload[variant] = {}
        for metric in metric_names:
            if any(metric not in reference_metrics[seed] or metric not in candidate_metrics[seed] for seed in seeds):
                continue
            full = np.asarray([reference_metrics[seed][metric] for seed in seeds], dtype=np.float64)
            ablated = np.asarray([candidate_metrics[seed][metric] for seed in seeds], dtype=np.float64)
            if not np.all(np.isfinite(full)) or not np.all(np.isfinite(ablated)):
                continue
            difference = _paired_summary(ablated - full)
            record = {
                "seeds": seeds,
                "full_mean": float(full.mean()),
                "ablation_mean": float(ablated.mean()),
                "ablation_minus_full": difference,
            }
            payload[variant][metric] = record
            rows.append(
                {
                    "ablation": variant,
                    "metric": metric,
                    "n_seeds": len(seeds),
                    "full_mean": record["full_mean"],
                    "ablation_mean": record["ablation_mean"],
                    "ablation_minus_full_mean": difference["mean"],
                    "ablation_minus_full_std": difference["std"],
                    "ablation_minus_full_ci95_low": difference.get("ci95_low", ""),
                    "ablation_minus_full_ci95_high": difference.get("ci95_high", ""),
                }
            )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        output_dir / "ablation_comparison.json",
        {
            "difference_definition": "ablation_minus_full, paired by training seed",
            "reference_summary": args.reference_summary,
            "comparisons": payload,
        },
    )
    fields = [
        "ablation", "metric", "n_seeds", "full_mean", "ablation_mean",
        "ablation_minus_full_mean", "ablation_minus_full_std",
        "ablation_minus_full_ci95_low", "ablation_minus_full_ci95_high",
    ]
    with (output_dir / "ablation_comparison.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Compared {len(variants)} ablations; saved to {output_dir}")


if __name__ == "__main__":
    main()
