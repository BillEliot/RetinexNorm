"""Evaluate a locked external acquisition domain without using it for model fitting.

This entry point reuses the audited unpaired metrics in ``scripts/evaluate.py``
while keeping external and internal-reference grouping rules separate.
"""

import argparse
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.utils.data import DataLoader

from data.dataset import SingleDomainDataset
from data.splitting import split_group_key
from models.checkpoint import load_retinexnorm_model
from scripts.evaluate import run_evaluation
from utils.config import load_config
from utils.reproducibility import canonical_json_hash, seed_everything, stable_sample_id, write_json


GROUP_UNITS = ("file", "parent", "stem_prefix", "regex")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Locked external-domain evaluation for RetinexNorm",
    )
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--external_dir", required=True)
    parser.add_argument("--external_name", default="TongeImageDataset")
    parser.add_argument("--reference_target_dir", default=None)
    parser.add_argument("--reference_target_split", default=None, choices=["train", "val", "test", "all"])
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--external_group_unit", required=True, choices=GROUP_UNITS)
    parser.add_argument("--external_group_regex", default=None)
    parser.add_argument("--max_pixels_per_image", type=int, default=2048)
    parser.add_argument("--min_mask_l", type=float, default=None)
    parser.add_argument("--bootstrap_samples", type=int, default=None)
    parser.add_argument("--bootstrap_seed", type=int, default=None)
    parser.add_argument("--permutation_samples", type=int, default=None)
    parser.add_argument("--include_paths", action="store_true")
    parser.add_argument("--compute_fid", action="store_true")
    parser.add_argument(
        "--confirm_segmented",
        action="store_true",
        help="Confirm that images use the same tongue segmentation/background convention as the internal data.",
    )
    parser.add_argument(
        "--allow_non_test_reference",
        action="store_true",
        help="Exploratory only: allow a reference target split other than the locked test split.",
    )
    return parser.parse_args()


def _slug(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return cleaned.strip("._") or "external_dataset"


def _default_output_dir(checkpoint_path: Path, external_name: str) -> Path:
    run_dir = checkpoint_path.parent.parent if checkpoint_path.parent.name == "checkpoints" else checkpoint_path.parent
    return run_dir / "external_eval" / _slug(external_name)


def _group_keys(paths: list[Path], unit: str, regex: str | None) -> list[str]:
    return [split_group_key(path, unit, regex) for path in paths]


def _selected_summary(results: dict[str, float]) -> dict[str, object]:
    metric_names = (
        "group_balanced_input_output_masked_ssim",
        "group_balanced_input_output_masked_rgb_l1",
        "group_balanced_input_output_chroma_gradient_l1",
        "group_balanced_input_output_masked_delta_e00",
        "source_to_target_group_balanced_lab_wasserstein_avg",
        "output_to_target_group_balanced_lab_wasserstein_avg",
        "improvement_group_balanced_lab_wasserstein_avg",
        "source_to_target_group_balanced_lab_js_distance_avg",
        "output_to_target_group_balanced_lab_js_distance_avg",
        "improvement_group_balanced_lab_js_distance_avg",
        "source_to_target_group_balanced_lab_centroid_delta_e00",
        "output_to_target_group_balanced_lab_centroid_delta_e00",
        "improvement_group_balanced_lab_centroid_delta_e00",
        "source_to_target_group_balanced_lab_feature_energy_distance",
        "output_to_target_group_balanced_lab_feature_energy_distance",
        "improvement_group_balanced_lab_feature_energy_distance",
    )
    return {
        "study_role": "external_standard_device_safety_and_cross_device_harmonization",
        "interpretation": {
            "input_output": (
                "External-device change and structure safety. SSIM and chroma-gradient preservation are safety "
                "endpoints; Delta-E is descriptive because a different standard device may require harmonization."
            ),
            "source_to_target": "Original external-device distribution versus locked internal target-test reference.",
            "output_to_target": "Normalized external-device distribution versus locked internal target-test reference.",
            "improvement": "Distribution-gap reduction; positive values favor normalization.",
        },
        "selected_metrics": {name: results[name] for name in metric_names if name in results},
    }


def main() -> None:
    args = parse_args()
    if not args.confirm_segmented:
        raise ValueError(
            "External ROI metrics require the same segmented tongue/background convention as training. "
            "Inspect preprocessing, then rerun with --confirm_segmented."
        )
    if args.external_group_unit == "regex" and not args.external_group_regex:
        raise ValueError("--external_group_regex is required when --external_group_unit=regex")

    config_path = Path(args.config)
    config = load_config(config_path)

    data_cfg = config["data"]
    split_cfg = data_cfg.get("split", {})
    evaluation_cfg = config.get("evaluation", {})
    reference_split = args.reference_target_split or split_cfg.get("target_eval_split", "test")
    if reference_split != "test" and not args.allow_non_test_reference:
        raise ValueError(
            "Confirmatory external evaluation must use the locked target test split. "
            "Use --allow_non_test_reference only for explicitly exploratory analyses."
        )

    bootstrap_samples = args.bootstrap_samples or int(evaluation_cfg.get("bootstrap_samples", 5000))
    bootstrap_seed = args.bootstrap_seed or int(evaluation_cfg.get("bootstrap_seed", 2026))
    permutation_samples = args.permutation_samples or int(evaluation_cfg.get("permutation_samples", 10000))
    min_mask_l = args.min_mask_l
    if min_mask_l is None:
        min_mask_l = float(data_cfg.get("mask_min_l", 5.0))

    external_dir = Path(args.external_dir).resolve()
    reference_dir = Path(args.reference_target_dir or data_cfg["target_dir"]).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    if external_dir == reference_dir:
        raise ValueError("External and internal reference directories must be different.")
    for label, path in (
        ("external_dir", external_dir),
        ("reference_target_dir", reference_dir),
        ("checkpoint", checkpoint_path),
    ):
        if not path.exists():
            raise FileNotFoundError(f"{label} does not exist: {path}")

    output_dir = Path(args.output_dir) if args.output_dir else _default_output_dir(checkpoint_path, args.external_name)
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    split_ratios = tuple(split_cfg.get("ratios", [0.8, 0.1, 0.1]))
    split_seed = int(split_cfg.get("seed", 42))
    reference_group_unit = split_cfg.get("unit", "file")
    reference_group_regex = split_cfg.get("group_regex")
    common_dataset_kwargs = {
        "image_size": int(data_cfg["image_size"]),
        "split_ratios": split_ratios,
        "split_seed": split_seed,
        "resize_mode": data_cfg.get("resize_mode", "letterbox"),
        "mask_min_l": min_mask_l,
        "background_rgb_threshold": data_cfg.get("background_rgb_threshold", 5),
    }
    external_dataset = SingleDomainDataset(
        str(external_dir),
        split="all",
        split_unit=args.external_group_unit,
        split_group_regex=args.external_group_regex,
        **common_dataset_kwargs,
    )
    reference_dataset = SingleDomainDataset(
        str(reference_dir),
        split=reference_split,
        split_unit=reference_group_unit,
        split_group_regex=reference_group_regex,
        **common_dataset_kwargs,
    )
    external_groups = _group_keys(
        external_dataset.image_paths,
        args.external_group_unit,
        args.external_group_regex,
    )
    reference_groups = _group_keys(
        reference_dataset.image_paths,
        reference_group_unit,
        reference_group_regex,
    )
    if len(set(external_groups)) < 2:
        raise ValueError(
            "External grouping produced fewer than two groups. Use patient/acquisition IDs when available; "
            "otherwise explicitly use --external_group_unit file and report image-level inference."
        )
    if args.external_group_unit == "file":
        print("WARNING: patient IDs are unavailable; external uncertainty will be image-level, not patient-level.")

    num_workers = args.num_workers
    if num_workers is None:
        num_workers = int(config.get("training", {}).get("num_workers", 4))
    external_loader = DataLoader(
        external_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    reference_loader = DataLoader(
        reference_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    seed_everything(bootstrap_seed, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"External evaluation on: {device}")
    print(
        f"External: {len(external_dataset)} images / {len(set(external_groups))} groups | "
        f"reference target-{reference_split}: {len(reference_dataset)} images / {len(set(reference_groups))} groups"
    )
    model, checkpoint = load_retinexnorm_model(config, checkpoint_path, device)
    results = run_evaluation(
        model=model,
        source_loader=external_loader,
        target_loader=reference_loader,
        device=device,
        output_dir=output_dir,
        split_unit=args.external_group_unit,
        split_group_regex=args.external_group_regex,
        target_split_unit=reference_group_unit,
        target_split_group_regex=reference_group_regex,
        max_pixels_per_image=args.max_pixels_per_image,
        min_mask_l=min_mask_l,
        include_paths=args.include_paths,
        compute_fid_metric=args.compute_fid,
        bootstrap_samples=bootstrap_samples,
        bootstrap_seed=bootstrap_seed,
        permutation_samples=permutation_samples,
    )
    write_json(output_dir / "metrics.json", results)
    write_json(output_dir / "external_summary.json", _selected_summary(results))

    manifest: dict[str, object] = {
        "study_role": "external_standard_device_safety_and_cross_device_harmonization",
        "external_dataset_name": args.external_name,
        "external_acquisition": "different_standard_tongue_device",
        "paired_mobile_standard_images": False,
        "phenotype_labels_available": False,
        "confirmatory_correction_accuracy_supported": False,
        "config_hash": canonical_json_hash(config),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_schema_version": checkpoint.get("schema_version", 1),
        "source_split": "external_all",
        "target_split": reference_split,
        "split_seed": split_seed,
        "external_group_unit": args.external_group_unit,
        "external_group_regex": args.external_group_regex,
        "reference_group_unit": reference_group_unit,
        "reference_group_regex": reference_group_regex,
        "external_patient_level_inference": args.external_group_unit != "file",
        "bootstrap_samples": bootstrap_samples,
        "bootstrap_seed": bootstrap_seed,
        "permutation_samples": permutation_samples,
        "source_sample_ids": [
            stable_sample_id(path.relative_to(external_dataset.image_dir))
            for path in external_dataset.image_paths
        ],
        "target_sample_ids": [
            stable_sample_id(path.relative_to(reference_dataset.image_dir))
            for path in reference_dataset.image_paths
        ],
        "limitations": [
            "No paired mobile/standard acquisition is available, so per-image correction accuracy is not estimable.",
            "Unknown clinical labels prevent disease-stratified effectiveness and labeled semantic-preservation tests.",
            "Distribution alignment is confounded by population and acquisition-device differences and is secondary.",
        ],
    }
    if args.include_paths:
        manifest["source_paths"] = [str(path) for path in external_dataset.image_paths]
        manifest["target_paths"] = [str(path) for path in reference_dataset.image_paths]
    manifest["manifest_hash"] = canonical_json_hash(manifest)
    write_json(output_dir / "evaluation_manifest.json", manifest)

    print("\n=== External Evaluation Summary ===")
    for name, value in _selected_summary(results)["selected_metrics"].items():
        print(f"  {name}: {value:.4f}")
    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()
