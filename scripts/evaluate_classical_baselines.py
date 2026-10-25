"""Fit and evaluate classical baselines without target-test leakage."""

import argparse
import hashlib
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.dataset import SingleDomainDataset
from models.baselines import GlobalLabAffineBaseline, LabQuantileBaseline
from scripts.evaluate import run_evaluation
from utils.config import load_config
from utils.reproducibility import canonical_json_hash, seed_everything, stable_sample_id, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate classical Lab baselines")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output_dir", default="outputs/classical_baselines")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--fit_pixels_per_image", type=int, default=256)
    parser.add_argument("--quantiles", type=int, default=257)
    parser.add_argument("--bootstrap_samples", type=int, default=None)
    parser.add_argument("--permutation_samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


@torch.no_grad()
def collect_fit_pixels(loader: DataLoader, max_pixels_per_image: int) -> np.ndarray:
    samples = []
    for batch in tqdm(loader, desc="Fitting baseline statistics"):
        lab = batch["lab"]
        mask = batch["mask"][:, 0] > 0.5
        for index in range(lab.shape[0]):
            pixels = lab[index, :, mask[index]].T
            if len(pixels) > max_pixels_per_image:
                indices = torch.linspace(0, len(pixels) - 1, max_pixels_per_image).long()
                pixels = pixels[indices]
            samples.append(pixels.numpy())
    return np.concatenate(samples, axis=0)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sample_ids(dataset: SingleDomainDataset) -> list[str]:
    return [stable_sample_id(path.relative_to(dataset.image_dir)) for path in dataset.image_paths]


def validate_split_contract(split_cfg: dict) -> None:
    required = {"source_train_split": "train", "target_train_split": "train", "target_eval_split": "test"}
    for field, expected in required.items():
        if split_cfg.get(field, expected) != expected:
            raise ValueError(f"Classical held-out evaluation requires {field}={expected!r}")


def write_baseline_manifest(
    method_dir: Path,
    method_name: str,
    config: dict,
    evaluation_protocol: dict,
    source_train: SingleDomainDataset,
    target_train: SingleDomainDataset,
    source_test: SingleDomainDataset,
    target_test: SingleDomainDataset,
    args: argparse.Namespace,
) -> None:
    manifest = {
        "schema_version": 1,
        "artifact_type": "deterministic_classical_baseline_evaluation",
        "method": method_name,
        "config_hash": canonical_json_hash(config),
        "evaluation_protocol_hash": canonical_json_hash(evaluation_protocol),
        "source_split": "test",
        "target_split": "test",
        "split_seed": evaluation_protocol["split_seed"],
        "bootstrap_samples": evaluation_protocol["bootstrap_samples"],
        "bootstrap_seed": evaluation_protocol["bootstrap_seed"],
        "permutation_samples": evaluation_protocol["permutation_samples"],
        "source_sample_ids": sample_ids(source_test),
        "target_sample_ids": sample_ids(target_test),
        "fit_source_split": "train",
        "fit_target_split": "train",
        "fit_source_sample_ids": sample_ids(source_train),
        "fit_target_sample_ids": sample_ids(target_train),
        "evaluation_parameters": {
            "max_pixels_per_image": 2048,
            "min_mask_l": evaluation_protocol["min_mask_l"],
            "histogram_bins": 64,
            "image_size": config["data"]["image_size"],
            "resize_mode": config["data"].get("resize_mode", "letterbox"),
            "split_unit": evaluation_protocol["split_unit"],
            "split_group_regex": evaluation_protocol["split_group_regex"],
        },
        "fitting_parameters": {
            "batch_size": args.batch_size,
            "fit_pixels_per_image": args.fit_pixels_per_image,
            "quantiles": args.quantiles,
            "seed": args.seed,
            "source_fit_loader_order": "dataset_order_no_shuffle",
            "target_fit_loader_order": "dataset_order_no_shuffle",
        },
        "implementation_hashes": {
            "scripts/evaluate_classical_baselines.py": file_sha256(Path(__file__).resolve()),
            "models/baselines.py": file_sha256(PROJECT_ROOT / "models" / "baselines.py"),
            "scripts/evaluate.py": file_sha256(PROJECT_ROOT / "scripts" / "evaluate.py"),
        },
    }
    manifest["manifest_hash"] = canonical_json_hash(manifest)
    write_json(method_dir / "evaluation_manifest.json", manifest)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    evaluation_cfg = config.get("evaluation", {})
    bootstrap_samples = (
        args.bootstrap_samples
        if args.bootstrap_samples is not None
        else int(evaluation_cfg.get("bootstrap_samples", 5000))
    )
    permutation_samples = (
        args.permutation_samples
        if args.permutation_samples is not None
        else int(evaluation_cfg.get("permutation_samples", 10000))
    )
    seed_everything(args.seed, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split_cfg = config["data"].get("split", {})
    validate_split_contract(split_cfg)
    ratios = tuple(split_cfg.get("ratios", [0.8, 0.1, 0.1]))
    split_seed = int(split_cfg.get("seed", 42))
    split_unit = split_cfg.get("unit", "parent")
    group_regex = split_cfg.get("group_regex")
    mask_min_l = float(config["data"].get("mask_min_l", 5.0))
    dataset_kwargs = {
        "image_size": config["data"]["image_size"],
        "split_ratios": ratios,
        "split_seed": split_seed,
        "split_unit": split_unit,
        "split_group_regex": group_regex,
        "resize_mode": config["data"].get("resize_mode", "letterbox"),
        "mask_min_l": mask_min_l,
        "background_rgb_threshold": config["data"].get("background_rgb_threshold", 5),
    }
    source_train = SingleDomainDataset(
        config["data"]["source_dir"], split=split_cfg.get("source_train_split", "train"), **dataset_kwargs
    )
    target_train = SingleDomainDataset(
        config["data"]["target_dir"], split=split_cfg.get("target_train_split", "train"), **dataset_kwargs
    )
    source_test = SingleDomainDataset(config["data"]["source_dir"], split="test", **dataset_kwargs)
    target_test = SingleDomainDataset(
        config["data"]["target_dir"], split=split_cfg.get("target_eval_split", "test"), **dataset_kwargs
    )
    workers = int(config["training"].get("num_workers", 4))
    source_fit_loader = DataLoader(source_train, batch_size=args.batch_size, shuffle=False, num_workers=workers)
    target_fit_loader = DataLoader(target_train, batch_size=args.batch_size, shuffle=False, num_workers=workers)
    source_loader = DataLoader(source_test, batch_size=args.batch_size, shuffle=False, num_workers=workers)
    target_loader = DataLoader(target_test, batch_size=args.batch_size, shuffle=False, num_workers=workers)

    source_pixels = collect_fit_pixels(source_fit_loader, args.fit_pixels_per_image)
    target_pixels = collect_fit_pixels(target_fit_loader, args.fit_pixels_per_image)
    source_mean = torch.from_numpy(source_pixels.mean(axis=0)).float()
    source_std = torch.from_numpy(source_pixels.std(axis=0)).float()
    target_mean = torch.from_numpy(target_pixels.mean(axis=0)).float()
    target_std = torch.from_numpy(target_pixels.std(axis=0)).float()
    probabilities = np.linspace(0.0, 1.0, args.quantiles)
    source_quantiles = torch.from_numpy(np.quantile(source_pixels, probabilities, axis=0).T).float()
    target_quantiles = torch.from_numpy(np.quantile(target_pixels, probabilities, axis=0).T).float()

    baselines = {
        "global_lab_affine": GlobalLabAffineBaseline(
            source_mean, source_std, target_mean, target_std, mask_min_l
        ).to(device),
        "lab_quantile_mapping": LabQuantileBaseline(
            source_quantiles, target_quantiles, mask_min_l
        ).to(device),
    }
    output_root = Path(args.output_dir)
    comparison = {}
    evaluation_protocol = {
        "source_split": "test",
        "target_split": split_cfg.get("target_eval_split", "test"),
        "fit_source_split": split_cfg.get("source_train_split", "train"),
        "fit_target_split": split_cfg.get("target_train_split", "train"),
        "split_seed": split_seed,
        "split_ratios": ratios,
        "split_unit": split_unit,
        "split_group_regex": group_regex,
        "bootstrap_samples": bootstrap_samples,
        "bootstrap_seed": args.seed,
        "permutation_samples": permutation_samples,
        "min_mask_l": mask_min_l,
    }
    for name, model in baselines.items():
        print(f"\nEvaluating baseline: {name}")
        model.eval()
        method_dir = output_root / name
        method_dir.mkdir(parents=True, exist_ok=True)
        results = run_evaluation(
            model=model,
            source_loader=source_loader,
            target_loader=target_loader,
            device=device,
            output_dir=method_dir,
            split_unit=split_unit,
            split_group_regex=group_regex,
            max_pixels_per_image=2048,
            min_mask_l=mask_min_l,
            include_paths=False,
            compute_fid_metric=False,
            bootstrap_samples=bootstrap_samples,
            bootstrap_seed=args.seed,
            permutation_samples=permutation_samples,
        )
        write_json(method_dir / "metrics.json", results)
        write_baseline_manifest(
            method_dir=method_dir,
            method_name=name,
            config=config,
            evaluation_protocol=evaluation_protocol,
            source_train=source_train,
            target_train=target_train,
            source_test=source_test,
            target_test=target_test,
            args=args,
        )
        comparison[name] = results
    write_json(output_root / "comparison.json", comparison)
    print(f"\nBaseline comparison saved to: {output_root / 'comparison.json'}")


if __name__ == "__main__":
    main()
