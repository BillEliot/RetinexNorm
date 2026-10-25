"""Run RetinexNorm inference and save corrected images without evaluation."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.dataset import SingleDomainDataset
from models.checkpoint import load_retinexnorm_model
from utils.color_space import denormalize_lab, lab_to_rgb
from utils.config import load_config
from utils.reproducibility import (
    canonical_json_hash,
    collect_environment,
    seed_everything,
    stable_sample_id,
    write_json,
)


IMAGE_SAVE_FORMATS: dict[str, tuple[str, dict[str, Any]]] = {
    ".jpg": ("JPEG", {"quality": 95, "subsampling": 0}),
    ".jpeg": ("JPEG", {"quality": 95, "subsampling": 0}),
    ".png": ("PNG", {}),
    ".bmp": ("BMP", {}),
    ".tif": ("TIFF", {}),
    ".tiff": ("TIFF", {}),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate RetinexNorm-corrected images; no evaluation metrics are computed."
    )
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--input_dir",
        default=None,
        help="Images to normalize. Defaults to data.source_dir in the config.",
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Inference artifact directory. Defaults to <run_dir>/inference.",
    )
    parser.add_argument(
        "--split",
        default="all",
        choices=["train", "val", "test", "all"],
        help="Optional deterministic subset. Generic deployment inference normally uses all.",
    )
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--overwrite_output",
        action="store_true",
        help="Replace existing destination images from an intentional rerun.",
    )
    parser.add_argument(
        "--include_paths",
        action="store_true",
        help="Include potentially identifying absolute paths in the inference manifest.",
    )
    return parser.parse_args()


def _default_output_dir(checkpoint_path: Path) -> Path:
    if checkpoint_path.parent.name == "checkpoints":
        run_dir = checkpoint_path.parent.parent
    else:
        run_dir = checkpoint_path.parent
    return run_dir / "inference"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ensure_output_outside_input(input_dir: Path, image_output_dir: Path) -> None:
    try:
        image_output_dir.relative_to(input_dir)
    except ValueError:
        return
    raise ValueError(
        "The inference image directory must not be inside the input tree; "
        "otherwise later dataset scans can ingest generated images."
    )


def _build_output_map(
    image_paths: list[Path],
    input_dir: Path,
    image_output_dir: Path,
) -> dict[Path, Path]:
    """Map inputs to outputs while preserving directories, names, and suffixes."""

    output_map: dict[Path, Path] = {}
    destinations: dict[str, Path] = {}
    for raw_path in image_paths:
        input_path = raw_path.resolve()
        try:
            relative_path = input_path.relative_to(input_dir)
        except ValueError as exc:
            raise ValueError(f"Input image is outside input_dir: {input_path}") from exc
        output_path = image_output_dir / relative_path
        collision_key = str(output_path).casefold()
        previous = destinations.get(collision_key)
        if previous is not None:
            raise ValueError(
                "Two inputs map to the same destination: "
                f"{previous} and {input_path}. Rename one input before inference."
            )
        destinations[collision_key] = input_path
        output_map[input_path] = output_path
    return output_map


def _save_image_atomic(rgb: np.ndarray, output_path: Path) -> None:
    format_spec = IMAGE_SAVE_FORMATS.get(output_path.suffix.lower())
    if format_spec is None:
        raise ValueError(f"Unsupported output image suffix: {output_path.suffix}")
    image_format, save_options = format_spec
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f".{output_path.name}.tmp")
    image_array = np.rint(rgb * 255.0).clip(0, 255).astype(np.uint8)
    try:
        Image.fromarray(image_array).save(
            temporary_path,
            format=image_format,
            **save_options,
        )
        temporary_path.replace(output_path)
    finally:
        temporary_path.unlink(missing_ok=True)


@torch.inference_mode()
def run_inference(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    output_map: dict[Path, Path],
) -> list[dict[str, str]]:
    """Normalize every loader image and write it to its preflighted destination."""

    records: list[dict[str, str]] = []
    for batch in tqdm(loader, desc="Normalizing images"):
        normalized_lab = model(batch["lab"].to(device))["normalized"]
        output_rgb = lab_to_rgb(denormalize_lab(normalized_lab)).clamp(0, 1)
        output_rgb_np = output_rgb.cpu().numpy().transpose(0, 2, 3, 1)

        for index, raw_path in enumerate(batch["path"]):
            input_path = Path(raw_path).resolve()
            output_path = output_map[input_path]
            _save_image_atomic(output_rgb_np[index], output_path)
            records.append(
                {
                    "sample_id": stable_sample_id(
                        input_path.relative_to(loader.dataset.image_dir.resolve())
                    ),
                    "output_path": output_path.as_posix(),
                }
            )
    return records


def main() -> None:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch_size must be positive")
    if args.num_workers is not None and args.num_workers < 0:
        raise ValueError("--num_workers cannot be negative")

    config_path = Path(args.config).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    for label, path in (("config", config_path), ("checkpoint", checkpoint_path)):
        if not path.is_file():
            raise FileNotFoundError(f"{label} file does not exist: {path}")
    config: dict[str, Any] = load_config(config_path)

    data_cfg = config["data"]
    split_cfg = data_cfg.get("split", {})
    input_dir = Path(args.input_dir or data_cfg["source_dir"]).resolve()
    if not input_dir.is_dir():
        raise FileNotFoundError(f"input_dir does not exist: {input_dir}")
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else _default_output_dir(checkpoint_path).resolve()
    )
    image_output_dir = output_dir / "normalized_images" / args.split
    _ensure_output_outside_input(input_dir, image_output_dir)

    seed = args.seed
    if seed is None:
        seed = int(config.get("training", {}).get("seed", 42))
    seed_everything(seed, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = SingleDomainDataset(
        image_dir=str(input_dir),
        image_size=int(data_cfg["image_size"]),
        split=args.split,
        split_ratios=tuple(split_cfg.get("ratios", (0.8, 0.1, 0.1))),
        split_seed=int(split_cfg.get("seed", 42)),
        split_unit=split_cfg.get("unit", "file"),
        split_group_regex=split_cfg.get("group_regex"),
        resize_mode=data_cfg.get("resize_mode", "letterbox"),
        mask_min_l=float(data_cfg.get("mask_min_l", 5.0)),
        background_rgb_threshold=int(data_cfg.get("background_rgb_threshold", 5)),
    )
    output_map = _build_output_map(dataset.image_paths, input_dir, image_output_dir)
    expected_outputs = {str(path.resolve()).casefold() for path in output_map.values()}
    unexpected_outputs = (
        [
            path
            for path in image_output_dir.rglob("*")
            if (
                path.is_file()
                and path.suffix.lower() in IMAGE_SAVE_FORMATS
                and str(path.resolve()).casefold() not in expected_outputs
            )
        ]
        if image_output_dir.exists()
        else []
    )
    if unexpected_outputs:
        raise FileExistsError(
            "The split output tree contains files outside this inference selection; first: "
            f"{unexpected_outputs[0]}. Use a fresh --output_dir to avoid mixing runs."
        )
    existing_outputs = [path for path in output_map.values() if path.exists()]
    if existing_outputs and not args.overwrite_output:
        raise FileExistsError(
            f"{len(existing_outputs)} destination image(s) already exist; first: "
            f"{existing_outputs[0]}. Use --overwrite_output only for an intentional rerun."
        )

    num_workers = args.num_workers
    if num_workers is None:
        num_workers = int(config.get("training", {}).get("num_workers", 4))
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    print(f"Inference on: {device}")
    print(f"Input: {len(dataset)} images from {input_dir} | split: {args.split}")
    print(f"Output: {image_output_dir}")
    model, checkpoint = load_retinexnorm_model(config, checkpoint_path, device)
    records = run_inference(model, loader, device, output_map)

    manifest: dict[str, Any] = {
        "study_role": "image_generation_only_no_quantitative_evaluation",
        "metrics_computed": False,
        "config_hash": canonical_json_hash(config),
        "checkpoint_sha256": _sha256_file(checkpoint_path),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_schema_version": checkpoint.get("schema_version", 1),
        "input_split": args.split,
        "split_seed": int(split_cfg.get("seed", 42)),
        "split_unit": split_cfg.get("unit", "file"),
        "n_images": len(records),
        "image_size": int(data_cfg["image_size"]),
        "resize_mode": data_cfg.get("resize_mode", "letterbox"),
        "native_resolution_preserved": False,
        "output_format": "preserve_input_extension",
        "output_tree": f"normalized_images/{args.split}",
        "sample_ids": [record["sample_id"] for record in records],
    }
    if args.include_paths:
        manifest["config_path"] = str(config_path)
        manifest["checkpoint_path"] = str(checkpoint_path)
        manifest["input_dir"] = str(input_dir)
        manifest["outputs"] = records
    manifest["manifest_hash"] = canonical_json_hash(manifest)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / f"inference_manifest_{args.split}.json"
    write_json(manifest_path, manifest)
    write_json(output_dir / "environment.json", collect_environment())
    print(f"Saved {len(records)} normalized image(s) with original suffixes.")
    print(f"Inference manifest: {manifest_path}")


if __name__ == "__main__":
    main()
