"""Audit image integrity, grouped splits, and duplicate leakage before training."""

import argparse
import hashlib
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from PIL import Image

from data.splitting import build_split_map, scan_image_directory, split_group_key
from utils.config import load_config
from utils.reproducibility import canonical_json_hash, stable_sample_id, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit RetinexNorm datasets")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", default="outputs/data_audit.json")
    parser.add_argument("--hash_files", action="store_true", help="Detect exact duplicate image content.")
    parser.add_argument(
        "--include_paths",
        action="store_true",
        help="Include relative image paths in the JSON report for local duplicate cleanup.",
    )
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_domain(
    directory: Path,
    paths: list[Path],
    split_map: dict[str, list[Path]],
    split_unit: str,
    group_regex: str | None,
) -> tuple[dict, list[str]]:
    corrupt: list[str] = []
    widths: list[int] = []
    heights: list[int] = []
    for path in paths:
        try:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                width, height = image.size
            widths.append(width)
            heights.append(height)
        except Exception:
            corrupt.append(stable_sample_id(path.relative_to(directory)))

    groups = {split_group_key(path, split_unit, group_regex) for path in paths}
    aspect_ratios = [width / height for width, height in zip(widths, heights) if height > 0]
    report = {
        "images": len(paths),
        "groups": len(groups),
        "corrupt_images": len(corrupt),
        "width_min": min(widths) if widths else None,
        "width_max": max(widths) if widths else None,
        "height_min": min(heights) if heights else None,
        "height_max": max(heights) if heights else None,
        "aspect_ratio_min": min(aspect_ratios) if aspect_ratios else None,
        "aspect_ratio_max": max(aspect_ratios) if aspect_ratios else None,
        "split_images": {name: len(items) for name, items in split_map.items()},
        "split_groups": {
            name: len({split_group_key(path, split_unit, group_regex) for path in items})
            for name, items in split_map.items()
        },
    }
    return report, corrupt



if __name__ == "__main__":
    args = parse_args()
    config = load_config(args.config)
    source_dir = Path(config["data"]["source_dir"])
    target_dir = Path(config["data"]["target_dir"])
    split_cfg = config["data"].get("split", {})
    ratios = tuple(split_cfg.get("ratios", [0.8, 0.1, 0.1]))
    seed = int(split_cfg.get("seed", 42))
    split_unit = split_cfg.get("unit", "file")
    group_regex = split_cfg.get("group_regex")

    source_paths = scan_image_directory(source_dir)
    target_paths = scan_image_directory(target_dir)
    source_splits = build_split_map(source_paths, ratios, seed, split_unit, group_regex)
    target_splits = build_split_map(target_paths, ratios, seed, split_unit, group_regex)
    source_report, source_corrupt = inspect_domain(
        source_dir, source_paths, source_splits, split_unit, group_regex
    )
    target_report, target_corrupt = inspect_domain(
        target_dir, target_paths, target_splits, split_unit, group_regex
    )

    report = {
        "config_hash": canonical_json_hash(config),
        "split_seed": seed,
        "split_ratios": ratios,
        "split_unit": split_unit,
        "source": source_report,
        "target": target_report,
        "corrupt_source_ids": source_corrupt,
        "corrupt_target_ids": target_corrupt,
        "notes": [
            "Disease/healthy and acquisition-site stratification cannot be audited without a metadata table.",
            "All reported identifiers are one-way path hashes; raw patient folder names are not exported.",
        ],
    }

    if args.hash_files:
        content_to_entries: dict[str, list[dict[str, str]]] = {}
        for domain, directory, split_map in (
            ("source", source_dir, source_splits),
            ("target", target_dir, target_splits),
        ):
            for split, paths in split_map.items():
                for path in paths:
                    relative_path = path.relative_to(directory)
                    entry = {
                        "domain": domain,
                        "split": split,
                        "sample_id": stable_sample_id(relative_path),
                    }
                    if args.include_paths:
                        entry["relative_path"] = relative_path.as_posix()
                    content_to_entries.setdefault(file_sha256(path), []).append(entry)
        duplicates = [entries for entries in content_to_entries.values() if len(entries) > 1]
        cross_split = [
            entries
            for entries in duplicates
            if len({(item["domain"], item["split"]) for item in entries}) > 1
        ]
        report["exact_duplicate_sets"] = len(duplicates)
        report["cross_domain_or_split_duplicate_sets"] = len(cross_split)
        report["duplicate_examples"] = cross_split[:100]
        if args.include_paths:
            report["notes"].append(
                "Relative paths were included by explicit request; treat this report as sensitive metadata."
            )

    report["audit_hash"] = canonical_json_hash(report)
    write_json(args.output, report)
    print(f"Source: {source_report['images']} images / {source_report['groups']} groups")
    print(f"Target: {target_report['images']} images / {target_report['groups']} groups")
    print(f"Corrupt images: {len(source_corrupt) + len(target_corrupt)}")
    if args.hash_files:
        print(f"Cross-domain/split exact duplicate sets: {report['cross_domain_or_split_duplicate_sets']}")
    print(f"Audit saved to: {args.output}")
