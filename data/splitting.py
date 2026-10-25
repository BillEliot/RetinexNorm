"""Shared image discovery and deterministic patient-level splitting."""

import random
import re
from pathlib import Path


VALID_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
VALID_SPLITS = {"train", "val", "test", "all"}
VALID_SPLIT_UNITS = {"file", "parent", "stem_prefix", "regex"}


def scan_image_directory(directory: Path) -> list[Path]:
    """Recursively discover supported image files in stable order."""

    if not directory.exists():
        return []
    return sorted(
        path for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in VALID_IMAGE_EXTENSIONS
    )


def split_group_key(path: Path | str, split_unit: str, group_regex: str | None) -> str:
    """Return the subject/acquisition key used for leakage-safe splitting."""

    item = Path(path)
    if split_unit not in VALID_SPLIT_UNITS:
        raise ValueError(f"split_unit must be one of {sorted(VALID_SPLIT_UNITS)}, got: {split_unit}")
    if split_unit == "parent":
        return item.parent.name
    if split_unit == "stem_prefix":
        return item.stem.split("_")[0].split("-")[0]
    if split_unit == "regex":
        if not group_regex:
            raise ValueError("group_regex is required when split_unit='regex'")
        match = re.search(group_regex, item.as_posix())
        if match is None:
            raise ValueError(f"Path does not match group_regex: {item}")
        return match.group(1) if match.groups() else match.group(0)
    return item.as_posix()


def split_image_paths(
    paths: list[Path],
    split: str,
    split_ratios: tuple[float, float, float],
    split_seed: int,
    split_unit: str,
    group_regex: str | None,
) -> list[Path]:
    """Select one deterministic split while keeping each group intact."""

    if split not in VALID_SPLITS:
        raise ValueError(f"split must be one of {sorted(VALID_SPLITS)}, got: {split}")
    if split_unit not in VALID_SPLIT_UNITS:
        raise ValueError(f"split_unit must be one of {sorted(VALID_SPLIT_UNITS)}, got: {split_unit}")
    if split_unit == "regex" and not group_regex:
        raise ValueError("group_regex is required when split_unit='regex'")
    if split == "all":
        return sorted(paths)
    if len(split_ratios) != 3 or any(ratio < 0 for ratio in split_ratios):
        raise ValueError("split_ratios must contain three non-negative values")
    ratio_sum = sum(split_ratios)
    if ratio_sum <= 0:
        raise ValueError("split_ratios must sum to a positive value")

    groups: dict[str, list[Path]] = {}
    for path in paths:
        key = split_group_key(path, split_unit, group_regex)
        groups.setdefault(key, []).append(path)
    grouped_paths = list(groups.values())
    random.Random(split_seed).shuffle(grouped_paths)

    train_end = int(len(grouped_paths) * split_ratios[0] / ratio_sum)
    val_end = train_end + int(len(grouped_paths) * split_ratios[1] / ratio_sum)
    if split == "train":
        selected_groups = grouped_paths[:train_end]
    elif split == "val":
        selected_groups = grouped_paths[train_end:val_end]
    else:
        selected_groups = grouped_paths[val_end:]
    return sorted(path for group in selected_groups for path in group)


def build_split_map(
    paths: list[Path],
    split_ratios: tuple[float, float, float],
    split_seed: int,
    split_unit: str,
    group_regex: str | None,
) -> dict[str, list[Path]]:
    """Return train/validation/test partitions produced by the shared splitter."""

    return {
        split: split_image_paths(
            paths, split, split_ratios, split_seed, split_unit, group_regex
        )
        for split in ("train", "val", "test")
    }
