"""Configuration inheritance and locked one-factor ablation validation."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


ABLATION_SPECS: dict[str, dict[str, Any]] = {
    "full_k5": {},
    "no_adversarial": {
        "training.lambda_adversarial": 0.0,
        "training.use_adversarial": False,
    },
    "no_color_statistics": {"training.lambda_color": 0.0},
    "no_target_identity": {"training.lambda_identity": 0.0},
    "no_chroma_structure": {"training.lambda_chroma_structure": 0.0},
    "no_diversity": {"training.lambda_diversity": 0.0},
    "no_proximal_net": {"model.use_proximal_net": False},
    "unroll_k3": {"model.num_unroll_steps": 3},
    "unroll_k7": {"model.num_unroll_steps": 7},
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _load_config(path: Path, stack: tuple[Path, ...]) -> dict[str, Any]:
    resolved = path.resolve()
    if resolved in stack:
        chain = " -> ".join(str(item) for item in (*stack, resolved))
        raise ValueError(f"Cyclic config inheritance: {chain}")
    if not resolved.is_file():
        raise FileNotFoundError(f"Config file does not exist: {resolved}")
    with resolved.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if not isinstance(payload, dict):
        raise TypeError(f"Top-level YAML must be a mapping: {resolved}")
    base_reference = payload.pop("_base_", None)
    if base_reference is None:
        return payload
    if not isinstance(base_reference, str) or not base_reference.strip():
        raise TypeError(f"_base_ must be one non-empty path string: {resolved}")
    base_path = (resolved.parent / base_reference).resolve()
    base = _load_config(base_path, (*stack, resolved))
    return _deep_merge(base, payload)


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(value, dict):
        flattened: dict[str, Any] = {}
        for key in sorted(value):
            path = f"{prefix}.{key}" if prefix else str(key)
            flattened.update(_flatten(value[key], path))
        return flattened
    return {prefix: value}


def config_differences(
    reference: dict[str, Any],
    candidate: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Return leaf-level changes, excluding descriptive experiment metadata."""

    reference_flat = {
        key: value for key, value in _flatten(reference).items()
        if not key.startswith("experiment.") and key != "experiment"
    }
    candidate_flat = {
        key: value for key, value in _flatten(candidate).items()
        if not key.startswith("experiment.") and key != "experiment"
    }
    missing = object()
    differences: dict[str, dict[str, Any]] = {}
    for key in sorted(set(reference_flat) | set(candidate_flat)):
        before = reference_flat.get(key, missing)
        after = candidate_flat.get(key, missing)
        if before != after:
            differences[key] = {
                "reference": None if before is missing else before,
                "ablation": None if after is missing else after,
            }
    return differences


def validate_ablation_config(config: dict[str, Any], path: str | Path) -> dict[str, Any] | None:
    experiment = config.get("experiment")
    if not isinstance(experiment, dict) or experiment.get("family") != "retinex_ablation":
        return None
    ablation_id = experiment.get("id")
    if ablation_id not in ABLATION_SPECS:
        raise ValueError(f"Unknown retinex ablation id: {ablation_id!r}")
    reference_value = experiment.get("reference_config")
    if not isinstance(reference_value, str) or not reference_value:
        raise ValueError("Ablation experiment.reference_config is required")
    config_path = Path(path).resolve()
    reference_path = (config_path.parent / reference_value).resolve()
    reference = _load_config(reference_path, ())
    differences = config_differences(reference, config)
    expected = ABLATION_SPECS[ablation_id]
    if set(differences) != set(expected):
        unexpected = sorted(set(differences) - set(expected))
        missing = sorted(set(expected) - set(differences))
        raise ValueError(
            f"Ablation {ablation_id!r} is not single-factor locked; "
            f"unexpected changes={unexpected}, missing changes={missing}"
        )
    wrong_values = {
        key: {"expected": expected[key], "actual": differences[key]["ablation"]}
        for key in expected
        if differences[key]["ablation"] != expected[key]
    }
    if wrong_values:
        raise ValueError(f"Ablation {ablation_id!r} has wrong override values: {wrong_values}")
    return {
        "family": "retinex_ablation",
        "id": ablation_id,
        "reference_config": str(reference_path),
        "changes": differences,
    }


def normalized_multiseed_config(config: dict[str, Any]) -> dict[str, Any]:
    """Remove only intentional run-specific fields before protocol hashing."""

    normalized = deepcopy(config)
    normalized.setdefault("training", {})["seed"] = "MULTISEED"
    logging = normalized.setdefault("logging", {})
    if "output_dir" in logging:
        logging["output_dir"] = "RUN_SPECIFIC"
    if "checkpoint_dir" in logging:
        logging["checkpoint_dir"] = "RUN_SPECIFIC"
    return normalized


def load_config(path: str | Path) -> dict[str, Any]:
    """Load YAML with optional `_base_` inheritance and validate ablations."""

    config_path = Path(path).resolve()
    config = _load_config(config_path, ())
    validate_ablation_config(config, config_path)
    return config
