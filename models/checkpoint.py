"""Checkpoint loading and migration for RetinexNorm."""

from collections import OrderedDict
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn

from models.retinex_norm import RetinexNorm


def load_checkpoint_file(checkpoint_path: str | Path, device: torch.device) -> dict[str, Any]:
    """Load trusted local checkpoints across PyTorch pre/post 2.6 APIs."""

    try:
        return torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(checkpoint_path, map_location=device)


def _to_logit(value: torch.Tensor) -> torch.Tensor:
    return torch.logit(value.clamp(1e-4, 1.0 - 1e-4))


def migrate_generator_state_dict(
    state_dict: dict[str, torch.Tensor],
) -> tuple[OrderedDict[str, torch.Tensor], bool]:
    """Migrate pre-v2 unconstrained scalar parameters to bounded logits."""

    migrated = OrderedDict(state_dict)
    changed = False
    scalar_renames = {
        "canonical_illum": "canonical_illum_logit",
        "refine_scale": "refine_scale_logit",
    }
    for old_name, new_name in scalar_renames.items():
        if old_name in migrated and new_name not in migrated:
            migrated[new_name] = _to_logit(migrated.pop(old_name))
            changed = True

    for key in list(migrated):
        if key.endswith(".step_size"):
            new_key = f"{key[:-len('.step_size')]}.step_size_logit"
            if new_key not in migrated:
                migrated[new_key] = _to_logit(migrated.pop(key))
                changed = True

    return migrated, changed


def load_generator_checkpoint(
    model: nn.Module,
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[dict[str, Any], bool]:
    checkpoint = load_checkpoint_file(checkpoint_path, device)
    state_dict, migrated = migrate_generator_state_dict(checkpoint["generator_state_dict"])
    model.load_state_dict(state_dict, strict=True)
    return checkpoint, migrated


def load_retinexnorm_model(
    config: Mapping[str, Any],
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[RetinexNorm, dict[str, Any]]:
    """Build RetinexNorm from a config and load a generator checkpoint."""

    model_cfg = config["model"]
    data_cfg = config["data"]
    model = RetinexNorm(
        num_unroll_steps=model_cfg["num_unroll_steps"],
        in_channels=model_cfg["in_channels"],
        base_channels=model_cfg["base_channels"],
        epsilon=model_cfg["epsilon"],
        share_params=model_cfg["share_params"],
        use_proximal_net=model_cfg["use_proximal_net"],
        preserve_background=model_cfg.get("preserve_background", True),
        mask_min_l=data_cfg.get("mask_min_l", 5.0),
    ).to(device)
    checkpoint, migrated = load_generator_checkpoint(model, checkpoint_path, device)
    if migrated:
        print("Loaded a pre-v2 checkpoint with bounded-parameter migration.")
    model.eval()
    return model, checkpoint
