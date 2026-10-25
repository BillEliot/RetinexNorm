"""Utility modules for RetinexNorm."""

from utils.color_space import rgb_to_lab, lab_to_rgb, normalize_lab, denormalize_lab

__all__ = [
    "rgb_to_lab",
    "lab_to_rgb",
    "normalize_lab",
    "denormalize_lab",
    "get_train_transforms",
    "get_eval_transforms",
]


def get_train_transforms(*args, **kwargs):
    """Lazy import to avoid requiring albumentations at module load."""
    from utils.augmentation import get_train_transforms as _get
    return _get(*args, **kwargs)


def get_eval_transforms(*args, **kwargs):
    """Lazy import to avoid requiring albumentations at module load."""
    from utils.augmentation import get_eval_transforms as _get
    return _get(*args, **kwargs)
