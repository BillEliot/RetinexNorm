"""Unpaired tongue image dataset for color normalization training.

Loads images from two separate directories (phone source / standard target)
and returns random pairs for unpaired training. Handles augmentation,
resizing, and conversion to CIE-Lab color space.
"""

import random
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset
from PIL import Image
import albumentations

from utils.color_space import rgb_to_lab, normalize_lab
from data.splitting import scan_image_directory, split_group_key, split_image_paths
from utils.augmentation import (
    get_eval_transforms as build_eval_transforms,
    get_train_transforms as build_train_transforms,
)


def _transform_segmented_image(
    image: np.ndarray,
    transform: albumentations.Compose,
    background_rgb_threshold: int,
) -> tuple[Tensor, Tensor]:
    """Apply identical geometry to RGB and foreground mask, then zero background."""

    foreground = (image.max(axis=2) > background_rgb_threshold).astype(np.uint8)
    transformed = transform(image=image, mask=foreground)
    rgb = transformed["image"].float()
    mask = transformed["mask"]
    if not isinstance(mask, Tensor):
        mask = torch.as_tensor(mask)
    mask = mask.float()
    if mask.ndim == 2:
        mask = mask.unsqueeze(0)
    return rgb * mask, mask



class UnpairedTongueDataset(Dataset):
    """Dataset for unpaired cross-domain tongue image training.

    Loads source (phone) and target (standard device) images from
    separate directories. Each __getitem__ returns one sample from
    each domain, randomly paired (since no correspondence exists).

    The source domain is iterated fully each epoch; target images are
    sampled randomly with replacement (since target << source).

    Args:
        source_dir: Path to phone-captured tongue images.
        target_dir: Path to standard device tongue images.
        image_size: Target spatial size (square crop/resize).
        transform_source: Augmentation pipeline for source images.
        transform_target: Augmentation pipeline for target images.
        mode: 'train' or 'eval'. In eval mode, no random target pairing.
    """

    def __init__(
        self,
        source_dir: str,
        target_dir: str,
        image_size: int = 256,
        transform_source: Optional[albumentations.Compose] = None,
        transform_target: Optional[albumentations.Compose] = None,
        mode: Literal["train", "eval"] = "train",
        split: Optional[Literal["train", "val", "test", "all"]] = None,
        source_split: Optional[Literal["train", "val", "test", "all"]] = None,
        target_split: Optional[Literal["train", "val", "test", "all"]] = None,
        split_ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
        split_seed: int = 42,
        split_unit: str = "file",
        split_group_regex: Optional[str] = None,
        resize_mode: str = "letterbox",
        mask_min_l: float = 5.0,
        background_rgb_threshold: int = 5,
    ) -> None:
        super().__init__()

        self.source_dir = Path(source_dir)
        self.target_dir = Path(target_dir)
        self.image_size = image_size
        self.mode = mode
        legacy_split = split or "train"
        self.source_split = source_split or legacy_split
        self.target_split = target_split or legacy_split
        self.resize_mode = resize_mode
        self.mask_min_l = float(mask_min_l)
        self.background_rgb_threshold = int(background_rgb_threshold)
        self.split_unit = split_unit
        self.split_group_regex = split_group_regex

        # Collect image paths
        source_paths = scan_image_directory(self.source_dir)
        target_paths = scan_image_directory(self.target_dir)
        self.source_paths = split_image_paths(
            source_paths, self.source_split, split_ratios, split_seed, split_unit, split_group_regex
        )
        self.target_paths = split_image_paths(
            target_paths, self.target_split, split_ratios, split_seed, split_unit, split_group_regex
        )
        self.source_groups = [
            split_group_key(path, split_unit, split_group_regex) for path in self.source_paths
        ]
        self.target_groups = [
            split_group_key(path, split_unit, split_group_regex) for path in self.target_paths
        ]

        assert len(self.source_paths) > 0, f"No images found in source dir: {source_dir}"
        assert len(self.target_paths) > 0, f"No images found in target dir: {target_dir}"

        # Default transforms if not provided
        if transform_source is None:
            if mode == "train":
                self.transform_source = self.get_train_transforms(image_size, resize_mode=resize_mode)
            elif mode == "eval":
                self.transform_source = self.get_eval_transforms(image_size, resize_mode=resize_mode)
        else:
            self.transform_source = transform_source

        if transform_target is None:
            if mode == "train":
                self.transform_target = self.get_train_transforms(
                    image_size, resize_mode=resize_mode, gaussian_noise=False
                )
            elif mode == "eval":
                self.transform_target = self.get_eval_transforms(image_size, resize_mode=resize_mode)
        else:
            self.transform_target = transform_target

    def get_train_transforms(
        self,
        image_size: int = 256,
        resize_mode: str = "letterbox",
        horizontal_flip: bool = True,
        vertical_flip: bool = False,
        rotation_limit: int = 15,
        gaussian_noise: bool = True,
        noise_var_limit: tuple[float, float] = (5.0, 15.0),
        color_jitter: bool = False,
    ) -> albumentations.Compose:
        """Build training augmentation pipeline.

        Note: Color jitter is disabled by default since we are performing
        color normalization - augmenting color would be counterproductive.

        Args:
            image_size: Target spatial size (square).
            horizontal_flip: Enable random horizontal flipping.
            vertical_flip: Enable random vertical flipping.
            rotation_limit: Max rotation angle in degrees.
            gaussian_noise: Add Gaussian noise augmentation.
            noise_var_limit: Variance range for Gaussian noise.
            color_jitter: Enable color jitter (disabled for color normalization).

        Returns:
            Albumentations Compose pipeline.
        """

        return build_train_transforms(
            image_size=image_size,
            resize_mode=resize_mode,
            horizontal_flip=horizontal_flip,
            vertical_flip=vertical_flip,
            rotation_limit=rotation_limit,
            gaussian_noise=gaussian_noise,
            noise_var_limit=noise_var_limit,
            color_jitter=color_jitter,
        )
    
    def get_eval_transforms(self, image_size: int = 256, resize_mode: str = "letterbox") -> albumentations.Compose:
        """Build evaluation/inference transform pipeline.

        Args:
            image_size: Target spatial size (square).

        Returns:
            Albumentations Compose pipeline.
        """

        return build_eval_transforms(image_size=image_size, resize_mode=resize_mode)

    def __len__(self) -> int:
        """Dataset length is determined by source domain size."""

        return len(self.source_paths)

    def _load_image(self, path: Path) -> np.ndarray:
        """Load image as RGB numpy array (H, W, 3) uint8."""
        
        with Image.open(path) as image:
            return np.array(image.convert("RGB"))

    def __getitem__(self, idx: int) -> dict[str, Tensor | str]:
        """Get one source-target pair.

        Args:
            idx: Index into source dataset.

        Returns:
            Dictionary with:
                - 'source_rgb': Source image as RGB tensor [0,1], (3, H, W).
                - 'source_lab': Source image in normalized Lab, (3, H, W).
                - 'target_rgb': Target image as RGB tensor [0,1], (3, H, W).
                - 'target_lab': Target image in normalized Lab, (3, H, W).
                - 'source_path': Source image filename.
                - 'target_path': Target image filename.
        """

        # Load source image
        source_rgb, source_geometry_mask = _transform_segmented_image(
            self._load_image(self.source_paths[idx]),
            self.transform_source,
            self.background_rgb_threshold,
        )

        # Load target image (random pairing for unpaired training)
        if self.mode == "train":
            target_idx = random.randint(0, len(self.target_paths) - 1)
        elif self.mode == "eval":
            target_idx = idx % len(self.target_paths)

        target_rgb, target_geometry_mask = _transform_segmented_image(
            self._load_image(self.target_paths[target_idx]),
            self.transform_target,
            self.background_rgb_threshold,
        )

        # Convert to Lab space (need batch dimension for our functions)
        source_lab_raw = rgb_to_lab(source_rgb.unsqueeze(0))  # (1, 3, H, W)
        source_lab = normalize_lab(source_lab_raw).squeeze(0)  # (3, H, W)
        source_mask = (
            (source_lab_raw[:, 0:1] > self.mask_min_l).float().squeeze(0)
            * source_geometry_mask
        )

        target_lab_raw = rgb_to_lab(target_rgb.unsqueeze(0))  # (1, 3, H, W)
        target_lab = normalize_lab(target_lab_raw).squeeze(0)  # (3, H, W)
        target_mask = (
            (target_lab_raw[:, 0:1] > self.mask_min_l).float().squeeze(0)
            * target_geometry_mask
        )

        return {
            "source_rgb": source_rgb,
            "source_lab": source_lab,
            "source_mask": source_mask,
            "target_rgb": target_rgb,
            "target_lab": target_lab,
            "target_mask": target_mask,
            "source_path": str(self.source_paths[idx]),
            "target_path": str(self.target_paths[target_idx]),
            "source_group": self.source_groups[idx],
            "target_group": self.target_groups[target_idx],
        }



class SingleDomainDataset(Dataset):
    """Dataset for single-domain inference/evaluation.

    Loads images from one directory for batch inference.

    Args:
        image_dir: Path to image directory.
        image_size: Target spatial size.
        transform: Optional custom transform.
    """

    def __init__(
        self,
        image_dir: str,
        image_size: int = 256,
        transform: Optional[albumentations.Compose] = None,
        split: str = "all",
        split_ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
        split_seed: int = 42,
        split_unit: str = "file",
        split_group_regex: Optional[str] = None,
        resize_mode: str = "letterbox",
        mask_min_l: float = 5.0,
        background_rgb_threshold: int = 5,
    ) -> None:
        super().__init__()

        self.image_dir = Path(image_dir)
        self.image_size = image_size
        self.resize_mode = resize_mode
        self.mask_min_l = float(mask_min_l)
        self.background_rgb_threshold = int(background_rgb_threshold)
        self.split_unit = split_unit
        self.split_group_regex = split_group_regex
        self.transform = transform or self.get_eval_transforms(image_size, resize_mode=resize_mode)
        image_paths = scan_image_directory(self.image_dir)
        self.image_paths = split_image_paths(
            image_paths, split, split_ratios, split_seed, split_unit, split_group_regex
        )

        assert len(self.image_paths) > 0, f"No images found in: {image_dir}"

    def get_eval_transforms(self, image_size: int = 256, resize_mode: str = "letterbox") -> albumentations.Compose:
        """Build evaluation/inference transform pipeline.

        Args:
            image_size: Target spatial size (square).

        Returns:
            Albumentations Compose pipeline.
        """

        return build_eval_transforms(image_size=image_size, resize_mode=resize_mode)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> dict[str, Tensor | str]:
        """Load and preprocess a single image.

        Returns:
            Dictionary with 'rgb', 'lab', 'path'.
        """

        with Image.open(self.image_paths[idx]) as image:
            img_np = np.array(image.convert("RGB"))

        rgb, geometry_mask = _transform_segmented_image(
            img_np, self.transform, self.background_rgb_threshold
        )

        lab_raw = rgb_to_lab(rgb.unsqueeze(0))
        lab = normalize_lab(lab_raw).squeeze(0)
        mask = (lab_raw[:, 0:1] > self.mask_min_l).float().squeeze(0) * geometry_mask

        return {
            "rgb": rgb,
            "lab": lab,
            "mask": mask,
            "path": str(self.image_paths[idx]),
            "group": split_group_key(self.image_paths[idx], self.split_unit, self.split_group_regex),
        }
