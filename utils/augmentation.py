"""Color-safe augmentation pipelines for segmented tongue images."""

import inspect
import math

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2


def _pad_to_square(image_size: int) -> A.PadIfNeeded:
    """Build a version-compatible zero-padding transform."""

    kwargs = {
        "min_height": image_size,
        "min_width": image_size,
        "border_mode": cv2.BORDER_CONSTANT,
    }
    parameters = inspect.signature(A.PadIfNeeded).parameters
    if "position" in parameters:
        kwargs["position"] = "center"
    if "fill" in parameters:
        kwargs.update({"fill": 0, "fill_mask": 0})
    else:
        kwargs.update({"value": 0, "mask_value": 0})
    return A.PadIfNeeded(**kwargs)


def _resize_pipeline(image_size: int, resize_mode: str) -> list[A.BasicTransform]:
    if resize_mode == "stretch":
        return [A.Resize(image_size, image_size, interpolation=cv2.INTER_LINEAR)]
    if resize_mode == "letterbox":
        return [
            A.LongestMaxSize(max_size=image_size, interpolation=cv2.INTER_LINEAR),
            _pad_to_square(image_size),
        ]
    raise ValueError(f"resize_mode must be 'letterbox' or 'stretch', got: {resize_mode}")


def _rotation(rotation_limit: int) -> A.Rotate:
    kwargs = {
        "limit": rotation_limit,
        "border_mode": cv2.BORDER_CONSTANT,
        "p": 0.5,
    }
    parameters = inspect.signature(A.Rotate).parameters
    if "fill" in parameters:
        kwargs.update({"fill": 0, "fill_mask": 0})
    else:
        kwargs.update({"value": 0, "mask_value": 0})
    return A.Rotate(**kwargs)


def _gaussian_noise(noise_var_limit: tuple[float, float]) -> A.GaussNoise:
    """Handle Albumentations 1.x variance and 2.x std-range APIs."""

    parameters = inspect.signature(A.GaussNoise).parameters
    if "var_limit" in parameters:
        return A.GaussNoise(var_limit=noise_var_limit, p=0.3)

    low, high = noise_var_limit
    std_range = (math.sqrt(max(low, 0.0)) / 255.0, math.sqrt(max(high, 0.0)) / 255.0)
    return A.GaussNoise(std_range=std_range, mean_range=(0.0, 0.0), p=0.3)


def get_train_transforms(
    image_size: int = 256,
    resize_mode: str = "letterbox",
    horizontal_flip: bool = True,
    vertical_flip: bool = False,
    rotation_limit: int = 15,
    gaussian_noise: bool = True,
    noise_var_limit: tuple[float, float] = (5.0, 15.0),
    color_jitter: bool = False,
) -> A.Compose:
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
    transforms_list = _resize_pipeline(image_size, resize_mode)

    if horizontal_flip:
        transforms_list.append(A.HorizontalFlip(p=0.5))

    if vertical_flip:
        transforms_list.append(A.VerticalFlip(p=0.5))

    if rotation_limit > 0:
        transforms_list.append(_rotation(rotation_limit))

    if gaussian_noise:
        transforms_list.append(_gaussian_noise(noise_var_limit))

    if color_jitter:
        transforms_list.append(
            A.ColorJitter(
                brightness=0.1,
                contrast=0.1,
                saturation=0.1,
                hue=0.02,
                p=0.3,
            )
        )

    # Normalize to [0, 1] and convert to tensor
    transforms_list.extend([
        A.Normalize(mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0), max_pixel_value=255.0),
        ToTensorV2(),
    ])

    return A.Compose(transforms_list)


def get_eval_transforms(image_size: int = 256, resize_mode: str = "letterbox") -> A.Compose:
    """Build evaluation/inference transform pipeline.

    Args:
        image_size: Target spatial size (square).

    Returns:
        Albumentations Compose pipeline.
    """
    transforms_list = _resize_pipeline(image_size, resize_mode)
    transforms_list.extend([
        A.Normalize(mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0), max_pixel_value=255.0),
        ToTensorV2(),
    ])
    return A.Compose(transforms_list)
