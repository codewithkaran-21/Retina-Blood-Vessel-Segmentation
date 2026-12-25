"""Lossless fundus image, vessel mask, and FOV mask preprocessing."""

from __future__ import annotations

from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np


def read_rgb_image(path: str | Path) -> np.ndarray:
    """Read an image (.tif, .png, .jpg, .gif) as an HxWx3 uint8 RGB array."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Image file not found: {p}")

    if p.suffix.lower() == ".gif":
        arr = imageio.imread(p)
        if arr.ndim == 2:
            return np.stack([arr, arr, arr], axis=-1).astype(np.uint8)
        return arr[..., :3].astype(np.uint8)

    bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if bgr is None:
        arr = imageio.imread(p)
        if arr.ndim == 2:
            return np.stack([arr, arr, arr], axis=-1).astype(np.uint8)
        return arr[..., :3].astype(np.uint8)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def read_binary_mask(path: str | Path, threshold: int = 127) -> np.ndarray:
    """Read a binary mask (.gif, .png, .tif, .jpg) as an HxW uint8 array with values in {0, 1}."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Mask file not found: {p}")

    if p.suffix.lower() == ".gif":
        raw = imageio.imread(p)
        if raw.ndim == 3:
            raw = raw[..., 0]
    else:
        raw = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if raw is None:
            raw = imageio.imread(p)
            if raw.ndim == 3:
                raw = raw[..., 0]

    return (raw > threshold).astype(np.uint8)


def apply_clahe(rgb_image: np.ndarray, mode: str = "clahe_rgb") -> np.ndarray:
    """Enhance retinal vessel contrast while keeping output HxWx3 uint8.

    Modes:
    - raw: unchanged RGB image
    - clahe_rgb: CLAHE applied to the L channel in LAB color space
    - clahe_green_3ch: CLAHE on the high-contrast green channel, stacked 3x
    """
    if mode == "raw":
        return rgb_image.copy()

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    if mode == "clahe_rgb":
        lab = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2LAB)
        lab[..., 0] = clahe.apply(lab[..., 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    if mode == "clahe_green_3ch":
        green = rgb_image[..., 1]
        enhanced = clahe.apply(green)
        return np.stack([enhanced, enhanced, enhanced], axis=-1)

    raise ValueError(f"Unknown preprocessing mode: {mode}")


def resize_image(image: np.ndarray, image_size: tuple[int, int]) -> np.ndarray:
    """Resize HxWx3 image to (height, width) with area/linear interpolation."""
    height, width = image_size
    if image.shape[:2] == (height, width):
        return image
    interp = cv2.INTER_AREA if (image.shape[0] > height or image.shape[1] > width) else cv2.INTER_LINEAR
    return cv2.resize(image, (width, height), interpolation=interp)


def resize_mask(mask: np.ndarray, image_size: tuple[int, int]) -> np.ndarray:
    """Resize HxW binary mask to (height, width) with nearest-neighbor interpolation."""
    height, width = image_size
    if mask.shape[:2] == (height, width):
        return (mask > 0).astype(np.uint8)
    resized = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
    return (resized > 0).astype(np.uint8)


def preprocess_image(
    rgb_image: np.ndarray,
    image_size: tuple[int, int] = (512, 512),
    mode: str = "clahe_rgb",
    fov_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Full image preprocessing: optional FOV zeroing, contrast enhancement, resize, [0, 1] float32."""
    img = apply_clahe(rgb_image, mode=mode)
    if fov_mask is not None:
        fov = fov_mask
        if fov.shape[:2] != img.shape[:2]:
            fov = resize_mask(fov, img.shape[:2])
        img = img * (fov[..., None] > 0).astype(np.uint8)
    img = resize_image(img, image_size)
    return (img.astype(np.float32) / 255.0).clip(0.0, 1.0)


def preprocess_mask(mask: np.ndarray, image_size: tuple[int, int] = (512, 512)) -> np.ndarray:
    """Resize binary mask losslessly and return float32 HxWx1 array in {0.0, 1.0}."""
    resized = resize_mask(mask, image_size)
    return resized.astype(np.float32)[..., None]


def save_png(path: str | Path, image: np.ndarray) -> Path:
    """Save an RGB or grayscale uint8 image losslessly as PNG, failing loudly on error."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    to_write = image
    if image.ndim == 3 and image.shape[-1] == 3:
        to_write = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(out_path), to_write):
        raise OSError(f"Failed to write image: {out_path}")
    return out_path
