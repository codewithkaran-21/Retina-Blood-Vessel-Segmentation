"""Lossless, leak-free DRIVE dataset discovery, splitting, augmentation, and tf.data pipelines."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import albumentations as A
import numpy as np
from sklearn.model_selection import KFold, train_test_split

from .preprocessing import (
    preprocess_image,
    preprocess_mask,
    read_binary_mask,
    read_rgb_image,
    resize_mask,
    save_png,
)


@dataclass(frozen=True)
class Sample:
    """A single fundus image paired with its ground-truth vessel mask and optional metadata."""

    sample_id: str
    image_path: Path
    mask_path: Path
    fov_path: Path | None = None
    second_manual_path: Path | None = None


def _extract_numeric_id(path: Path) -> str:
    prefix = path.stem.split("_")[0]
    return prefix


def discover_drive_split(root_dir: str | Path, split: str) -> list[Sample]:
    """Discover raw DRIVE samples (.tif images + .gif masks) for 'training' or 'test'.

    Matches files by numeric ID (e.g., '21') so ordering bugs or stray .jpg files never corrupt pairing.
    """
    if split not in {"training", "test"}:
        raise ValueError(f"split must be 'training' or 'test', got {split}")

    base = Path(root_dir) / split
    images_dir = base / "images"
    manual_dir = base / "1st_manual"
    fov_dir = base / "mask"
    second_dir = base / "2nd_manual"

    if not images_dir.exists() or not manual_dir.exists():
        raise FileNotFoundError(f"DRIVE split directories not found under {base}")

    images = {_extract_numeric_id(p): p for p in sorted(images_dir.glob("*.tif"))}
    manuals = {_extract_numeric_id(p): p for p in sorted(manual_dir.glob("*.gif"))}
    fovs = {_extract_numeric_id(p): p for p in sorted(fov_dir.glob("*.gif"))} if fov_dir.exists() else {}
    seconds = (
        {_extract_numeric_id(p): p for p in sorted(second_dir.glob("*.gif"))} if second_dir.exists() else {}
    )

    common_ids = sorted(set(images) & set(manuals))
    if not common_ids:
        raise ValueError(f"No matching .tif/.gif image-mask pairs found in {base}")

    missing_images = set(manuals) - set(images)
    missing_manuals = set(images) - set(manuals)
    if missing_images or missing_manuals:
        raise ValueError(
            f"Mismatched DRIVE {split} set: missing images={sorted(missing_images)}, "
            f"missing manuals={sorted(missing_manuals)}"
        )

    return [
        Sample(
            sample_id=sid,
            image_path=images[sid],
            mask_path=manuals[sid],
            fov_path=fovs.get(sid),
            second_manual_path=seconds.get(sid),
        )
        for sid in common_ids
    ]


def get_train_val_split(
    samples: list[Sample],
    val_split: float = 0.2,
    seed: int = 42,
) -> tuple[list[Sample], list[Sample]]:
    """Deterministic image-level train/val split with zero leakage."""
    if len(samples) < 2:
        raise ValueError("Need at least 2 samples to create a train/validation split.")
    train_samples, val_samples = train_test_split(
        samples,
        test_size=val_split,
        random_state=seed,
        shuffle=True,
    )
    return list(train_samples), list(val_samples)


def get_kfold_splits(
    samples: list[Sample],
    n_folds: int = 5,
    seed: int = 42,
) -> list[tuple[list[Sample], list[Sample]]]:
    """Deterministic k-fold splits for small medical imaging datasets."""
    if n_folds < 2 or n_folds > len(samples):
        raise ValueError(f"n_folds must be in [2, {len(samples)}], got {n_folds}")
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds: list[tuple[list[Sample], list[Sample]]] = []
    for train_idx, val_idx in kf.split(samples):
        folds.append(([samples[i] for i in train_idx], [samples[i] for i in val_idx]))
    return folds


def build_train_augmenter() -> A.Compose:
    """Online geometric + photometric augmentation tailored for retinal fundus images."""
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Affine(
                scale=(0.9, 1.1),
                translate_percent=(-0.05, 0.05),
                rotate=(-20, 20),
                border_mode=0,
                p=0.5,
            ),
            A.ElasticTransform(alpha=60, sigma=60 * 0.08, p=0.3),
            A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.4),
        ]
    )


def load_sample_arrays(
    sample: Sample,
    image_size: tuple[int, int] = (512, 512),
    preprocessing: str = "clahe_rgb",
    use_fov_mask: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load preprocessed (image_f32, mask_f32, fov_u8, orig_rgb_resized_u8) for one sample."""
    rgb = read_rgb_image(sample.image_path)
    mask = read_binary_mask(sample.mask_path)
    fov = read_binary_mask(sample.fov_path) if (use_fov_mask and sample.fov_path is not None) else None

    img_f32 = preprocess_image(rgb, image_size=image_size, mode=preprocessing, fov_mask=fov)
    mask_f32 = preprocess_mask(mask, image_size=image_size)
    if fov is not None:
        fov_resized = resize_mask(fov, image_size)
    else:
        fov_resized = np.ones(image_size, dtype=np.uint8)

    orig_u8 = (preprocess_image(rgb, image_size=image_size, mode="raw", fov_mask=None) * 255).astype(np.uint8)
    return img_f32, mask_f32, fov_resized, orig_u8


def build_tf_dataset(
    samples: Iterable[Sample],
    image_size: tuple[int, int] = (512, 512),
    preprocessing: str = "clahe_rgb",
    use_fov_mask: bool = True,
    batch_size: int = 4,
    augment: bool = False,
    shuffle: bool = False,
    seed: int = 42,
):
    """Create a tf.data.Dataset with online augmentation and exact batch count."""
    import tensorflow as tf

    sample_list = list(samples)
    images = []
    masks = []
    for sample in sample_list:
        img, mask, _, _ = load_sample_arrays(
            sample,
            image_size=image_size,
            preprocessing=preprocessing,
            use_fov_mask=use_fov_mask,
        )
        images.append(img)
        masks.append(mask)

    x_arr = np.stack(images, axis=0)
    y_arr = np.stack(masks, axis=0)
    ds = tf.data.Dataset.from_tensor_slices((x_arr, y_arr))

    if shuffle:
        ds = ds.shuffle(buffer_size=len(sample_list), seed=seed, reshuffle_each_iteration=True)

    if augment:
        aug = build_train_augmenter()

        def _augment(img_t: np.ndarray, mask_t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            img_u8 = np.clip(img_t * 255.0, 0, 255).astype(np.uint8)
            mask_u8 = (mask_t[..., 0] > 0.5).astype(np.uint8)
            res = aug(image=img_u8, mask=mask_u8)
            out_img = res["image"].astype(np.float32) / 255.0
            out_mask = (res["mask"] > 0).astype(np.float32)[..., None]
            return out_img, out_mask

        def _tf_augment(img_t, mask_t):
            img_out, mask_out = tf.numpy_function(_augment, [img_t, mask_t], [tf.float32, tf.float32])
            img_out.set_shape([image_size[0], image_size[1], 3])
            mask_out.set_shape([image_size[0], image_size[1], 1])
            return img_out, mask_out

        ds = ds.map(_tf_augment, num_parallel_calls=tf.data.AUTOTUNE)

    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def export_lossless_dataset(
    root_dir: str | Path,
    output_dir: str | Path,
    image_size: tuple[int, int] = (512, 512),
    preprocessing: str = "clahe_rgb",
) -> None:
    """Export raw DRIVE training & test splits as clean lossless PNG files (no JPEG mask artifacts)."""
    out_root = Path(output_dir)
    for split_name in ("training", "test"):
        samples = discover_drive_split(root_dir, split_name)
        for sample in samples:
            img_f32, mask_f32, fov_u8, _ = load_sample_arrays(
                sample,
                image_size=image_size,
                preprocessing=preprocessing,
                use_fov_mask=True,
            )
            save_png(out_root / split_name / "image" / f"{sample.sample_id}.png", (img_f32 * 255).astype(np.uint8))
            save_png(out_root / split_name / "mask" / f"{sample.sample_id}.png", (mask_f32[..., 0] * 255).astype(np.uint8))
            save_png(out_root / split_name / "fov" / f"{sample.sample_id}.png", (fov_u8 * 255).astype(np.uint8))
