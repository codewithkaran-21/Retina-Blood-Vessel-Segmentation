"""Visual diagnostics for predictions, error maps, and overlays."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .preprocessing import save_png


def make_error_map(
    y_true: np.ndarray,
    y_pred_bin: np.ndarray,
    fov_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Build an RGB error map: TP=green, FP=red, FN=blue, TN=dark gray."""
    yt = (np.asarray(y_true).squeeze() > 0.5).astype(np.uint8)
    yp = (np.asarray(y_pred_bin).squeeze() > 0).astype(np.uint8)
    if fov_mask is not None:
        fov = (np.asarray(fov_mask).squeeze() > 0).astype(np.uint8)
        yt = yt * fov
        yp = yp * fov

    canvas = np.zeros((*yt.shape, 3), dtype=np.uint8)
    canvas[(yt == 1) & (yp == 1)] = (0, 220, 100)   # TP: green
    canvas[(yt == 0) & (yp == 1)] = (240, 60, 60)   # FP: red
    canvas[(yt == 1) & (yp == 0)] = (60, 140, 255)  # FN: blue
    return canvas


def make_overlay(rgb_image: np.ndarray, y_pred_bin: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Overlay predicted vessel mask in bright green onto the fundus RGB image."""
    base = rgb_image.astype(np.float32)
    mask = (np.asarray(y_pred_bin).squeeze() > 0)
    color = np.zeros_like(base)
    color[..., 1] = 255.0
    out = base.copy()
    out[mask] = (1.0 - alpha) * base[mask] + alpha * color[mask]
    return np.clip(out, 0, 255).astype(np.uint8)


def _add_label(panel: np.ndarray, text: str) -> np.ndarray:
    labeled = panel.copy()
    cv2.rectangle(labeled, (0, 0), (labeled.shape[1], 28), (18, 18, 22), -1)
    cv2.putText(
        labeled,
        text,
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (240, 240, 245),
        1,
        cv2.LINE_AA,
    )
    return labeled


def save_diagnostic_panel(
    path: str | Path,
    orig_rgb: np.ndarray,
    y_true: np.ndarray,
    y_pred_bin: np.ndarray,
    fov_mask: np.ndarray | None = None,
    dice_score: float | None = None,
) -> Path:
    """Save a 4-panel RGB comparison: Original | Ground Truth | Prediction | Error Map."""
    gt_u8 = (np.asarray(y_true).squeeze() > 0.5).astype(np.uint8) * 255
    pred_u8 = (np.asarray(y_pred_bin).squeeze() > 0).astype(np.uint8) * 255

    gt_rgb = np.stack([gt_u8, gt_u8, gt_u8], axis=-1)
    pred_rgb = np.stack([pred_u8, pred_u8, pred_u8], axis=-1)
    err_rgb = make_error_map(y_true, y_pred_bin, fov_mask=fov_mask)

    pred_label = f"Prediction (Dice={dice_score:.3f})" if dice_score is not None else "Prediction"
    sep = np.full((orig_rgb.shape[0], 6, 3), 255, dtype=np.uint8)

    panels = [
        _add_label(orig_rgb, "Original Fundus"),
        _add_label(gt_rgb, "Ground Truth"),
        _add_label(pred_rgb, pred_label),
        _add_label(err_rgb, "Error (TP:G FP:R FN:B)"),
    ]
    strip = np.concatenate([panels[0], sep, panels[1], sep, panels[2], sep, panels[3]], axis=1)
    return save_png(path, strip)
