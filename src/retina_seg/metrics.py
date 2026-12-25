"""Evaluation metrics (FOV-masked), threshold tuning, and vessel morphology stats."""

from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    fov_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute medical segmentation metrics, optionally restricted to the retinal FOV mask."""
    yt = np.asarray(y_true).squeeze()
    yp = np.asarray(y_prob).squeeze()

    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true={yt.shape}, y_prob={yp.shape}")

    if fov_mask is not None:
        fov = np.asarray(fov_mask).squeeze() > 0
        yt = yt[fov]
        yp = yp[fov]

    yt_bin = (yt > 0.5).astype(np.uint8).ravel()
    yp_float = yp.astype(np.float32).ravel()
    yp_bin = (yp_float >= threshold).astype(np.uint8)

    tp = float(np.sum((yt_bin == 1) & (yp_bin == 1)))
    tn = float(np.sum((yt_bin == 0) & (yp_bin == 0)))
    fp = float(np.sum((yt_bin == 0) & (yp_bin == 1)))
    fn = float(np.sum((yt_bin == 1) & (yp_bin == 0)))

    total = max(tp + tn + fp + fn, 1.0)
    accuracy = (tp + tn) / total
    dice = (2.0 * tp) / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0 else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0

    has_both_classes = len(np.unique(yt_bin)) == 2
    auc_roc = float(roc_auc_score(yt_bin, yp_float)) if has_both_classes else float("nan")
    pr_auc = float(average_precision_score(yt_bin, yp_float)) if has_both_classes else float("nan")
    mcc = float(matthews_corrcoef(yt_bin, yp_bin)) if has_both_classes else 0.0

    return {
        "dice": dice,
        "iou": iou,
        "auc_roc": auc_roc,
        "pr_auc": pr_auc,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "accuracy": accuracy,
        "mcc": mcc,
    }


def find_best_threshold(
    y_trues: Iterable[np.ndarray],
    y_probs: Iterable[np.ndarray],
    fov_masks: Iterable[np.ndarray] | None = None,
    candidates: np.ndarray | None = None,
) -> tuple[float, float]:
    """Find the probability threshold maximizing mean Dice/F1 on validation images."""
    trues = list(y_trues)
    probs = list(y_probs)
    fovs = list(fov_masks) if fov_masks is not None else [None] * len(trues)
    if not trues:
        raise ValueError("Cannot tune threshold on an empty validation set.")

    grid = candidates if candidates is not None else np.linspace(0.10, 0.96, 44)
    best_thresh = 0.5
    best_dice = -1.0

    for thresh in grid:
        scores = [
            compute_binary_metrics(yt, yp, threshold=float(thresh), fov_mask=fov)["dice"]
            for yt, yp, fov in zip(trues, probs, fovs)
        ]
        mean_dice = float(np.mean(scores))
        if mean_dice > best_dice:
            best_dice = mean_dice
            best_thresh = float(thresh)

    return round(best_thresh, 4), round(best_dice, 6)


def compute_vessel_stats(binary_mask: np.ndarray, fov_mask: np.ndarray | None = None) -> dict[str, float]:
    """Compute basic retinal vessel morphology metrics for downstream screening analysis."""
    mask = (np.asarray(binary_mask).squeeze() > 0).astype(np.uint8)
    if fov_mask is not None:
        fov = (np.asarray(fov_mask).squeeze() > 0).astype(np.uint8)
        mask = mask * fov
        denom = max(int(np.sum(fov)), 1)
    else:
        denom = max(int(mask.size), 1)

    vessel_pixels = int(np.sum(mask))
    num_labels, _ = cv2.connectedComponents(mask, connectivity=8)
    # Subtract background component 0
    connected_components = max(int(num_labels) - 1, 0)

    return {
        "vessel_pixels": vessel_pixels,
        "vessel_density_pct": round(100.0 * vessel_pixels / denom, 3),
        "connected_components": connected_components,
    }


def summarize_metrics(rows: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """Aggregate per-image metric dicts into mean and std."""
    if not rows:
        return {}
    keys = [k for k, v in rows[0].items() if isinstance(v, (int, float))]
    summary: dict[str, dict[str, float]] = {}
    for key in keys:
        vals = np.array([r[key] for r in rows], dtype=np.float64)
        vals = vals[~np.isnan(vals)]
        summary[key] = {
            "mean": float(np.mean(vals)) if len(vals) else float("nan"),
            "std": float(np.std(vals)) if len(vals) else float("nan"),
        }
    return summary
