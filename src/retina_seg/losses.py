"""Segmentation loss functions and differentiable Keras metrics."""

from __future__ import annotations

import tensorflow as tf

SMOOTH = 1e-7


def dice_coef(y_true, y_pred):
    """Per-image soft Dice coefficient averaged over the batch."""
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    axes = [1, 2, 3]
    intersection = tf.reduce_sum(y_true * y_pred, axis=axes)
    denominator = tf.reduce_sum(y_true, axis=axes) + tf.reduce_sum(y_pred, axis=axes)
    dice = (2.0 * intersection + SMOOTH) / (denominator + SMOOTH)
    return tf.reduce_mean(dice)


def iou_coef(y_true, y_pred):
    """Per-image soft Intersection-over-Union (Jaccard) averaged over the batch."""
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    axes = [1, 2, 3]
    intersection = tf.reduce_sum(y_true * y_pred, axis=axes)
    union = tf.reduce_sum(y_true, axis=axes) + tf.reduce_sum(y_pred, axis=axes) - intersection
    iou = (intersection + SMOOTH) / (union + SMOOTH)
    return tf.reduce_mean(iou)


def dice_loss(y_true, y_pred):
    """Soft Dice loss (1 - Dice)."""
    return 1.0 - dice_coef(y_true, y_pred)


def make_bce_dice_loss(bce_weight: float = 0.5, dice_weight: float = 0.5):
    """Hybrid Binary Cross-Entropy + Dice loss for imbalanced thin-vessel segmentation."""

    def bce_dice_loss(y_true, y_pred):
        y_true_f = tf.cast(y_true, tf.float32)
        y_pred_f = tf.clip_by_value(tf.cast(y_pred, tf.float32), SMOOTH, 1.0 - SMOOTH)
        bce = tf.reduce_mean(tf.keras.losses.binary_crossentropy(y_true_f, y_pred_f))
        return bce_weight * bce + dice_weight * dice_loss(y_true_f, y_pred_f)

    bce_dice_loss.__name__ = "bce_dice_loss"
    return bce_dice_loss


def make_tversky_loss(alpha: float = 0.3, beta: float = 0.7):
    """Tversky loss allowing explicit FP (alpha) vs FN (beta) weighting for fine vessels."""

    def tversky_loss(y_true, y_pred):
        y_true_f = tf.cast(y_true, tf.float32)
        y_pred_f = tf.cast(y_pred, tf.float32)
        axes = [1, 2, 3]
        tp = tf.reduce_sum(y_true_f * y_pred_f, axis=axes)
        fp = tf.reduce_sum((1.0 - y_true_f) * y_pred_f, axis=axes)
        fn = tf.reduce_sum(y_true_f * (1.0 - y_pred_f), axis=axes)
        tversky = (tp + SMOOTH) / (tp + alpha * fp + beta * fn + SMOOTH)
        return 1.0 - tf.reduce_mean(tversky)

    tversky_loss.__name__ = "tversky_loss"
    return tversky_loss


def build_loss(
    name: str,
    bce_weight: float = 0.5,
    dice_weight: float = 0.5,
    tversky_alpha: float = 0.3,
    tversky_beta: float = 0.7,
):
    """Instantiate a configured loss function by name."""
    if name == "dice":
        return dice_loss
    if name == "bce_dice":
        return make_bce_dice_loss(bce_weight=bce_weight, dice_weight=dice_weight)
    if name == "tversky":
        return make_tversky_loss(alpha=tversky_alpha, beta=tversky_beta)
    raise ValueError(f"Unknown loss name: {name}")


def get_custom_objects() -> dict:
    """Return custom objects dictionary for deserializing saved Keras models."""
    return {
        "dice_coef": dice_coef,
        "iou_coef": iou_coef,
        "iou": iou_coef,
        "dice_loss": dice_loss,
        "bce_dice_loss": make_bce_dice_loss(),
        "tversky_loss": make_tversky_loss(),
    }
