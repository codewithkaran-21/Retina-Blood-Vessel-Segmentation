"""Backward-compatible exports for segmentation losses and Keras metrics."""

from pathlib import Path
import sys

SRC = Path(__file__).resolve().parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from retina_seg.losses import (  # noqa: E402
    dice_coef,
    dice_loss,
    get_custom_objects,
    iou_coef as iou,
    make_bce_dice_loss,
    make_tversky_loss,
)

__all__ = [
    "dice_coef",
    "dice_loss",
    "get_custom_objects",
    "iou",
    "make_bce_dice_loss",
    "make_tversky_loss",
]
