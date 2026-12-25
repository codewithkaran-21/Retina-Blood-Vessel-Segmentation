"""Backward-compatible exports for segmentation architectures."""

from pathlib import Path
import sys

SRC = Path(__file__).resolve().parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from retina_seg.models import (  # noqa: E402
    build_attention_resunet,
    build_model,
    build_unet,
    conv_block,
    decoder_block,
    encoder_block,
)

__all__ = [
    "build_attention_resunet",
    "build_model",
    "build_unet",
    "conv_block",
    "decoder_block",
    "encoder_block",
]

if __name__ == "__main__":
    model = build_unet((512, 512, 3))
    model.summary()
