"""Inference CLI for segmenting a single fundus image or a directory of images."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np

from .losses import get_custom_objects
from .metrics import compute_vessel_stats
from .preprocessing import preprocess_image, read_rgb_image, resize_image, save_png
from .visualize import make_overlay

IMAGE_EXTENSIONS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".gif"}


def collect_inputs(input_path: str | Path) -> list[Path]:
    p = Path(input_path)
    if p.is_file():
        return [p]
    if p.is_dir():
        return sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS)
    raise FileNotFoundError(f"Input path not found: {p}")


def run_inference(
    model_path: str | Path,
    input_path: str | Path,
    output_dir: str | Path = "outputs/inference",
    image_size: tuple[int, int] = (512, 512),
    preprocessing: str = "clahe_rgb",
    threshold: float = 0.5,
) -> list[dict]:
    import tensorflow as tf

    files = collect_inputs(input_path)
    if not files:
        raise ValueError(f"No supported images found in {input_path}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = tf.keras.models.load_model(str(model_path), custom_objects=get_custom_objects(), compile=False)
    results = []

    for img_path in files:
        rgb = read_rgb_image(img_path)
        orig_resized = resize_image(rgb, image_size)
        inp = preprocess_image(rgb, image_size=image_size, mode=preprocessing)

        t0 = time.perf_counter()
        prob = model.predict(np.expand_dims(inp, axis=0), verbose=0)[0].squeeze()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        pred_bin = (prob >= threshold).astype(np.uint8)
        mask_path = save_png(out_dir / f"{img_path.stem}_mask.png", pred_bin * 255)
        overlay_path = save_png(out_dir / f"{img_path.stem}_overlay.png", make_overlay(orig_resized, pred_bin))
        stats = compute_vessel_stats(pred_bin)

        results.append(
            {
                "input": str(img_path),
                "mask_path": str(mask_path),
                "overlay_path": str(overlay_path),
                "threshold": threshold,
                "latency_ms": round(latency_ms, 2),
                **stats,
            }
        )

    report_path = out_dir / "report.json"
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"Processed {len(results)} image(s). Report saved to {report_path}")
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run retinal vessel segmentation inference.")
    parser.add_argument("--model", required=True, help="Path to trained .keras or .h5 model.")
    parser.add_argument("--input", required=True, help="Path to input image or folder.")
    parser.add_argument("--output-dir", default="outputs/inference", help="Output folder.")
    parser.add_argument("--preprocessing", default="clahe_rgb", choices=["raw", "clahe_rgb", "clahe_green_3ch"])
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_inference(
        model_path=args.model,
        input_path=args.input,
        output_dir=args.output_dir,
        image_size=(args.height, args.width),
        preprocessing=args.preprocessing,
        threshold=args.threshold,
    )


if __name__ == "__main__":
    main()
