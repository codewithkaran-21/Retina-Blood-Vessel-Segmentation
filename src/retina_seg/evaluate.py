"""FOV-masked test evaluation with human 2nd-observer comparison and error-map panels."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
from tqdm import tqdm

from .config import load_config
from .data import discover_drive_split, load_sample_arrays
from .losses import get_custom_objects
from .metrics import compute_binary_metrics, compute_vessel_stats, summarize_metrics
from .preprocessing import read_binary_mask, resize_mask
from .visualize import save_diagnostic_panel


def evaluate_second_observer(
    root_dir: str | Path = ".",
    image_size: tuple[int, int] = (512, 512),
    use_fov_mask: bool = True,
) -> dict[str, dict[str, float]]:
    """Compute human inter-observer agreement on DRIVE test (2nd_manual vs 1st_manual)."""
    samples = discover_drive_split(root_dir, "test")
    rows = []
    for sample in samples:
        if sample.second_manual_path is None:
            continue
        gt = resize_mask(read_binary_mask(sample.mask_path), image_size)
        obs2 = resize_mask(read_binary_mask(sample.second_manual_path), image_size)
        fov = (
            resize_mask(read_binary_mask(sample.fov_path), image_size)
            if (use_fov_mask and sample.fov_path is not None)
            else None
        )
        metrics = compute_binary_metrics(gt, obs2.astype(np.float32), threshold=0.5, fov_mask=fov)
        rows.append(metrics)
    return summarize_metrics(rows)


def run_evaluation(
    model_path: str | Path,
    root_dir: str | Path = ".",
    output_dir: str | Path = "outputs/eval",
    image_size: tuple[int, int] = (512, 512),
    preprocessing: str = "clahe_rgb",
    use_fov_mask: bool = True,
    threshold: float = 0.5,
    batch_size: int = 2,
    save_visuals: bool = True,
    compare_second_observer: bool = True,
) -> dict:
    import tensorflow as tf

    model_file = Path(model_path)
    if not model_file.exists():
        raise FileNotFoundError(f"Model file not found: {model_file}")

    out_dir = Path(output_dir)
    pred_dir = out_dir / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    if save_visuals:
        pred_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading model from {model_file}...", flush=True)
    model = tf.keras.models.load_model(str(model_file), custom_objects=get_custom_objects(), compile=False)

    samples = discover_drive_split(root_dir, "test")
    print(f"Loaded {len(samples)} DRIVE test images (threshold={threshold:.4f}, fov_mask={use_fov_mask}).", flush=True)

    images, masks, fovs, origs = [], [], [], []
    for sample in samples:
        img, mask, fov, orig_u8 = load_sample_arrays(
            sample,
            image_size=image_size,
            preprocessing=preprocessing,
            use_fov_mask=use_fov_mask,
        )
        images.append(img)
        masks.append(mask)
        fovs.append(fov)
        origs.append(orig_u8)

    batch_x = np.stack(images, axis=0)
    t0 = time.perf_counter()
    preds = model.predict(batch_x, batch_size=batch_size, verbose=1)
    elapsed_s = time.perf_counter() - t0
    latency_ms = 1000.0 * elapsed_s / max(len(samples), 1)

    rows = []
    for sample, mask, fov, orig_u8, y_prob in tqdm(
        zip(samples, masks, fovs, origs, preds), total=len(samples), desc="Scoring & saving"
    ):
        eval_fov = fov if use_fov_mask else None
        m = compute_binary_metrics(mask, y_prob, threshold=threshold, fov_mask=eval_fov)
        y_bin = (y_prob.squeeze() >= threshold).astype(np.uint8)
        stats = compute_vessel_stats(y_bin, fov_mask=eval_fov)

        row = {"sample_id": sample.sample_id, **m, **stats}
        rows.append(row)

        if save_visuals:
            save_diagnostic_panel(
                pred_dir / f"{sample.sample_id}_panel.png",
                orig_rgb=orig_u8,
                y_true=mask,
                y_pred_bin=y_bin,
                fov_mask=eval_fov,
                dice_score=m["dice"],
            )

    summary = summarize_metrics(rows)
    df = pd.DataFrame(rows)
    csv_path = out_dir / "score.csv"
    df.to_csv(csv_path, index=False)

    result = {
        "model_path": str(model_file),
        "n_test_images": len(samples),
        "threshold": threshold,
        "use_fov_mask": use_fov_mask,
        "preprocessing": preprocessing,
        "inference_total_s": round(elapsed_s, 3),
        "latency_ms_per_image": round(latency_ms, 2),
        "metrics": summary,
    }

    if compare_second_observer:
        result["human_second_observer"] = evaluate_second_observer(
            root_dir=root_dir, image_size=image_size, use_fov_mask=use_fov_mask
        )

    summary_path = out_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)

    print("\n=== Test Results (FOV-masked) ===" if use_fov_mask else "\n=== Test Results ===")
    for key in ("dice", "iou", "auc_roc", "pr_auc", "sensitivity", "specificity", "precision", "mcc", "accuracy"):
        if key in summary:
            print(f"  {key:12s}: {summary[key]['mean']:.4f} +/- {summary[key]['std']:.4f}")
    print(f"  latency     : {latency_ms:.1f} ms/image ({elapsed_s:.2f}s total)")
    print(f"Saved metrics to {csv_path} and {summary_path}")
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained vessel segmentation model.")
    parser.add_argument("--config", default=None, help="Optional YAML config used for training.")
    parser.add_argument("--model", default=None, help="Path to .keras or .h5 checkpoint.")
    parser.add_argument("--root-dir", default=".", help="Dataset root containing test/.")
    parser.add_argument("--output-dir", default=None, help="Directory to save scores and visual panels.")
    parser.add_argument("--threshold", type=float, default=None, help="Override probability threshold.")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--no-fov-mask", action="store_true", help="Disable retinal FOV masking.")
    parser.add_argument("--no-visuals", action="store_true", help="Skip saving 4-panel PNGs.")
    parser.add_argument("--baseline-only", action="store_true", help="Only compute DRIVE 2nd-observer human baseline.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    if args.baseline_only:
        summary = evaluate_second_observer(root_dir=args.root_dir, use_fov_mask=not args.no_fov_mask)
        print("=== DRIVE 2nd Human Observer vs 1st Manual (FOV-masked) ===" if not args.no_fov_mask else "=== DRIVE 2nd Human Observer ===")
        for key in ("dice", "iou", "sensitivity", "specificity", "precision", "mcc", "accuracy"):
            if key in summary:
                print(f"  {key:12s}: {summary[key]['mean']:.4f} +/- {summary[key]['std']:.4f}")
        out_dir = Path(args.output_dir or "outputs/benchmarks")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / "human_baseline.json"
        with out_file.open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        print(f"Saved human baseline to {out_file}")
        return

    image_size = (512, 512)
    preprocessing = "clahe_rgb"
    use_fov_mask = not args.no_fov_mask
    threshold = 0.5
    model_path = args.model
    output_dir = args.output_dir or "outputs/eval"

    if args.config:
        cfg = load_config(args.config)
        image_size = cfg.data.image_size
        preprocessing = cfg.data.preprocessing
        use_fov_mask = cfg.data.use_fov_mask and not args.no_fov_mask
        output_dir = args.output_dir or str(Path(cfg.output_dir) / "eval")
        meta_file = Path(cfg.output_dir) / "run_metadata.json"
        if meta_file.exists():
            with meta_file.open("r", encoding="utf-8") as fh:
                meta = json.load(fh)
            if not model_path and meta.get("best_checkpoint"):
                # Normalize Windows backslashes so checkpoints also load cleanly on WSL2/Linux.
                model_path = str(Path(meta["best_checkpoint"].replace("\\", "/")))
            if args.threshold is None:
                threshold = float(meta.get("recommended_threshold", 0.5))
        elif not model_path:
            raise FileNotFoundError(
                f"Training metadata not found: {meta_file}. "
                f"Finish training for '{cfg.name}' first or pass --model explicitly."
            )
        elif cfg.evaluation.threshold is not None and args.threshold is None:
            threshold = float(cfg.evaluation.threshold)

    if args.threshold is not None:
        threshold = args.threshold

    if not model_path:
        raise FileNotFoundError("No model specified. Pass --config <trained_config.yaml> or --model <checkpoint>.")

    run_evaluation(
        model_path=model_path,
        root_dir=args.root_dir,
        output_dir=output_dir,
        image_size=image_size,
        preprocessing=preprocessing,
        use_fov_mask=use_fov_mask,
        threshold=threshold,
        batch_size=args.batch_size,
        save_visuals=not args.no_visuals,
    )


if __name__ == "__main__":
    main()
