"""Leak-free threshold re-tuning and probability ensembling across trained models."""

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
from .data import Sample, discover_drive_split, load_sample_arrays
from .evaluate import evaluate_second_observer
from .losses import get_custom_objects
from .metrics import compute_binary_metrics, compute_vessel_stats, find_best_threshold, summarize_metrics
from .visualize import save_diagnostic_panel


def _load_model_entry(config_path: str) -> tuple[dict, object]:
    import tensorflow as tf

    cfg = load_config(config_path)
    meta_path = Path(cfg.output_dir) / "run_metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Training metadata not found: {meta_path}")
    with meta_path.open("r", encoding="utf-8") as fh:
        meta = json.load(fh)

    ckpt_str = meta.get("best_checkpoint")
    if not ckpt_str:
        raise FileNotFoundError(f"No best_checkpoint recorded in {meta_path}")
    ckpt_path = Path(ckpt_str.replace("\\", "/"))
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")

    print(f"Loading {cfg.name} from {ckpt_path}...", flush=True)
    model = tf.keras.models.load_model(str(ckpt_path), custom_objects=get_custom_objects(), compile=False)
    info = {
        "name": cfg.name,
        "config_path": config_path,
        "checkpoint": str(ckpt_path),
        "preprocessing": cfg.data.preprocessing,
        "image_size": cfg.data.image_size,
        "use_fov_mask": cfg.data.use_fov_mask,
        "val_ids": meta["folds"][0]["val_ids"],
    }
    return info, model


def _predict_set(
    model,
    samples: list[Sample],
    image_size: tuple[int, int],
    preprocessing: str,
    use_fov_mask: bool,
    batch_size: int = 2,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray], float]:
    imgs, masks, fovs, origs = [], [], [], []
    for s in samples:
        im, mk, fov, orig = load_sample_arrays(
            s, image_size=image_size, preprocessing=preprocessing, use_fov_mask=use_fov_mask
        )
        imgs.append(im)
        masks.append(mk)
        fovs.append(fov)
        origs.append(orig)
    t0 = time.perf_counter()
    preds = model.predict(np.stack(imgs, axis=0), batch_size=batch_size, verbose=0)
    elapsed_s = time.perf_counter() - t0
    return masks, [p.squeeze() for p in preds], fovs, origs, elapsed_s


def run_ensemble(
    config_paths: list[str],
    root_dir: str = ".",
    output_dir: str = "outputs/ensemble",
    batch_size: int = 2,
    save_visuals: bool = True,
) -> dict:
    if len(config_paths) < 2:
        raise ValueError("Provide at least two --configs to build an ensemble.")

    entries = [_load_model_entry(cp) for cp in config_paths]
    infos = [e[0] for e in entries]
    models = [e[1] for e in entries]

    val_id_sets = [set(i["val_ids"]) for i in infos]
    if any(s != val_id_sets[0] for s in val_id_sets[1:]):
        raise ValueError("All ensembled models must share the exact same validation split for leak-free tuning.")

    image_size = infos[0]["image_size"]
    use_fov_mask = infos[0]["use_fov_mask"]
    shared_val_ids = val_id_sets[0]

    train_pool = discover_drive_split(root_dir, "training")
    val_samples = [s for s in train_pool if s.sample_id in shared_val_ids]
    test_samples = discover_drive_split(root_dir, "test")

    grid = np.linspace(0.10, 0.96, 44)
    val_probs_per_model: list[list[np.ndarray]] = []
    test_probs_per_model: list[list[np.ndarray]] = []
    val_masks: list[np.ndarray] = []
    val_fovs: list[np.ndarray] = []
    test_masks: list[np.ndarray] = []
    test_fovs: list[np.ndarray] = []
    test_origs: list[np.ndarray] = []
    retuned_singles: dict[str, dict] = {}
    total_test_s = 0.0

    for info, model in zip(infos, models):
        vm, vp, vf, _, _ = _predict_set(
            model, val_samples, image_size, info["preprocessing"], use_fov_mask, batch_size
        )
        tm, tp, tfov, torig, t_s = _predict_set(
            model, test_samples, image_size, info["preprocessing"], use_fov_mask, batch_size
        )
        total_test_s += t_s
        if not val_masks:
            val_masks, val_fovs = vm, vf
            test_masks, test_fovs, test_origs = tm, tfov, torig

        val_probs_per_model.append(vp)
        test_probs_per_model.append(tp)

        # Re-tune single model threshold on validation set only.
        best_th, best_vd = find_best_threshold(vm, vp, fov_masks=vf, candidates=grid)
        rows = [
            compute_binary_metrics(mk, p, threshold=best_th, fov_mask=fov if use_fov_mask else None)
            for mk, p, fov in zip(tm, tp, tfov)
        ]
        summary = summarize_metrics(rows)
        retuned_singles[info["name"]] = {
            "threshold": best_th,
            "val_dice": best_vd,
            "test_metrics": summary,
            "inference_s": round(t_s, 3),
        }
        print(
            f"[Single re-tuned] {info['name']}: th={best_th:.3f} | "
            f"val_dice={best_vd:.4f} | test_dice={summary['dice']['mean']:.4f} +/- {summary['dice']['std']:.4f}",
            flush=True,
        )

    # Equal-weight probability ensemble (tuned strictly on val).
    n_models = len(models)
    eq_val_probs = [np.mean([val_probs_per_model[m][i] for m in range(n_models)], axis=0) for i in range(len(val_samples))]
    eq_test_probs = [np.mean([test_probs_per_model[m][i] for m in range(n_models)], axis=0) for i in range(len(test_samples))]
    eq_th, eq_vd = find_best_threshold(val_masks, eq_val_probs, fov_masks=val_fovs, candidates=grid)

    # For 2-model ensembles, also search blending weight w on validation set only.
    best_weights = [1.0 / n_models] * n_models
    best_w_th, best_w_vd = eq_th, eq_vd
    if n_models == 2:
        for w0 in np.linspace(0.2, 0.8, 7):
            w1 = 1.0 - float(w0)
            blend_val = [w0 * val_probs_per_model[0][i] + w1 * val_probs_per_model[1][i] for i in range(len(val_samples))]
            th, vd = find_best_threshold(val_masks, blend_val, fov_masks=val_fovs, candidates=grid)
            if vd > best_w_vd:
                best_w_vd = vd
                best_w_th = th
                best_weights = [round(float(w0), 3), round(float(w1), 3)]

    ens_test_probs = [
        sum(best_weights[m] * test_probs_per_model[m][i] for m in range(n_models))
        for i in range(len(test_samples))
    ]

    out_dir = Path(output_dir)
    pred_dir = out_dir / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    if save_visuals:
        pred_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for sample, mk, fov, orig, prob in tqdm(
        zip(test_samples, test_masks, test_fovs, test_origs, ens_test_probs),
        total=len(test_samples),
        desc="Scoring ensemble",
    ):
        eval_fov = fov if use_fov_mask else None
        m = compute_binary_metrics(mk, prob, threshold=best_w_th, fov_mask=eval_fov)
        y_bin = (prob >= best_w_th).astype(np.uint8)
        stats = compute_vessel_stats(y_bin, fov_mask=eval_fov)
        rows.append({"sample_id": sample.sample_id, **m, **stats})
        if save_visuals:
            save_diagnostic_panel(
                pred_dir / f"{sample.sample_id}_panel.png",
                orig_rgb=orig,
                y_true=mk,
                y_pred_bin=y_bin,
                fov_mask=eval_fov,
                dice_score=m["dice"],
            )

    ens_summary = summarize_metrics(rows)
    eq_rows = [
        compute_binary_metrics(mk, p, threshold=eq_th, fov_mask=fov if use_fov_mask else None)
        for mk, p, fov in zip(test_masks, eq_test_probs, test_fovs)
    ]
    eq_summary = summarize_metrics(eq_rows)

    csv_path = out_dir / "score.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    human = evaluate_second_observer(root_dir=root_dir, image_size=image_size, use_fov_mask=use_fov_mask)
    result = {
        "models": [i["name"] for i in infos],
        "weights": dict(zip([i["name"] for i in infos], best_weights)),
        "threshold": best_w_th,
        "val_dice": best_w_vd,
        "use_fov_mask": use_fov_mask,
        "inference_total_s": round(total_test_s, 3),
        "latency_ms_per_image": round(1000.0 * total_test_s / max(len(test_samples), 1), 2),
        "equal_weight_ensemble": {"threshold": eq_th, "val_dice": eq_vd, "test_metrics": eq_summary},
        "retuned_single_models": retuned_singles,
        "metrics": ens_summary,
        "human_second_observer": human,
    }

    summary_path = out_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)

    print(
        f"\n=== Weighted Ensemble ({result['weights']}, th={best_w_th:.3f}) ==="
    )
    for key in ("dice", "iou", "auc_roc", "pr_auc", "sensitivity", "specificity", "precision", "mcc", "accuracy"):
        if key in ens_summary:
            print(f"  {key:12s}: {ens_summary[key]['mean']:.4f} +/- {ens_summary[key]['std']:.4f}")
    print(f"  latency     : {result['latency_ms_per_image']:.1f} ms/image ({total_test_s:.2f}s total)")
    print(f"Saved ensemble metrics to {csv_path} and {summary_path}")
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate re-tuned thresholds & probability ensemble.")
    parser.add_argument(
        "--configs",
        nargs="+",
        default=["configs/baseline_unet.yaml", "configs/attention_resunet.yaml"],
        help="List of trained YAML configs sharing the same validation split.",
    )
    parser.add_argument("--root-dir", default=".")
    parser.add_argument("--output-dir", default="outputs/ensemble")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--no-visuals", action="store_true")
    args = parser.parse_args(argv)
    run_ensemble(
        config_paths=args.configs,
        root_dir=args.root_dir,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        save_visuals=not args.no_visuals,
    )


if __name__ == "__main__":
    main()
