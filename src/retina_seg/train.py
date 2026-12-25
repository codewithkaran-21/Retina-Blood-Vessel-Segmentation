"""Reproducible, leak-free training entrypoint with optional k-fold CV and val threshold tuning."""

from __future__ import annotations

import argparse
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np

from .config import ExperimentConfig, load_config
from .data import (
    Sample,
    build_tf_dataset,
    discover_drive_split,
    get_kfold_splits,
    get_train_val_split,
    load_sample_arrays,
)
from .losses import build_loss, dice_coef, iou_coef
from .metrics import find_best_threshold, summarize_metrics, compute_binary_metrics
from .models import build_model


def set_global_seed(seed: int) -> None:
    import tensorflow as tf

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    # Prevent TensorFlow from pre-allocating all VRAM on 4 GB GPUs (e.g. GTX 1650 Ti).
    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass


def _predict_samples(model, samples: list[Sample], cfg: ExperimentConfig) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    images, masks, fovs = [], [], []
    for sample in samples:
        img, mask, fov, _ = load_sample_arrays(
            sample,
            image_size=cfg.data.image_size,
            preprocessing=cfg.data.preprocessing,
            use_fov_mask=cfg.data.use_fov_mask,
        )
        images.append(img)
        masks.append(mask)
        fovs.append(fov)
    preds = model.predict(np.stack(images, axis=0), batch_size=cfg.training.batch_size, verbose=0)
    return masks, [p for p in preds], fovs


def train_single_fold(
    cfg: ExperimentConfig,
    train_samples: list[Sample],
    val_samples: list[Sample],
    fold_dir: Path,
    fold_label: str = "fold_0",
) -> dict:
    import tensorflow as tf
    from tensorflow.keras.callbacks import CSVLogger, EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, TensorBoard
    from tensorflow.keras.metrics import BinaryAccuracy, Precision, Recall
    from tensorflow.keras.optimizers import Adam

    fold_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = fold_dir / "best_model.keras"
    history_path = fold_dir / "history.csv"
    tb_dir = fold_dir / "tensorboard"

    print(
        f"[{fold_label}] Train={len(train_samples)} ({[s.sample_id for s in train_samples]}) | "
        f"Val={len(val_samples)} ({[s.sample_id for s in val_samples]})",
        flush=True,
    )

    train_ds = build_tf_dataset(
        train_samples,
        image_size=cfg.data.image_size,
        preprocessing=cfg.data.preprocessing,
        use_fov_mask=cfg.data.use_fov_mask,
        batch_size=cfg.training.batch_size,
        augment=cfg.data.augment,
        shuffle=True,
        seed=cfg.seed,
    )
    val_ds = build_tf_dataset(
        val_samples,
        image_size=cfg.data.image_size,
        preprocessing=cfg.data.preprocessing,
        use_fov_mask=cfg.data.use_fov_mask,
        batch_size=cfg.training.batch_size,
        augment=False,
        shuffle=False,
        seed=cfg.seed,
    )

    input_shape = (cfg.data.image_size[0], cfg.data.image_size[1], 3)
    model = build_model(
        architecture=cfg.model.architecture,
        input_shape=input_shape,
        base_filters=cfg.model.base_filters,
        dropout_rate=cfg.model.dropout_rate,
    )
    loss_fn = build_loss(
        name=cfg.loss.name,
        bce_weight=cfg.loss.bce_weight,
        dice_weight=cfg.loss.dice_weight,
        tversky_alpha=cfg.loss.tversky_alpha,
        tversky_beta=cfg.loss.tversky_beta,
    )
    model.compile(
        loss=loss_fn,
        optimizer=Adam(learning_rate=cfg.training.learning_rate),
        metrics=[BinaryAccuracy(name="accuracy"), dice_coef, iou_coef, Recall(name="recall"), Precision(name="precision")],
    )

    print(f"[{fold_label}] Model={model.name} params={model.count_params():,} loss={cfg.loss.name}", flush=True)

    callbacks = [
        ModelCheckpoint(str(checkpoint_path), monitor="val_loss", save_best_only=True, verbose=1),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=cfg.training.lr_factor,
            patience=cfg.training.lr_patience,
            min_lr=cfg.training.min_lr,
            verbose=1,
        ),
        CSVLogger(str(history_path)),
        EarlyStopping(
            monitor="val_loss",
            patience=cfg.training.early_stopping_patience,
            restore_best_weights=True,
            verbose=1,
        ),
    ]
    try:
        import tensorboard  # noqa: F401
        callbacks.append(TensorBoard(log_dir=str(tb_dir)))
    except ImportError:
        print(f"[{fold_label}] tensorboard not installed; skipping TensorBoard callback.", flush=True)

    # Do NOT pass miscomputed steps_per_epoch; Keras iterates the exact tf.data batch count.
    model.fit(train_ds, validation_data=val_ds, epochs=cfg.training.epochs, callbacks=callbacks, verbose=1)

    # Tune threshold strictly on the validation fold (never on test set!).
    val_trues, val_preds, val_fovs = _predict_samples(model, val_samples, cfg)
    best_thresh, best_val_dice = find_best_threshold(val_trues, val_preds, fov_masks=val_fovs)
    val_rows = [
        compute_binary_metrics(yt, yp, threshold=best_thresh, fov_mask=fov)
        for yt, yp, fov in zip(val_trues, val_preds, val_fovs)
    ]
    val_summary = summarize_metrics(val_rows)

    result = {
        "fold": fold_label,
        "checkpoint": str(checkpoint_path),
        "train_ids": [s.sample_id for s in train_samples],
        "val_ids": [s.sample_id for s in val_samples],
        "best_threshold": best_thresh,
        "best_val_dice": best_val_dice,
        "val_metrics": val_summary,
        "params": int(model.count_params()),
    }
    print(f"[{fold_label}] Best val Dice={best_val_dice:.4f} at threshold={best_thresh:.3f}", flush=True)
    return result


def run_training(cfg: ExperimentConfig) -> dict:
    import tensorflow as tf

    set_global_seed(cfg.seed)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_pool = discover_drive_split(cfg.data.root_dir, "training")
    print(f"Discovered {len(train_pool)} raw DRIVE training images (test set untouched).", flush=True)
    print(f"TensorFlow {tf.__version__} | GPUs: {tf.config.list_physical_devices('GPU')}", flush=True)

    if cfg.training.n_folds > 1:
        splits = get_kfold_splits(train_pool, n_folds=cfg.training.n_folds, seed=cfg.seed)
    else:
        splits = [get_train_val_split(train_pool, val_split=cfg.data.val_split, seed=cfg.seed)]

    fold_results = []
    for idx, (tr, va) in enumerate(splits):
        fold_label = f"fold_{idx}"
        fold_dir = out_dir / fold_label if len(splits) > 1 else out_dir
        fold_results.append(train_single_fold(cfg, tr, va, fold_dir=fold_dir, fold_label=fold_label))

    best_fold = max(fold_results, key=lambda r: r["best_val_dice"])
    mean_threshold = float(np.mean([r["best_threshold"] for r in fold_results]))
    mean_val_dice = float(np.mean([r["best_val_dice"] for r in fold_results]))

    metadata = {
        "name": cfg.name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "tensorflow_version": tf.__version__,
        "config": cfg.to_dict(),
        "folds": fold_results,
        "best_fold": best_fold["fold"],
        "best_checkpoint": best_fold["checkpoint"],
        "recommended_threshold": round(mean_threshold, 4),
        "mean_val_dice": round(mean_val_dice, 6),
    }

    meta_path = out_dir / "run_metadata.json"
    with meta_path.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)
    print(f"Training complete. Metadata saved to {meta_path}", flush=True)
    return metadata


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train retinal blood vessel segmentation model.")
    parser.add_argument("--config", default="configs/baseline_unet.yaml", help="Path to YAML config.")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--base-filters", type=int, default=None, help="Override model base filters.")
    parser.add_argument("--folds", type=int, default=None, help="Override number of CV folds.")
    parser.add_argument("--output-dir", type=str, default=None, help="Override output directory.")
    parser.add_argument("--dry-run", action="store_true", help="Validate config, data split, and model without training.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg.training.epochs = args.epochs
    if args.batch_size is not None:
        cfg.training.batch_size = args.batch_size
    if args.base_filters is not None:
        cfg.model.base_filters = args.base_filters
    if args.folds is not None:
        cfg.training.n_folds = args.folds
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    cfg.validate()

    if args.dry_run:
        train_pool = discover_drive_split(cfg.data.root_dir, "training")
        test_pool = discover_drive_split(cfg.data.root_dir, "test")
        model = build_model(
            cfg.model.architecture,
            input_shape=(cfg.data.image_size[0], cfg.data.image_size[1], 3),
            base_filters=cfg.model.base_filters,
            dropout_rate=cfg.model.dropout_rate,
        )
        print(
            f"[DRY RUN] config={cfg.name} arch={model.name} params={model.count_params():,} "
            f"train_pool={len(train_pool)} test_pool={len(test_pool)} folds={cfg.training.n_folds}",
            flush=True,
        )
        return

    run_training(cfg)


if __name__ == "__main__":
    main()
