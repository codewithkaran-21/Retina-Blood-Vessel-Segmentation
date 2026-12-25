# Retinal Blood Vessel Segmentation (`retina-vessel-seg`)

A reproducible, leak-free deep learning pipeline for **binary semantic segmentation of retinal blood vessels** from color fundus photographs on the **DRIVE** benchmark.

Built with **TensorFlow/Keras**, **GroupNormalization**, **online Albumentations**, **FOV-masked medical evaluation**, **validation-only threshold tuning**, **probability ensembling**, **human inter-observer benchmarking**, **TP/FP/FN error-map diagnostics**, and **automated CI tests**.

---

## Highlights

- **10.9× Dice improvement:** `0.0707` (legacy broken prototype) → **`0.7735 ± 0.0134`** (`AttentionResUNet`, re-tuned threshold `0.960`) — within **0.014 Dice** of the **DRIVE 2nd human observer (`0.7878 ± 0.0199`)**.
- **Best ranking & cleanest masks from ensembling:** Blending `UNet` (`clahe_rgb`, `bce_dice`) + `AttentionResUNet` (`clahe_green_3ch`, `tversky`) reached **`0.9648 ± 0.0077` AUC-ROC** and **`0.8602 ± 0.0159` PR-AUC**, while reducing fragmented false-positive components by **~19%** (`105.1 → 85.3`).
- **Peak single-image performance:** Test image `02` scored **`0.8101` Dice** / **`0.6809` IoU** / **`0.9736` AUC-ROC** / **`0.9006` PR-AUC**, exceeding the average human inter-observer agreement.
- **Zero data leakage & full reproducibility:** Typed YAML configs, deterministic numeric-ID DRIVE pairing, strict train/val/test separation, lossless `.gif`/`.tif`/`.png` mask handling, and **16/16 passing automated unit & regression tests**.

---

## Problem Statement & Clinical Motivation

Retinal fundus photography is a non-invasive imaging modality widely used to screen for:
- **Diabetic retinopathy**
- **Glaucoma**
- **Hypertensive retinopathy**
- **Age-related macular degeneration**

Accurate segmentation of the retinal vascular tree enables automated quantification of **vessel density, branching patterns, tortuosity, and capillary dropout**.

### Why Accuracy Is Misleading Here
Retinal blood vessels occupy only a small fraction of pixels inside the circular retinal field of view (FOV). A model that predicts mostly background can achieve **~95% pixel accuracy** while missing almost every vessel. In fact, the legacy broken model in this repo achieved **higher raw accuracy (`0.9500`)** than a **second human ophthalmologist (`0.9472`)**, while scoring only **`0.0707` Dice** vs **`0.7878`**.

This project therefore optimizes and reports **FOV-masked overlap and ranking metrics**: **Dice (F1), IoU (Jaccard), AUC-ROC, PR-AUC, Sensitivity (Recall), Specificity, Precision, and Matthews Correlation Coefficient (MCC)**.

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["Raw DRIVE (.tif / .gif)"] --> B["FOV Mask + CLAHE Preprocessing"]
    B --> C["Leak-Free Split / K-Fold CV"]
    C --> D["Online Albumentations (Train Only)"]
    D --> E["UNet / AttentionResUNet (GroupNorm)"]
    E --> F["BCE+Dice / Tversky Loss"]
    F --> G["Val-Only Threshold Tuning (0.10-0.96)"]
    G --> H["Probability Ensemble (Val-Weighted)"]
    H --> I["FOV-Masked Test Eval + 2nd Observer"]
    I --> J["4-Panel Error Maps + JSON/CSV Reports"]
```

---

## Dataset Setup (DRIVE)

This pipeline reads raw **DRIVE** files directly by numeric image ID (ignoring any stray `.jpg` exports):

```text
training/
├── images/        # 20 color fundus images (21_training.tif .. 40_training.tif)
├── 1st_manual/    # 20 primary manual vessel masks (21_manual1.gif .. 40_manual1.gif)
└── mask/          # 20 retinal FOV masks (21_training_mask.gif .. 40_training_mask.gif)
test/
├── images/        # 20 color fundus images (01_test.tif .. 20_test.tif)
├── 1st_manual/    # 20 primary manual vessel masks (01_manual1.gif .. 20_manual1.gif)
├── 2nd_manual/    # 20 secondary human annotator masks (inter-observer benchmark)
└── mask/          # 20 retinal FOV masks (01_test_mask.gif .. 20_test_mask.gif)
```

- **Strict split:** `training/` (20 images) is split deterministically (`seed=42`) into **16 train / 4 val** (`val_ids: ['21', '22', '36', '38']`) — or **k-fold CV** via `training.n_folds`.
- **Untouched test set:** `test/` (20 images) is never used for training, early stopping, checkpointing, threshold selection, or ensemble weight tuning.
- **Lossless masks:** Masks are resized with `cv2.INTER_NEAREST` and binarized at `> 127` (never saved as lossy JPEG).

---

## Visual Prediction Results

Each panel shows **Original Fundus | Ground Truth | Prediction | Error Map** *(Green = True Positive, Red = False Positive, Blue = False Negative)*.

### Weighted Ensemble — Best Test Case (`02_test`, Dice = `0.8101`, AUC-ROC = `0.9736`)
![Ensemble Best Case 02](docs/assets/ensemble_best_02.png)

### Weighted Ensemble — Strong Typical Case (`04_test`, Dice = `0.7940`, 58 components)
![Ensemble Strong Case 04](docs/assets/ensemble_strong_04.png)

### Weighted Ensemble — Hardest Test Case (`11_test`, Dice = `0.7535`, AUC-ROC = `0.9549`)
![Ensemble Hardest Case 11](docs/assets/ensemble_hardest_11.png)

### Side-by-Side Single-Model Comparison on Test Image `01`
**Fixed `UNet` + `GroupNorm` (`clahe_rgb`, `bce_dice`, Dice = `0.777`):**
![Baseline UNet 01](docs/assets/baseline_unet_01.png)

**`AttentionResUNet` + `GroupNorm` (`clahe_green_3ch`, `tversky`, `th=0.800`, Dice = `0.761`):**
![Attention ResUNet 01](docs/assets/attention_resunet_01.png)

> *Notice in the error maps how both models capture major and medium vessels cleanly (solid green), with errors concentrated along 1–2 pixel vessel edges and faint capillary tips (thin red/blue outlines).*

---

## Verified Benchmark Results (DRIVE Test Set, `512×512`)

All new experiments share the exact same leak-free split (**16 train / 4 val** from `training/`, **20 held-out test** images), evaluated strictly inside the retinal **FOV mask**.

| Experiment | Params | Thresh | FOV | Dice (F1) | IoU (Jaccard) | AUC-ROC | PR-AUC | Sensitivity | Specificity | Precision | MCC | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Human 2nd Observer** (`2nd_manual` vs `1st_manual`) | — | — | Yes | **0.7878 ± 0.0199** | **0.6504 ± 0.0272** | 0.8742 | 0.6523 | 0.7759 ± 0.0582 | 0.9725 ± 0.0081 | 0.8063 ± 0.0434 | 0.7598 ± 0.0204 | 0.9472 ± 0.0047 |
| Legacy Broken Prototype (`files/score.csv`) | — | 0.500 | No | 0.0707 ± 0.0521 | 0.0373 ± 0.0283 | — | — | 0.0700 ± 0.0737 | — | 0.1170 ± 0.0763 | — | 0.9500 ± 0.0210 |
| Fixed `UNet` + `BatchNorm` *(pre-GroupNorm)* | 7.77M | 0.200 | Yes | 0.0183 ± 0.0175 | 0.0093 ± 0.0091 | 0.7409 ± 0.0256 | 0.3317 ± 0.0435 | 0.0096 ± 0.0094 | 0.9956 ± 0.0022 | 0.2479 ± 0.1812 | 0.0243 ± 0.0396 | 0.8702 ± 0.0122 |
| Fixed `UNet` + `GroupNorm` *(initial `th=0.575`)* | 7.76M | 0.575 | Yes | 0.7651 ± 0.0180 | 0.6199 ± 0.0236 | 0.9597 ± 0.0086 | 0.8483 ± 0.0193 | 0.7622 ± 0.0526 | **0.9673 ± 0.0073** | **0.7732 ± 0.0429** | 0.7330 ± 0.0195 | 0.9409 ± 0.0044 |
| Fixed `UNet` + `GroupNorm` *(re-tuned)* | 7.76M | 0.560 | Yes | 0.7652 ± 0.0178 | 0.6201 ± 0.0234 | 0.9597 ± 0.0086 | 0.8483 ± 0.0193 | 0.7652 ± 0.0524 | 0.9667 ± 0.0074 | 0.7703 ± 0.0430 | 0.7330 ± 0.0193 | 0.9407 ± 0.0043 |
| `AttentionResUNet` + `GroupNorm` *(initial `th=0.800`)* | 8.20M | 0.800 | Yes | 0.7653 ± 0.0155 | 0.6200 ± 0.0205 | 0.9598 ± 0.0091 | 0.8483 ± 0.0169 | **0.8526 ± 0.0385** | 0.9461 ± 0.0076 | 0.6970 ± 0.0395 | 0.7334 ± 0.0141 | 0.9339 ± 0.0034 |
| **`AttentionResUNet` + `GroupNorm` *(re-tuned)*** | 8.20M | 0.960 | Yes | **0.7735 ± 0.0134** | **0.6308 ± 0.0180** | 0.9598 ± 0.0091 | 0.8483 ± 0.0169 | 0.8273 ± 0.0408 | 0.9554 ± 0.0066 | 0.7294 ± 0.0376 | **0.7413 ± 0.0138** | 0.9387 ± 0.0034 |
| Ensemble *(equal 0.5 / 0.5)* | 15.97M | 0.700 | Yes | 0.7714 ± 0.0143 | 0.6281 ± 0.0192 | 0.9641 ± 0.0079 | 0.8585 ± 0.0163 | 0.7816 ± 0.0500 | 0.9652 ± 0.0073 | 0.7661 ± 0.0409 | 0.7395 ± 0.0154 | **0.9414 ± 0.0036** |
| **Ensemble *(val-weighted 0.2 / 0.8)*** | 15.97M | 0.800 | Yes | **0.7729 ± 0.0136** | **0.6301 ± 0.0182** | **0.9648 ± 0.0077** | **0.8602 ± 0.0159** | 0.8317 ± 0.0413 | 0.9541 ± 0.0073 | 0.7252 ± 0.0394 | 0.7409 ± 0.0135 | 0.9382 ± 0.0034 |

### Per-Image Metrics — Weighted Ensemble (`0.2 UNet + 0.8 AttentionResUNet`, `th=0.800`)

| Image | Dice (F1) | IoU | AUC-ROC | PR-AUC | Sensitivity | Specificity | Precision | MCC | Vessel Density (%) | Components |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `01` | 0.7694 | 0.6252 | 0.9716 | 0.8622 | 0.8704 | 0.9410 | 0.6894 | 0.7368 | 16.521 | 85 |
| **`02`** | **0.8101** | **0.6809** | 0.9736 | **0.9006** | 0.8486 | 0.9566 | 0.7750 | **0.7760** | 16.398 | 65 |
| `03` | 0.7743 | 0.6317 | 0.9600 | 0.8607 | 0.7855 | 0.9583 | 0.7634 | 0.7351 | 15.036 | 132 |
| `04` | 0.7940 | 0.6584 | 0.9602 | 0.8730 | 0.8145 | 0.9632 | 0.7745 | 0.7614 | 14.123 | **58** |
| `05` | 0.7888 | 0.6512 | 0.9584 | 0.8686 | 0.8030 | 0.9635 | 0.7751 | 0.7552 | 14.044 | 84 |
| `06` | 0.7731 | 0.6301 | 0.9543 | 0.8506 | 0.7601 | **0.9662** | **0.7865** | 0.7367 | 13.611 | 79 |
| `07` | 0.7763 | 0.6344 | 0.9555 | 0.8520 | 0.7998 | 0.9603 | 0.7542 | 0.7415 | 14.027 | 80 |
| `08` | 0.7627 | 0.6165 | 0.9574 | 0.8368 | 0.7853 | 0.9605 | 0.7414 | 0.7278 | 13.358 | 103 |
| `09` | 0.7646 | 0.6189 | 0.9601 | 0.8436 | 0.8077 | 0.9594 | 0.7258 | 0.7327 | 13.074 | 76 |
| `10` | 0.7609 | 0.6141 | 0.9624 | 0.8444 | 0.8235 | 0.9539 | 0.7072 | 0.7286 | 13.857 | 103 |
| `11` | 0.7535 | 0.6045 | 0.9549 | 0.8408 | 0.8130 | 0.9486 | 0.7022 | 0.7162 | 15.022 | 91 |
| `12` | 0.7756 | 0.6335 | 0.9678 | 0.8654 | 0.8444 | 0.9524 | 0.7172 | 0.7438 | 14.733 | 74 |
| `13` | 0.7692 | 0.6250 | 0.9584 | 0.8511 | 0.7937 | 0.9555 | 0.7462 | 0.7303 | 15.056 | 100 |
| `14` | 0.7630 | 0.6168 | 0.9706 | 0.8588 | 0.8578 | 0.9482 | 0.6871 | 0.7335 | 14.614 | 86 |
| `15` | 0.7537 | 0.6047 | 0.9726 | 0.8594 | 0.8845 | 0.9459 | 0.6566 | 0.7305 | 14.096 | 94 |
| `16` | 0.7885 | 0.6508 | 0.9699 | 0.8728 | 0.8402 | 0.9563 | 0.7428 | 0.7564 | 14.766 | 83 |
| `17` | 0.7686 | 0.6242 | 0.9591 | 0.8403 | 0.8057 | 0.9592 | 0.7348 | 0.7355 | 13.488 | 94 |
| `18` | 0.7701 | 0.6261 | 0.9735 | 0.8595 | 0.8824 | 0.9467 | 0.6831 | 0.7438 | 14.873 | 61 |
| `19` | 0.7783 | 0.6371 | 0.9760 | 0.8856 | 0.9034 | 0.9432 | 0.6837 | 0.7531 | 15.809 | 75 |
| `20` | 0.7633 | 0.6172 | **0.9792** | 0.8774 | **0.9104** | 0.9435 | 0.6571 | 0.7427 | 14.717 | 83 |
| **Mean ± Std** | **0.7729 ± 0.0136** | **0.6301 ± 0.0182** | **0.9648 ± 0.0077** | **0.8602 ± 0.0159** | **0.8317 ± 0.0413** | **0.9541 ± 0.0073** | **0.7252 ± 0.0394** | **0.7409 ± 0.0135** | **14.561 ± 0.917** | **85.3 ± 16.4** |

### Vessel Morphology & Latency Comparison

| Model | Avg. Vessel Pixels | Avg. Vessel Density (%) | Avg. Connected Components | Batched CPU Eval Latency |
| :--- | :---: | :---: | :---: | :---: |
| `baseline_unet` (`th=0.575`) | 22,575.9 | 12.52% | 105.1 ± 22.0 | **895 ms/img** (17.90s / 20) |
| `attention_resunet` (`th=0.800`) | 27,995.9 | 15.53% | 98.6 ± 21.5 | 1,639 ms/img (32.77s / 20) |
| **Weighted Ensemble (`0.2 / 0.8`)** | 26,249.0 | 14.56% | **85.3 ± 16.4** | 2,693 ms/img (53.86s / 20) |

---

## Model & Experiment Configurations

| Parameter | `configs/baseline_unet.yaml` | `configs/attention_resunet.yaml` |
| :--- | :--- | :--- |
| Architecture | 4-stage `UNet` (`3×3` conv, `GroupNorm`) | 4-stage `AttentionResUNet` (residual blocks + attention gates, `GroupNorm`) |
| Trainable Parameters | `7,763,041` | `8,201,525` |
| Input Preprocessing | `clahe_rgb` (CLAHE on LAB L-channel) | `clahe_green_3ch` (CLAHE on green channel, stacked 3×) |
| Loss Function | `bce_dice` (`0.5` BCE + `0.5` soft Dice) | `tversky` (`α=0.3`, `β=0.7`) |
| Dropout / LR / Batch | `0.10` / `3e-4` / `2` | `0.15` / `3e-4` / `2` |
| Online Augmentations | Horizontal/Vertical flip, RandomRotate90, Affine, ElasticTransform, RandomBrightnessContrast | Same (applied to training fold only) |

---

## Engineering Postmortem: Bugs Found & Fixed

Every major jump in this project came from identifying a real bug with empirical verification:

| # | Area | Root Cause | Evidence / Impact | Fix |
| :---: | :--- | :--- | :--- | :--- |
| 1 | **U-Net graph bug** | `conv_blocks` passed `inputs` (not `x`) into the second `Conv2D`, discarding the first conv+BN+ReLU; used `2×2` kernels; decoder had no conv blocks after `Concatenate`. | Legacy model collapsed to `0.0707` Dice. | Fixed double `3×3` conv blocks, added decoder refinement, added graph regression test in `tests/test_models.py`. |
| 2 | **Small-batch `BatchNorm` collapse** | With 16 images and `batch_size=2–4` (4–8 steps/epoch), Keras `BatchNormalization(momentum=0.99)` moving stats stayed heavily stale at val/test time. | Same weights scored **`0.0012` Dice** (`training=False`) vs **`0.7575` Dice** (`training=True`)! Eval collapsed to `0.0183` Dice. | Replaced all `BatchNormalization` layers with `GroupNormalization` (largest divisor ≤ 8). Zero train/eval drift verified by unit test. |
| 3 | **Data leakage** | `train.py` validated, checkpointed, and early-stopped directly on `new_data/test`. | Test metrics were optimistically biased. | Enforced split strictly from `training/` only (single split or k-fold CV); `test/` untouched until evaluation. |
| 4 | **Epoch truncation** | `len(train_dataset) // batch_size` divided an already-batched `tf.data.Dataset` by `batch_size` again. | Skipped ~half of every epoch silently. | Removed manual `steps_per_epoch` override so Keras iterates exact batch count. |
| 5 | **Lossy JPEG masks** | Binary masks resized with bilinear interpolation and saved as `.jpg`; `(x / 255.0).astype(np.int32)` truncated near-white pixels (`254`) to `0`. | Corrupt mask artifacts (`[0,1,2,3,...]`) around thin vessels. | Direct raw `.tif`/`.gif` loading, `cv2.INTER_NEAREST` resizing, `> 127` binarization, and lossless `.png` export. |
| 6 | **Windows path bug** | `eval.py` parsed filenames with `x.split("/")[-1]`, breaking on `\` paths. | `cv2.imwrite` silently returned `False` and saved zero images. | Cross-platform `pathlib` / `os.path`, loud `OSError` on write failure, normalized checkpoint paths between Windows & WSL2. |
| 7 | **Silent eval fallback** | Passing `--config` when `run_metadata.json` was missing silently fell back to evaluating `outputs/baseline_unet/best_model.keras`. | Misattributed metrics when training stopped early. | Now raises `FileNotFoundError` unless `--model` is explicitly passed. |
| 8 | **Threshold ceiling** | Tversky loss (`α=0.3, β=0.7`) shifts probabilities upward; original search grid stopped at `0.80`. | Re-tuning to `0.10–0.96` lifted `AttentionResUNet` from **`0.7653 → 0.7735` Dice** (+0.0082) with zero retraining. | Widened default `find_best_threshold` grid to `np.linspace(0.10, 0.96, 44)`. |

---

## Project Structure

```text
├── configs/
│   ├── baseline_unet.yaml        # Fixed 4-stage UNet + CLAHE RGB + BCE+Dice
│   └── attention_resunet.yaml    # 4-stage AttentionResUNet + CLAHE Green + Tversky
├── docs/assets/                  # Curated prediction & error-map panels for README
├── src/retina_seg/
│   ├── config.py                 # Typed YAML config dataclasses & validation
│   ├── preprocessing.py          # Lossless I/O, CLAHE modes, FOV masking, nearest-neighbor resize
│   ├── data.py                   # Numeric-ID DRIVE pairing, k-fold splits, online Albumentations
│   ├── models.py                 # UNet & AttentionResUNet (GroupNorm)
│   ├── losses.py                 # Per-image Dice, IoU, BCE+Dice, and Tversky losses
│   ├── metrics.py                # FOV-masked metrics, threshold tuning, vessel morphology stats
│   ├── visualize.py              # 4-panel error maps (TP/FP/FN) & vessel overlays
│   ├── train.py                  # Reproducible training + GPU memory growth + val threshold tuning
│   ├── evaluate.py               # Held-out test evaluation + 2nd human observer comparison
│   ├── ensemble.py               # Leak-free threshold re-tuning & probability ensemble CLI
│   └── predict.py                # Single-image / directory inference CLI
├── tests/
│   ├── test_data.py              # Config validation, zero-leakage split, loud missing-metadata error
│   ├── test_metrics.py           # FOV masking, edge cases, threshold tuning, vessel stats
│   ├── test_models.py            # Output shapes, graph regression test, GroupNorm train==eval test
│   └── test_preprocessing.py     # CLAHE modes, binary resize, FOV zeroing, PNG roundtrip
├── .github/workflows/ci.yml      # Ruff lint + unit test CI on push/PR
├── train.py / eval.py            # Backward-compatible root CLI wrappers
├── model.py / metrics.py         # Backward-compatible root re-exports
├── pyproject.toml                # Package metadata, optional extras, CLI console scripts
└── requirements.txt
```

---

## Quickstart & Reproducing Results

### 1. Installation

**Windows (CPU-only for TF >= 2.11):**
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e . --no-deps
```

**WSL2 / Ubuntu with NVIDIA GPU *(recommended for fast training)*:**
> Native Windows TensorFlow `>= 2.11` runs CPU-only. With WSL2 + an existing Windows NVIDIA driver (do **not** install Linux display drivers inside Ubuntu), a GTX 1650 Ti (4 GB VRAM) trains at **~2s/epoch**.

```bash
sudo apt update && sudo apt install -y python3-venv python3-pip libgl1 libglib2.0-0
python3 -m venv .venv-wsl
source .venv-wsl/bin/activate
pip install --upgrade pip
pip install "tensorflow[and-cuda]" tensorboard
pip install numpy pandas opencv-python albumentations imageio scikit-learn PyYAML tqdm
pip install -e . --no-deps
python -c "import tensorflow as tf; print('TF:', tf.__version__, 'GPUs:', tf.config.list_physical_devices('GPU'))"
```

### 2. Compute the DRIVE Human 2nd-Observer Baseline
```bash
python eval.py --baseline-only
```

### 3. Dry-Run & Train
```bash
# Validate config, dataset pairing, and model without training
python train.py --config configs/baseline_unet.yaml --dry-run

# Train baseline UNet (GPU memory growth enabled automatically)
python train.py --config configs/baseline_unet.yaml --batch-size 2

# Train AttentionResUNet
python train.py --config configs/attention_resunet.yaml --batch-size 2
```

### 4. Evaluate on Held-Out DRIVE Test Set
```bash
python eval.py --config configs/baseline_unet.yaml
python eval.py --config configs/attention_resunet.yaml
```

### 5. Re-Tune Thresholds & Run Probability Ensemble
```bash
python -m retina_seg.ensemble --configs configs/baseline_unet.yaml configs/attention_resunet.yaml
```
Generates `outputs/ensemble/summary.json`, `outputs/ensemble/score.csv`, and 4-panel error maps in `outputs/ensemble/predictions/`.

### 6. Inference on New Fundus Images
Outputs a binary vessel mask PNG, green vessel overlay PNG, and `report.json` with latency, vessel density (%), and connected component count:
```bash
python -m retina_seg.predict \
  --model outputs/attention_resunet/best_model.keras \
  --input test/images/01_test.tif \
  --preprocessing clahe_green_3ch \
  --threshold 0.96 \
  --output-dir outputs/inference
```

### 7. Automated Tests
```bash
python -m unittest discover -s tests -v
```
All **16/16** tests pass locally (covering preprocessing, lossless mask roundtrip, FOV metrics, threshold tuning, leak-free k-fold splits, U-Net graph connectivity, `GroupNormalization` train/eval invariance, loss exactness, and loud missing-metadata errors).

---

## Roadmap
- Run full 5-fold cross-validation (`n_folds: 5`) for both `UNet` and `AttentionResUNet` and evaluate out-of-fold ensembles.
- Test cross-dataset generalization on **STARE** and **CHASE_DB1** (zero-shot domain shift evaluation).
- Export trained checkpoints to **ONNX** (FP16/INT8) with CPU latency benchmarks.
- Add a lightweight **FastAPI + Gradio/Streamlit** demo for interactive overlay inspection and vessel density reporting.

## License
MIT — see [LICENSE](LICENSE).
