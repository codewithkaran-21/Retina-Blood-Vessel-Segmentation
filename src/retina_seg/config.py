"""Typed YAML configuration loading and validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


VALID_PREPROCESSING = {"raw", "clahe_rgb", "clahe_green_3ch"}
VALID_ARCHITECTURES = {"unet", "attention_resunet"}
VALID_LOSSES = {"dice", "bce_dice", "tversky"}


@dataclass
class DataConfig:
    root_dir: str = "."
    image_size: tuple[int, int] = (512, 512)  # (height, width)
    preprocessing: str = "clahe_rgb"
    val_split: float = 0.2
    use_fov_mask: bool = True
    augment: bool = True
    cache_in_memory: bool = True


@dataclass
class ModelConfig:
    architecture: str = "unet"
    base_filters: int = 32
    dropout_rate: float = 0.1


@dataclass
class LossConfig:
    name: str = "bce_dice"
    bce_weight: float = 0.5
    dice_weight: float = 0.5
    tversky_alpha: float = 0.3
    tversky_beta: float = 0.7


@dataclass
class TrainingConfig:
    batch_size: int = 4
    epochs: int = 80
    learning_rate: float = 3e-4
    lr_patience: int = 7
    lr_factor: float = 0.5
    min_lr: float = 1e-6
    early_stopping_patience: int = 15
    n_folds: int = 1


@dataclass
class EvaluationConfig:
    threshold: float | None = None
    save_visuals: bool = True
    compare_second_observer: bool = True


@dataclass
class ExperimentConfig:
    name: str = "baseline_unet"
    seed: int = 42
    output_dir: str = "outputs/baseline_unet"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    def validate(self) -> None:
        if len(self.data.image_size) != 2 or any(s <= 0 or s % 16 != 0 for s in self.data.image_size):
            raise ValueError(
                f"data.image_size must be two positive multiples of 16, got {self.data.image_size}"
            )
        if self.data.preprocessing not in VALID_PREPROCESSING:
            raise ValueError(
                f"data.preprocessing must be one of {sorted(VALID_PREPROCESSING)}, got {self.data.preprocessing}"
            )
        if not (0.0 < self.data.val_split < 1.0):
            raise ValueError(f"data.val_split must be in (0, 1), got {self.data.val_split}")
        if self.model.architecture not in VALID_ARCHITECTURES:
            raise ValueError(
                f"model.architecture must be one of {sorted(VALID_ARCHITECTURES)}, got {self.model.architecture}"
            )
        if self.model.base_filters <= 0:
            raise ValueError(f"model.base_filters must be positive, got {self.model.base_filters}")
        if not (0.0 <= self.model.dropout_rate < 1.0):
            raise ValueError(f"model.dropout_rate must be in [0, 1), got {self.model.dropout_rate}")
        if self.loss.name not in VALID_LOSSES:
            raise ValueError(f"loss.name must be one of {sorted(VALID_LOSSES)}, got {self.loss.name}")
        if self.training.batch_size <= 0 or self.training.epochs <= 0:
            raise ValueError("training.batch_size and training.epochs must be positive.")
        if self.training.n_folds < 1:
            raise ValueError(f"training.n_folds must be >= 1, got {self.training.n_folds}")
        if self.evaluation.threshold is not None and not (0.0 < self.evaluation.threshold < 1.0):
            raise ValueError(
                f"evaluation.threshold must be null or in (0, 1), got {self.evaluation.threshold}"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate an ExperimentConfig from a YAML file."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    data_raw = dict(raw.get("data", {}))
    if "image_size" in data_raw:
        data_raw["image_size"] = tuple(int(v) for v in data_raw["image_size"])

    cfg = ExperimentConfig(
        name=str(raw.get("name", cfg_path.stem)),
        seed=int(raw.get("seed", 42)),
        output_dir=str(raw.get("output_dir", f"outputs/{cfg_path.stem}")),
        data=DataConfig(**data_raw),
        model=ModelConfig(**raw.get("model", {})),
        loss=LossConfig(**raw.get("loss", {})),
        training=TrainingConfig(**raw.get("training", {})),
        evaluation=EvaluationConfig(**raw.get("evaluation", {})),
    )
    cfg.validate()
    return cfg
