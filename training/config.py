from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Literal


SEED: int = 42


# Project root is assumed to be the parent of `training/`.
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DATASET_PATH: Path = PROJECT_ROOT / "datasets" / "PlantVillage"
TRAIN_DIR: Path = DATASET_PATH / "train"
VAL_DIR: Path = DATASET_PATH / "val"
TEST_DIR: Path = DATASET_PATH / "test"

OUTPUT_PATH: Path = PROJECT_ROOT / "models" / "disease_detection"
CHECKPOINTS_DIR: Path = OUTPUT_PATH / "checkpoints"
LOGS_DIR: Path = OUTPUT_PATH / "logs"          
PLOTS_DIR: Path = OUTPUT_PATH / "plots"


# Image / dataset parameters

IMAGE_SIZE: tuple[int, int] = (224, 224)
NUM_CHANNELS: int = 3
BATCH_SIZE: int = 32

# Held-out split ratios used ONLY if DATASET_PATH has no pre-split
# train/val/test subfolders and we fall back to a single-directory split.
VALIDATION_SPLIT: float = 0.15
TEST_SPLIT: float = 0.15

INITIAL_EPOCHS: int = 15      # Stage 1: frozen backbone / custom CNN full training
FINE_TUNE_EPOCHS: int = 10    # Stage 2: fine-tuning unfrozen top layers

INITIAL_LEARNING_RATE: float = 1e-3
FINE_TUNE_LEARNING_RATE: float = 1e-5
FINE_TUNE_UNFREEZE_LAYERS: int = 30   # how many final backbone layers to unfreeze

EARLY_STOPPING_PATIENCE: int = 5
REDUCE_LR_PATIENCE: int = 3
REDUCE_LR_FACTOR: float = 0.5
MIN_LEARNING_RATE: float = 1e-7


# Valid values: "custom_cnn", "mobilenetv2", "efficientnetb0", or "all"
ModelName = Literal["custom_cnn", "mobilenetv2", "efficientnetb0"]
MODEL_SELECTION: ModelName | Literal["all"] = "all"

ALL_MODEL_NAMES: tuple[ModelName, ...] = ("custom_cnn", "mobilenetv2", "efficientnetb0")


USE_MIXED_PRECISION: bool = True


RESUME_TRAINING: bool = True


def as_dict() -> dict:
    
    return {
        "seed": SEED,
        "dataset_path": str(DATASET_PATH),
        "output_path": str(OUTPUT_PATH),
        "image_size": list(IMAGE_SIZE),
        "num_channels": NUM_CHANNELS,
        "batch_size": BATCH_SIZE,
        "validation_split": VALIDATION_SPLIT,
        "test_split": TEST_SPLIT,
        "initial_epochs": INITIAL_EPOCHS,
        "fine_tune_epochs": FINE_TUNE_EPOCHS,
        "initial_learning_rate": INITIAL_LEARNING_RATE,
        "fine_tune_learning_rate": FINE_TUNE_LEARNING_RATE,
        "fine_tune_unfreeze_layers": FINE_TUNE_UNFREEZE_LAYERS,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "reduce_lr_patience": REDUCE_LR_PATIENCE,
        "reduce_lr_factor": REDUCE_LR_FACTOR,
        "min_learning_rate": MIN_LEARNING_RATE,
        "model_selection": MODEL_SELECTION,
        "use_mixed_precision": USE_MIXED_PRECISION,
        "resume_training": RESUME_TRAINING,
    }


def ensure_output_dirs() -> None:
    """Creates every output directory this pipeline writes to, idempotently."""
    for path in (OUTPUT_PATH, CHECKPOINTS_DIR, LOGS_DIR, PLOTS_DIR):
        path.mkdir(parents=True, exist_ok=True)