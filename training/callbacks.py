from __future__ import annotations

from pathlib import Path

import tensorflow as tf

from training import config


def _checkpoint_path(model_name: str, stage: str) -> Path:
    return config.CHECKPOINTS_DIR / f"{model_name}_{stage}_best.keras"


def _csv_log_path(model_name: str, stage: str) -> Path:
    return config.LOGS_DIR / f"{model_name}_{stage}_history.csv"


def _tensorboard_log_dir(model_name: str, stage: str) -> Path:
    return config.LOGS_DIR / "tensorboard" / f"{model_name}_{stage}"


def build_callbacks(model_name: str, stage: str) -> list[tf.keras.callbacks.Callback]:
   
    config.ensure_output_dirs()
    (config.CHECKPOINTS_DIR).mkdir(parents=True, exist_ok=True)
    (config.LOGS_DIR / "tensorboard").mkdir(parents=True, exist_ok=True)

    checkpoint_cb = tf.keras.callbacks.ModelCheckpoint(
        filepath=str(_checkpoint_path(model_name, stage)),
        monitor="val_loss",
        save_best_only=True,
        save_weights_only=False,
        verbose=1,
    )

    csv_logger_cb = tf.keras.callbacks.CSVLogger(
        filename=str(_csv_log_path(model_name, stage)),
        append=True,   # append=True is what makes resumed training extend the same log file
    )

    tensorboard_cb = tf.keras.callbacks.TensorBoard(
        log_dir=str(_tensorboard_log_dir(model_name, stage)),
        histogram_freq=1,
    )

    early_stopping_cb = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=config.EARLY_STOPPING_PATIENCE,
        restore_best_weights=True,
        verbose=1,
    )

    reduce_lr_cb = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=config.REDUCE_LR_FACTOR,
        patience=config.REDUCE_LR_PATIENCE,
        min_lr=config.MIN_LEARNING_RATE,
        verbose=1,
    )

    return [checkpoint_cb, csv_logger_cb, tensorboard_cb, early_stopping_cb, reduce_lr_cb]


def find_resumable_checkpoint(model_name: str, stage: str) -> Path | None:
  
    if not config.RESUME_TRAINING:
        return None

    path = _checkpoint_path(model_name, stage)
    return path if path.exists() else None