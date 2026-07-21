from __future__ import annotations

import dataclasses
from pathlib import Path

import tensorflow as tf

from training import config


@dataclasses.dataclass(frozen=True)
class DatasetBundle:
    """Container for the three splits plus the resolved class names."""
    train: tf.data.Dataset
    val: tf.data.Dataset
    test: tf.data.Dataset
    class_names: list[str]
    num_classes: int


def _has_presplit_directories() -> bool:
    
    return config.TRAIN_DIR.exists() and config.VAL_DIR.exists() and config.TEST_DIR.exists()


def _load_presplit() -> tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, list[str]]:
    train_ds = tf.keras.utils.image_dataset_from_directory(
        config.TRAIN_DIR,
        labels="inferred",
        label_mode="categorical",
        image_size=config.IMAGE_SIZE,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        seed=config.SEED,
    )
    class_names = train_ds.class_names

    val_ds = tf.keras.utils.image_dataset_from_directory(
        config.VAL_DIR,
        labels="inferred",
        label_mode="categorical",
        image_size=config.IMAGE_SIZE,
        batch_size=config.BATCH_SIZE,
        shuffle=False,   # deterministic — required for reproducible val metrics across epochs
    )

    test_ds = tf.keras.utils.image_dataset_from_directory(
        config.TEST_DIR,
        labels="inferred",
        label_mode="categorical",
        image_size=config.IMAGE_SIZE,
        batch_size=config.BATCH_SIZE,
        shuffle=False,   # deterministic — required so predictions align with y_true for metrics
    )

    return train_ds, val_ds, test_ds, class_names


def _load_single_directory_split() -> tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, list[str]]:
   
    train_ds = tf.keras.utils.image_dataset_from_directory(
        config.DATASET_PATH,
        labels="inferred",
        label_mode="categorical",
        image_size=config.IMAGE_SIZE,
        batch_size=config.BATCH_SIZE,
        validation_split=config.VALIDATION_SPLIT + config.TEST_SPLIT,
        subset="training",
        seed=config.SEED,
        shuffle=True,
    )
    class_names = train_ds.class_names

    holdout_ds = tf.keras.utils.image_dataset_from_directory(
        config.DATASET_PATH,
        labels="inferred",
        label_mode="categorical",
        image_size=config.IMAGE_SIZE,
        batch_size=config.BATCH_SIZE,
        validation_split=config.VALIDATION_SPLIT + config.TEST_SPLIT,
        subset="validation",
        seed=config.SEED,
        shuffle=False,
    )

    # Split the combined holdout set into val/test halves deterministically.
    holdout_batches = tf.data.experimental.cardinality(holdout_ds).numpy()
    val_batches = int(holdout_batches * (config.VALIDATION_SPLIT / (config.VALIDATION_SPLIT + config.TEST_SPLIT)))

    val_ds = holdout_ds.take(val_batches)
    test_ds = holdout_ds.skip(val_batches)

    return train_ds, val_ds, test_ds, class_names


def _optimize(ds: tf.data.Dataset, *, training: bool) -> tf.data.Dataset:
 
    ds = ds.cache()
    if training:
        ds = ds.shuffle(buffer_size=1000, seed=config.SEED, reshuffle_each_iteration=True)
    return ds.prefetch(buffer_size=tf.data.AUTOTUNE)


def build_augmentation_pipeline() -> tf.keras.Sequential:
    
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal_and_vertical", seed=config.SEED),
            tf.keras.layers.RandomRotation(0.07, seed=config.SEED),          # ~25 degrees
            tf.keras.layers.RandomZoom(0.15, seed=config.SEED),
            tf.keras.layers.RandomTranslation(0.15, 0.15, seed=config.SEED),
        ],
        name="augmentation",
    )


def load_datasets() -> DatasetBundle:
    
    if _has_presplit_directories():
        train_ds, val_ds, test_ds, class_names = _load_presplit()
    else:
        train_ds, val_ds, test_ds, class_names = _load_single_directory_split()

    train_ds = _optimize(train_ds, training=True)
    val_ds = _optimize(val_ds, training=False)
    test_ds = _optimize(test_ds, training=False)

    return DatasetBundle(
        train=train_ds,
        val=val_ds,
        test=test_ds,
        class_names=class_names,
        num_classes=len(class_names),
    )


def unbatch_labels(ds: tf.data.Dataset) -> tf.Tensor:
   
    labels = [y for _, y in ds]
    return tf.concat(labels, axis=0)