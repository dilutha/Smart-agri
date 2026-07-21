from __future__ import annotations

import tensorflow as tf

from training.preprocessing.dataset import build_augmentation_pipeline


def build_custom_cnn(input_shape: tuple[int, int, int], num_classes: int) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=input_shape, name="image_input")

    x = build_augmentation_pipeline()(inputs)
    x = tf.keras.layers.Rescaling(1.0 / 255.0, name="rescaling")(x)

    x = tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu", name="conv_block1")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling2D(2)(x)

    x = tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu", name="conv_block2")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling2D(2)(x)

    x = tf.keras.layers.Conv2D(128, 3, padding="same", activation="relu", name="conv_block3")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling2D(2)(x)

    x = tf.keras.layers.Conv2D(256, 3, padding="same", activation="relu", name="conv_block4_last_conv")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling2D(2)(x)

    x = tf.keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.5)(x)

  
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", dtype="float32", name="predictions")(x)

    return tf.keras.Model(inputs, outputs, name="custom_cnn")



LAST_CONV_LAYER_NAME: str = "conv_block4_last_conv"