from __future__ import annotations

import dataclasses
from typing import Literal

import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0, MobileNetV2
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess

from training.preprocessing.dataset import build_augmentation_pipeline

BackboneName = Literal["mobilenetv2", "efficientnetb0"]


LAST_CONV_LAYER_NAMES: dict[str, str] = {
    "mobilenetv2": "out_relu",
    "efficientnetb0": "top_activation",
}


@dataclasses.dataclass
class TransferModelBundle:
    model: tf.keras.Model
    base_model: tf.keras.Model
    backbone_name: BackboneName


def _build_backbone(backbone_name: BackboneName, input_shape: tuple[int, int, int]) -> tuple[tf.keras.Model, callable]:
    if backbone_name == "mobilenetv2":
        base_model = MobileNetV2(input_shape=input_shape, include_top=False, weights="imagenet")
        preprocess_fn = mobilenet_preprocess
    elif backbone_name == "efficientnetb0":
        base_model = EfficientNetB0(input_shape=input_shape, include_top=False, weights="imagenet")
        preprocess_fn = efficientnet_preprocess
    else:
        raise ValueError(f"Unknown backbone: {backbone_name}")

    return base_model, preprocess_fn


def build_transfer_model(
    input_shape: tuple[int, int, int],
    num_classes: int,
    backbone_name: BackboneName,
) -> TransferModelBundle:
    base_model, preprocess_fn = _build_backbone(backbone_name, input_shape)
    base_model.trainable = False  # Stage 1: frozen backbone

    inputs = tf.keras.Input(shape=input_shape, name="image_input")
    x = build_augmentation_pipeline()(inputs)


    x = tf.keras.layers.Lambda(preprocess_fn, name="backbone_preprocessing")(x)

    x = base_model(x, training=False)  # training=False keeps BatchNorm stats frozen in Stage 1
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)

    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", dtype="float32", name="predictions")(x)

    model = tf.keras.Model(inputs, outputs, name=f"transfer_{backbone_name}")

    return TransferModelBundle(model=model, base_model=base_model, backbone_name=backbone_name)


def unfreeze_for_fine_tuning(base_model: tf.keras.Model, num_layers_to_unfreeze: int) -> None:
    base_model.trainable = True
    for layer in base_model.layers[:-num_layers_to_unfreeze]:
        layer.trainable = False

    # BatchNorm layers must remain frozen even within the "unfrozen" tail —
    # updating BatchNorm running statistics on a small fine-tuning dataset
    # destabilizes the very features transfer learning relies on.
    for layer in base_model.layers[-num_layers_to_unfreeze:]:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False