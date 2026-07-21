from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import tensorflow as tf

from training import config, metrics, plots
from training.callbacks import build_callbacks, find_resumable_checkpoint
from training.models.custom_cnn import LAST_CONV_LAYER_NAME as CUSTOM_CNN_LAST_CONV
from training.models.custom_cnn import build_custom_cnn
from training.models.transfer_learning import (
    LAST_CONV_LAYER_NAMES,
    build_transfer_model,
    unfreeze_for_fine_tuning,
)
from training.preprocessing.dataset import DatasetBundle, load_datasets


def _configure_hardware() -> None:
    
    gpus = tf.config.list_physical_devices("GPU")
    print(f"Detected compute devices — GPUs: {len(gpus)} | Platform: {platform.platform()}")

    if config.USE_MIXED_PRECISION and gpus:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
        print("Mixed precision policy enabled: mixed_float16")
    else:
        print("Mixed precision NOT enabled (no GPU detected or disabled in config)")

    tf.random.set_seed(config.SEED)


def _compile_model(model: tf.keras.Model, learning_rate: float) -> None:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )


def _train_stage(
    model: tf.keras.Model,
    model_name: str,
    stage: str,
    epochs: int,
    dataset_bundle: DatasetBundle,
) -> None:
    
    resumable_path = find_resumable_checkpoint(model_name, stage)
    if resumable_path is not None:
        print(f"Resuming {model_name} ({stage}) from checkpoint: {resumable_path}")
        model.load_weights(str(resumable_path))

    callback_list = build_callbacks(model_name, stage)

    model.fit(
        dataset_bundle.train,
        validation_data=dataset_bundle.val,
        epochs=epochs,
        callbacks=callback_list,
        verbose=1,
    )


def _train_custom_cnn(dataset_bundle: DatasetBundle) -> tuple[tf.keras.Model, float, str]:
    model = build_custom_cnn((*config.IMAGE_SIZE, config.NUM_CHANNELS), dataset_bundle.num_classes)
    _compile_model(model, config.INITIAL_LEARNING_RATE)

    start = time.perf_counter()
    _train_stage(model, "custom_cnn", "initial", config.INITIAL_EPOCHS, dataset_bundle)
    training_time = time.perf_counter() - start

    plots.plot_training_curves("custom_cnn", "initial")
    return model, training_time, CUSTOM_CNN_LAST_CONV


def _train_transfer_model(dataset_bundle: DatasetBundle, backbone_name: str) -> tuple[tf.keras.Model, float, str]:
    bundle = build_transfer_model(
        (*config.IMAGE_SIZE, config.NUM_CHANNELS), dataset_bundle.num_classes, backbone_name
    )
    _compile_model(bundle.model, config.INITIAL_LEARNING_RATE)

    start = time.perf_counter()

    # Stage 1: frozen backbone, train the new classification head only.
    _train_stage(bundle.model, backbone_name, "initial", config.INITIAL_EPOCHS, dataset_bundle)

    # Stage 2: unfreeze top layers, recompile at a low LR, fine-tune.
    unfreeze_for_fine_tuning(bundle.base_model, config.FINE_TUNE_UNFREEZE_LAYERS)
    _compile_model(bundle.model, config.FINE_TUNE_LEARNING_RATE)
    _train_stage(bundle.model, backbone_name, "finetune", config.FINE_TUNE_EPOCHS, dataset_bundle)

    training_time = time.perf_counter() - start

    plots.plot_training_curves(backbone_name, "initial")
    plots.plot_training_curves(backbone_name, "finetune")

    return bundle.model, training_time, LAST_CONV_LAYER_NAMES[backbone_name]


MODEL_TRAINERS = {
    "custom_cnn": _train_custom_cnn,
    "mobilenetv2": lambda ds: _train_transfer_model(ds, "mobilenetv2"),
    "efficientnetb0": lambda ds: _train_transfer_model(ds, "efficientnetb0"),
}


def _resolve_models_to_train() -> list[str]:
    if config.MODEL_SELECTION == "all":
        return list(config.ALL_MODEL_NAMES)
    return [config.MODEL_SELECTION]


def main() -> None:
    config.ensure_output_dirs()
    _configure_hardware()

    print("Loading datasets...")
    dataset_bundle = load_datasets()
    print(f"Classes ({dataset_bundle.num_classes}): {dataset_bundle.class_names}")

    models_to_train = _resolve_models_to_train()
    print(f"Training plan: {models_to_train}")

    all_results: dict[str, dict] = {}

    for model_name in models_to_train:
        print(f"\n{'=' * 60}\nTraining: {model_name}\n{'=' * 60}")

        trainer_fn = MODEL_TRAINERS[model_name]
        model, training_time_seconds, last_conv_layer_name = trainer_fn(dataset_bundle)

        print(f"Evaluating {model_name} on test set...")
        eval_result = metrics.evaluate_model(model, dataset_bundle.test, dataset_bundle.class_names)

        plots.plot_confusion_matrix(eval_result.confusion_matrix, dataset_bundle.class_names, model_name)
        plots.save_classification_report(eval_result.classification_report, model_name)

        final_model_path = config.OUTPUT_PATH / f"{model_name}_v1.keras"
        model.save(final_model_path)
        print(f"Saved final model: {final_model_path}")

        model_result = eval_result.to_metadata_dict()
        model_result["training_time_seconds"] = training_time_seconds
        model_result["last_conv_layer_name"] = last_conv_layer_name
        all_results[model_name] = model_result

        print(
            f"{model_name} — Accuracy: {model_result['accuracy']:.4f} | "
            f"F1: {model_result['f1_score']:.4f} | "
            f"Train time: {training_time_seconds:.1f}s | "
            f"Predict: {model_result['prediction_time_ms']:.3f}ms/sample"
        )

    best_model_name = max(all_results, key=lambda name: all_results[name]["f1_score"])
    print(f"\nBest model by weighted F1: {best_model_name}")

    metadata = {
        "module": "disease_detection",
        "version": "v1",
        "image_size": list(config.IMAGE_SIZE),
        "class_labels": dataset_bundle.class_names,
        "models": all_results,
        "active_model": best_model_name,
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

    metadata_path = config.OUTPUT_PATH / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2))
    print(f"Saved metadata: {metadata_path}")

    config_snapshot_path = config.OUTPUT_PATH / "config_snapshot.json"
    config_snapshot_path.write_text(json.dumps(config.as_dict(), indent=2))
    print(f"Saved config snapshot: {config_snapshot_path}")


if __name__ == "__main__":
    main()