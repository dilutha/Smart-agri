from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from training import config


def plot_training_curves(model_name: str, stage: str) -> None:

    csv_path = config.LOGS_DIR / f"{model_name}_{stage}_history.csv"
    if not csv_path.exists():
        return

    history = pd.read_csv(csv_path)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(history["epoch"], history["loss"], label="Train Loss")
    axes[0].plot(history["epoch"], history["val_loss"], label="Val Loss")
    axes[0].set_title(f"{model_name} ({stage}) — Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(history["epoch"], history["accuracy"], label="Train Accuracy")
    axes[1].plot(history["epoch"], history["val_accuracy"], label="Val Accuracy")
    axes[1].set_title(f"{model_name} ({stage}) — Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    fig.tight_layout()
    output_path = config.PLOTS_DIR / f"{model_name}_{stage}_training_curves.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm: list[list[int]], class_names: list[str], model_name: str) -> None:
    cm_array = np.array(cm)

    fig, ax = plt.subplots(figsize=(max(10, len(class_names) * 0.3), max(8, len(class_names) * 0.3)))
    im = ax.imshow(cm_array, cmap="Greens")

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=90, fontsize=6)
    ax.set_yticklabels(class_names, fontsize=6)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {model_name}")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()

    output_path = config.PLOTS_DIR / f"confusion_matrix_{model_name}.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_classification_report(report_text: str, model_name: str) -> None:
   
    output_path = config.PLOTS_DIR / f"classification_report_{model_name}.txt"
    output_path.write_text(report_text)