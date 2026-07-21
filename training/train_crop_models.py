import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd


from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier


from training.preprocessing.crop_preprocessing import (
    FEATURE_COLUMNS,
    load_and_prepare,
    save_preprocessing_artifacts,
)

DATA_PATH = "datasets/raw/crop_recommendation.csv"
OUTPUT_DIR = Path("models/crop_recommendation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_CONFIGS = {
    "decision_tree": DecisionTreeClassifier(
        max_depth=10, min_samples_split=5, random_state=42
    ),
    "random_forest": RandomForestClassifier(
        n_estimators=200, max_depth=15, min_samples_split=4, random_state=42, n_jobs=-1
    ),
    "xgboost": XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
    ),
}


def evaluate_model(model, X_test, y_test) -> dict:
    start = time.perf_counter()
    y_pred = model.predict(X_test)
    prediction_time_ms = (time.perf_counter() - start) * 1000 / len(X_test)

    y_proba = model.predict_proba(X_test)

    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, average="weighted", zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_proba, multi_class="ovr", average="weighted")),
        "prediction_time_ms": prediction_time_ms,
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }


def plot_confusion_matrix(cm, labels, model_name: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=6)
    ax.set_yticklabels(labels, fontsize=6)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {model_name}")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"confusion_matrix_{model_name}.png", dpi=150)
    plt.close(fig)


def plot_feature_importance(model, model_name: str) -> None:
    if not hasattr(model, "feature_importances_"):
        return
    importances = pd.Series(model.feature_importances_, index=FEATURE_COLUMNS).sort_values()

    fig, ax = plt.subplots(figsize=(8, 5))
    importances.plot(kind="barh", ax=ax, color="#2e7d32")
    ax.set_title(f"Feature Importance — {model_name}")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"feature_importance_{model_name}.png", dpi=150)
    plt.close(fig)


def main() -> None:
    data = load_and_prepare(DATA_PATH)
    save_preprocessing_artifacts(data, str(OUTPUT_DIR))

    class_labels = list(data.label_encoder.classes_)
    results = {}

    for model_name, model in MODEL_CONFIGS.items():
        print(f"\nTraining {model_name}...")

        start = time.perf_counter()
        model.fit(data.X_train, data.y_train)
        training_time = time.perf_counter() - start

        metrics = evaluate_model(model, data.X_test, data.y_test)
        metrics["training_time_seconds"] = training_time

        joblib.dump(model, OUTPUT_DIR / f"{model_name}_v1.pkl")
        plot_confusion_matrix(metrics.pop("confusion_matrix"), class_labels, model_name)
        plot_feature_importance(model, model_name)

        results[model_name] = metrics
        print(f"  Accuracy: {metrics['accuracy']:.4f} | F1: {metrics['f1_score']:.4f} | "
              f"Train time: {training_time:.2f}s | Predict time: {metrics['prediction_time_ms']:.4f}ms")

    best_model_name = max(results, key=lambda name: results[name]["f1_score"])

    metadata = {
        "module": "crop_recommendation",
        "version": "v1",
        "feature_columns": FEATURE_COLUMNS,
        "class_labels": class_labels,
        "models": results,
        "active_model": best_model_name,
        "trained_at": pd.Timestamp.now().isoformat(),
    }

    with open(OUTPUT_DIR / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nBest model: {best_model_name} (by weighted F1) — saved as active in metadata.json")


if __name__ == "__main__":
    main()