from __future__ import annotations

import dataclasses
import time

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from training.preprocessing.dataset import unbatch_labels


@dataclasses.dataclass
class EvaluationResult:
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: float
    prediction_time_ms: float
    confusion_matrix: list[list[int]]
    classification_report: str

    def to_metadata_dict(self) -> dict:
       
        return {
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1_score": self.f1_score,
            "roc_auc": self.roc_auc,
            "prediction_time_ms": self.prediction_time_ms,
        }


def evaluate_model(model: tf.keras.Model, test_ds: tf.data.Dataset, class_names: list[str]) -> EvaluationResult:
    
    y_true_onehot = unbatch_labels(test_ds).numpy()
    y_true = np.argmax(y_true_onehot, axis=1)

    num_samples = y_true.shape[0]

    start = time.perf_counter()
    y_proba = model.predict(test_ds, verbose=0)
    elapsed_seconds = time.perf_counter() - start

    prediction_time_ms = (elapsed_seconds / num_samples) * 1000.0
    y_pred = np.argmax(y_proba, axis=1)

    report_text = classification_report(y_true, y_pred, target_names=class_names, zero_division=0)

    return EvaluationResult(
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        recall=float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        f1_score=float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        roc_auc=float(roc_auc_score(y_true_onehot, y_proba, multi_class="ovr", average="weighted")),
        prediction_time_ms=prediction_time_ms,
        confusion_matrix=confusion_matrix(y_true, y_pred).tolist(),
        classification_report=report_text,
    )