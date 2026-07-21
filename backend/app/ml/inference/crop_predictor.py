import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from app.core.exceptions import ModelNotLoadedError

FEATURE_COLUMNS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]


class CropPredictor:
    def __init__(self, models_dir: str):
        self.models_dir = Path(models_dir) / "crop_recommendation"
        self.model = None
        self.scaler = None
        self.label_encoder = None
        self.metadata: dict = {}
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        try:
            with open(self.models_dir / "metadata.json") as f:
                self.metadata = json.load(f)

            active_model_name = self.metadata["active_model"]
            self.model = joblib.load(self.models_dir / f"{active_model_name}_v1.pkl")
            self.scaler = joblib.load(self.models_dir / "scaler.pkl")
            self.label_encoder = joblib.load(self.models_dir / "label_encoder.pkl")
        except FileNotFoundError as exc:
            raise ModelNotLoadedError(
                f"Crop recommendation model artifacts not found: {exc}"
            ) from exc

    def predict(self, features: dict) -> dict:
        """
        features: {"nitrogen": ..., "phosphorus": ..., "potassium": ...,
                   "temperature": ..., "humidity": ..., "ph": ..., "rainfall": ...}
        """
        input_df = pd.DataFrame(
            [[
                features["nitrogen"], features["phosphorus"], features["potassium"],
                features["temperature"], features["humidity"],
                features["ph"], features["rainfall"],
            ]],
            columns=FEATURE_COLUMNS,
        )

        scaled_input = self.scaler.transform(input_df)
        probabilities = self.model.predict_proba(scaled_input)[0]

        predicted_idx = int(np.argmax(probabilities))
        predicted_crop = self.label_encoder.inverse_transform([predicted_idx])[0]
        confidence = float(probabilities[predicted_idx])

        feature_importance = self._get_feature_importance(input_df)

        return {
            "predicted_crop": predicted_crop,
            "confidence": confidence,
            "model_name": self.metadata["active_model"],
            "feature_importance": feature_importance,
        }

    def _get_feature_importance(self, input_df: pd.DataFrame) -> dict:
        """
        Returns global feature importances from the tree model as a simple,
        fast explainability signal. SHAP (per-prediction, more precise)
        is layered on top in explainability/shap_explainer.py.
        """
        if not hasattr(self.model, "feature_importances_"):
            return {}
        return dict(zip(FEATURE_COLUMNS, self.model.feature_importances_.round(4).tolist()))