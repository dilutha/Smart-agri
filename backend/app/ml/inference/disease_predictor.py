
import json
from pathlib import Path

import base64
import cv2
import numpy as np
import tensorflow as tf

from app.core.exceptions import ModelNotLoadedError
from app.ml.explainability.gradcam import GradCAM
from app.ml.preprocessing.image_preprocessor import load_and_preprocess_image, prepare_for_model


class DiseasePredictor:
    def __init__(self, models_dir: str):
        self.models_dir = Path(models_dir) / "disease_detection"
        self.model = None
        self.metadata: dict = {}
        self.gradcam: GradCAM | None = None
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        try:
            with open(self.models_dir / "metadata.json") as f:
                self.metadata = json.load(f)

            active_model_name = self.metadata["active_model"]
            model_path = self.models_dir / f"{active_model_name}_v1.keras"

           
            self.model = tf.keras.models.load_model(model_path, safe_mode=False)

           
            conv_layer_name = self.metadata["models"][active_model_name].get("last_conv_layer_name")
            if conv_layer_name:
                self.gradcam = GradCAM(self.model, conv_layer_name)

        except (FileNotFoundError, OSError, KeyError) as exc:
            raise ModelNotLoadedError(f"Disease detection model not found or invalid: {exc}") from exc

    def predict(self, image_bytes: bytes) -> dict:
        original_image = load_and_preprocess_image(image_bytes)
        model_input = prepare_for_model(original_image)

        probabilities = self.model.predict(model_input, verbose=0)[0]
        predicted_idx = int(np.argmax(probabilities))
        predicted_disease = self.metadata["class_labels"][predicted_idx]
        confidence = float(probabilities[predicted_idx])

        top3_idx = np.argsort(probabilities)[-3:][::-1]
        top3 = [
            {"disease": self.metadata["class_labels"][i], "probability": float(probabilities[i])}
            for i in top3_idx
        ]

        result = {
            "predicted_disease": predicted_disease,
            "confidence": confidence,
            "model_name": self.metadata["active_model"],
            "top3_predictions": top3,
        }

        if self.gradcam:
            result["gradcam_overlay_base64"] = self._generate_gradcam_overlay(
                original_image, model_input, predicted_idx
            )

        return result

    def _generate_gradcam_overlay(self, original_image: np.ndarray, model_input: np.ndarray, class_idx: int) -> str:
        heatmap = self.gradcam.generate_heatmap(model_input, class_idx)
        overlay = self.gradcam.overlay_heatmap(original_image, heatmap)
        overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
        _, buffer = cv2.imencode(".jpg", overlay_bgr)
        return base64.b64encode(buffer).decode("utf-8")