import shap
import pandas as pd

FEATURE_COLUMNS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]


class ShapExplainer:
    def __init__(self, model):
        # TreeExplainer is optimized for tree-based models (RF/XGBoost/DT)
        self.explainer = shap.TreeExplainer(model)

    def explain(self, scaled_input: pd.DataFrame, predicted_class_idx: int) -> dict:
        shap_values = self.explainer.shap_values(scaled_input)

        # Multi-class: shap_values is a list of arrays, one per class
        if isinstance(shap_values, list):
            values_for_class = shap_values[predicted_class_idx][0]
        else:
            values_for_class = shap_values[0]

        return {
            feature: round(float(value), 4)
            for feature, value in zip(FEATURE_COLUMNS, values_for_class)
        }