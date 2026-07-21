import cv2
import numpy as np
import tensorflow as tf


class GradCAM:
    def __init__(self, model: tf.keras.Model, last_conv_layer_name: str):
        self.model = model
        self.grad_model = tf.keras.models.Model(
            inputs=model.inputs,
            outputs=[model.get_layer(last_conv_layer_name).output, model.output],
        )

    def generate_heatmap(self, preprocessed_image: np.ndarray, predicted_class_idx: int) -> np.ndarray:
        with tf.GradientTape() as tape:
            conv_outputs, predictions = self.grad_model(preprocessed_image)
            class_score = predictions[:, predicted_class_idx]

        grads = tape.gradient(class_score, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)

        return heatmap.numpy()

    @staticmethod
    def overlay_heatmap(original_image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
        
        heatmap_resized = cv2.resize(heatmap, (original_image.shape[1], original_image.shape[0]))
        heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

        
        overlaid = heatmap_colored * alpha + original_image * (1 - alpha)
        return np.clip(overlaid, 0, 255).astype(np.uint8)