import numpy as np
import tensorflow as tf
import shap
import matplotlib.pyplot as plt
from skimage.segmentation import mark_boundaries
import json
import os
CLASS_NAMES = [
    "Apple Scab", "Apple Black Rot", "Corn Common Rust", "Corn Gray Leaf Spot", 
    "Potato Early Blight", "Potato Late Blight", "Tomato Mosaic Virus", "Healthy" 
]
def create_shap_explainer(model: tf.keras.Model, background_data: np.ndarray) -> shap.Explainer:
    def model_predictor(images):
        images_scaled = images / 255.0  
        return model.predict(images_scaled)
    if background_data.ndim == 4 and background_data.shape[0] > 0:
        background_sample = background_data[0]
    else:
        background_sample = np.zeros((224, 224, 3))
    masker = shap.maskers.Image("blur(32,32)", background_sample.shape)

    explainer = shap.Explainer(
        model_predictor, 
        masker, 
        output_names=CLASS_NAMES
    )
    return explainer
def run_shap_explanation(explainer: shap.Explainer, test_image: np.ndarray, top_k: int = 1):
    if test_image.ndim != 4:
        test_image = np.expand_dims(test_image, axis=0)
    shap_values = explainer(
        test_image, 
        max_evals=1000, 
        batch_size=50, 
        outputs=shap.Explanation.argsort.flip[:top_k]
    ) 
    shap.image_plot(
        shap_values, 
        test_image / 255.0,
        labels=shap_values.output_names,
        show=True
    )
    return shap_values
if __name__ == '__main__':
    print("XAI Service functions defined. Ready for integration in the notebook.")