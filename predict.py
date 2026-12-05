from pathlib import Path
import cv2
import numpy as np
import tensorflow as tf
from preprocessing import preprocess_image

CLASS_NAMES = ["Fresh", "Medium", "Rotten"]

def load_model(model_path="models/fruit_quality_cnn.keras"):
    return tf.keras.models.load_model(model_path)

def predict_image(image_bgr, model_path="models/fruit_quality_cnn.keras"):
    model = load_model(model_path) if isinstance(model_path, (str, Path)) else model_path
    processed = preprocess_image(image_bgr)["normalized"]
    probabilities = model.predict(np.expand_dims(processed, axis=0), verbose=0)[0]
    scores = {name: float(score) for name, score in zip(CLASS_NAMES, probabilities)}
    return max(scores, key=scores.get), scores
