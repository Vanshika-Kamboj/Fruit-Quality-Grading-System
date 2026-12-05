import cv2
import numpy as np

IMAGE_SIZE = (128, 128)

def preprocess_image(image_bgr):
    """Return resized, blurred and normalized RGB representations."""
    resized_bgr = cv2.resize(image_bgr, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    resized_rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
    blurred_rgb = cv2.GaussianBlur(resized_rgb, (5, 5), 0)
    normalized = blurred_rgb.astype(np.float32) / 255.0
    return {
        "resized_rgb": resized_rgb,
        "blurred_rgb": blurred_rgb,
        "normalized": normalized
    }

def load_and_preprocess(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Unable to read image: {path}")
    return preprocess_image(image)["normalized"]
