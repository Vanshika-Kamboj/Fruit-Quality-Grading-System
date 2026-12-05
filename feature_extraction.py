import cv2
import numpy as np

def extract_features(image_rgb):
    """Handcrafted descriptors for inspection; not used as CNN input."""
    rgb = image_rgb.astype(np.float32)
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    largest_area = max((cv2.contourArea(c) for c in contours), default=0.0)
    result = {}
    for i, channel in enumerate(["R", "G", "B"]):
        result[f"{channel}_mean"] = float(np.mean(rgb[:, :, i]))
        result[f"{channel}_std"] = float(np.std(rgb[:, :, i]))
    result.update({
        "gray_mean": float(np.mean(gray)),
        "gray_std": float(np.std(gray)),
        "laplacian_variance": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "edge_pixel_count": int(np.count_nonzero(edges)),
        "contour_count": int(len(contours)),
        "largest_contour_area": float(largest_area)
    })
    return result
