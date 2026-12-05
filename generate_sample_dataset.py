from pathlib import Path
import cv2
import numpy as np

CLASSES = ["Fresh", "Medium", "Rotten"]
SIZE = 128

def make_image(label, rng):
    # Synthetic illustrations for software demonstration only; not real fruit photos.
    canvas = np.full((SIZE, SIZE, 3), (225, 225, 220), dtype=np.uint8)
    noise = rng.normal(0, 4, canvas.shape).astype(np.int16)
    canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    if label == "Fresh":
        color = (45, 165, 55)
        spots, radius = 2, 2
    elif label == "Medium":
        color = (45, 125, 65)
        spots, radius = 8, 3
    else:
        color = (35, 65, 45)
        spots, radius = 18, 4
    center = (SIZE // 2 + int(rng.integers(-5, 6)), SIZE // 2 + int(rng.integers(-5, 6)))
    axes = (int(rng.integers(34, 43)), int(rng.integers(39, 47)))
    cv2.ellipse(canvas, center, axes, int(rng.integers(-12, 13)), 0, 360, color, -1)
    cv2.ellipse(canvas, (center[0]-12, center[1]-18), (8, 12), 20, 0, 360, (160, 205, 150), -1)
    for _ in range(spots):
        x = int(rng.integers(max(0, center[0]-axes[0]), min(SIZE, center[0]+axes[0])))
        y = int(rng.integers(max(0, center[1]-axes[1]), min(SIZE, center[1]+axes[1])))
        spot_color = (25, 45, 30) if label == "Rotten" else (65, 85, 50)
        cv2.circle(canvas, (x, y), radius, spot_color, -1)
    return canvas

def generate_dataset(output_dir="dataset", images_per_class=300, seed=42):
    output_dir = Path(output_dir)
    rng = np.random.default_rng(seed)
    for label in CLASSES:
        folder = output_dir / label
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(images_per_class):
            image = make_image(label, rng)
            cv2.imwrite(str(folder / f"{label.lower()}_{i+1:04d}.png"), image)
    print(f"Created {len(CLASSES) * images_per_class} synthetic images in {output_dir.resolve()}")

if __name__ == "__main__":
    generate_dataset()
