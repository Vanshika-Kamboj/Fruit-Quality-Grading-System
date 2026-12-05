from pathlib import Path
import json
import numpy as np
import cv2
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
from tensorflow.keras import layers, models
from preprocessing import preprocess_image

CLASS_NAMES = ["Fresh", "Medium", "Rotten"]
IMAGE_SIZE = (128, 128)

def load_dataset(dataset_dir):
    images, labels = [], []
    for label_id, label in enumerate(CLASS_NAMES):
        folder = Path(dataset_dir) / label
        for path in sorted(folder.glob("*")):
            image = cv2.imread(str(path))
            if image is None:
                continue
            images.append(preprocess_image(image)["normalized"])
            labels.append(label_id)
    if not images:
        raise ValueError("No readable images found. Run generate_sample_dataset.py first.")
    return np.asarray(images, dtype=np.float32), np.asarray(labels, dtype=np.int64)

def build_model():
    model = models.Sequential([
        layers.Input(shape=(128, 128, 3)),
        layers.Conv2D(16, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.30),
        layers.Dense(3, activation="softmax")
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model

def split_data(X, y):
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )
    return X_train, X_val, X_test, y_train, y_val, y_test

def train_model(dataset_dir="dataset", model_path="models/fruit_quality_cnn.keras"):
    X, y = load_dataset(dataset_dir)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
    model = build_model()
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    callbacks = [tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=4, restore_best_weights=True
    )]
    history = model.fit(
        X_train, y_train, validation_data=(X_val, y_val),
        epochs=20, batch_size=32, callbacks=callbacks, verbose=1
    )
    model.save(model_path)
    metrics, cm, report = _evaluate(model, X_test, y_test)
    metrics.update({"training_images": len(X_train), "validation_images": len(X_val),
                    "test_images": len(X_test), "epochs_completed": len(history.history["loss"])})
    Path("metrics.json").write_text(json.dumps(metrics, indent=2))
    np.savetxt("confusion_matrix.csv", cm, delimiter=",", fmt="%d")
    Path("classification_report.txt").write_text(report)
    print(json.dumps(metrics, indent=2))
    return history

def _evaluate(model, X_test, y_test):
    predictions = np.argmax(model.predict(X_test, verbose=0), axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, predictions, average="weighted", zero_division=0
    )
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "weighted_precision": float(precision),
        "weighted_recall": float(recall),
        "weighted_f1": float(f1)
    }
    cm = confusion_matrix(y_test, predictions, labels=[0, 1, 2])
    report = classification_report(y_test, predictions, target_names=CLASS_NAMES, zero_division=0)
    return metrics, cm, report

def evaluate_model(dataset_dir, model_path):
    X, y = load_dataset(dataset_dir)
    _, _, X_test, _, _, y_test = split_data(X, y)
    model = tf.keras.models.load_model(model_path)
    metrics, cm, report = _evaluate(model, X_test, y_test)
    return metrics, cm, report

if __name__ == "__main__":
    train_model()
