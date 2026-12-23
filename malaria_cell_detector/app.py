from __future__ import annotations

import io
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "malaria_cnn.keras"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"
IMAGE_SIZE = (128, 128)
MAX_UPLOAD_BYTES = 8 * 1024 * 1024
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

_model = None
_model_load_error: str | None = None


def get_model():
    """Load the trained Keras model once, when a prediction is requested."""
    global _model, _model_load_error
    if _model is not None:
        return _model
    if not MODEL_PATH.exists():
        return None
    try:
        import tensorflow as tf

        _model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        _model_load_error = None
        return _model
    except Exception as exc:  # Keep the UI available and report a useful setup error.
        _model_load_error = str(exc)
        return None


def model_status() -> dict[str, Any]:
    exists = MODEL_PATH.exists()
    loaded = get_model() is not None if exists else False
    return {
        "trained": bool(exists and loaded),
        "model_file_found": exists,
        "error": _model_load_error,
    }


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def prepare_image(file_bytes: bytes) -> np.ndarray:
    """Decode an uploaded image and prepare one RGB image for the CNN."""
    with Image.open(io.BytesIO(file_bytes)) as image:
        image = image.convert("RGB")
        image = image.resize(IMAGE_SIZE)
        array = np.asarray(image, dtype=np.float32)
    return np.expand_dims(array, axis=0)


@app.get("/")
def index():
    return render_template("index.html", status=model_status())


@app.get("/health")
def health():
    return jsonify({"status": "ok", "model": model_status()})


@app.post("/predict")
def predict():
    model = get_model()
    if model is None:
        message = "The CNN model is not ready yet. Add the NIH dataset and run the training script first."
        if _model_load_error:
            message = "The saved model could not be loaded. Check the TensorFlow version and retrain the model."
        return jsonify({"error": message}), 503

    uploaded = request.files.get("image")
    if uploaded is None or uploaded.filename == "":
        return jsonify({"error": "Choose an image before selecting Analyze image."}), 400
    if not allowed_file(uploaded.filename):
        return jsonify({"error": "Please upload a PNG, JPG, or JPEG image."}), 400

    file_bytes = uploaded.read(MAX_UPLOAD_BYTES + 1)
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        return jsonify({"error": "The image is too large. Maximum file size is 8 MB."}), 413

    try:
        batch = prepare_image(file_bytes)
    except (UnidentifiedImageError, OSError, ValueError):
        return jsonify({"error": "The selected file is not a valid image. Try another PNG or JPG."}), 400

    try:
        prediction = np.asarray(model.predict(batch, verbose=0)).reshape(-1)
        if prediction.size != 2 or not np.all(np.isfinite(prediction)):
            raise ValueError("Unexpected model output shape or values.")

        # Training uses class_names=["Parasitized", "Uninfected"].
        predicted_index = int(np.argmax(prediction))
        labels = ["Parasitized", "Uninfected"]
        label = labels[predicted_index]
        confidence = float(prediction[predicted_index]) * 100.0
        return jsonify({
            "label": label,
            "display_label": "Malaria-infected" if label == "Parasitized" else "Uninfected",
            "confidence": round(confidence, 2),
            "class_probabilities": {
                "Malaria-infected": round(float(prediction[0]) * 100.0, 2),
                "Uninfected": round(float(prediction[1]) * 100.0, 2),
            },
            "notice": "Educational demonstration only. This result is not a medical diagnosis.",
        })
    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({"error": "The model could not analyze this image. Check that the trained model matches this project."}), 500


@app.errorhandler(413)
def request_entity_too_large(_error):
    return jsonify({"error": "The image is too large. Maximum file size is 8 MB."}), 413


if __name__ == "__main__":
    # Debug mode is convenient for local college-project development.
    app.run(host="127.0.0.1", port=5000, debug=True)
