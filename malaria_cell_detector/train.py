from __future__ import annotations

import argparse
import json
from pathlib import Path

import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = BASE_DIR / "dataset" / "cell_images"
MODEL_DIR = BASE_DIR / "models"
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
CLASS_NAMES = ["Parasitized", "Uninfected"]


def build_model() -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3))
    x = tf.keras.layers.Rescaling(1.0 / 255)(inputs)
    x = tf.keras.layers.RandomFlip("horizontal")(x)
    x = tf.keras.layers.RandomRotation(0.08)(x)

    for filters in (32, 64, 128):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.MaxPooling2D()(x)
        x = tf.keras.layers.Dropout(0.20)(x)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    outputs = tf.keras.layers.Dense(2, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="malaria_cell_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a CNN to classify malaria cell images.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR,
                        help="Folder containing Parasitized/ and Uninfected/ subfolders.")
    parser.add_argument("--epochs", type=int, default=12, help="Number of training epochs (default: 12).")
    args = parser.parse_args()

    if args.epochs < 1:
        raise SystemExit("--epochs must be at least 1.")
    for class_name in CLASS_NAMES:
        if not (args.data / class_name).is_dir():
            raise SystemExit(
                f"Missing folder: {args.data / class_name}\n"
                "Expected dataset layout: dataset/cell_images/Parasitized and dataset/cell_images/Uninfected"
            )

    print(f"Loading images from: {args.data}")
    train_ds = tf.keras.utils.image_dataset_from_directory(
        args.data,
        labels="inferred",
        label_mode="int",
        class_names=CLASS_NAMES,
        validation_split=0.2,
        subset="training",
        seed=42,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        args.data,
        labels="inferred",
        label_mode="int",
        class_names=CLASS_NAMES,
        validation_split=0.2,
        subset="validation",
        seed=42,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
    )

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(buffer_size=autotune)
    val_ds = val_ds.prefetch(buffer_size=autotune)

    model = build_model()
    model.summary()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(MODEL_DIR / "malaria_cnn.keras", monitor="val_loss", save_best_only=True),
    ]

    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)
    model.save(MODEL_DIR / "malaria_cnn.keras")

    # Calculate class-wise precision and recall from the held-out validation set.
    # This avoids applying binary Precision/Recall metrics directly to sparse labels.
    true_labels = []
    predicted_labels = []
    for images, labels in val_ds:
        probabilities = model.predict(images, verbose=0)
        true_labels.extend(labels.numpy().astype(int).tolist())
        predicted_labels.extend(probabilities.argmax(axis=1).astype(int).tolist())

    class_metrics = {}
    for class_index, class_name in enumerate(CLASS_NAMES):
        tp = sum(t == class_index and p == class_index for t, p in zip(true_labels, predicted_labels))
        fp = sum(t != class_index and p == class_index for t, p in zip(true_labels, predicted_labels))
        fn = sum(t == class_index and p != class_index for t, p in zip(true_labels, predicted_labels))
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        class_metrics[class_name] = {"precision": precision, "recall": recall, "true_positives": tp,
                                     "false_positives": fp, "false_negatives": fn}

    # Save final epoch measurements for the project report/dashboard.
    metrics = {key: [float(value) for value in values] for key, values in history.history.items()}
    metadata = {
        "model_name": "Malaria Cell Detector CNN",
        "image_size": list(IMAGE_SIZE),
        "class_names": CLASS_NAMES,
        "epochs_completed": len(history.epoch),
        "final_metrics": {key: values[-1] for key, values in metrics.items() if values},
        "validation_class_metrics": class_metrics,
        "history": metrics,
        "note": "Validation metrics are for this dataset split and do not establish clinical performance.",
    }
    (MODEL_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\nTraining complete.")
    print(f"Saved model: {MODEL_DIR / 'malaria_cnn.keras'}")
    print(f"Saved metrics: {MODEL_DIR / 'model_metadata.json'}")
    print("Class order: 0 = Parasitized, 1 = Uninfected")


if __name__ == "__main__":
    main()
