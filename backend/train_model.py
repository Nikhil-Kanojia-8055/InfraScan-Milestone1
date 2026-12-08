
from pathlib import Path
import json
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "datasets" / "prepared"
OUTPUT_DIR = ROOT / "backend" / "model_output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 16
EPOCHS = 5
SEED = 42

tf.keras.utils.set_random_seed(SEED)

def load_split(filename):
    df = pd.read_csv(DATA_DIR / filename)

    paths = [str(ROOT / p) for p in df["image_path"]]
    labels = df["label"].astype("float32").to_numpy()

    return paths, labels

def decode_image(path, label):
    image_bytes = tf.io.read_file(path)
    image = tf.io.decode_jpeg(image_bytes, channels=3)
    image = tf.image.resize(image, IMAGE_SIZE)
    image = tf.cast(image, tf.float32) / 255.0
    return image, label

def make_dataset(filename, training=False):
    paths, labels = load_split(filename)

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    if training:
        ds = ds.shuffle(
            min(len(paths), 5000),
            seed=SEED,
            reshuffle_each_iteration=True,
        )

    ds = ds.map(
        decode_image,
        num_parallel_calls=2,
    )
    ds = ds.batch(BATCH_SIZE)
    ds = ds.prefetch(1)

    return ds

print("Loading dataset splits...")
train_ds = make_dataset("train.csv", training=True)
val_ds = mak
e_dataset("validation.csv")
test_ds = make_dataset("test.csv")

# Small CNN suitable for an initial CPU baseline
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(128, 128, 3)),

    tf.keras.layers.Conv2D(16, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(32, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(64, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(1, activation="sigmoid"),
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall"),
    ],
)

model.summary()

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        str(OUTPUT_DIR / "best_model.keras"),
        monitor="val_loss",
        save_best_only=True,
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True,
    ),
]

print("\nStarting CPU training...")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
)

model.save(OUTPUT_DIR / "crack_classifier.keras")

# Plot training history
plt.figure(figsize=(8, 5))
plt.plot(history.history["accuracy"], label="Training accuracy")
plt.plot(history.history["val_accuracy"], label="Validation accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("InfraScan Crack Classifier Training")
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "training_accuracy.png")
plt.close()

# Final evaluation on held-out test data
print("\nEvaluating on test dataset...")
test_loss, test_accuracy, test_precision, test_recall = model.evaluate(
    test_ds,
    verbose=1,
)

y_true = np.concatenate([
    labels.numpy().astype(int)
    for _, labels in test_ds
])

probabilities = model.predict(test_ds, verbose=1).ravel()
y_pred = (probabilities >= 0.5).astype(int)

report = classification_report(
    y_true,
    y_pred,
    labels=[0, 1],
    target_names=["uncracked", "cracked"],
    output_dict=True,
    zero_division=0,
)

print("\nClassification report:")
print(classification_report(
    y_true,
    y_pred,
    labels=[0, 1],
    target_names=["uncracked", "cracked"],
    zero_division=0,
))

cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Uncracked", "Cracked"],
).plot()
plt.title("InfraScan Test Confusion Matrix")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "confusion_matrix.png")
plt.close()

results = {
    "test_loss": float(test_loss),
    "test_accuracy": float(test_accuracy),
    "test_precision": float(test_precision),
    "test_recall": float(test_recall),
    "classification_report": report,
    "confusion_matrix": cm.tolist(),
    "image_size": list(IMAGE_SIZE),
    "epochs_requested": EPOCHS,
}

with open(OUTPUT_DIR / "evaluation.json", "w") as f:
    json.dump(results, f, indent=2)

print("\nTraining and evaluation finished.")
print(f"Test accuracy:  {test_accuracy:.4f}")
print(f"Test precision: {test_precision:.4f}")
print(f"Test recall:    {test_recall:.4f}")
print(f"Results saved to: {OUTPUT_DIR}")
