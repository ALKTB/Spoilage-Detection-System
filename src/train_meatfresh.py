import os
import random
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras import layers, models
from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = r"C:\Spoilage_Detection_System\data_meatfresh_binary"
OUTPUT_DIR = r"C:\Spoilage_Detection_System\run_outputs_meatfresh"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 20
SEED = 42
INITIAL_LEARNING_RATE = 0.0001


# ============================================================
# REPRODUCIBILITY
# ============================================================

os.environ["PYTHONHASHSEED"] = str(SEED)

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

if os.path.exists(OUTPUT_DIR):
    import shutil
    shutil.rmtree(OUTPUT_DIR)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# PRINT CONFIGURATION
# ============================================================

print("=" * 70)
print("MEAT FRESHNESS SPOILAGE DETECTION - CNN TRAINING")
print("=" * 70)

print("\nConfiguration:")
print("Dataset:", DATA_DIR)
print("Image size:", IMG_SIZE)
print("Batch size:", BATCH_SIZE)
print("Epochs:", EPOCHS)
print("Random seed:", SEED)
print("Initial learning rate:", INITIAL_LEARNING_RATE)

print("\nTensorFlow version:", tf.__version__)


# ============================================================
# LOAD DATASETS
# ============================================================

print("\nLoading training dataset...")

train_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATA_DIR, "train"),
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=True,
    seed=SEED
)

class_names = train_ds.class_names

print("Class names:", class_names)

print("\nLoading validation dataset...")

val_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATA_DIR, "val"),
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=False
)

print("\nLoading test dataset...")

test_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATA_DIR, "test"),
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=False
)


# ============================================================
# PERFORMANCE
# ============================================================

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)
test_ds = test_ds.prefetch(AUTOTUNE)


# ============================================================
# BUILD CNN MODEL
# ============================================================

print("\nBuilding CNN model...")

model = models.Sequential([
    
    layers.Input(shape=(224, 224, 3)),

    layers.Rescaling(1.0 / 255),

    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D(),

    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D(),

    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.MaxPooling2D(),

    layers.Flatten(),

    layers.Dense(128, activation="relu"),

    layers.Dropout(0.5),

    layers.Dense(1, activation="sigmoid")
])


# ============================================================
# COMPILE MODEL
# ============================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=INITIAL_LEARNING_RATE,
        clipnorm=1.0
    ),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)


# ============================================================
# MODEL SUMMARY
# ============================================================

print("\nCNN Architecture:")
model.summary()


# ============================================================
# CALLBACKS
# ============================================================

best_model_path = os.path.join(
    OUTPUT_DIR,
    "best_model.keras"
)

final_model_path = os.path.join(
    OUTPUT_DIR,
    "final_model.keras"
)

history_csv_path = os.path.join(
    OUTPUT_DIR,
    "history.csv"
)

# Save the model with the lowest validation loss.
checkpoint = tf.keras.callbacks.ModelCheckpoint(
    best_model_path,
    monitor="val_loss",
    save_best_only=True,
    mode="min",
    verbose=1
)

# Reduce the learning rate if validation loss stops improving.
# This helps prevent large optimizer updates after the model has
# already reached a good solution.
reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=2,
    mode="min",
    min_delta=0.0001,
    min_lr=1e-7,
    verbose=1
)

# Stop when validation loss has stopped improving and restore the
# weights from the best epoch.
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    mode="min",
    restore_best_weights=True,
    verbose=1
)

csv_logger = tf.keras.callbacks.CSVLogger(
    history_csv_path,
    append=False
)


# ============================================================
# TRAIN MODEL
# ============================================================

print("\n")
print("=" * 70)
print("STARTING TRAINING")
print("=" * 70)

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[
        checkpoint,
        reduce_lr,
        early_stopping,
        csv_logger
    ]
)


# ============================================================
# SAVE FINAL MODEL
# ============================================================

# EarlyStopping(restore_best_weights=True) has restored the best
# validation-loss weights before this point.
model.save(final_model_path)

print("\nFinal model (best restored weights) saved to:")
print(final_model_path)

print("\nBest checkpoint saved to:")
print(best_model_path)


# ============================================================
# SAVE TRAINING HISTORY
# ============================================================

history_df = pd.DataFrame(history.history)

history_df.insert(
    0,
    "epoch",
    range(1, len(history_df) + 1)
)

history_df.to_csv(
    os.path.join(OUTPUT_DIR, "training_history.csv"),
    index=False
)


# ============================================================
# PLOT ACCURACY
# ============================================================

plt.figure(figsize=(10, 6))

epochs_ran = range(1, len(history.history["accuracy"]) + 1)

plt.plot(
    epochs_ran,
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    epochs_ran,
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("Training and Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.tight_layout()

accuracy_plot_path = os.path.join(
    OUTPUT_DIR,
    "accuracy_plot.png"
)

plt.savefig(
    accuracy_plot_path,
    dpi=300
)

plt.close()


# ============================================================
# PLOT LOSS
# ============================================================

plt.figure(figsize=(10, 6))

plt.plot(
    epochs_ran,
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    epochs_ran,
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.tight_layout()

loss_plot_path = os.path.join(
    OUTPUT_DIR,
    "loss_plot.png"
)

plt.savefig(
    loss_plot_path,
    dpi=300
)

plt.close()


# ============================================================
# EVALUATE ON TEST / HOLDOUT DATA
# ============================================================

print("\n")
print("=" * 70)
print("FINAL TEST EVALUATION")
print("=" * 70)

test_loss, test_accuracy = model.evaluate(
    test_ds,
    verbose=1
)

print("\nTest Loss:")
print(f"{test_loss:.4f}")

print("\nTest Accuracy:")
print(f"{test_accuracy:.4f}")

print(f"\nTest Accuracy Percentage:")
print(f"{test_accuracy * 100:.2f}%")


# ============================================================
# PREDICTIONS
# ============================================================

print("\nGenerating predictions...")

predictions = model.predict(
    test_ds,
    verbose=1
)

predicted_labels = (
    predictions.ravel() >= 0.5
).astype(int)

true_labels = np.concatenate([
    y.numpy().ravel()
    for x, y in test_ds
]).astype(int)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    true_labels,
    predicted_labels
)

print("\nConfusion Matrix:")
print(cm)

cm_df = pd.DataFrame(
    cm,
    index=["Actual Fresh", "Actual Spoiled"],
    columns=["Predicted Fresh", "Predicted Spoiled"]
)

cm_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "confusion_matrix.csv"
    )
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

report = classification_report(
    true_labels,
    predicted_labels,
    target_names=["Fresh", "Spoiled"],
    digits=4
)

print("\nClassification Report:")
print(report)

with open(
    os.path.join(
        OUTPUT_DIR,
        "classification_report.txt"
    ),
    "w"
) as f:

    f.write(report)


# ============================================================
# SAVE TEST RESULTS
# ============================================================

with open(
    os.path.join(
        OUTPUT_DIR,
        "test_results.txt"
    ),
    "w"
) as f:

    f.write("MEAT FRESHNESS CNN TEST RESULTS\n")
    f.write("=" * 60 + "\n\n")
    f.write("Training uses Adam with a reduced initial learning rate, ")
    f.write("gradient clipping, ReduceLROnPlateau, and EarlyStopping.\n")
    f.write("The reported test metrics are from the restored best validation-loss weights.\n\n")

    f.write(f"Test Loss: {test_loss:.6f}\n")
    f.write(f"Test Accuracy: {test_accuracy:.6f}\n")
    f.write(
        f"Test Accuracy Percentage: "
        f"{test_accuracy * 100:.2f}%\n"
    )

    f.write("\nConfusion Matrix:\n")
    f.write(str(cm))

    f.write("\n\nClassification Report:\n")
    f.write(report)


# ============================================================
# FINISHED
# ============================================================

print("\n")
print("=" * 70)
print("TRAINING AND EVALUATION COMPLETE")
print("=" * 70)

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nGenerated files:")
print("1. best_model.keras")
print("2. final_model.keras")
print("3. history.csv")
print("4. training_history.csv")
print("5. accuracy_plot.png")
print("6. loss_plot.png")
print("7. confusion_matrix.csv")
print("8. classification_report.txt")
print("9. test_results.txt")

print("\nTraining stabilization:")
print("- Adam learning rate:", INITIAL_LEARNING_RATE)
print("- Gradient clipping: clipnorm=1.0")
print("- ReduceLROnPlateau: factor=0.5, patience=2")
print("- EarlyStopping: patience=5, restore_best_weights=True")

print("\nClass mapping:")
print("0 = Fresh")
print("1 = Spoiled")

print("\nDone.")