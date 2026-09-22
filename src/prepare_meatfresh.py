import os
import shutil
import pandas as pd
from sklearn.model_selection import train_test_split

# ============================================================
# CONFIGURATION
# ============================================================

SOURCE = r"C:\Users\DRAGO\Downloads\archive (1)\Meat Freshness.v1-new-dataset.multiclass"

OUTPUT = r"C:\Spoilage_Detection_System\data_meatfresh_binary"

RANDOM_SEED = 42
VALIDATION_SIZE = 0.15

# ============================================================
# FUNCTIONS
# ============================================================

def load_labels(csv_path):
    df = pd.read_csv(csv_path)

    # Remove leading/trailing spaces from CSV column names
    df.columns = df.columns.str.strip()

    required_columns = ["filename", "Fresh", "Half-Fresh", "Spoiled"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"Missing column '{column}' in {csv_path}"
            )

    # Keep ONLY original Fresh and Spoiled images.
    df = df[(df["Fresh"] == 1) | (df["Spoiled"] == 1)].copy()

    # Convert one-hot labels to binary labels.
    df["label"] = df["Spoiled"].astype(int)

    # Safety check: every remaining image must be exactly one class.
    invalid = df[
        ((df["Fresh"] + df["Spoiled"]) != 1)
    ]

    if len(invalid) > 0:
        raise ValueError(
            f"Found {len(invalid)} invalid labels in {csv_path}"
        )

    return df


def copy_images(df, source_dir, output_dir):
    counts = {
        "fresh": 0,
        "spoiled": 0
    }

    for _, row in df.iterrows():

        filename = row["filename"]

        if row["label"] == 0:
            class_name = "fresh"
        else:
            class_name = "spoiled"

        source_file = os.path.join(source_dir, filename)
        destination_dir = os.path.join(output_dir, class_name)
        destination_file = os.path.join(destination_dir, filename)

        if not os.path.exists(source_file):
            raise FileNotFoundError(
                f"Image not found:\n{source_file}"
            )

        os.makedirs(destination_dir, exist_ok=True)

        shutil.copy2(source_file, destination_file)

        counts[class_name] += 1

    return counts


# ============================================================
# START
# ============================================================

print("=" * 60)
print("MEAT FRESHNESS DATASET PREPARATION")
print("=" * 60)

train_source = os.path.join(SOURCE, "train")
valid_source = os.path.join(SOURCE, "valid")

train_csv = os.path.join(train_source, "_classes.csv")
valid_csv = os.path.join(valid_source, "_classes.csv")

# ------------------------------------------------------------
# Read original labels
# ------------------------------------------------------------

print("\nReading training labels...")
train_df = load_labels(train_csv)

print("Reading holdout labels...")
test_df = load_labels(valid_csv)

print("\nOriginal binary subset:")
print(
    f"Training Fresh:   {(train_df['label'] == 0).sum()}"
)
print(
    f"Training Spoiled: {(train_df['label'] == 1).sum()}"
)
print(
    f"Holdout Fresh:    {(test_df['label'] == 0).sum()}"
)
print(
    f"Holdout Spoiled:  {(test_df['label'] == 1).sum()}"
)

# ------------------------------------------------------------
# Split ONLY the original training data into train + validation
# ------------------------------------------------------------

train_part, val_part = train_test_split(
    train_df,
    test_size=VALIDATION_SIZE,
    random_state=RANDOM_SEED,
    stratify=train_df["label"]
)

print("\nNew split:")
print(f"Training images:   {len(train_part)}")
print(f"Validation images: {len(val_part)}")
print(f"Holdout images:    {len(test_df)}")

# ------------------------------------------------------------
# Create output folders
# ------------------------------------------------------------

if os.path.exists(OUTPUT):
    print("\nRemoving previous prepared dataset...")
    shutil.rmtree(OUTPUT)

os.makedirs(OUTPUT, exist_ok=True)

train_output = os.path.join(OUTPUT, "train")
val_output = os.path.join(OUTPUT, "val")
test_output = os.path.join(OUTPUT, "test")

# ------------------------------------------------------------
# Copy images
# ------------------------------------------------------------

print("\nCopying training images...")
train_counts = copy_images(
    train_part,
    train_source,
    train_output
)

print("Copying validation images...")
val_counts = copy_images(
    val_part,
    train_source,
    val_output
)

print("Copying holdout/test images...")
test_counts = copy_images(
    test_df,
    valid_source,
    test_output
)

# ------------------------------------------------------------
# Save CSV records
# ------------------------------------------------------------

train_part.to_csv(
    os.path.join(OUTPUT, "train_labels.csv"),
    index=False
)

val_part.to_csv(
    os.path.join(OUTPUT, "val_labels.csv"),
    index=False
)

test_df.to_csv(
    os.path.join(OUTPUT, "test_labels.csv"),
    index=False
)

# ------------------------------------------------------------
# Final report
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("DATASET PREPARATION COMPLETE")
print("=" * 60)

print("\nTRAIN")
print(f"Fresh:   {train_counts['fresh']}")
print(f"Spoiled: {train_counts['spoiled']}")

print("\nVALIDATION")
print(f"Fresh:   {val_counts['fresh']}")
print(f"Spoiled: {val_counts['spoiled']}")

print("\nTEST / HOLDOUT")
print(f"Fresh:   {test_counts['fresh']}")
print(f"Spoiled: {test_counts['spoiled']}")

print("\nDataset location:")
print(OUTPUT)

print("\nHalf-Fresh images were excluded from this binary experiment.")
print("Random seed:", RANDOM_SEED)