# Spoilage Detection System for Food Safety

A computer-vision-based food spoilage detection project developed as part of a university project. The current repository contains a reproducible reconstruction of the image-classification component using a Convolutional Neural Network (CNN).

> **Important:** The original CNN source code and exact original test metrics were lost. The training pipeline in this repository is therefore a **reconstructed and reproducible implementation**, not a claim that it is the exact original 2024 code.

---

## Project Overview

The original project aimed to detect food spoilage using two complementary approaches:

- **Gas sensing** for chemical changes associated with spoilage.
- **Computer vision** for visual changes in food appearance.

The original system concept also included Arduino-based hardware and a mobile application for notifications.

The current work focuses on the **computer-vision / CNN component**, because the original hardware is no longer available.

---

## Current Status

| Component | Status |
|---|---|
| CNN image classification | Completed |
| Dataset preparation | Completed |
| Training/validation evaluation | Completed |
| Independent holdout evaluation | Completed |
| Training and loss curves | Included |
| Confusion matrix | Included as CSV |
| Classification report | Included |
| Reproducible training script | Included |
| Original Arduino hardware | Not currently available |
| Original CNN source code | Not recovered |
| Trained model file | Not included in repository |

---

## Dataset

The current experiment uses the **Meat Freshness Image Dataset**.

The original dataset contains three visual freshness classes:

- Fresh
- Half-Fresh
- Spoiled

For the main binary experiment, only **Fresh** and **Spoiled** were used.

### Binary class mapping

| Class | Binary label | Use |
|---|---:|---|
| Fresh | 0 | Included |
| Half-Fresh | — | Excluded from binary experiment |
| Spoiled | 1 | Included |

Half-Fresh was excluded rather than automatically being treated as spoiled. This preserves the original dataset labels and avoids introducing a new definition of "spoiled."

### Dataset counts

| Dataset portion | Fresh | Spoiled | Total |
|---|---:|---:|---:|
| Original training source | 675 | 510 | 1,185 |
| Training split | 574 | 433 | 1,007 |
| Validation split | 101 | 77 | 178 |
| Original holdout/test set | 178 | 114 | 292 |
| Binary images used | 853 | 624 | 1,477 |

The training source was split into training and validation subsets using a **15% stratified validation split** with random seed **42**.

The original holdout/validation directory supplied with the dataset was preserved as an untouched test/holdout set.

---

## CNN Configuration

| Parameter | Value |
|---|---|
| Image size | 224 × 224 |
| Batch size | 32 |
| Maximum epochs | 20 |
| Random seed | 42 |
| Optimizer | Adam |
| Initial learning rate | 0.0001 |
| Loss function | Binary cross-entropy |
| Output activation | Sigmoid |
| Gradient clipping | `clipnorm = 1.0` |
| Learning-rate reduction | ReduceLROnPlateau |
| Early stopping | Enabled |
| Best-model criterion | Minimum validation loss |

### Stabilization settings

The stabilized experiment used:

- Initial learning rate: `0.0001`
- Gradient clipping: `clipnorm=1.0`
- ReduceLROnPlateau:
  - factor: `0.5`
  - patience: `2`
  - minimum learning rate: `1e-7`
- EarlyStopping:
  - patience: `5`
  - restore best weights: enabled
- Model checkpoint:
  - monitored metric: `val_loss`
  - mode: `min`

---

## Model Architecture

The CNN consists of the following layers:

1. Rescaling by `1/255`
2. Convolutional layer — 32 filters
3. Max pooling
4. Convolutional layer — 64 filters
5. Max pooling
6. Convolutional layer — 128 filters
7. Max pooling
8. Flatten
9. Dense layer — 128 neurons, ReLU activation
10. Dropout — 0.5
11. Output layer — 1 neuron, sigmoid activation

The model contains approximately **11.17 million trainable parameters**.

---

## Final Holdout Results

The stabilized experiment was evaluated on the untouched **292-image holdout set**.

| Metric | Result |
|---|---:|
| Test / holdout loss | 0.0548 |
| Test / holdout accuracy | 97.95% |
| Fresh precision | 98.31% |
| Fresh recall | 98.31% |
| Fresh F1-score | 98.31% |
| Spoiled precision | 97.37% |
| Spoiled recall | 97.37% |
| Spoiled F1-score | 97.37% |

### Confusion Matrix

| Actual \ Predicted | Fresh | Spoiled |
|---|---:|---:|
| Fresh | 175 | 3 |
| Spoiled | 3 | 111 |

Therefore:

- 175 Fresh images were correctly classified as Fresh.
- 3 Fresh images were classified as Spoiled.
- 3 Spoiled images were classified as Fresh.
- 111 Spoiled images were correctly classified as Spoiled.

---

## Training Curves

### Accuracy

![Training and validation accuracy](results/accuracy_plot.png)

### Loss

![Training and validation loss](results/loss_plot.png)

The plots show the training and validation metrics across the training epochs.

---

## Experiment History

Several experiments were performed during reconstruction.

### Experiment 1 — Sequential Meat Dataset, Random Split

A dataset containing sequential images of the same meat sample was randomly divided into training, validation, and test sets.

The resulting test accuracy was:

**100%**

However, this result was considered unreliable for estimating generalization because visually similar frames from the same time series could appear in both training and test sets.

### Experiment 2 — Sequential Meat Dataset, Temporal Split

The same type of dataset was divided chronologically so that later images were kept for testing.

Result:

**50.35% test accuracy**

Confusion matrix:

```text
[[  1, 142],
 [  0, 143]]
```

This experiment demonstrated that the model did not generalize well to later stages of the same time-series sample.

### Experiment 3 — Meat Freshness Dataset, Initial Training

The new Meat Freshness dataset was used with the Fresh/Spoiled binary setup.

Initial configuration:

- Adam optimizer
- Default initial learning rate
- 20 maximum epochs
- Same CNN architecture

Holdout accuracy:

**91.10%**

Confusion matrix:

```text
[[152, 26],
 [  0, 114]]
```

The training showed a large validation instability around epoch 16.

### Experiment 4 — Meat Freshness Dataset, Stabilized Training

A new experiment was performed using the same CNN architecture but with controlled optimization settings:

- Lower initial learning rate: `0.0001`
- Gradient clipping
- Learning-rate reduction
- Early stopping
- Best checkpoint selected using validation loss

Holdout accuracy:

**97.95%**

Confusion matrix:

```text
[[175,   3],
 [  3, 111]]
```

The 97.95% result belongs specifically to this stabilized experiment and should not be presented as the result of the earlier 91.10% experiment.

---

## Repository Structure

```text
Spoilage-Detection-System/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── documentation/
│   ├── DATASET.md
│   ├── EXPERIMENT_HISTORY.md
│   └── REPRODUCIBILITY.md
│
├── results/
│   ├── accuracy_plot.png
│   ├── loss_plot.png
│   ├── confusion_matrix.csv
│   ├── classification_report.txt
│   └── test_results.txt
│
└── src/
    ├── prepare_meatfresh.py
    └── train_meatfresh.py
```

The dataset, Python virtual environment, and trained model files are intentionally excluded from the repository.

---

## Files

### `src/prepare_meatfresh.py`

Prepares the original dataset for the binary Fresh/Spoiled experiment.

The script:

- Reads the dataset CSV labels.
- Removes leading/trailing whitespace from column names.
- Selects Fresh and Spoiled images.
- Excludes Half-Fresh images.
- Creates a stratified training/validation split.
- Preserves the original holdout set.
- Copies images into the required directory structure.
- Records the resulting dataset split.

### `src/train_meatfresh.py`

Trains and evaluates the CNN.

The script:

- Loads the prepared dataset.
- Builds the CNN.
- Trains for up to 20 epochs.
- Uses validation loss for checkpoint selection.
- Reduces the learning rate when validation loss stops improving.
- Uses early stopping.
- Restores the best weights.
- Generates training history and evaluation results.

---

## Reproducibility

The project environment used for the current experiment includes:

| Package | Version |
|---|---|
| Python | 3.12.10 |
| TensorFlow | 2.21.0 |
| Keras | 3.15.1 |
| NumPy | 2.5.3 |
| Pandas | 3.0.5 |
| Matplotlib | 3.11.2 |
| scikit-learn | 1.9.1 |
| Pillow | 12.3.0 |
| OpenCV | 5.0.0.93 |

Detailed setup and execution instructions are available in:

- `documentation/REPRODUCIBILITY.md`
- `documentation/DATASET.md`
- `documentation/EXPERIMENT_HISTORY.md`

---

## How to Run

### 1. Create and activate the virtual environment

From the project directory:

```text
python -m venv .venv
.venv\Scripts\activate
```

### 2. Install dependencies

```text
pip install -r requirements.txt
```

### 3. Prepare the dataset

Place the downloaded dataset in the location described in `documentation/DATASET.md`, then run:

```text
python src\prepare_meatfresh.py
```

### 4. Train the CNN

```text
python src\train_meatfresh.py
```

The training script generates the model history and evaluation outputs in the configured output directory.

---

## Reproducibility Notes

The dataset itself is **not stored in this GitHub repository**.

The trained `.keras` model files are also **not stored in the repository**.

This keeps the repository small and avoids committing large binary/data files.

A person reproducing the experiment should:

1. Obtain the same dataset.
2. Follow the preparation instructions.
3. Use the documented package versions.
4. Run the preparation script.
5. Run the training script.
6. Compare the resulting metrics with the documented experiment.

Exact results can vary slightly between environments because of differences in hardware, TensorFlow execution, and numerical operations.

---

## Original Project Context

The original university project was broader than the current CNN reconstruction.

The proposed system combined:

- Arduino hardware
- Gas sensors
- Camera-based image analysis
- Machine learning
- Mobile application communication

The original project used hardware such as an Arduino MEGA 2560, camera, MQ-series gas sensors, and ESP32-based communication.

The original concept was to combine chemical and visual indicators of food spoilage and provide warnings to the user.

The current repository focuses only on the reconstructed computer-vision component because the original hardware and CNN source code are no longer available.

---

## Limitations

The current results should be interpreted with the following limitations:

- The binary experiment excludes the Half-Fresh class.
- The dataset is focused on meat freshness rather than all possible food types.
- Visual classification alone cannot detect every form of food spoilage.
- Dataset composition and image conditions can affect model performance.
- The 97.95% result is based on this particular dataset and holdout set.
- The current implementation does not reproduce the original Arduino/gas-sensor hardware system.
- The original CNN source code was not recovered, so the current implementation is a reconstruction.

---

## Future Work

Potential future development includes:

- Adding more food types.
- Increasing dataset size and diversity.
- Including different camera angles and lighting conditions.
- Investigating a three-class Fresh / Half-Fresh / Spoiled model.
- Combining image classification with gas-sensor measurements.
- Rebuilding the hardware integration.
- Connecting the classification system to a mobile application.
- Testing the model using images captured under real refrigerator conditions.
- Evaluating generalization using independent datasets.

---

## Project Documentation

For more detailed information, see:

- **Dataset:** `documentation/DATASET.md`
- **Experiment history:** `documentation/EXPERIMENT_HISTORY.md`
- **Reproducibility:** `documentation/REPRODUCIBILITY.md`

---

## Academic Note

The documented results should be reported with their corresponding experiment configuration.

In particular:

- **100%** came from a random split of sequential images from the first meat dataset and was not treated as a reliable generalization result.
- **50.35%** came from a temporal split of that dataset.
- **91.10%** came from the initial experiment on the Meat Freshness dataset.
- **97.95%** came from the stabilized Meat Freshness experiment documented in this repository.

The **97.95% holdout accuracy** should therefore be described specifically as the result of the stabilized configuration rather than as a recovered result from the original 2024 implementation.

---

## Repository

This project is maintained as a private GitHub repository so that the source code, documentation, experiment history, and results can be preserved and shared with authorized collaborators.
