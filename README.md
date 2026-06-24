# Handwritten Alphabet Recognition (A–Z)

A deep learning project that recognizes handwritten English letters (A–Z) from images using a Convolutional Neural Network (CNN). Built and trained entirely in Google Colab, achieving **99.09% validation accuracy** in 12 epochs.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [How It Works](#how-it-works)
- [Model Architecture](#model-architecture)
- [Training Results](#training-results)
- [Training Curves](#training-curves)
- [Inference](#inference)
- [Key Takeaways](#key-takeaways)

---

## Project Overview

This project tackles **optical character recognition (OCR)** for handwritten uppercase English letters. Given an image of a handwritten letter, the model predicts which letter (A–Z) it is, along with confidence scores for the top 5 candidates.

Notable aspects of this implementation:

- The **entire training dataset is preprocessed before training begins** — rather than feeding raw pixel data to the model, every image is cleaned, binarized, cropped, and normalized upfront. This means the model never sees noisy or inconsistently formatted inputs during training, which directly contributes to the high accuracy achieved.
- The **same preprocessing pipeline** is applied during inference — a common oversight that causes trained models to perform poorly on real-world inputs. The inference pipeline mirrors training exactly, with one intentional difference: a slightly stronger Gaussian blur (5×5 vs 3×3) to better handle noise in real-world handwritten inputs.
- The model learns features automatically from raw pixels, requiring no manual feature engineering.
- Results are fully **probabilistic**: the model outputs a confidence score for every class, not just a single hard prediction.

---

## Dataset

**Source:** [A–Z Handwritten Alphabets in .csv format](https://www.kaggle.com/datasets/sachinpatel21/az-handwritten-alphabets-in-csv-format) — Kaggle

| Property      | Value                           |
|---------------|---------------------------------|
| Total samples | 372,450 images                  |
| Classes       | 26 (A–Z, labeled 0–25)          |
| Image size    | 28 × 28 pixels, grayscale       |
| Format        | CSV (1 label + 784 pixel cols)  |

Each row represents one image: the first column is the class label (0 = A, 1 = B, ..., 25 = Z), and the remaining 784 columns are flattened pixel values for a 28×28 image.

---

## How It Works

### 1. Load and Shuffle

The CSV is loaded as a pandas DataFrame, shuffled randomly, and split into pixel data (`X`) and labels (`y`). Shuffling prevents the model from fitting to any incidental ordering in the original dataset.

### 2. Preprocessing Pipeline

Each image is reshaped into 28×28 and passed through the following steps. The same sequence is applied during inference, with one minor difference: the Gaussian blur uses a **(3×3)** kernel during training and a **(5×5)** kernel during inference (slightly stronger smoothing for real-world inputs).

```
Raw Image (28×28)
      |
      v
(1) Gaussian Blur (3x3)       -- smooths noise and minor imperfections
      |
      v
(2) Otsu Thresholding         -- automatically binarizes the image (black & white)
    + Inversion               -- ensures white stroke on black background
      |
      v
(3) Bounding Box Crop         -- removes empty borders, isolates the character
      |
      v
(4) Aspect-Ratio Resize       -- fits the character within 20x20, no distortion
      |
      v
(5) Zero Padding              -- centers the character on a clean 28x28 canvas
      |
      v
(6) Normalize / 255           -- scales pixel values from [0, 255] to [0.0, 1.0]
      |
      v
Final: (28, 28, 1) float32
```

> Without consistent preprocessing, a model trained on clean centered images will degrade significantly when given real-world inputs with margins, varying brightness, or noise.

> **Implementation note:** Preprocessing is performed once upfront across all 372,450 images and the results are stored in memory before any splitting or training begins. This means `model.fit()` receives fully preprocessed arrays — the model never sees raw pixels. This is the correct and efficient approach: preprocessing once upfront is significantly faster than repeating it on every batch during each training epoch. The same steps are then reapplied manually at inference time to ensure consistency.

### 3. Train/Test Split

The dataset is split 80/20 using **stratified sampling**, ensuring all 26 classes are proportionally represented in both sets.

| Split    | Samples  |
|----------|----------|
| Training | 297,960  |
| Testing  | 74,490   |

### 4. Model Training

The CNN is trained on the preprocessed training set. After each epoch, performance is evaluated on the held-out test set to monitor generalization.

### 5. Inference

At prediction time, the same preprocessing pipeline is applied to the input image before it is passed to the model. The model returns a probability distribution over all 26 classes.

---

## Model Architecture

The model is a **Convolutional Neural Network (CNN)** — a class of neural network designed specifically for image data. Unlike plain dense networks, CNNs share weights across spatial positions via convolution filters, allowing them to recognize a feature regardless of where it appears in the image. This property is essential for handwriting, where the same letter may be drawn at different positions or scales.

```
Input:  (28, 28, 1)
      |
      v
Conv2D(32 filters, 3x3, ReLU)   -- detects low-level features: edges, curves
MaxPooling2D(2x2)                -- reduces spatial size, retains dominant features
      |
      v
Conv2D(64 filters, 3x3, ReLU)   -- detects higher-level features: strokes, junctions
MaxPooling2D(2x2)
      |
      v
Flatten()                        -- converts 2D feature maps to a 1D vector
Dense(256, ReLU)                 -- combines all learned features
Dropout(0.3)                     -- randomly disables 30% of neurons during training,
      |                             preventing overfitting by discouraging co-adaptation
      v
Dense(26, Softmax)               -- outputs a probability for each of the 26 classes
```

| Hyperparameter | Value                           |
|----------------|---------------------------------|
| Optimizer      | Adam                            |
| Loss function  | Sparse Categorical Crossentropy |
| Batch size     | 128                             |
| Epochs         | 12                              |
| Dropout rate   | 0.3                             |

---

## Training Results

| Epoch  | Train Accuracy | Val Accuracy | Train Loss | Val Loss |
|--------|----------------|--------------|------------|----------|
| 1      | 83.71%         | 97.58%       | 0.5762     | 0.0842   |
| 2      | 97.15%         | 98.21%       | 0.0997     | 0.0634   |
| 4      | 98.12%         | 98.57%       | 0.0634     | 0.0511   |
| 6      | 98.62%         | 98.85%       | 0.0450     | 0.0412   |
| 8      | 98.87%         | 99.02%       | 0.0349     | 0.0362   |
| 10     | 99.05%         | 99.11%       | 0.0289     | 0.0352   |
| **12** | **99.20%**     | **99.09%**   | **0.0240** | **0.0373** |

**Key observations:**

- The model reaches ~97.5% validation accuracy after a single epoch, indicating that the preprocessing pipeline and architecture are well-suited to the problem.
- Training and validation accuracy remain closely aligned throughout, with no significant overfitting.
- A slight divergence in loss at epoch 12 — training loss continues to decrease while validation loss begins to plateau — is a typical early indicator that further training would begin to overfit. Stopping at 12 epochs is well-justified.

---

## Training Curves

### Loss

![Training vs Validation Loss](training_loss.png)

Both curves drop steeply in the first two epochs and then gradually converge. The validation loss (dashed red) tracks closely with training loss (solid blue) throughout — a strong indicator that the model is **generalizing well** rather than memorizing the training data. The slight upward trend in validation loss at the end suggests the model is approaching its capacity ceiling for this dataset at this architecture size.

### Accuracy

![Training vs Validation Accuracy](training_accuracy.png)

A notable pattern: **validation accuracy is consistently higher than training accuracy in the early epochs**. This is a direct effect of **Dropout** — during training, 30% of neurons are randomly deactivated, making the training objective harder. During validation, all neurons are active, so the model performs slightly better. As training progresses and the model stabilizes, both curves converge at approximately 99.1%, confirming that the model has learned genuine, generalizable letter-recognition features.

---

## Inference

To run prediction on a handwritten letter image:

```python
predicted_letter = load_and_predict_image("your_letter.png")
print(f"Predicted: {predicted_letter}")
```

The function outputs the original image alongside the preprocessed 28×28 input, the predicted letter with its confidence score, and a bar chart of the top 5 candidate letters.

**Example output:**
```
Top 5 Predictions:
A: 99.03%
R: 0.95%
Q: 0.01%
D: 0.00%
M: 0.00%
```

---

## Key Takeaways

| Concept                      | What This Project Demonstrates                                                                 |
|------------------------------|-----------------------------------------------------------------------------------------------|
| Preprocessing consistency    | Training and inference use the exact same pipeline — critical for real-world performance       |
| Dropout regularization       | Prevents overfitting; accounts for the early pattern of val accuracy exceeding train accuracy  |
| Stratified splitting         | Ensures balanced class representation across train and test sets                               |
| Bounding box normalization   | Makes the model position-invariant — it learns letter shape, not canvas position               |
| Softmax output               | Returns calibrated probabilities over all 26 classes, enabling interpretable Top-K predictions |

---
