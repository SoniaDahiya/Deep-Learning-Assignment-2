# Deep Learning Assignment 2: Image Classification on CIFAR-10

**Comparative Study of a Custom CNN vs. Transfer Learning (MobileNetV2)**

## Overview

This project presents a comprehensive end-to-end image classification pipeline on the CIFAR-10 dataset. The study compares two distinct modeling approaches:

1. **Baseline Model**: A Convolutional Neural Network (CNN) trained from scratch
2. **Transfer Learning Model**: MobileNetV2 pretrained on ImageNet, adapted for CIFAR-10 classification

The objective is to evaluate which methodology provides superior generalization on unseen data and to quantify the performance difference using standard evaluation metrics.

---

## Dataset: CIFAR-10

CIFAR-10 is a widely-used benchmark dataset in computer vision research.

**Dataset Specifications**
- **Total Images**: 60,000
- **Classes**: 10 (Airplane, Automobile, Bird, Cat, Deer, Dog, Frog, Horse, Ship, Truck)
- **Image Resolution**: 32×32 pixels
- **Color Space**: RGB
- **Train/Test Split**: 50,000 / 10,000 images

**Characteristics**
- Objects are small and centered
- Diverse background variations
- Visual similarity between some classes (e.g., dog vs. cat)
- Suitable for evaluating both custom model and transfer learning approaches

---

## Methodology

### 1. Data Preprocessing

**Normalization**
- Pixel values scaled from `[0, 255]` to `[0, 1]`
- Improves gradient stability and convergence speed

**Train/Validation Split**
- Training set: 40,000 images (80%)
- Validation set: 10,000 images (20%)
- Used to monitor generalization during training

### 2. Data Augmentation

Online augmentation is applied during training to increase data diversity:
- Random rotation (±15°)
- Horizontal flip
- Width shift (±10%)
- Height shift (±10%)
- Zoom (±10%)

**Benefit**: Reduces overfitting and encourages learning of rotation/translation-invariant features.

### 3. Baseline Model: Custom CNN

**Architecture**
```
Input: 32×32×3
├─ Conv2D (32 filters, 3×3) → ReLU
├─ MaxPooling2D (2×2)
├─ Conv2D (64 filters, 3×3) → ReLU
├─ MaxPooling2D (2×2)
├─ Conv2D (128 filters, 3×3) → ReLU
├─ MaxPooling2D (2×2)
├─ Flatten
├─ Dense (128) → ReLU
└─ Dense (10) → Softmax
```

**Training Configuration**
- Loss: `sparse_categorical_crossentropy`
- Optimizer: Adam
- Epochs: 15
- Batch size: 64
- Early monitoring: Validation accuracy/loss each epoch

### 4. Transfer Learning Model: MobileNetV2

**Approach**
1. Load ImageNet-pretrained MobileNetV2 (excludes top classifier)
2. Freeze all backbone layers (feature extraction only)
3. Add custom task-specific head for 10 CIFAR classes
4. Train only the new dense layers

**Architecture**
```
Input: 96×96×3 (resized from 32×32)
├─ MobileNetV2 Backbone (Frozen)
├─ GlobalAveragePooling2D
├─ Dense (128) → ReLU
└─ Dense (10) → Softmax
```

**Training Configuration**
- Loss: `sparse_categorical_crossentropy`
- Optimizer: Adam
- Epochs: 10
- Batch size: 64
- Only top layers are trainable

**Rationale**: MobileNetV2 learned powerful low-level and mid-level features from 1.4M ImageNet images. Reusing these features reduces training time and improves generalization.

---

## Results

### Test Set Performance

| Metric | Custom CNN | Transfer Learning |
|--------|:-----------:|:-----------------:|
| **Accuracy** | 0.73 (73%) | 0.79 (79%) |
| **Weighted Precision** | 0.73 | 0.80 |
| **Weighted Recall** | 0.73 | 0.79 |
| **Weighted F1-Score** | 0.73 | 0.79 |

### Key Findings

1. **Performance Improvement**: Transfer learning achieved **6 percentage points higher accuracy** (79% vs 73%)

2. **Precision-Recall Balance**: Weighted precision improved from 0.73 to 0.80, indicating better handling of class imbalance and false positives

3. **Generalization**: Both training and validation curves for the transfer model show stable convergence with minimal overfitting

4. **Efficiency**: Transfer model converges faster (10 epochs) compared to baseline (15 epochs) due to fewer trainable parameters

### Interpretation

- **Why Transfer Learning Wins**: Pretrained ImageNet features capture universal visual patterns (edges, textures, shapes) applicable across datasets
- **Limited CIFAR-10 Data**: With only 50,000 training samples, transfer learning leverages external knowledge more effectively
- **Model Complexity**: MobileNetV2's architecture is optimized for efficiency without sacrificing representational power

---

## Project Structure

```
Deep-Learning-Assignment-2/
├── README.md                              # This file
├── dataset/
│   └── cifar-10-batches-py/              # CIFAR-10 dataset
│       ├── data_batch_1, 2, 3, 4, 5
│       ├── test_batch
│       └── batches.meta
└── notebook/
    └── cnn_transfer_learning.ipynb       # Main analysis notebook
```

---

## How to Run

### Requirements

Ensure the following Python packages are installed:

```
numpy
matplotlib
tensorflow >= 2.10
scikit-learn
seaborn
```

### Installation

```bash
pip install -r requirements.txt
```

### Execution

1. **Open the notebook**:
   ```bash
   jupyter notebook notebook/cnn_transfer_learning.ipynb
   ```

2. **Run all cells** in order:
   - Cells 1–5: Load and preprocess data
   - Cells 6–10: Train custom CNN
   - Cells 11–15: Build and train transfer learning model
   - Cells 16–20: Evaluate and compare both models

3. **View outputs**:
   - Training/validation curves (accuracy, loss)
   - Confusion matrices
   - Classification reports (precision, recall, F1-score per class)
   - Summary comparison table

**Execution Time**: ~5–10 minutes (CPU); ~1–2 minutes (GPU with CUDA)

---

## Key Takeaways

### For This Dataset

- **Transfer learning is the recommended approach** for CIFAR-10 when training resources and dataset size are limited
- **Pretrained features transfer well** from ImageNet to natural object classification
- **Data augmentation helps both models** but is more critical for the baseline CNN

### General Insights

1. **Always consider transfer learning first** for image tasks (unless domain gap is severe)
2. **Freezing backbone layers reduces overfitting** and training time
3. **Proper validation monitoring** is essential to detect and prevent overfitting
4. **Class-specific metrics** (confusion matrix, per-class F1) reveal which categories are harder to classify

---

## Conclusion

This assignment demonstrates that **transfer learning with MobileNetV2 outperforms a custom CNN trained from scratch** on CIFAR-10, achieving 79% test accuracy compared to 73%. The 6-point improvement validates the hypothesis that leveraging pretrained features from large diverse datasets (ImageNet) provides better generalization when adapting to new classification tasks.

While training a custom CNN from scratch is valuable for understanding deep learning fundamentals, transfer learning is the practical choice for real-world applications with limited labeled data.

---

## References

- Krizhevsky, A. (2009). Learning Multiple Layers of Features from Tiny Images. Technical Report.
- Sandler, M., et al. (2018). MobileNetV2: Inverted Residuals and Linear Bottlenecks. CVPR.
- Keras/TensorFlow Documentation: https://keras.io

---

**Author**: Student  
**Date**: March 5, 2026  
**Course**: Deep Learning Assignment 2
