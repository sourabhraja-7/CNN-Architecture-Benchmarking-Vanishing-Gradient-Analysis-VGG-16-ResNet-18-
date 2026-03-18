# CNN Architecture Benchmarking & Vanishing-Gradient Analysis (VGG-16 / ResNet-18)

**Authors:** Sourabh Raja

---

## Overview

A full PyTorch image-classification pipeline built on a **30,000-image, 64×64 dataset** across **3 classes** (dogs / food / vehicles). The project benchmarks **VGG-16 (Version C)** against **ResNet-18**, systematically studies regularization and initialization strategies, and verifies the vanishing-gradient problem in a deeper VGG variant via **backward-hook L2 gradient norm** analysis.

---

## Dataset

| Property       | Details                                  |
|----------------|------------------------------------------|
| Total Images   | 30,000                                   |
| Resolution     | 64 × 64 pixels                           |
| Classes        | Dogs, Food, Vehicles                     |
| Class Balance  | Equal distribution — no resampling needed |

**Split:** 70% Train / 10% Validation / 20% Test (stratified random split)

---

## Repository Structure

```
├── VGG-16_Resnet-18.ipynb   # VGG-16 & ResNet-18 training, evaluation, comparison
├── Vanishing-Gradient_Analysis .ipynb   # Vanishing-gradient analysis & CNN design experiments
└── README.md
```

---

## Part 1 – VGG-16 & ResNet-18 Pipeline 

### VGG-16 (Version C)
- 5 convolutional blocks using 3×3 and 1×1 convolutions + ReLU
- MaxPool(2×2) downsampling after each block; AdaptiveAvgPool(2×2) before classifier
- Classifier head: 2048 → 4096 → 4096 → 3 with Dropout

**Training strategy:**
1. **Weight initialization comparison** — Xavier vs He: He initialization chosen (better validation accuracy due to ReLU-aware variance scaling)
2. **Optimizer & batch size sweep** — SGD vs Adam × batch sizes {32, 64}: best combo is **Adam + batch 32**
3. **Regularization** — Data augmentation (random flip, rotation, color jitter) + weight decay + early stopping (patience=5)

| Stage                          | Val / Test Accuracy |
|-------------------------------|---------------------|
| Before regularization (He)    | 91.90%              |
| After full regularization     | **93.78%**          |

### ResNet-18
- Custom implementation with `BasicBlock` residual connections + Batch Normalization
- Stem: Conv(7×7, stride=2) → BN → ReLU → MaxPool
- 4 residual stages; same training config (Adam, batch=32, early stopping)
- Test accuracy: **92.73%**

### Evaluation Metrics
Both models evaluated with:
- Accuracy, Precision, Recall, **Macro-F1**
- **ROC / AUC** — all 3 classes achieve AUC > 0.98
- Confusion matrix + misclassified example visualization

### VGG-16 vs ResNet-18 Summary

| Model      | Test Acc | Test Loss | Macro-F1 |
|------------|----------|-----------|----------|
| VGG-16     | **93.78%** | 0.1753  | **0.9380** |
| ResNet-18  | 92.73%   | **0.2023** | 0.9276  |

VGG-16 wins on accuracy/F1; ResNet-18 shows more stable loss behavior thanks to residual connections.

---

## Part 2 – Vanishing-Gradient Analysis 

### VGG-Deep (Deeper Baseline)
A deeper VGG-like network (16 convolutional layers) trained with SGD (no momentum) for 10 epochs. Training accuracy rises from 63.45% → 88.49%, but validation accuracy is unstable — in contrast to VGG-16's smooth convergence.

### Gradient Norm Analysis via Backward Hooks
`register_full_backward_hook` is attached to every `Conv2d` layer in VGG-Deep. During training, the **L2 norm of weight gradients** is recorded at each step.

**Findings:**
- Early layers (closer to input) consistently show **much smaller gradient magnitudes** than later layers
- This depth-dependent shrinkage confirms **vanishing gradients** in deep networks without skip connections
- ResNet-18's residual connections bypass this by allowing gradients to flow directly through skip paths

### Additional CNN Design Experiments
A lightweight `SmallVGG` is used to isolate the effect of individual design choices:

| Factor             | Options Tested              | Winner        |
|--------------------|-----------------------------|---------------|
| Activation function | ReLU, LeakyReLU, ELU, GELU | **ELU**       |
| Pooling type       | MaxPool, AvgPool            | **MaxPool**   |
| Kernel size        | 3×3, 5×5, 7×7              | **3×3**       |

---

## Requirements

```bash
pip install torch torchvision torchinfo scikit-learn numpy pandas matplotlib seaborn
```

All notebooks are designed to run in **Google Colab** (Part 1) or locally (Part 2). Update `dataset_root` in the notebook to point to your local copy of `cnn_dataset/`.

---

## How to Run

1. Place the `cnn_dataset/` folder in your working directory (or mount Google Drive in Colab)
2. Run **Part 1** first — it trains and saves `best_regularized_model.pt` and `best_resnet18.pt`
3. Run **Part 2** — loads the dataset independently and trains VGG-Deep with gradient hooks

---

## References

1. Simonyan & Zisserman (2015) – VGG: https://arxiv.org/abs/1409.1556
2. He et al. (2016) – ResNet: https://arxiv.org/pdf/1512.03385.pdf
3. PyTorch Documentation: https://pytorch.org/docs/stable/
4. Scikit-learn Documentation: https://scikit-learn.org/0.21/documentation.html
5. Matplotlib: https://matplotlib.org/stable/index.html
