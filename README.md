# DATA 255 – Lab 1: ImageNet-20 Image Classification

**Course:** DATA 255 – Deep Learning, Spring 2026  
**Task:** 20-class image classification on a subset of ImageNet (ILSVRC)

---

## Architecture — DepthSepNet (Custom, from scratch)

A custom CNN built entirely from scratch using PyTorch — no pretrained weights.

**Key design choices:**
- **Stem:** Two standard conv layers (stride-2) to extract low-level features → 120×120
- **Stages 1–4:** Depthwise-Separable Conv blocks with progressively increasing channels (128 → 256 → 512 → 1024), each with stride-2 downsampling
- **Squeeze-Excitation (SE) attention** in every DS block for channel recalibration
- **Residual DS Blocks** (skip connections) stacked within each stage for gradient flow
- **Multi-scale feature fusion:** Concatenates global average-pooled outputs from Stage 3 (512-d) and Stage 4 (1024-d) → 1536-d feature vector
- **Classifier head:** Linear(1536→512) → BN → ReLU → Dropout(0.4) → Linear(512→20)
- **Weight init:** Kaiming Normal for Conv, Xavier Uniform for Linear
- **Total parameters:** ~9.4 million

**Input:** [B, 3, 240, 240]  
**Output:** [B, 20]

---

## Training Details

| Hyperparameter | Value |
|---|---|
| Optimizer | AdamW (lr=1e-3, weight_decay=1e-4) |
| Scheduler | CosineAnnealingLR (T_max=80, eta_min=1e-6) |
| Loss | CrossEntropyLoss (label_smoothing=0.1) |
| Batch size | 64 |
| Epochs | 80 |
| Gradient clipping | max_norm=5.0 |

**Data augmentation (training):**
- Resize to 256×256, RandomCrop to 240×240
- RandomHorizontalFlip (p=0.5), RandomVerticalFlip (p=0.1)
- ColorJitter (brightness, contrast, saturation, hue)
- RandomRotation (±15°), RandomGrayscale (p=0.05)
- ImageNet normalization (mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])

**Best validation accuracy:** ~75.1% (achieved at epoch 39)

---

## Dataset

- **Training:** 6,000 images (300 per class × 20 classes)
- **Validation:** 1,000 images (50 per class × 20 classes)
- Source: ImageNet ILSVRC 2012–2017 subset (provided via Canvas)

---

## NPU Deployment

1. Export trained model to ONNX (`depthsepnet_imagenet20.onnx`, opset 17, ~37.7 MB)
2. Prepare calibration data: 5 images × 20 classes = 100 images from training set
3. Convert `.onnx` → `.mxq` using the provided conversion script
4. Run `.mxq` on NPU against the validation dataset

---

## Files

| File | Description |
|---|---|
| `LAB1_DL.ipynb` | Full training notebook with output history |
| `convert_to_mxq.py` | ONNX to MXQ conversion script |

> Note: Dataset files, model weights (`.pth`), and compiled model (`.mxq`) are not included in this repo due to size. The `.mxq` file is submitted separately on Canvas.