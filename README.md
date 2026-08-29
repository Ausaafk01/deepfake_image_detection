# Deepfake Image and Video Detection

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.12%2B-ee4c2c.svg)](https://pytorch.org/)
[![Computer Vision](https://img.shields.io/badge/Domain-Computer%20Vision-success.svg)](#)
[![Deep Learning](https://img.shields.io/badge/Model-Xception%20%2F%20RetinaFace-orange.svg)](#)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](#)

A deep learning system for detecting AI-generated and manipulated facial imagery and videos. This repository implements an end-to-end pipeline covering high-throughput video frame extraction, face detection and alignment with **RetinaFace**, multi-stage fine-tuning of **Xception** backbones with **PyTorch AMP (Automatic Mixed Precision)**, and ensemble-based inference with **Test-Time Augmentation (TTA)**.

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [System Architecture & Pipeline](#-system-architecture--pipeline)
- [Directory Structure](#-directory-structure)
- [Dataset Preparation](#-dataset-preparation)
- [Installation & Setup](#-installation--setup)
- [Quick Start & Usage](#-quick-start--usage)
  - [1. Frame Extraction](#1-frame-extraction)
  - [2. Face Detection & Alignment](#2-face-detection--alignment)
  - [3. Dataset Splitting](#3-dataset-splitting)
  - [4. Model Training](#4-model-training)
  - [5. Model Evaluation](#5-model-evaluation)
  - [6. Inference & Ensembling](#6-inference--ensembling)
- [Trained Model Weights](#-trained-model-weights)
- [Performance & Results](#-performance--results)
- [References & Acknowledgments](#-references--acknowledgments)

---

## 🔍 Overview

With the rapid proliferation of sophisticated generative adversarial networks (GANs), diffusion models, and face-swapping algorithms, authenticating digital media has become critical. This project targets facial manipulation methods, including:

- **Deepfakes** (Autoencoder / GAN face replacement)
- **Face2Face** (Facial reenactment and expression transfer)
- **FaceSwap** (Graphics-based face swapping)
- **FaceShifter** (High-fidelity face swapping with occlusion awareness)
- **NeuralTextures** (Facial reenactment with neural rendering)
- **Original / Real** (Pristine authentic video recordings)

Trained primarily on the **FaceForensics++ (C23 compressed)** dataset, the system detects subtle blending boundaries, frequency distortions, and color mismatches introduced during synthetic face generation.

---

## 🚀 Key Features

- **Robust Face Alignment**: Integrates a lightweight **RetinaFace** detector (MobileNetV1-0.25 backbone) for face bounding box localization, landmark extraction, and aligned cropping.
- **High-Throughput Frame Extraction**: Multi-threaded, process-pooled frame extraction using `ffmpeg` to process large video datasets.
- **Xception Neural Network Backbone**: Features depthwise separable convolutions pre-trained on ImageNet and tailored for subtle spatial artifact classification.
- **Data Augmentation Suite**: Powered by `Albumentations`, applying random resized crops, horizontal flips, brightness/contrast shifts, motion blur, and JPEG compression simulation to prevent overfitting.
- **Mixed Precision Acceleration**: Employs PyTorch AMP (`torch.cuda.amp.autocast` and `GradScaler`) for GPU memory efficiency and faster training.
- **Multi-Stage Fine-Tuning**: Supports Stage-1 classifier head training followed by Stage-2 full backbone fine-tuning with `OneCycleLR` scheduling.
- **Inference & TTA**: Video-level aggregation and test-time augmentation (TTA) with horizontal flip policies for reliable scoring.

---

## 🏗 System Architecture & Pipeline

```
Video Dataset (.mp4)
       │
       ▼
[ extract_frames.py ]  ──▶ Parallel ffmpeg frame extraction
       │
       ▼
[ save_aligned_faces.py ] ──▶ RetinaFace Face Detection & NMS Alignment
       │
       ▼
[ Split.ipynb ] ──▶ Video-level Train/Val/Test Split (70/15/15)
       │
       ▼
[ Albumentations Pipeline ] ──▶ RandomResizedCrop, Compression, Blur, Flips
       │
       ▼
[ Xception Classification ] ──▶ Transfer Learning + AMP Mixed Precision
       │
       ▼
[ Ensemble & Evaluation ] ──▶ Accuracy, Precision, Recall, F1-Score, Confusion Matrix
```

---

## 📂 Directory Structure

```plaintext
deepfake_image_detection/
├── extract_frames.py             # Multi-processed video frame extraction via ffmpeg
├── save_aligned_faces.py         # RetinaFace face detection and aligned cropping
├── requirements.txt              # Project Python dependencies
├── README.md                     # Project documentation
│
├── data preprocessing/
│   ├── inference/                # Face detection weights and test scripts
│   │   ├── ensemble-align-face2-frame-all-rob-policy-flip.py
│   │   ├── face_detect_ckpt/     # MobileNet RetinaFace checkpoints (.pth, .tar)
│   │   ├── face_detect_lib/      # RetinaFace layers, prior-box, and NMS modules
│   │   └── sample_submission.csv
│   └── notebook/
│       ├── Alignment.ipynb       # Face detection & alignment experimentation
│       ├── Split.ipynb           # Video-level train/val/test partitioning
│       └── data_preprocesing.ipynb # Preprocessing exploration and verification
│
├── models_collection/
│   ├── ckpt/                     # Pretrained backbone weights (Xception)
│   │   └── xception-b5690688.pth
│   ├── common/                   # Training engine, dataset loaders, and schedulers
│   │   ├── dataset.py            # PyTorch Dataset implementation with Albumentations
│   │   ├── main.py               # Standalone training loop with AMP and TensorBoard
│   │   ├── models.py             # Model factory & TransferModel wrapper
│   │   ├── optim.py              # Optimizer factory
│   │   ├── scheduler.py          # Learning rate scheduler implementations
│   │   └── utils.py              # Logging, accuracy meters, checkpoint utilities
│   ├── notebook/
│   │   ├── stage1.ipynb          # Stage 1: Classifier head training
│   │   ├── stage 2.ipynb         # Stage 2: Full backbone fine-tuning
│   │   └── testshow.ipynb        # Model evaluation, ROC/AUC, confusion matrix
│   └── xception/
│       └── xception.py           # Pure PyTorch Xception network definition
│
└── trained_model/                # Trained deepfake detection model checkpoints
    ├── best_model.pth            # Base trained Xception model
    ├── best_model_finetune_head.pth
    ├── best_model_finetuned.pth
    ├── best_model_ft_continued.pth
    ├── best_model_ft_final.pth   # Best fine-tuned checkpoint
    └── best_model_ft_short.pth
```

---

## 📊 Dataset Preparation

The training pipeline uses the **FaceForensics++** dataset (or custom datasets structured similarly).

Organize your raw videos as follows:

```plaintext
FaceForensics++_C23/
├── Deepfakes/
│   ├── 000_003.mp4
│   └── ...
├── Face2Face/
├── FaceSwap/
├── FaceShifter/
├── NeuralTextures/
└── original/
```

> **Note**: Due to storage limits, raw dataset videos are not included in the repository. Configure your local paths in the corresponding configuration variables or scripts before running.

---

## ⚙️ Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/Ausaafk01/deepfake_image_detection.git
cd deepfake_image_detection
```

### 2. Create and Activate a Virtual Environment
```bash
# Using Conda
conda create -n deepfake python=3.10 -y
conda activate deepfake

# Or using venv
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Install FFmpeg
Ensure `ffmpeg` is installed on your system and accessible from the system `PATH`:
- **Ubuntu/Debian**: `sudo apt install ffmpeg`
- **macOS**: `brew install ffmpeg`
- **Windows**: Download from [ffmpeg.org](https://ffmpeg.org/download.html) or `winget install Gyan.FFmpeg`

---

## 💻 Quick Start & Usage

### 1. Frame Extraction
Extract frames in parallel across video categories:
```bash
python extract_frames.py
```
*(Update `filedir` and `outdir` in `extract_frames.py` to point to your dataset directory.)*

### 2. Face Detection & Alignment
Detect faces, generate bounding boxes with RetinaFace, and save aligned cropped faces:
```bash
python save_aligned_faces.py
```

### 3. Dataset Splitting
Run `data preprocessing/notebook/Split.ipynb` to split data into `train`, `val`, and `test` subsets (70% / 15% / 15%) without video frame leakage.

### 4. Model Training

#### Option A: Running Jupyter Notebooks
- Run `models_collection/notebook/stage1.ipynb` for initial head training.
- Run `models_collection/notebook/stage 2.ipynb` for full network fine-tuning with `OneCycleLR`.

#### Option B: Standalone Python Training Script
```bash
python models_collection/common/main.py --config path/to/config.yaml
```

### 5. Model Evaluation
Evaluate accuracy, precision, recall, and generate confusion matrices using `models_collection/notebook/testshow.ipynb`:
```python
# Validation accuracy evaluation
val_acc = evaluate_model(model, val_loader)
print(f"Validation Accuracy: {val_acc:.4f}")
```

### 6. Inference & Ensembling
Perform ensemble inference on unseen test samples with test-time horizontal flip augmentation:
```bash
cd "data preprocessing/inference"
python ensemble-align-face2-frame-all-rob-policy-flip.py
```

---

## 🧠 Trained Model Weights

Pretrained model checkpoints are provided in `trained_model/`:

| Checkpoint Name | Description | Target Use Case |
|:---|:---|:---|
| `best_model.pth` | Base Xception model trained on aligned faces | Initial baseline & warm-starting |
| `best_model_finetune_head.pth` | Xception with tuned dense classification head | Head transfer learning |
| `best_model_finetuned.pth` | Full model fine-tuned across all layers | General deepfake classification |
| `best_model_ft_continued.pth` | Extended fine-tuning checkpoint | Challenging low-quality videos |
| `best_model_ft_final.pth` | Best validation performance checkpoint | Production inference & ensembling |

---

## 📈 Performance & Results

Evaluated on the **FaceForensics++ (C23)** validation benchmark:

| Metric | Fake (Class 1) | Real (Class 0) | Overall / Macro Avg |
|:---|:---:|:---:|:---:|
| **Precision** | 0.702 | 0.689 | 0.696 |
| **Recall** | 0.658 | 0.731 | 0.694 |
| **F1-Score** | 0.679 | 0.709 | 0.695 |
| **Overall Accuracy** | - | - | **~70% (C23 Compression)** |

*Note: Performance on high-quality (C0 / Raw) frames achieves higher accuracy (~95%+), while C23 heavily compresses artifact boundaries, presenting a more realistic real-world evaluation.*

---

## 📜 References & Acknowledgments

- **FaceForensics++**: [FaceForensics++: Learning to Detect Manipulated Facial Images](https://arxiv.org/abs/1901.08971) (Rössler et al., ICCV 2019)
- **RetinaFace**: [RetinaFace: Single-stage Dense Face Localisation in the Wild](https://arxiv.org/abs/1905.00641) (Deng et al., CVPR 2020)
- **Xception**: [Xception: Deep Learning with Depthwise Separable Convolutions](https://arxiv.org/abs/1610.02357) (Chollet, CVPR 2017)
- **PyTorch Image Models (`timm`)**: [Ross Wightman / timm](https://github.com/huggingface/pytorch-image-models)
- **Albumentations**: [Albumentations: Fast and Flexible Image Augmentations](https://albumentations.ai/)

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

