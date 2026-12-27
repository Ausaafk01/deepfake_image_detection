# Deepfake Image Detection — Technical Report

## 1. Overview & Status

PyTorch-based deepfake detection pipeline targeting facial manipulation methods in **FaceForensics++ (C23)** (`DeepFakeDetection`, `Deepfakes`, `Face2Face`, `FaceShifter`, `FaceSwap`, `NeuralTextures`, and `original`). The codebase covers parallel video frame extraction, RetinaFace face detection and cropping, video-level train/val/test splitting, Xception binary classification (`real` vs. `fake`), and a multi-model video ensemble inference script.

**Status:** College pipeline — CLI/script, not deployed

---

## 2. Tech Stack

- **Declared in `requirements.txt`:** `torch>=1.12.0`, `torchvision>=0.13.0`, `timm>=0.6.12`, `albumentations>=1.3.0`, `opencv-python>=4.6.0`, `numpy>=1.21.0`, `scikit-learn>=1.0.0`, `matplotlib>=3.5.0`, `tqdm>=4.64.0`, `easydict>=1.9`, `pyyaml>=6.0`, `tensorboardX>=2.5.1`, `scipy>=1.9.0`, `Pillow>=9.0.0`
- **Additional imports / external tools in code:** `pandas`, `seaborn`, `imageio_ffmpeg`, `ffmpeg` (invoked via `subprocess`), `concurrent.futures` (`ProcessPoolExecutor`, `ThreadPoolExecutor`)

---

## 3. Repository Map

```text
deepfake_image_detection/
├── extract_frames.py                          # Multiprocess ffmpeg frame extraction (.mp4 -> .png)
├── save_aligned_faces.py                      # RetinaFace face detection & largest-face JPEG cropping
├── requirements.txt                           # Python package requirements
├── LICENSE                                    # Empty file (0 bytes)
├── README.md                                  # This technical report
├── data preprocessing/
│   ├── inference/                             # DUPLICATE: byte-for-byte identical to models_collection/inference/
│   └── notebook/
│       ├── data_preprocesing.ipynb            # Samples 1k fake + 1k real FF++ videos; extracts every 4th frame (.jpg)
│       ├── Alignment.ipynb                    # Runs RetinaFace cropping across frames/cls/method/vid
│       └── Split.ipynb                        # Video-level 70/15/15 split & train/val/test.txt generation
├── models_collection/
│   ├── ckpt/
│   │   └── xception-b5690688.pth              # Pretrained Xception checkpoint (91,674,713 bytes)
│   ├── common/
│   │   ├── main.py                            # CLI training script (AMP, Albumentations, TensorBoardX)
│   │   ├── models.py                          # model_entry / TransferModel wrapper (Xception + stubbed backbones)
│   │   ├── dataset.py                         # FaceDataset (reads .txt list, infers label from path)
│   │   ├── optim.py                           # optim_entry helper (SGD / Adam)
│   │   ├── scheduler.py                       # StepLRScheduler with linear warmup
│   │   ├── utils.py                           # Logger, AverageMeter, accuracy, distributed samplers, ckpt helpers
│   │   └── __init__.py                        # Empty package marker
│   ├── xception/
│   │   ├── xception.py                        # Custom Xception implementation (SeparableConv2d, Block, xception)
│   │   └── __init__.py                        # Exports xception
│   ├── inference/
│   │   ├── ensemble-align-face2-frame-all-rob-policy-flip.py  # 11-model video ensemble + RetinaFace + flip TTA
│   │   ├── sample_submission.csv              # 400 test video filenames (filename,label)
│   │   ├── README.md                          # Inference run instructions
│   │   ├── face_detect_ckpt/                  # MobileNet0.25 RetinaFace weights (.pth, .tar)
│   │   ├── face_detect_lib/                   # RetinaFace (models/net.py, retinaface.py, config.py, prior_box.py, box_utils.py, py_cpu_nms.py)
│   │   └── submit_models/README.md            # External Google Drive link for ensemble .pth.tar weights
│   └── notebook/
│       ├── stage1.ipynb                       # Stage 1 Xception training (7 epochs) + full val evaluation
│       ├── stage 2.ipynb                      # Cell 0: partial unfreeze + OneCycleLR; Cell 1: full fine-tune + AdamW
│       └── testshow.ipynb                     # Validation evaluation & plots for best_model_ft_continued.pth
└── trained_model/                             # Saved Xception .pth checkpoints (6 files, ~83.55 MB each)
```

---

## 4. End-to-End Pipeline

### 4.1 Frame Extraction
- **`extract_frames.py`**: Scans `D:\Deepfake\FaceForensics++_C23\<cls>\*.mp4`, creates `outdir/<cls>/<video_id>`, and runs `ffmpeg -i <videopath> frame%d.png -loglevel panic` using `ProcessPoolExecutor` (`os.cpu_count() // 2` if `> 4` else `2` workers).
- **`data preprocessing/notebook/data_preprocesing.ipynb`**: Reads `FF++_Metadata.csv`, selects all `1000` `REAL` and `1000` randomly sampled `FAKE` videos (`SEED=42`, saved to `FF++_Selected_1kFake_AllReal.csv`), and uses `imageio_ffmpeg` with `ThreadPoolExecutor(max_workers=2)` to extract every 4th frame (`select='not(mod(n\,4))'`, `-vsync vfr`, `-q:v 2`) as `frame_%05d.jpg`.

### 4.2 Face Detection & Cropping
- **`save_aligned_faces.py` & `Alignment.ipynb`**: Uses `RetinaFace(cfg=cfg_mnet, phase='test')` (`MobileNetV1` 0.25 backbone + `FPN` + 3 `SSH` modules + `ClassHead`/`BboxHead`/`LandmarkHead` in `face_detect_lib/`).
- Preprocessing subtracts BGR mean `(104, 117, 123)` without resizing. `PriorBox` (`min_sizes=[[16,32],[64,128],[256,512]]`, `steps=[8,16,32]`, `variance=[0.1,0.2]`) and `decode` produce boxes; detections are filtered at `scores > 0.7`, deduplicated with `py_cpu_nms(dets, 0.4)`, and the largest-area bounding box is cropped and saved at `IMWRITE_JPEG_QUALITY=95` (`frame` -> `face`).

### 4.3 Dataset Splitting
- **`Split.ipynb`**: Splits video folders per manipulation method (`RATIOS=(0.7, 0.15, 0.15)`, `SEED=42`, `COPY_MODE="copy"`) across 6 fake methods and `real/original`, writing `train.txt`, `val.txt`, and `test.txt` (`<img_path> <label>`).
- Observed split counts in notebook outputs: `179,035` train images (`90,676` class `0`, `88,359` class `1`) and `38,679` validation images (`18,983` `fake`, `19,696` `real`).

### 4.4 Model Architecture
- **`models_collection/xception/xception.py`**: `xception(num_classes=1000, bypass_last_bn=False)` with `conv1`/`conv2`, 12 residual `Block`s using `SeparableConv2d`, `conv3`/`conv4`, `adaptive_avg_pool2d((1, 1))`, and `fc(2048, num_classes)`.
- **`models_collection/common/models.py`**: `model_entry(config)` calls `model_selection` -> `TransferModel`, which wraps `return_pytorch04_xception` (unsqueezes 2D `pointwise` weights to 4D and optionally prepends `nn.Dropout(p=dropout)` before `fc`). `resnet34` and `efficientnet-b0`/`b1`/`b3` branches exist in `TransferModel` but import missing modules.
- **Notebooks (`stage1.ipynb`, `stage 2.ipynb`, `testshow.ipynb`)**: Instantiate `timm.create_model('xception', pretrained=False, num_classes=2)`. `stage 2.ipynb` and `testshow.ipynb` replace `model.fc` with `nn.Sequential(nn.Dropout(0.5), nn.Linear(in_f, 2))`.

### 4.5 Dataset Loading, Labels & Augmentations
- **`models_collection/common/dataset.py`**: `FaceDataset(root, source_txt, transform=None, resize=299, bgr=False, output_index=False)` reads relative paths from `source_txt`, assigns `label=0` if `"real"` in lowercase path or `1` if `"fake"`, and loads RGB images via OpenCV.
- **`main.py` (Albumentations)**:
  - Train: `RandomResizedCrop((input_size, input_size), scale=(min_scale**2, 1.0))` (defaults: `input_size=299`, `min_scale=0.5`), `HorizontalFlip(p=0.5)`, `RandomBrightnessContrast(0.25, 0.1, p=0.5)`, `ImageCompression(quality_lower=50, p=0.2)`, `MotionBlur(p=0.2)`, `Normalize` (`(0.485,0.456,0.406)/(0.229,0.224,0.225)` if `imgnet_mean` else `(0.5,0.5,0.5)`), `ToTensorV2`.
  - Val: `Resize(input_size, input_size)`, `Normalize`, `ToTensorV2`.
- **Notebooks (`torchvision.datasets.ImageFolder` at `299x299`)**:
  - `stage1.ipynb`: `Resize((299, 299))`, `RandomHorizontalFlip`, `RandomRotation(10)`, `Normalize([0.5]*3, [0.5]*3)`.
  - `stage 2.ipynb`: `RandomResizedCrop(299, scale=(0.7, 1.0), ratio=(0.9, 1.1))`, `RandomHorizontalFlip`, `ColorJitter`, ImageNet `Normalize`, `RandomErasing(p=0.25, scale=(0.02, 0.2))`.

### 4.6 Training Loop, Optimizer, Scheduler, AMP & Checkpointing
- **`main.py`**: Single-GPU AMP (`GradScaler`, `autocast`), `nn.CrossEntropyLoss(weight=[1 - positive_weight, positive_weight])` (default `0.5`), `optim_entry` (`Adam`/`SGD`), `StepLRScheduler` (`STEP` with linear warmup), `save_epoch_model` (`epoch_{ep}.pth`, `epoch_final.pth`), and TensorBoardX logging.
- **`stage1.ipynb`**: 7 epochs, batch `16`, `CrossEntropyLoss(weight=[1.0, 1.3])`, `Adam(lr=1e-4, weight_decay=1e-5)`, AMP, patience `5`. Observed best val accuracy: `0.6552` (Eval2 cell: `0.6551`).
- **`stage 2.ipynb` Cell 0**: 3 epochs, batch `16`, warm-started from `best_model.pth`, unfreezes `block9`–`block12` + `fc`, `Adam` (`BACKBONE_MAX_LR=1e-4`, `HEAD_MAX_LR=1e-3`, `weight_decay=1e-5`), `OneCycleLR(pct_start=0.1, anneal_strategy='cos')`, Mixup (`alpha=0.2`), label smoothing (`0.06`), saves `best_model_ft_final.pth`. Observed best val accuracy: `0.6763`.
- **`stage 2.ipynb` Cell 1**: 7 epochs, batch `16`, warm-started from `best_model_ft_final.pth`, full-model `AdamW(lr=3e-5, weight_decay=1e-4)`, `CosineAnnealingWarmRestarts(T_0=2, T_mult=2, eta_min=1e-6)`, Mixup (`0.2`), label smoothing (`0.06`), saves `best_model_ft_continued.pth`.

### 4.7 Evaluation & Inference
- **`testshow.ipynb`**: Evaluates `best_model_ft_continued.pth` on `38,679` validation images (`BATCH=64`), generating confusion matrix, classification report, metric bar chart, and 8 sample predictions. Observed validation accuracy: `0.6951` (macro F1 `0.6943`).
- **`models_collection/inference/ensemble-align-face2-frame-all-rob-policy-flip.py`**: `Test` class samples up to `frame_nums=160` frames per `.mp4` in `./sample_submission.csv`, tracks up to 2 face tubes via RetinaFace (`vis_thres=0.8`, IoU `0.5`), crops `256x256` and `299x299` faces, and runs 11 models (4 `SlowFast` 50 + `ResNet34` at `256x256`; `Xception` + `EfficientNet-B0`, `2x B1`, `B1-long`, `B3` at `299x299`) with horizontal flip TTA (`isFlip`) and `get_final_score_policy` (`sf_weight=0.4`, `img_weight=0.6`), writing `submission.csv`.

---

## 5. Weights & Artifacts

| Path | Size (bytes) | Notes |
| --- | ---: | --- |
| `models_collection/ckpt/xception-b5690688.pth` | 91,674,713 | Pretrained Xception backbone |
| `trained_model/best_model.pth` | 83,553,362 | Stage 1 Xception checkpoint |
| `trained_model/best_model_finetuned.pth` | 83,556,162 | Fine-tuned Xception checkpoint |
| `trained_model/best_model_finetune_head.pth` | 83,557,410 | Head fine-tuned checkpoint |
| `trained_model/best_model_ft_final.pth` | 83,555,946 | Stage 2 Cell 0 output |
| `trained_model/best_model_ft_short.pth` | 83,555,946 | Identical byte size to `best_model_ft_final.pth` |
| `trained_model/best_model_ft_continued.pth` | 83,557,130 | Stage 2 Cell 1 output (evaluated in `testshow.ipynb`) |
| `models_collection/inference/face_detect_ckpt/mobilenet0.25_Final.pth` | 1,789,735 | RetinaFace detector weights (duplicated in `data preprocessing/inference/`) |
| `models_collection/inference/face_detect_ckpt/mobilenetV1X0.25_pretrain.tar` | 3,827,150 | MobileNetV1-0.25 backbone weights (duplicated in `data preprocessing/inference/`) |
| `models_collection/inference/sample_submission.csv` | 7,216 | 400 `.mp4` test entries (`filename,label`, duplicated) |
| `models_collection/inference/submit_models/*.pth.tar` | — | 11 ensemble checkpoints not included in repo (Google Drive link in `submit_models/README.md`) |

---

## 6. Setup & Run Commands

```bash
pip install -r requirements.txt
```

```bash
# 1. Extract frames (edit filedir/outdir first)
python extract_frames.py

# 2. Crop faces (see Known Bugs before running; notebooks Alignment.ipynb + Split.ipynb were used instead)
python save_aligned_faces.py

# 3. Train via CLI (requires creating a YAML config first)
python models_collection/common/main.py --config <path-to-config.yaml> [--load_path <ckpt.pth>] [--datetime <tag>]

# 4. Run video ensemble inference (from models_collection/inference/ with ./test_videos and ./submit_models populated)
python ensemble-align-face2-frame-all-rob-policy-flip.py
```

---

## 7. Known Bugs, Gaps & Hardcoded Paths

- **Hardcoded `D:\Deepfake\...` paths:** `extract_frames.py`, `save_aligned_faces.py`, `models_collection/common/main.py`, `models_collection/common/models.py`, `face_detect_lib/models/retinaface.py` (`mobilenetV1X0.25_pretrain.tar`), and all 6 notebooks hardcode `D:\Deepfake\...` instead of `D:\deepfake_image_detection\...` or relative paths.
- **Missing config & backbone modules:** `main.py` defaults `--config` to `D:\Deepfake\models_collection\cfgs\config_xception.yaml` (missing from repo). `models.py` references `models_collection.resnet.resnet` and `models_collection.efficientnet.efficientnet`, neither of which exists in `models_collection/`, and `ckpt/` lacks `resnet34` and `efficientnet` weights.
- **Broken `save_aligned_faces.py`:** Filters for `.jpg` while `extract_frames.py` outputs `.png`; iterates 2 directory levels (`cls/vid`) instead of 3 (`cls/method/vid`); does not add `face_detect_lib` to `sys.path`; and never loads `mobilenet0.25_Final.pth` into `net`.
- **`main.py` / `FaceDataset` / `optim.py` mismatches:** `main.py` passes `image_format=...` to `FaceDataset`, which has no `image_format` parameter; `--evaluate` is parsed in `main.py` but unused; `optim_entry` in `optim.py` does not pass `model.parameters()` to `Adam`/`SGD`.
- **`stage1.ipynb` key prefix bug & save-path mismatch:** Cell 2 prepends `"model."` to `xception-b5690688.pth` keys before loading into `timm` `xception`, resulting in `236 missing and 236 unexpected keys` (random init). Cell 5 saves `best_model.pth` to `models_collection/ckpt/`, whereas Cell Eval2 and `stage 2.ipynb` load from `trained_model/best_model.pth`.
- **Duplicate folder:** `data preprocessing/inference/` is an exact duplicate of `models_collection/inference/`.
