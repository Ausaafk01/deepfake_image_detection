# main.py (single-GPU, epoch-based, AMP-enabled)
import os
import sys
import time
import yaml
import logging
from datetime import datetime
from easydict import EasyDict

import torch
import torch.nn as nn
import torch.optim as optim
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast

import albumentations as A
from albumentations.pytorch.transforms import ToTensorV2

# TensorboardX (optional)
try:
    from tensorboardX import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except Exception:
    TENSORBOARD_AVAILABLE = False

# -------------------------
# Add project paths
# -------------------------
PROJECT_ROOTS = [
    r"D:\Deepfake\models_collection\common",
    r"D:\Deepfake\models_collection",
    r"D:\Deepfake",
]
for p in PROJECT_ROOTS:
    if p not in sys.path:
        sys.path.append(p)

# -------------------------
# Imports from project
# -------------------------
from models_collection.common.dataset import FaceDataset
from models_collection.common.models import model_entry
try:
    from models_collection.common.scheduler import get_scheduler
except Exception:
    get_scheduler = None
try:
    from models_collection.common.optim import optim_entry
except Exception:
    optim_entry = None
from models_collection.common.utils import create_logger, AverageMeter, accuracy, save_checkpoint, load_state, parameters_string

# -------------------------
# Helper mkdir
# -------------------------
def mkdir(path):
    os.makedirs(path, exist_ok=True)

# -------------------------
# Argument parsing
# -------------------------
import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--config', default=r"D:\Deepfake\models_collection\cfgs\config_xception.yaml", type=str)
parser.add_argument('--datetime', default=datetime.now().strftime("%Y%m%d-%H%M%S"), type=str)
parser.add_argument('--evaluate', action='store_true')
parser.add_argument('--load_path', default='', type=str)
args = parser.parse_args()

# -------------------------
# Load config
# -------------------------
with open(args.config, 'r') as f:
    cfg_all = yaml.safe_load(f)

cfg = EasyDict(cfg_all.get('common', cfg_all))
batch_size = int(cfg.get('batch_size', 4))
workers = int(cfg.get('workers', 2))
save_path = cfg.get('save_path', r"D:\Deepfake\trained_model")
train_root = cfg.get('train_root')
train_source = cfg.get('train_source')
val_roots = cfg.get('val_root', [])
val_sources = cfg.get('val_source', [])
epochs = int(cfg.get('epochs', cfg.get('max_iter', 3)))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Logging & Tensorboard
mkdir(save_path)
log_file = os.path.join(save_path, f"train_{args.datetime}.log")
logger = create_logger('train_logger', log_file)
tb_writer = SummaryWriter(save_path) if TENSORBOARD_AVAILABLE else None

logger.info(f"Config loaded from: {args.config}")
logger.info(f"Device: {device}; batch_size: {batch_size}; workers: {workers}; epochs: {epochs}")
logger.info(f"Train root: {train_root}; Train list: {train_source}")
if val_sources:
    logger.info(f"Validation sources: {val_sources}")

cudnn.benchmark = True

# -------------------------
# Augmentations
# -------------------------
aug_cfg = cfg.get('augmentation', {})
input_size = int(aug_cfg.get('input_size', 299))
imgnet_mean = aug_cfg.get('imgnet_mean', False)
model_mean = (0.485, 0.456, 0.406) if imgnet_mean else (0.5, 0.5, 0.5)
model_std  = (0.229, 0.224, 0.225) if imgnet_mean else (0.5, 0.5, 0.5)

train_transforms = A.Compose([
    A.RandomResizedCrop((input_size, input_size), scale=(aug_cfg.get('min_scale', 0.5) ** 2., 1.)),
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.1, p=0.5),
    A.ImageCompression(quality_lower=50, p=0.2),
    A.MotionBlur(p=0.2),
    A.Normalize(mean=model_mean, std=model_std),
    ToTensorV2()
])



val_transforms = A.Compose([
    A.Resize(input_size, input_size),  # Resize still accepts two ints
    A.Normalize(mean=model_mean, std=model_std),
    ToTensorV2()
])


# -------------------------
# Datasets and loaders
# -------------------------
logger.info("Creating datasets and loaders...")

train_dataset = FaceDataset(
    train_root, train_source,
    transform=train_transforms,
    resize=input_size,
    image_format=cfg.get('image_format', None),
    random_frame=cfg.get('train_random_frame', False),
    bgr=aug_cfg.get('bgr', False)
)

train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=workers,
    pin_memory=True
)

val_loaders = []
if val_sources and val_roots:
    for vr, vs in zip(val_roots, val_sources):
        vd = FaceDataset(
            vr, vs,
            transform=val_transforms,
            output_index=True,
            resize=input_size,
            image_format=cfg.get('image_format', None),
            bgr=aug_cfg.get('bgr', False)
        )
        val_loaders.append(DataLoader(vd, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=True))

logger.info(f"Train samples: {len(train_loader.dataset)}; Train batches: {len(train_loader)}")
for i, vl in enumerate(val_loaders):
    logger.info(f"Val[{i}] samples: {len(vl.dataset)}; Val batches: {len(vl)}")

# -------------------------
# Model, criterion, optimizer
# -------------------------
logger.info("Creating model...")
model = model_entry(cfg.get('model', {})).to(device)

positive_weight = cfg.get('positive_weight', 0.5)
weight = torch.tensor([1. - positive_weight, positive_weight], dtype=torch.float).to(device)
criterion = nn.CrossEntropyLoss(weight=weight)

if optim_entry is not None:
    opt_config = cfg.get('optimizer', {})
    opt_type = opt_config.get('type', 'Adam')
    opt_kwargs = opt_config.get('kwargs', {})
    if 'lr' not in opt_kwargs:
        opt_kwargs['lr'] = cfg.get('lr_scheduler', {}).get('base_lr', 1e-4)
    optimizer = optim_entry({'type': opt_type, 'kwargs': opt_kwargs})
else:
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

lr_scheduler = None
if get_scheduler is not None and 'lr_scheduler' in cfg:
    try:
        sched_cfg = cfg.lr_scheduler
        sched_cfg['optimizer'] = optimizer
        sched_cfg['last_iter'] = 0
        lr_scheduler = get_scheduler(sched_cfg)
    except Exception:
        lr_scheduler = None

scaler = GradScaler(enabled=True)

# -------------------------
# Helper functions
# -------------------------
def batch_accuracy(outputs, targets):
    _, preds = torch.max(outputs, 1)
    return (preds == targets).float().mean().item()

def save_epoch_model(epoch, model, optimizer, save_dir):
    mkdir(save_dir)
    fname = os.path.join(save_dir, f"epoch_{epoch}.pth")
    state = {'epoch': epoch, 'state_dict': model.state_dict(), 'optimizer': optimizer.state_dict()}
    torch.save(state, fname)
    logger.info(f"Saved checkpoint: {fname}")

# -------------------------
# Training & Validation loops
# -------------------------
def validate_all(val_loaders, model, criterion, device, epoch, tb_writer=None):
    model.eval()
    val_loss_m = AverageMeter()
    val_acc_m = AverageMeter()
    with torch.no_grad():
        for vidx, vl in enumerate(val_loaders):
            total_loss, total_acc, total_n = 0.0, 0.0, 0
            for bidx, (images, labels, *rest) in enumerate(vl):
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                acc = batch_accuracy(outputs, labels)
                n = images.size(0)
                total_loss += loss.item() * n
                total_acc += acc * n
                total_n += n
                # print every batch
                logger.info(f"Validation[{vidx}] Batch {bidx}/{len(vl)} - Loss: {loss.item():.4f}, Acc: {acc:.4f}")
            avg_loss = total_loss / max(total_n, 1)
            avg_acc = total_acc / max(total_n, 1)
            val_loss_m.update(avg_loss, 1)
            val_acc_m.update(avg_acc, 1)
            logger.info(f"Validation[{vidx}] Epoch {epoch} summary: Loss {avg_loss:.4f}, Acc {avg_acc:.4f}")
            if tb_writer is not None:
                tb_writer.add_scalar(f"val/loss_{vidx}", avg_loss, epoch)
                tb_writer.add_scalar(f"val/acc_{vidx}", avg_acc, epoch)
    model.train()
    return val_loss_m.avg, val_acc_m.avg

def train_one_epoch(epoch, model, train_loader, criterion, optimizer, device, scaler, tb_writer=None):
    model.train()
    running_loss, running_acc, total_samples = 0.0, 0.0, 0
    start = time.time()
    for batch_idx, (images, labels, *rest) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)
        batch_n = images.size(0)

        optimizer.zero_grad()
        with autocast(enabled=True):
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        acc = batch_accuracy(outputs, labels)
        running_loss += loss.item() * batch_n
        running_acc += acc * batch_n
        total_samples += batch_n

        if lr_scheduler is not None:
            try:
                lr_scheduler.step()
            except Exception:
                pass

        # print every batch
        logger.info(f"Epoch {epoch} Batch {batch_idx}/{len(train_loader)} - Loss: {loss.item():.4f}, Acc: {acc:.4f}")

        if tb_writer is not None:
            tb_writer.add_scalar("train/loss_batch", loss.item(), epoch * len(train_loader) + batch_idx)
            tb_writer.add_scalar("train/acc_batch", acc, epoch * len(train_loader) + batch_idx)

    epoch_loss = running_loss / max(total_samples, 1)
    epoch_acc = running_acc / max(total_samples, 1)
    logger.info(f"Epoch {epoch} TRAIN summary: Loss {epoch_loss:.4f}, Acc {epoch_acc:.4f}")
    if tb_writer is not None:
        tb_writer.add_scalar("train/loss_epoch", epoch_loss, epoch)
        tb_writer.add_scalar("train/acc_epoch", epoch_acc, epoch)
    return epoch_loss, epoch_acc

# -------------------------
# Load checkpoint if exists
# -------------------------
start_epoch = 1
if args.load_path:
    try:
        logger.info(f"Loading checkpoint from {args.load_path}")
        ck = torch.load(args.load_path, map_location='cpu')
        if 'state_dict' in ck:
            model.load_state_dict(ck['state_dict'], strict=False)
            if 'optimizer' in ck:
                optimizer.load_state_dict(ck['optimizer'])
            start_epoch = ck.get('epoch', 1) + 1
        else:
            model.load_state_dict(ck, strict=False)
    except Exception as e:
        logger.warning(f"Failed loading checkpoint: {e}")

# -------------------------
# Main training loop
# -------------------------
try:
    for ep in range(start_epoch, epochs + 1):
        logger.info(f"\nStarting epoch {ep}/{epochs}")
        train_loss, train_acc = train_one_epoch(ep, model, train_loader, criterion, optimizer, device, scaler, tb_writer=tb_writer)

        val_loss, val_acc = (None, None)
        if val_loaders:
            val_loss, val_acc = validate_all(val_loaders, model, criterion, device, ep, tb_writer=tb_writer)

        save_epoch_model(ep, model, optimizer, save_path)

        if tb_writer is not None:
            tb_writer.flush()
        torch.cuda.empty_cache()

    logger.info("Training completed.")
except KeyboardInterrupt:
    logger.warning("Training interrupted by user.")
finally:
    try:
        save_epoch_model('final', model, optimizer, save_path)
    except Exception:
        pass
    if tb_writer is not None:
        tb_writer.close()
