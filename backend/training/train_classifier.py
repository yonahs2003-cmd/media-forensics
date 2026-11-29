"""
Train an EfficientNet-B0 binary classifier: REAL vs AI-GENERATED.

Supports multiple dataset sources:
    - CIFAKE (32x32, old-gen AI): data/cifake/
    - High-res (256x256, modern generators): data/highres/
    - Combined mode: merges both for maximum diversity

Dataset structure expected:
    <data_dir>/
        train/
            REAL/   (*.png, *.jpg)
            FAKE/   (*.png, *.jpg)
        test/
            REAL/   (*.png, *.jpg)
            FAKE/   (*.png, *.jpg)

Usage:
    python -m training.train_classifier                                    # defaults (CIFAKE, 160px)
    python -m training.train_classifier --data-dir ../data/highres         # high-res dataset
    python -m training.train_classifier --combine                          # merge CIFAKE + high-res
    python -m training.train_classifier --img-size 224 --epochs 15         # custom settings

Output:
    backend/models/efficientnet_ai_detector.pt      # best checkpoint
    backend/training/training_log.json              # per-epoch metrics
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, ConcatDataset
from torchvision import transforms
from PIL import Image

# Ensure timm is importable even if called from project root
try:
    import timm
except ImportError:
    sys.exit(
        "timm is required: pip install timm\n"
        "Then retry this script."
    )

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BACKEND_DIR = Path(__file__).resolve().parent.parent      # backend/
PROJECT_DIR = BACKEND_DIR.parent                          # media-forensics/
DATA_DIR = PROJECT_DIR / "data" / "cifake"
HIGHRES_DIR = PROJECT_DIR / "data" / "highres"
MULTIGEN_DIR = PROJECT_DIR / "data" / "multigen"
MODEL_DIR = BACKEND_DIR / "models"
LOG_PATH = Path(__file__).resolve().parent / "training_log.json"

# ---------------------------------------------------------------------------
# Config — defaults, overridable via CLI
# ---------------------------------------------------------------------------
IMG_SIZE = 224          # EfficientNet-B0 native resolution for best accuracy
NUM_CLASSES = 1         # binary – sigmoid output
LABEL_MAP = {"REAL": 0, "FAKE": 1}   # 0 = real, 1 = AI


# ---------------------------------------------------------------------------
# Custom JPEG compression augmentation
# ---------------------------------------------------------------------------
class RandomJPEGCompression:
    """Simulate JPEG compression artifacts during training.

    Real-world images are almost always JPEG-compressed at varying quality
    levels. Training with this augmentation makes the model robust to
    compression artifacts that could otherwise confuse it.
    """

    def __init__(self, quality_range=(30, 95), p=0.3):
        self.quality_range = quality_range
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        quality = random.randint(*self.quality_range)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        return Image.open(buf).convert("RGB")


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class ForensicDataset(Dataset):
    """Dataset reading from REAL/FAKE folder structure.

    Supports both CIFAKE and high-res datasets with the same interface.
    """

    def __init__(self, root: str | Path, transform=None, name: str = ""):
        self.transform = transform
        self.samples: list[tuple[str, int]] = []
        self.name = name or str(root)

        root = Path(root)

        for label_name, label_id in LABEL_MAP.items():
            class_dir = root / label_name
            if not class_dir.is_dir():
                print(f"  ⚠ Directory not found: {class_dir}")
                continue
            for img_path in sorted(class_dir.iterdir()):
                if img_path.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
                    self.samples.append((str(img_path), label_id))

        # Count per class
        real_count = sum(1 for _, l in self.samples if l == 0)
        fake_count = sum(1 for _, l in self.samples if l == 1)
        print(f"  Loaded {len(self.samples)} images from {root} "
              f"(REAL={real_count}, FAKE={fake_count})")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(label, dtype=torch.float32)


# Keep backward compatibility alias
CIFAKEDataset = ForensicDataset


# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------
def get_train_transform(img_size: int = 160):
    """Strong augmentations for robust training:
    - Random horizontal flip
    - Color jitter (brightness, contrast, saturation, hue)
    - Random resized crop (simulates different framings + social media crops)
    - Random affine (slight rotation/translation)
    - Double JPEG compression (simulates social media re-encoding)
    - Random erasing (simulates occlusion/cropping)
    - Normalize to ImageNet stats
    """
    return transforms.Compose([
        transforms.Resize((img_size + 32, img_size + 32)),
        transforms.RandomResizedCrop(img_size, scale=(0.5, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(degrees=15, translate=(0.08, 0.08), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.1),
        # First compression pass — simulate camera/editor output
        RandomJPEGCompression(quality_range=(50, 95), p=0.4),
        # Second compression pass — simulate social media re-compression (WhatsApp, Telegram)
        RandomJPEGCompression(quality_range=(25, 75), p=0.3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.15, scale=(0.02, 0.15)),
    ])


def get_val_transform(img_size: int = 160):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def build_model(pretrained: bool = True) -> nn.Module:
    """EfficientNet-B0 with ImageNet pretrained backbone, 1-unit sigmoid head."""
    model = timm.create_model("efficientnet_b0", pretrained=pretrained)
    # Replace the classifier head
    in_features = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, 1),
    )
    return model


# ---------------------------------------------------------------------------
# Learning rate warmup scheduler
# ---------------------------------------------------------------------------
class WarmupCosineScheduler:
    """Linear warmup for `warmup_epochs`, then cosine annealing to `eta_min`."""

    def __init__(self, optimizer, warmup_epochs: int, total_epochs: int, eta_min: float = 1e-6):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.eta_min = eta_min
        self.base_lrs = [pg["lr"] for pg in optimizer.param_groups]
        self.current_epoch = 0

    def step(self):
        self.current_epoch += 1
        if self.current_epoch <= self.warmup_epochs:
            # Linear warmup
            scale = self.current_epoch / self.warmup_epochs
        else:
            # Cosine annealing
            progress = (self.current_epoch - self.warmup_epochs) / max(
                1, self.total_epochs - self.warmup_epochs
            )
            scale = self.eta_min / self.base_lrs[0] + (1 - self.eta_min / self.base_lrs[0]) * (
                0.5 * (1 + np.cos(np.pi * progress))
            )

        for pg, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            pg["lr"] = base_lr * scale

    def get_lr(self) -> float:
        return self.optimizer.param_groups[0]["lr"]


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------
def train_one_epoch(model, loader, criterion, optimizer, device, scaler,
                    grad_accum_steps: int = 1):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    optimizer.zero_grad()
    for batch_idx, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)

        with torch.amp.autocast("cuda", enabled=scaler is not None):
            outputs = model(images).squeeze(1)
            loss = criterion(outputs, labels)
            # Scale loss for gradient accumulation
            if grad_accum_steps > 1:
                loss = loss / grad_accum_steps

        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        # Step optimizer every grad_accum_steps batches (or on last batch)
        if (batch_idx + 1) % grad_accum_steps == 0 or (batch_idx + 1) == len(loader):
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad()

        # Track metrics using unscaled loss
        actual_loss = loss.item() * (grad_accum_steps if grad_accum_steps > 1 else 1)
        running_loss += actual_loss * images.size(0)
        preds = (torch.sigmoid(outputs) > 0.5).float()
        correct += (preds == labels).sum().item()
        total += images.size(0)

        if (batch_idx + 1) % 20 == 0:
            print(f"    Batch {batch_idx + 1}/{len(loader)} — "
                  f"loss: {actual_loss:.4f} — "
                  f"acc: {correct / total:.4f}")

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_labels = []
    all_probs = []

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images).squeeze(1)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        probs = torch.sigmoid(outputs)
        preds = (probs > 0.5).float()
        correct += (preds == labels).sum().item()
        total += images.size(0)

        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    epoch_loss = running_loss / total
    epoch_acc = correct / total

    # Compute precision, recall, F1
    all_labels = np.array(all_labels)
    all_preds = (np.array(all_probs) > 0.5).astype(float)

    tp = ((all_preds == 1) & (all_labels == 1)).sum()
    fp = ((all_preds == 1) & (all_labels == 0)).sum()
    fn = ((all_preds == 0) & (all_labels == 1)).sum()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "loss": epoch_loss,
        "accuracy": epoch_acc,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Train EfficientNet-B0 AI detector")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--img-size", type=int, default=224,
                        help="Input image resolution (default: 224, EfficientNet native)")
    parser.add_argument("--data-dir", type=str, default=str(DATA_DIR),
                        help="Path to dataset directory with train/test subdirs")
    parser.add_argument("--combine", action="store_true",
                        help="Combine CIFAKE + high-res datasets for maximum diversity")
    parser.add_argument("--multigen", action="store_true",
                        help="Use all available datasets: multigen + highres + CIFAKE")
    parser.add_argument("--label-smoothing", type=float, default=0.05,
                        help="Label smoothing factor for better generalization")
    parser.add_argument("--warmup-epochs", type=int, default=3,
                        help="Number of linear warmup epochs before cosine decay")
    parser.add_argument("--patience", type=int, default=5,
                        help="Early stopping patience (0 to disable)")
    parser.add_argument("--model-version", type=str, default=None,
                        help="Model version string (auto-generated if not set)")
    parser.add_argument("--no-amp", action="store_true", help="Disable mixed precision")
    parser.add_argument("--grad-accum-steps", type=int, default=1,
                        help="Gradient accumulation steps (effective batch = batch_size * grad_accum)")
    parser.add_argument("--freeze-backbone", type=int, default=0,
                        help="Freeze backbone for first N epochs (only train classifier head)")
    args = parser.parse_args()

    img_size = args.img_size

    # Auto-generate model version
    if args.model_version:
        model_version = args.model_version
    else:
        data_name = Path(args.data_dir).name
        if args.multigen:
            data_name = "multigen"
        elif args.combine:
            data_name = "combined"
        model_version = f"v3.0-{data_name}-{img_size}px"

    data_dir = Path(args.data_dir)
    train_dir = data_dir / "train"
    test_dir = data_dir / "test"

    if not args.combine and not args.multigen and (not train_dir.is_dir() or not test_dir.is_dir()):
        sys.exit(
            f"\n❌ Dataset not found at {data_dir}\n"
            f"Expected structure:\n"
            f"  {data_dir}/train/REAL/\n"
            f"  {data_dir}/train/FAKE/\n"
            f"  {data_dir}/test/REAL/\n"
            f"  {data_dir}/test/FAKE/\n\n"
            f"Download dataset first or use --combine / --multigen.\n"
        )

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"  EfficientNet-B0 AI Detector Training")
    print(f"{'='*60}")
    print(f"  Device:          {device}")
    if device.type == "cuda":
        print(f"  GPU:             {torch.cuda.get_device_name(0)}")
        print(f"  VRAM:            {torch.cuda.get_device_properties(0).total_mem / 1024**3:.1f} GB")
    print(f"  Epochs:          {args.epochs}")
    print(f"  Batch size:      {args.batch_size}")
    print(f"  LR:              {args.lr}")
    print(f"  Image size:      {img_size}x{img_size}")
    print(f"  Label smoothing: {args.label_smoothing}")
    print(f"  Warmup epochs:   {args.warmup_epochs}")
    print(f"  Early stopping:  {'off' if args.patience == 0 else f'patience={args.patience}'}")
    print(f"  Mixed precision: {'disabled' if args.no_amp else 'enabled'}")
    print(f"  Grad accum:      {args.grad_accum_steps}x (effective batch={args.batch_size * args.grad_accum_steps})")
    print(f"  Freeze backbone: {'first ' + str(args.freeze_backbone) + ' epochs' if args.freeze_backbone > 0 else 'off'}")
    print(f"  Model version:   {model_version}")
    print(f"  Data:            {data_dir}{' + multigen' if args.multigen else ' + combined' if args.combine else ''}")
    print(f"{'='*60}\n")

    # Data loaders
    print("Loading datasets...")
    train_transform = get_train_transform(img_size)
    val_transform = get_val_transform(img_size)

    if args.multigen or args.combine:
        # Combine available datasets for maximum diversity
        train_datasets = []
        test_datasets = []

        if (DATA_DIR / "train").is_dir():
            train_datasets.append(ForensicDataset(DATA_DIR / "train", transform=train_transform, name="cifake-train"))
            test_datasets.append(ForensicDataset(DATA_DIR / "test", transform=val_transform, name="cifake-test"))

        if (HIGHRES_DIR / "train").is_dir():
            train_datasets.append(ForensicDataset(HIGHRES_DIR / "train", transform=train_transform, name="highres-train"))
            test_datasets.append(ForensicDataset(HIGHRES_DIR / "test", transform=val_transform, name="highres-test"))

        if args.multigen and (MULTIGEN_DIR / "train").is_dir():
            train_datasets.append(ForensicDataset(MULTIGEN_DIR / "train", transform=train_transform, name="multigen-train"))
            test_datasets.append(ForensicDataset(MULTIGEN_DIR / "test", transform=val_transform, name="multigen-test"))

        if not train_datasets:
            sys.exit("❌ No datasets found. Need data/cifake/, data/highres/, or data/multigen/")

        train_ds = ConcatDataset(train_datasets)
        test_ds = ConcatDataset(test_datasets)
        mode_label = "multigen" if args.multigen else "combined"
        print(f"\n  {mode_label.title()} train: {len(train_ds)} images")
        print(f"  {mode_label.title()} test:  {len(test_ds)} images")
    else:
        train_ds = ForensicDataset(train_dir, transform=train_transform)
        test_ds = ForensicDataset(test_dir, transform=val_transform)

    if len(train_ds) == 0 or len(test_ds) == 0:
        sys.exit("❌ No images found. Check directory structure.")

    # CPU: use fewer workers to avoid overhead
    num_workers = 4 if device.type == "cuda" else 2
    pin_memory = (device.type == "cuda")
    persistent_workers = (device.type == "cuda")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin_memory,
                              persistent_workers=persistent_workers)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=pin_memory,
                             persistent_workers=persistent_workers)

    # Model
    print("\nBuilding EfficientNet-B0...")
    model = build_model(pretrained=True).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total params:     {total_params:,}")
    print(f"  Trainable params: {trainable_params:,}")

    # Optional backbone freezing for faster initial epochs
    freeze_backbone = args.freeze_backbone
    if freeze_backbone > 0:
        print(f"\n  Freezing backbone for first {freeze_backbone} epochs...")
        for name, param in model.named_parameters():
            if "classifier" not in name:
                param.requires_grad = False
        frozen_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  Trainable params (frozen): {frozen_trainable:,}")

    # Loss with label smoothing
    # BCEWithLogitsLoss doesn't have built-in label smoothing, so we apply it manually
    criterion = nn.BCEWithLogitsLoss()
    label_smoothing = args.label_smoothing

    def smoothed_criterion(outputs, labels):
        if label_smoothing > 0:
            labels = labels * (1 - label_smoothing) + 0.5 * label_smoothing
        return criterion(outputs, labels)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    # Learning rate scheduler with warmup
    scheduler = WarmupCosineScheduler(
        optimizer,
        warmup_epochs=args.warmup_epochs,
        total_epochs=args.epochs,
    )

    # Mixed precision
    use_amp = (device.type == "cuda") and (not args.no_amp)
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    # Gradient accumulation
    grad_accum_steps = args.grad_accum_steps

    # Training
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    best_f1 = 0.0
    epochs_without_improvement = 0
    generators_trained = []
    if args.multigen and (MULTIGEN_DIR / "manifest.json").exists():
        try:
            with open(MULTIGEN_DIR / "manifest.json") as f:
                manifest = json.load(f)
            generators_trained = [s.get("source", "unknown") for s in manifest.get("sources", [])]
        except Exception:
            pass
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        print(f"\n--- Epoch {epoch}/{args.epochs} ---")

        # Unfreeze backbone after freeze_backbone epochs
        if freeze_backbone > 0 and epoch == freeze_backbone + 1:
            print("  🔓 Unfreezing backbone — all parameters now trainable")
            for param in model.parameters():
                param.requires_grad = True
            unfrozen_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"  Trainable params: {unfrozen_trainable:,}")

        train_loss, train_acc = train_one_epoch(
            model, train_loader, smoothed_criterion, optimizer, device, scaler,
            grad_accum_steps=grad_accum_steps,
        )
        scheduler.step()

        # Evaluate with unsmoothed criterion for fair metrics
        val_metrics = evaluate(model, test_loader, criterion, device)
        elapsed = time.time() - t0

        lr_now = scheduler.get_lr()
        print(f"  Train loss: {train_loss:.4f} | Train acc: {train_acc:.4f}")
        print(f"  Val loss:   {val_metrics['loss']:.4f} | Val acc:   {val_metrics['accuracy']:.4f}")
        print(f"  Precision:  {val_metrics['precision']:.4f} | Recall: {val_metrics['recall']:.4f} | F1: {val_metrics['f1']:.4f}")
        print(f"  LR: {lr_now:.6f} | Time: {elapsed:.1f}s")

        epoch_record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 4),
            **{k: round(v, 4) for k, v in val_metrics.items()},
            "lr": round(lr_now, 6),
            "time_seconds": round(elapsed, 1),
        }
        history.append(epoch_record)

        # Save best model
        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            epochs_without_improvement = 0
            save_path = MODEL_DIR / "efficientnet_ai_detector.pt"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_f1": best_f1,
                "val_metrics": val_metrics,
                "img_size": img_size,
                "label_map": LABEL_MAP,
                "model_version": model_version,
                "training_config": {
                    "data_dir": str(data_dir),
                    "combined": args.combine,
                    "multigen": args.multigen,
                    "label_smoothing": label_smoothing,
                    "lr": args.lr,
                    "batch_size": args.batch_size,
                    "grad_accum_steps": grad_accum_steps,
                    "effective_batch_size": args.batch_size * grad_accum_steps,
                    "freeze_backbone_epochs": freeze_backbone,
                    "epochs_trained": epoch,
                    "augmentations": "strong_v3",
                    "generators_trained": generators_trained,
                },
            }, save_path)
            print(f"  [SAVED] New best F1 ({best_f1:.4f}) — saved to {save_path}")
        else:
            epochs_without_improvement += 1
            print(f"  [NO IMPROVEMENT] {epochs_without_improvement}/{args.patience} epochs")

            # Early stopping
            if args.patience > 0 and epochs_without_improvement >= args.patience:
                print(f"\n  ⚠ Early stopping triggered after {args.patience} epochs without improvement.")
                break

    # Save training log
    with open(LOG_PATH, "w") as f:
        json.dump(history, f, indent=2)
    print(f"\nTraining log saved to {LOG_PATH}")
    print(f"Best model saved to {MODEL_DIR / 'efficientnet_ai_detector.pt'}")
    print(f"Best F1: {best_f1:.4f}")
    print(f"Model version: {model_version}")
    print("\nDone! [OK]")


if __name__ == "__main__":
    main()
