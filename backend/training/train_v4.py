"""
Train EfficientNet-B0 v4.0 Classifier with Heavy Compression & Multi-Scale Invariance.

Datasets included:
  - data/highres (6,666 modern generator + real camera images)
  - data/kaggle_ai_vs_real (970 high-res art & photo images)
  - data/cifake (12,240 diverse scene images)

Features:
  - Aggressive JPEG compression augmentation (Q=25..95, p=0.6) to prevent WhatsApp false positives
  - Multi-scale random cropping (0.5..1.0 scale)
  - Cosine Annealing Learning Rate
  - Native 224px EfficientNet-B0 architecture
"""

from __future__ import annotations
import io
import os
import random
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image

try:
    import timm
except ImportError:
    sys.exit("timm is required: pip install timm")

IMG_SIZE = 224
MODEL_SAVE_PATH = Path("backend/models/efficientnet_ai_detector.pt")


class RandomJPEGCompression:
    def __init__(self, quality_range=(25, 95), p=0.6):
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


class UnifiedDataset(Dataset):
    def __init__(self, samples: List[Tuple[Path, int]], transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            with Image.open(path) as img:
                img = img.convert("RGB")
        except Exception:
            # Fallback dummy on corrupted image
            img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (128, 128, 128))

        if self.transform:
            img = self.transform(img)

        return img, torch.tensor([label], dtype=torch.float32)


def collect_samples() -> Tuple[List[Tuple[Path, int]], List[Tuple[Path, int]]]:
    train_samples = []
    val_samples = []

    # 1. data/highres
    highres = Path("data/highres")
    if highres.exists():
        for p in (highres / "train" / "REAL").glob("*.*"):
            if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]:
                train_samples.append((p, 0))
        for p in (highres / "train" / "FAKE").glob("*.*"):
            if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]:
                train_samples.append((p, 1))
        for p in (highres / "test" / "REAL").glob("*.*"):
            if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]:
                val_samples.append((p, 0))
        for p in (highres / "test" / "FAKE").glob("*.*"):
            if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]:
                val_samples.append((p, 1))

    # 2. data/kaggle_ai_vs_real
    kaggle = Path("data/kaggle_ai_vs_real")
    if kaggle.exists():
        k_real = list(kaggle.glob("**/RealArt/**/*.*")) + list(kaggle.glob("**/Real/**/*.*"))
        k_ai = list(kaggle.glob("**/AiArtData/**/*.*")) + list(kaggle.glob("**/Ai/**/*.*"))
        
        # 80/20 split
        random.seed(42)
        random.shuffle(k_real)
        random.shuffle(k_ai)
        
        split_r = int(len(k_real) * 0.8)
        split_a = int(len(k_ai) * 0.8)
        
        for p in k_real[:split_r]:
            if p.is_file() and p.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]:
                train_samples.append((p, 0))
        for p in k_real[split_r:]:
            if p.is_file() and p.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]:
                val_samples.append((p, 0))
                
        for p in k_ai[:split_a]:
            if p.is_file() and p.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]:
                train_samples.append((p, 1))
        for p in k_ai[split_a:]:
            if p.is_file() and p.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]:
                val_samples.append((p, 1))

    # 3. data/cifake sample
    cifake = Path("data/cifake")
    if cifake.exists():
        c_real_train = list((cifake / "train" / "REAL").glob("*.*"))[:2500]
        c_fake_train = list((cifake / "train" / "FAKE").glob("*.*"))[:2500]
        c_real_test = list((cifake / "test" / "REAL").glob("*.*"))[:500]
        c_fake_test = list((cifake / "test" / "FAKE").glob("*.*"))[:500]
        
        for p in c_real_train:
            train_samples.append((p, 0))
        for p in c_fake_train:
            train_samples.append((p, 1))
        for p in c_real_test:
            val_samples.append((p, 0))
        for p in c_fake_test:
            val_samples.append((p, 1))

    random.shuffle(train_samples)
    random.shuffle(val_samples)
    print(f"Dataset Collected: Train = {len(train_samples)} images, Val = {len(val_samples)} images")
    return train_samples, val_samples


def train(epochs=8, batch_size=32, lr=3e-4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    train_samples, val_samples = collect_samples()
    if not train_samples:
        print("Error: No training samples found.")
        return

    train_tf = transforms.Compose([
        RandomJPEGCompression(quality_range=(25, 95), p=0.6),
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.5, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    val_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_loader = DataLoader(
        UnifiedDataset(train_samples, transform=train_tf),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False
    )
    val_loader = DataLoader(
        UnifiedDataset(val_samples, transform=val_tf),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )

    # Initialize model
    model = timm.create_model("efficientnet_b0", pretrained=True, num_classes=1)
    
    # Load existing weights if available for fine-tuning
    if MODEL_SAVE_PATH.exists():
        try:
            ckpt = torch.load(MODEL_SAVE_PATH, map_location=device, weights_only=False)
            state_dict = ckpt.get("model_state_dict", ckpt)
            model.load_state_dict(state_dict)
            print("Loaded existing checkpoint for fine-tuning.")
        except Exception as e:
            print(f"Could not load checkpoint: {e}. Starting fresh pretrained weights.")

    model = model.to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_acc = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        t0 = time.time()

        for step, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            preds = (torch.sigmoid(outputs) >= 0.5).float()
            train_correct += (preds == labels).sum().item()
            train_total += images.size(0)

            if (step + 1) % 50 == 0 or (step + 1) == len(train_loader):
                acc = (train_correct / train_total) * 100.0
                print(f"Epoch {epoch}/{epochs} | Step {step+1}/{len(train_loader)} | Loss: {loss.item():.4f} | Acc: {acc:.2f}%")

        scheduler.step()

        # Validation
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)
                preds = (torch.sigmoid(outputs) >= 0.5).float()
                val_correct += (preds == labels).sum().item()
                val_total += images.size(0)

        val_acc = (val_correct / val_total) * 100.0 if val_total > 0 else 0.0
        train_acc = (train_correct / train_total) * 100.0
        elapsed = time.time() - t0

        print(f"=== Epoch {epoch}/{epochs} ({elapsed:.1f}s) -> Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}% ===")

        if val_acc > best_val_acc or epoch == epochs:
            best_val_acc = val_acc
            MODEL_SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "model_state_dict": model.state_dict(),
                "val_acc": val_acc,
                "epoch": epoch,
                "version": "v4.0-multigen-224px",
                "img_size": IMG_SIZE
            }, MODEL_SAVE_PATH)
            print(f"Saved best model checkpoint to {MODEL_SAVE_PATH} (Val Acc: {val_acc:.2f}%)")


if __name__ == "__main__":
    train(epochs=4, batch_size=32, lr=2e-4)
