"""
Evaluate the trained EfficientNet-B0 AI detector.

Runs on the test set and optionally tests adversarial robustness
(JPEG compression, resizing, blurring) and cross-dataset generalization.

Usage:
    python -m training.evaluate                       # standard evaluation
    python -m training.evaluate --adversarial          # + robustness tests
    python -m training.evaluate --cross-dataset        # test on all available datasets
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image

try:
    import timm
except ImportError:
    sys.exit("timm is required: pip install timm")

import os
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from training.train_classifier import (
    ForensicDataset, CIFAKEDataset, get_val_transform, build_model,
    DATA_DIR, HIGHRES_DIR, MULTIGEN_DIR, MODEL_DIR, IMG_SIZE
)

# ---------------------------------------------------------------------------
# Adversarial transforms
# ---------------------------------------------------------------------------
def get_adversarial_transforms(img_size: int = 160):
    """Transforms that simulate real-world degradations."""
    return {
        "jpeg_75": transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.Lambda(lambda img: _jpeg_compress(img, quality=75)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]),
        "jpeg_50": transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.Lambda(lambda img: _jpeg_compress(img, quality=50)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]),
        "jpeg_30": transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.Lambda(lambda img: _jpeg_compress(img, quality=30)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]),
        "resize_50pct": transforms.Compose([
            transforms.Resize((img_size // 2, img_size // 2)),
            transforms.Resize((img_size, img_size)),  # back up
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]),
        "blur": transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.GaussianBlur(kernel_size=5, sigma=(1.0, 2.0)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]),
        "crop_center": transforms.Compose([
            transforms.Resize((img_size + 40, img_size + 40)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]),
    }


def _jpeg_compress(img: Image.Image, quality: int) -> Image.Image:
    """Simulate JPEG compression by saving to buffer and reloading."""
    import io
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
@torch.no_grad()
def full_evaluate(model, loader, device) -> dict:
    model.eval()
    all_labels = []
    all_probs = []

    for images, labels in loader:
        images = images.to(device)
        outputs = model(images).squeeze(1)
        probs = torch.sigmoid(outputs)
        all_labels.extend(labels.numpy())
        all_probs.extend(probs.cpu().numpy())

    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    all_preds = (all_probs > 0.5).astype(float)

    tp = ((all_preds == 1) & (all_labels == 1)).sum()
    tn = ((all_preds == 0) & (all_labels == 0)).sum()
    fp = ((all_preds == 1) & (all_labels == 0)).sum()
    fn = ((all_preds == 0) & (all_labels == 1)).sum()

    accuracy = (tp + tn) / len(all_labels)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    # ROC-AUC (manual calculation to avoid sklearn dependency)
    sorted_indices = np.argsort(all_probs)[::-1]
    sorted_labels = all_labels[sorted_indices]
    tpr_list = []
    fpr_list = []
    positives = all_labels.sum()
    negatives = len(all_labels) - positives
    tp_running = 0
    fp_running = 0
    for label in sorted_labels:
        if label == 1:
            tp_running += 1
        else:
            fp_running += 1
        tpr_list.append(tp_running / positives if positives > 0 else 0)
        fpr_list.append(fp_running / negatives if negatives > 0 else 0)
    # Trapezoidal AUC
    auc = 0.0
    for i in range(1, len(fpr_list)):
        auc += (fpr_list[i] - fpr_list[i - 1]) * (tpr_list[i] + tpr_list[i - 1]) / 2

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(auc),
        "confusion_matrix": {
            "tp": int(tp), "tn": int(tn),
            "fp": int(fp), "fn": int(fn),
        },
        "total_samples": len(all_labels),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate AI detector")
    parser.add_argument("--adversarial", action="store_true",
                        help="Run adversarial robustness tests")
    parser.add_argument("--cross-dataset", action="store_true",
                        help="Evaluate on all available datasets (CIFAKE + high-res)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--data-dir", type=str, default=None,
                        help="Specific dataset to evaluate on (default: auto-detect from checkpoint)")
    parser.add_argument("--per-generator", action="store_true",
                        help="Break down results by AI generator (reads tags from filenames)")
    args = parser.parse_args()

    model_path = MODEL_DIR / "efficientnet_ai_detector.pt"
    if not model_path.exists():
        sys.exit(f"[ERROR] Model not found: {model_path}\nRun train_classifier.py first.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")

    # Load model
    model = build_model(pretrained=False)
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    img_size = checkpoint.get("img_size", 160)
    model_version = checkpoint.get("model_version", "unknown")
    training_config = checkpoint.get("training_config", {})
    print(f"Loaded model: version={model_version}, epoch={checkpoint['epoch']}, best_F1={checkpoint['best_f1']:.4f}")
    print(f"Model trained at: {img_size}x{img_size}")
    if training_config:
        print(f"Training data: {training_config.get('data_dir', 'unknown')}")
        print(f"Combined mode: {training_config.get('combined', False)}")

    num_workers = 0  # Force 0 to avoid PicklingError on Windows when using lambdas in dataset transforms
    pin_memory = (device.type == "cuda")

    val_transform = get_val_transform(img_size)

    # Determine datasets to evaluate
    datasets_to_eval = []

    if args.data_dir:
        test_dir = Path(args.data_dir) / "test"
        datasets_to_eval.append(("Custom", test_dir))
    elif args.cross_dataset:
        # Evaluate on all available datasets
        if (DATA_DIR / "test").is_dir():
            datasets_to_eval.append(("CIFAKE", DATA_DIR / "test"))
        if (HIGHRES_DIR / "test").is_dir():
            datasets_to_eval.append(("High-Res", HIGHRES_DIR / "test"))
    else:
        # Default: use the training data dir from checkpoint, or CIFAKE
        train_data_dir = training_config.get("data_dir", str(DATA_DIR))
        test_dir = Path(train_data_dir) / "test"
        if test_dir.is_dir():
            datasets_to_eval.append((Path(train_data_dir).name, test_dir))
        else:
            # Fallback to CIFAKE
            datasets_to_eval.append(("CIFAKE", DATA_DIR / "test"))

    # Also include multigen if cross-dataset requested
    if args.cross_dataset and (MULTIGEN_DIR / "test").is_dir():
        datasets_to_eval.append(("MultiGen", MULTIGEN_DIR / "test"))

    for ds_name, test_dir in datasets_to_eval:
        if not test_dir.is_dir():
            print(f"\n⚠ Dataset not found: {test_dir} — skipping")
            continue

        print(f"\n{'='*60}")
        print(f"  EVALUATION: {ds_name} (clean test set)")
        print(f"{'='*60}")

        test_ds = ForensicDataset(test_dir, transform=val_transform, name=ds_name)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                                 num_workers=num_workers, pin_memory=pin_memory)
        metrics = full_evaluate(model, test_loader, device)
        _print_metrics(metrics, f"{ds_name} (clean)")

        # Adversarial evaluation on this dataset
        if args.adversarial:
            print(f"\n{'='*60}")
            print(f"  ADVERSARIAL ROBUSTNESS: {ds_name}")
            print(f"{'='*60}")

            for name, transform in get_adversarial_transforms(img_size).items():
                print(f"\n--- {name} ---")
                adv_ds = ForensicDataset(test_dir, transform=transform, name=f"{ds_name}-{name}")
                adv_loader = DataLoader(adv_ds, batch_size=args.batch_size, shuffle=False,
                                        num_workers=num_workers, pin_memory=pin_memory)
                adv_metrics = full_evaluate(model, adv_loader, device)
                _print_metrics(adv_metrics, f"{ds_name}/{name}")

        # Per-generator breakdown
        if args.per_generator:
            print(f"\n{'='*60}")
            print(f"  PER-GENERATOR BREAKDOWN: {ds_name}")
            print(f"{'='*60}")
            _per_generator_eval(model, test_dir, val_transform, args.batch_size,
                                num_workers, pin_memory, device)


def _print_metrics(metrics: dict, label: str):
    cm = metrics["confusion_matrix"]
    print(f"\n  [{label}] Results on {metrics['total_samples']} samples:")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1:        {metrics['f1']:.4f}")
    print(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
    print(f"  Confusion: TP={cm['tp']} TN={cm['tn']} FP={cm['fp']} FN={cm['fn']}")


def _per_generator_eval(model, test_dir: Path, transform, batch_size: int,
                        num_workers: int, pin_memory: bool, device):
    """Evaluate per-generator accuracy by parsing generator tags from filenames.

    Expected filename patterns:
        defactify_sdxl_00042.png -> generator = 'defactify_sdxl'
        shanmuk_flux_00001.png   -> generator = 'shanmuk_flux'
        defactify_real_00100.png -> class = 'real'
    """
    fake_dir = test_dir / "FAKE"
    real_dir = test_dir / "REAL"

    if not fake_dir.is_dir():
        print("  ⚠ No FAKE directory found — cannot do per-generator breakdown")
        return

    # Group fake images by generator prefix
    gen_groups: dict[str, list[Path]] = {}
    for img_path in sorted(fake_dir.iterdir()):
        if img_path.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
            continue
        # Parse generator from filename: prefix_genname_NNNNN.ext
        parts = img_path.stem.rsplit("_", 1)  # split off the numeric suffix
        if len(parts) == 2 and parts[1].isdigit():
            gen_name = parts[0]  # e.g. 'defactify_sdxl' or 'shanmuk_flux'
        else:
            gen_name = "unknown"
        gen_groups.setdefault(gen_name, []).append(img_path)

    if not gen_groups:
        print("  ⚠ No generator tags found in filenames")
        return

    # Build a quick per-generator eval
    print(f"\n  Found {len(gen_groups)} generator(s): {list(gen_groups.keys())}")
    print(f"\n  {'Generator':<30} {'Count':>6} {'Acc':>8} {'Recall':>8} {'F1':>8}")
    print(f"  {'-'*30} {'-'*6} {'-'*8} {'-'*8} {'-'*8}")

    from training.train_classifier import ForensicDataset as _FD
    from torch.utils.data import DataLoader as _DL, Dataset as _DS

    class _GenDataset(_DS):
        """Minimal dataset from a list of paths with a fixed label."""
        def __init__(self, paths, label, transform):
            self.paths = paths
            self.label = label
            self.transform = transform
        def __len__(self):
            return len(self.paths)
        def __getitem__(self, idx):
            img = Image.open(self.paths[idx]).convert("RGB")
            if self.transform:
                img = self.transform(img)
            return img, torch.tensor(self.label, dtype=torch.float32)

    # Get some real images for context (use same count as largest generator group)
    real_paths = []
    if real_dir.is_dir():
        real_paths = sorted([p for p in real_dir.iterdir()
                             if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")])

    for gen_name, fake_paths in sorted(gen_groups.items()):
        # Build a balanced mini-dataset: N fake + N real
        n = len(fake_paths)
        real_subset = real_paths[:n] if len(real_paths) >= n else real_paths

        fake_ds = _GenDataset(fake_paths, 1.0, transform)
        real_ds = _GenDataset(real_subset, 0.0, transform)

        from torch.utils.data import ConcatDataset
        combined = ConcatDataset([real_ds, fake_ds])
        loader = _DL(combined, batch_size=batch_size, shuffle=False,
                     num_workers=num_workers, pin_memory=pin_memory)

        metrics = full_evaluate(model, loader, device)
        print(f"  {gen_name:<30} {n:>6} {metrics['accuracy']:>8.4f} "
              f"{metrics['recall']:>8.4f} {metrics['f1']:>8.4f}")

    print()

if __name__ == "__main__":
    main()
