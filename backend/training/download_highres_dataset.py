"""
Download a high-resolution AI-vs-Real dataset from Hugging Face.
Saves images in a balanced train/test structure at 256x256 resolution.

Usage:
    python -m training.download_highres_dataset --train-size 5000 --test-size 1000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from PIL import Image
from tqdm import tqdm

try:
    from datasets import load_dataset
except ImportError:
    print("[ERROR] datasets package is not installed. Run: pip install datasets")
    sys.exit(1)

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "highres"


def download_and_save(train_size: int, test_size: int):
    print("Loading Parveshiiii/AI-vs-Real dataset from Hugging Face...")
    
    # Parveshiiii/AI-vs-Real labels:
    # 0 = AI-generated (FAKE)
    # 1 = Real (REAL)
    
    try:
        # Load the train split
        train_ds = load_dataset("Parveshiiii/AI-vs-Real", split="train", verification_mode="no_checks")
        # Check if test split exists, otherwise we'll split train
        try:
            test_ds = load_dataset("Parveshiiii/AI-vs-Real", split="test", verification_mode="no_checks")
        except Exception:
            test_ds = None
    except Exception as e:
        print(f"[ERROR] Failed to load dataset: {e}")
        sys.exit(1)
        
    print(f"Loaded train set size: {len(train_ds)}")
    if test_ds:
        print(f"Loaded test set size: {len(test_ds)}")
    else:
        print("No test set found, will split train set dynamically.")
        
    # Helper to slice classes
    def extract_subset(dataset, label, count):
        filtered = dataset.filter(lambda x: x["binary_label"] == label)
        actual_count = min(count, len(filtered))
        return filtered.select(range(actual_count))

    print("Extracting class subsets...")
    if test_ds:
        train_real = extract_subset(train_ds, 1, train_size)
        train_fake = extract_subset(train_ds, 0, train_size)
        test_real = extract_subset(test_ds, 1, test_size)
        test_fake = extract_subset(test_ds, 0, test_size)
    else:
        # Split train_ds into train and test
        real_all = train_ds.filter(lambda x: x["binary_label"] == 1)
        fake_all = train_ds.filter(lambda x: x["binary_label"] == 0)
        
        # Ensure perfect balance based on the smaller class size (minority class)
        min_class_size = min(len(real_all), len(fake_all))
        
        # Allocate 80% to train and 20% to test dynamically
        max_train = int(min_class_size * 0.8)
        max_test = min_class_size - max_train
        
        train_count = min(train_size, max_train)
        test_count = min(test_size, max_test)
        
        print(f"  Detected class imbalance. Rebalancing dynamically:")
        print(f"  Class 0 (FAKE): {len(fake_all)} | Class 1 (REAL): {len(real_all)}")
        print(f"  Target size per class - Train: {train_count} | Test: {test_count}")

        train_real = real_all.select(range(train_count))
        test_real = real_all.select(range(train_count, train_count + test_count))
        
        train_fake = fake_all.select(range(train_count))
        test_fake = fake_all.select(range(train_count, train_count + test_count))

    splits = {
        "train/REAL": train_real,
        "train/FAKE": train_fake,
        "test/REAL": test_real,
        "test/FAKE": test_fake
    }

    for path_name, data in splits.items():
        out_dir = DATA_DIR / path_name
        out_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"Saving {len(data)} images to {out_dir}...")
        for idx, item in enumerate(tqdm(data)):
            img = item["image"]
            if not isinstance(img, Image.Image):
                continue
            # Resize to 256x256 for efficiency & storage preservation
            img = img.resize((256, 256), Image.Resampling.LANCZOS)
            # Save as PNG
            img.save(out_dir / f"{idx:05d}.png")

    print("\n[OK] High-resolution dataset downloaded and prepared successfully!")


def main():
    parser = argparse.ArgumentParser(description="Download high-res AI-vs-Real dataset")
    parser.add_argument("--train-size", type=int, default=5000, help="Train samples per class")
    parser.add_argument("--test-size", type=int, default=1000, help="Test samples per class")
    args = parser.parse_args()
    
    download_and_save(args.train_size, args.test_size)


if __name__ == "__main__":
    main()
