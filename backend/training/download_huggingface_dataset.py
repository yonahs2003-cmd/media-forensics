"""
Download the CIFAKE dataset from Hugging Face instead of Kaggle.
Requires: pip install datasets

This script downloads the dataset programmatically and saves the images
to the local directory structure expected by the trainer:
  data/cifake/train/REAL/
  data/cifake/train/FAKE/
  data/cifake/test/REAL/
  data/cifake/test/FAKE/
"""

import argparse
import sys
from pathlib import Path
from tqdm import tqdm

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "cifake"

def download_and_save(subset_train_size: int, subset_test_size: int):
    try:
        from datasets import load_dataset
    except ImportError:
        print("[ERROR] Hugging Face datasets package is not installed. Run: pip install datasets")
        sys.exit(1)

    print(f"Loading CIFAKE dataset from Hugging Face...")
    print(f"Downloading subset: train={subset_train_size} per class, test={subset_test_size} per class")

    # Load dataset. CIFAKE has label mappings: 0 = REAL, 1 = FAKE
    # Use slicing to only download what we need
    try:
        train_real = load_dataset("dragonintelligence/CIFAKE-image-dataset", split=f"train[label==0][:{subset_train_size}]")
        train_fake = load_dataset("dragonintelligence/CIFAKE-image-dataset", split=f"train[label==1][:{subset_train_size}]")
        
        test_real = load_dataset("dragonintelligence/CIFAKE-image-dataset", split=f"test[label==0][:{subset_test_size}]")
        test_fake = load_dataset("dragonintelligence/CIFAKE-image-dataset", split=f"test[label==1][:{subset_test_size}]")
    except Exception as e:
        print(f"[ERROR] Failed to load dataset: {e}")
        print("Falling back to loading full dataset metadata and slicing locally...")
        # Fallback if slice query syntax is not supported by this datasets version
        dataset = load_dataset("dragonintelligence/CIFAKE-image-dataset")
        train_real = dataset["train"].filter(lambda x: x["label"] == 0).select(range(min(subset_train_size, 50000)))
        train_fake = dataset["train"].filter(lambda x: x["label"] == 1).select(range(min(subset_train_size, 50000)))
        test_real = dataset["test"].filter(lambda x: x["label"] == 0).select(range(min(subset_test_size, 10000)))
        test_fake = dataset["test"].filter(lambda x: x["label"] == 1).select(range(min(subset_test_size, 10000)))

    # Mapping splits
    splits = {
        "train/REAL": train_real,
        "train/FAKE": train_fake,
        "test/REAL": test_real,
        "test/FAKE": test_fake
    }

    # Save images
    for path_name, data in splits.items():
        out_dir = DATA_DIR / path_name
        out_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"Saving {len(data)} images to {out_dir.relative_to(DATA_DIR.parent.parent)}...")
        
        for idx, item in enumerate(tqdm(data)):
            img = item["image"]
            # Save as PNG
            img.save(out_dir / f"{idx:05d}.png")

    print("\n[OK] Dataset download and extraction completed successfully!")

def main():
    parser = argparse.ArgumentParser(description="Download CIFAKE dataset from Hugging Face")
    parser.add_argument("--train-size", type=int, default=5000, 
                        help="Number of images per class (REAL/FAKE) to download for training")
    parser.add_argument("--test-size", type=int, default=1000, 
                        help="Number of images per class (REAL/FAKE) to download for testing")
    args = parser.parse_args()

    download_and_save(args.train_size, args.test_size)

if __name__ == "__main__":
    main()
