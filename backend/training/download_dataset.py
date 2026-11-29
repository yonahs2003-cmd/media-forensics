"""
Download the CIFAKE dataset for training.

This script downloads and extracts the CIFAKE dataset from Kaggle.

Prerequisites:
    pip install kaggle
    Set up Kaggle API credentials:
    1. Go to kaggle.com -> Account -> Create New API Token
    2. Place kaggle.json in C:\\Users\\<username>\\.kaggle\\kaggle.json

Usage:
    python -m training.download_dataset
"""

from __future__ import annotations

import os
import sys
import zipfile
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "cifake"
DATASET_SLUG = "birdy654/cifake-real-and-ai-generated-synthetic-images"


def download_kaggle():
    """Download CIFAKE dataset using Kaggle CLI."""
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        print("Kaggle package not installed. Installing...")
        os.system(f"{sys.executable} -m pip install kaggle")
        from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    try:
        api.authenticate()
    except Exception as e:
        print(f"\n❌ Kaggle authentication failed: {e}")
        print("\nTo fix this:")
        print("1. Go to https://www.kaggle.com/settings -> Account -> Create New API Token")
        print(f"2. Place the downloaded kaggle.json in: {Path.home() / '.kaggle' / 'kaggle.json'}")
        print("3. Re-run this script")
        sys.exit(1)

    print(f"\nDownloading CIFAKE dataset to {DATA_DIR}...")
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    api.dataset_download_files(
        DATASET_SLUG,
        path=str(DATA_DIR),
        unzip=True,
    )

    print("✅ Download complete!")


def verify_structure():
    """Verify the expected directory structure exists."""
    expected = [
        DATA_DIR / "train" / "REAL",
        DATA_DIR / "train" / "FAKE",
        DATA_DIR / "test" / "REAL",
        DATA_DIR / "test" / "FAKE",
    ]

    all_ok = True
    for d in expected:
        if d.is_dir():
            count = sum(1 for f in d.iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg"))
            print(f"  ✅ {d.relative_to(DATA_DIR)}: {count} images")
        else:
            print(f"  ❌ Missing: {d.relative_to(DATA_DIR)}")
            all_ok = False

    return all_ok


def main():
    print("=" * 60)
    print("  CIFAKE Dataset Downloader")
    print("=" * 60)

    if verify_structure():
        print("\n✅ Dataset already exists and looks correct!")
        return

    print("\nDataset not found. Downloading from Kaggle...")
    download_kaggle()

    print("\nVerifying structure...")
    if verify_structure():
        print("\n✅ Dataset ready for training!")
    else:
        print("\n⚠ Some directories are missing. You may need to manually extract.")
        print(f"  Check: {DATA_DIR}")


if __name__ == "__main__":
    main()
