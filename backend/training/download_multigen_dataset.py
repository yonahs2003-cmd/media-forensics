"""
Download multi-generator AI-vs-Real datasets from Hugging Face.

Combines two complementary sources for maximum generator diversity:
    1. Defactify (MS COCOAI): SD3, SD2.1, SDXL, DALL-E 3, Midjourney v6
    2. Shanmuk4622: SDXL, FLUX.1-schnell, Kandinsky 2.2, PixArt-Sigma, Wurstchen

Saves images with generator-tagged filenames for cross-generator evaluation:
    data/multigen/
        train/
            REAL/   defactify_real_00000.png, shanmuk_real_00000.png, ...
            FAKE/   defactify_sd3_00000.png, defactify_dalle3_00000.png, ...
        test/
            REAL/   ...
            FAKE/   ...
        manifest.json   # per-generator counts and metadata

Usage:
    python -m training.download_multigen_dataset
    python -m training.download_multigen_dataset --train-size 5000 --test-size 1000
    python -m training.download_multigen_dataset --sources defactify  # single source only
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

from PIL import Image
from tqdm import tqdm

try:
    from datasets import load_dataset
except ImportError:
    print("[ERROR] datasets package is not installed. Run: pip install datasets")
    sys.exit(1)

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "multigen"

# Generator label mappings for each source
DEFACTIFY_GENERATORS = {
    # The Defactify dataset has a 'source' or 'generator' column
    # Real images come from MS COCO
    # AI images are tagged by generator
}

SHANMUK_GENERATORS = {
    # Shanmuk dataset tags each AI image by generator model
}


def _save_images(
    data,
    out_dir: Path,
    prefix: str,
    target_size: int = 256,
    image_key: str = "image",
    max_count: int | None = None,
) -> int:
    """Save images from a HF dataset split to disk.

    Returns the number of images actually saved.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    total = min(len(data), max_count) if max_count else len(data)

    for idx in tqdm(range(total), desc=f"  {prefix}", unit="img"):
        try:
            item = data[idx]
            img = item[image_key] if image_key in item else item.get("img", item.get("image"))
            if img is None:
                continue
            if not isinstance(img, Image.Image):
                continue

            # Resize for storage efficiency
            if img.size[0] != target_size or img.size[1] != target_size:
                img = img.convert("RGB").resize(
                    (target_size, target_size), Image.Resampling.LANCZOS
                )
            else:
                img = img.convert("RGB")

            img.save(out_dir / f"{prefix}_{idx:05d}.png")
            count += 1
        except Exception as e:
            if idx < 3:
                print(f"    [WARN] Skipping image {idx}: {e}")
            continue

    return count


def download_defactify(train_per_class: int, test_per_class: int) -> dict:
    """Download from Rajarshi-Roy-research/Defactify_Image_Dataset.

    This dataset contains real MS COCO images and AI-generated versions
    from SD3, SD2.1, SDXL, DALL-E 3, and Midjourney v6.

    Returns manifest dict with per-generator counts.
    """
    print("\n" + "=" * 60)
    print("  SOURCE 1: Defactify (MS COCOAI)")
    print("  Generators: SD3, SD2.1, SDXL, DALL-E 3, Midjourney v6")
    print("=" * 60)

    manifest = {"source": "Defactify_Image_Dataset", "generators": {}}

    try:
        ds = load_dataset(
            "Rajarshi-Roy-research/Defactify_Image_Dataset",
            split="train",
            verification_mode="no_checks",
        )
        print(f"  Loaded dataset: {len(ds)} total samples")
    except Exception as e:
        print(f"  [ERROR] Failed to load Defactify dataset: {e}")
        print("  Skipping this source.")
        return manifest

    # Inspect columns to find label/generator columns
    columns = ds.column_names
    print(f"  Columns: {columns}")

    # Try to identify the label and generator columns
    label_col = None
    gen_col = None
    image_col = "image"

    for col in columns:
        col_lower = col.lower()
        if col_lower in ("label", "binary_label", "is_ai", "class", "is_real", "label_a"):
            label_col = col
        if col_lower in ("generator", "source", "model", "gen_model", "method", "label_b"):
            gen_col = col
        if col_lower in ("image", "img", "pixel_values"):
            image_col = col

    if label_col is None:
        # Try to infer from the data
        print(f"  [WARN] Could not auto-detect label column. Trying common patterns...")
        # Check first sample for clues
        sample = ds[0]
        for col in columns:
            val = sample[col]
            if isinstance(val, (int, float)) and val in (0, 1):
                label_col = col
                print(f"  -> Using '{label_col}' as label column (value={val})")
                break
            if isinstance(val, str) and val.lower() in (
                "real", "fake", "ai", "authentic", "synthetic",
            ):
                label_col = col
                print(f"  -> Using '{label_col}' as label column (value={val})")
                break

    if label_col is None:
        print("  [ERROR] Could not identify label column. Skipping Defactify.")
        return manifest

    print(f"  Label column: '{label_col}', Generator column: '{gen_col or 'N/A'}'")

    # Determine label values
    sample_label = ds[0][label_col]
    if isinstance(sample_label, str):
        # String labels
        unique_labels = set(ds[label_col][:200])  # sample first 200
        print(f"  Label values (sample): {unique_labels}")
        real_filter = lambda x: x[label_col].lower() in ("real", "authentic", "0")
        fake_filter = lambda x: x[label_col].lower() in ("fake", "ai", "synthetic", "generated", "1")
    else:
        # Numeric labels - need to figure out which is real
        # Convention: 0 = real, 1 = fake (or sometimes reversed)
        print(f"  Numeric labels detected. Sampling to determine mapping...")
        real_filter = lambda x: x[label_col] == 0
        fake_filter = lambda x: x[label_col] == 1

    print("  Filtering real images...")
    real_ds = ds.filter(real_filter)
    print(f"  -> {len(real_ds)} real images found")

    print("  Filtering fake images...")
    fake_ds = ds.filter(fake_filter)
    print(f"  -> {len(fake_ds)} fake images found")

    if len(real_ds) == 0 or len(fake_ds) == 0:
        # Try reversed mapping
        print("  [WARN] One class is empty - trying reversed label mapping...")
        real_ds_alt = ds.filter(fake_filter)
        fake_ds_alt = ds.filter(real_filter)
        if len(real_ds_alt) > 0 and len(fake_ds_alt) > 0:
            real_ds, fake_ds = real_ds_alt, fake_ds_alt
            print(f"  -> Reversed: {len(real_ds)} real, {len(fake_ds)} fake")
        else:
            print("  [ERROR] Could not split into real/fake. Skipping.")
            return manifest

    # Split into train/test (80/20 if no explicit split)
    real_total = len(real_ds)
    fake_total = len(fake_ds)

    real_train_n = min(train_per_class, int(real_total * 0.8))
    real_test_n = min(test_per_class, real_total - real_train_n)
    fake_train_n = min(train_per_class, int(fake_total * 0.8))
    fake_test_n = min(test_per_class, fake_total - fake_train_n)

    # Shuffle indices for randomness
    real_indices = list(range(len(real_ds)))
    fake_indices = list(range(len(fake_ds)))
    random.shuffle(real_indices)
    random.shuffle(fake_indices)

    print(f"\n  Saving: train={real_train_n} real + {fake_train_n} fake, "
          f"test={real_test_n} real + {fake_test_n} fake")

    # Save real train
    real_train = real_ds.select(real_indices[:real_train_n])
    n = _save_images(real_train, DATA_DIR / "train" / "REAL", "defactify_real",
                     image_key=image_col, max_count=real_train_n)
    manifest["generators"]["real_train"] = n

    # Save real test
    real_test = real_ds.select(real_indices[real_train_n:real_train_n + real_test_n])
    n = _save_images(real_test, DATA_DIR / "test" / "REAL", "defactify_real",
                     image_key=image_col, max_count=real_test_n)
    manifest["generators"]["real_test"] = n

    # For fake images, try to preserve generator tags in filenames
    if gen_col:
        # Group by generator
        print(f"\n  Grouping fake images by generator (column: '{gen_col}')...")
        DEFACTIFY_MAP = {
            0: "real",
            1: "sd21",
            2: "sdxl",
            3: "sd3",
            4: "dalle3",
            5: "midjourney6"
        }
        gen_groups: dict[str, list[int]] = {}
        for i in range(len(fake_ds)):
            gen_val = fake_ds[i][gen_col]
            try:
                gen_val = int(gen_val)
            except Exception:
                pass
            gen_name = DEFACTIFY_MAP.get(gen_val, str(gen_val)).lower().replace(" ", "_").replace("-", "_")
            gen_groups.setdefault(gen_name, []).append(i)

        print(f"  Generators found: {list(gen_groups.keys())}")

        # Allocate equally across generators
        n_gens = len(gen_groups)
        per_gen_train = max(1, fake_train_n // n_gens)
        per_gen_test = max(1, fake_test_n // n_gens)

        fake_train_total = 0
        fake_test_total = 0
        for gen_name, indices in gen_groups.items():
            random.shuffle(indices)
            safe_name = gen_name[:20]  # keep filenames reasonable

            # Train
            gen_train_n = min(per_gen_train, int(len(indices) * 0.8))
            if gen_train_n > 0:
                gen_train = fake_ds.select(indices[:gen_train_n])
                n = _save_images(gen_train, DATA_DIR / "train" / "FAKE",
                                 f"defactify_{safe_name}",
                                 image_key=image_col, max_count=gen_train_n)
                fake_train_total += n
                manifest["generators"][f"fake_train_{safe_name}"] = n

            # Test
            gen_test_n = min(per_gen_test, len(indices) - gen_train_n)
            if gen_test_n > 0:
                gen_test = fake_ds.select(indices[gen_train_n:gen_train_n + gen_test_n])
                n = _save_images(gen_test, DATA_DIR / "test" / "FAKE",
                                 f"defactify_{safe_name}",
                                 image_key=image_col, max_count=gen_test_n)
                fake_test_total += n
                manifest["generators"][f"fake_test_{safe_name}"] = n

        manifest["generators"]["fake_train_total"] = fake_train_total
        manifest["generators"]["fake_test_total"] = fake_test_total
    else:
        # No generator column - save with generic tag
        fake_train = fake_ds.select(fake_indices[:fake_train_n])
        n = _save_images(fake_train, DATA_DIR / "train" / "FAKE", "defactify_fake",
                         image_key=image_col, max_count=fake_train_n)
        manifest["generators"]["fake_train"] = n

        fake_test = fake_ds.select(fake_indices[fake_train_n:fake_train_n + fake_test_n])
        n = _save_images(fake_test, DATA_DIR / "test" / "FAKE", "defactify_fake",
                         image_key=image_col, max_count=fake_test_n)
        manifest["generators"]["fake_test"] = n

    return manifest


def download_shanmuk(train_per_class: int, test_per_class: int) -> dict:
    """Download from Shanmuk4622/ai-image-detection-dataset.

    Contains prompt-paired real/AI images from SDXL, FLUX.1-schnell,
    Kandinsky 2.2, PixArt-Sigma, Wurstchen.

    Returns manifest dict with per-generator counts.
    """
    print("\n" + "=" * 60)
    print("  SOURCE 2: Shanmuk4622/ai-image-detection-dataset")
    print("  Generators: SDXL, FLUX, Kandinsky, PixArt, Wurstchen")
    print("=" * 60)

    manifest = {"source": "ai-image-detection-dataset", "generators": {}}

    try:
        ds = load_dataset(
            "Shanmuk4622/ai-image-detection-dataset",
            split="train",
            verification_mode="no_checks",
        )
        print(f"  Loaded dataset: {len(ds)} total samples")
    except Exception as e:
        print(f"  [ERROR] Failed to load Shanmuk dataset: {e}")
        print("  Skipping this source.")
        return manifest

    columns = ds.column_names
    print(f"  Columns: {columns}")

    # Detect columns
    label_col = None
    gen_col = None
    image_col = "image"

    for col in columns:
        col_lower = col.lower()
        if col_lower in ("label", "binary_label", "is_ai", "class", "is_real", "target"):
            label_col = col
        if col_lower in ("generator", "source", "model", "gen_model", "method", "model_name"):
            gen_col = col
        if col_lower in ("image", "img", "pixel_values"):
            image_col = col

    # Try to auto-detect if not found
    if label_col is None:
        sample = ds[0]
        for col in columns:
            val = sample[col]
            if isinstance(val, (int, float)) and val in (0, 1):
                label_col = col
                break
            if isinstance(val, str) and val.lower() in (
                "real", "fake", "ai", "authentic", "synthetic",
            ):
                label_col = col
                break

    if label_col is None:
        print("  [ERROR] Could not identify label column. Skipping Shanmuk.")
        return manifest

    print(f"  Label column: '{label_col}', Generator column: '{gen_col or 'N/A'}'")

    # Split by class
    sample_label = ds[0][label_col]
    if isinstance(sample_label, str):
        real_filter = lambda x: x[label_col].lower() in ("real", "authentic", "0")
        fake_filter = lambda x: x[label_col].lower() in ("fake", "ai", "synthetic", "generated", "1")
    else:
        real_filter = lambda x: x[label_col] == 0
        fake_filter = lambda x: x[label_col] == 1

    print("  Filtering classes...")
    real_ds = ds.filter(real_filter)
    fake_ds = ds.filter(fake_filter)
    print(f"  -> {len(real_ds)} real, {len(fake_ds)} fake")

    if len(real_ds) == 0 or len(fake_ds) == 0:
        # Try reversed
        real_ds_alt = ds.filter(fake_filter)
        fake_ds_alt = ds.filter(real_filter)
        if len(real_ds_alt) > 0 and len(fake_ds_alt) > 0:
            real_ds, fake_ds = real_ds_alt, fake_ds_alt
            print(f"  -> Reversed: {len(real_ds)} real, {len(fake_ds)} fake")
        else:
            print("  [ERROR] Could not split. Skipping.")
            return manifest

    # Allocate train/test
    real_indices = list(range(len(real_ds)))
    fake_indices = list(range(len(fake_ds)))
    random.shuffle(real_indices)
    random.shuffle(fake_indices)

    real_train_n = min(train_per_class, int(len(real_ds) * 0.8))
    real_test_n = min(test_per_class, len(real_ds) - real_train_n)
    fake_train_n = min(train_per_class, int(len(fake_ds) * 0.8))
    fake_test_n = min(test_per_class, len(fake_ds) - fake_train_n)

    print(f"\n  Saving: train={real_train_n} real + {fake_train_n} fake, "
          f"test={real_test_n} real + {fake_test_n} fake")

    # Save real
    real_train = real_ds.select(real_indices[:real_train_n])
    n = _save_images(real_train, DATA_DIR / "train" / "REAL", "shanmuk_real",
                     image_key=image_col, max_count=real_train_n)
    manifest["generators"]["real_train"] = n

    real_test = real_ds.select(real_indices[real_train_n:real_train_n + real_test_n])
    n = _save_images(real_test, DATA_DIR / "test" / "REAL", "shanmuk_real",
                     image_key=image_col, max_count=real_test_n)
    manifest["generators"]["real_test"] = n

    # Save fake (with generator tags if available)
    if gen_col:
        print(f"\n  Grouping by generator (column: '{gen_col}')...")
        gen_groups: dict[str, list[int]] = {}
        for i in range(len(fake_ds)):
            gen_name = str(fake_ds[i][gen_col]).lower().replace(" ", "_").replace("-", "_")
            gen_groups.setdefault(gen_name, []).append(i)

        print(f"  Generators: {list(gen_groups.keys())}")

        n_gens = len(gen_groups)
        per_gen_train = max(1, fake_train_n // n_gens)
        per_gen_test = max(1, fake_test_n // n_gens)

        fake_train_total = 0
        fake_test_total = 0
        for gen_name, indices in gen_groups.items():
            random.shuffle(indices)
            safe_name = gen_name[:20]

            gen_train_n = min(per_gen_train, int(len(indices) * 0.8))
            if gen_train_n > 0:
                gen_train = fake_ds.select(indices[:gen_train_n])
                n = _save_images(gen_train, DATA_DIR / "train" / "FAKE",
                                 f"shanmuk_{safe_name}",
                                 image_key=image_col, max_count=gen_train_n)
                fake_train_total += n
                manifest["generators"][f"fake_train_{safe_name}"] = n

            gen_test_n = min(per_gen_test, len(indices) - gen_train_n)
            if gen_test_n > 0:
                gen_test = fake_ds.select(indices[gen_train_n:gen_train_n + gen_test_n])
                n = _save_images(gen_test, DATA_DIR / "test" / "FAKE",
                                 f"shanmuk_{safe_name}",
                                 image_key=image_col, max_count=gen_test_n)
                fake_test_total += n
                manifest["generators"][f"fake_test_{safe_name}"] = n

        manifest["generators"]["fake_train_total"] = fake_train_total
        manifest["generators"]["fake_test_total"] = fake_test_total
    else:
        fake_train = fake_ds.select(fake_indices[:fake_train_n])
        n = _save_images(fake_train, DATA_DIR / "train" / "FAKE", "shanmuk_fake",
                         image_key=image_col, max_count=fake_train_n)
        manifest["generators"]["fake_train"] = n

        fake_test = fake_ds.select(fake_indices[fake_train_n:fake_train_n + fake_test_n])
        n = _save_images(fake_test, DATA_DIR / "test" / "FAKE", "shanmuk_fake",
                         image_key=image_col, max_count=fake_test_n)
        manifest["generators"]["fake_test"] = n

    return manifest


def main():
    parser = argparse.ArgumentParser(
        description="Download multi-generator AI detection datasets from Hugging Face"
    )
    parser.add_argument(
        "--train-size", type=int, default=3000,
        help="Max train samples per class PER SOURCE (default: 3000)"
    )
    parser.add_argument(
        "--test-size", type=int, default=600,
        help="Max test samples per class PER SOURCE (default: 600)"
    )
    parser.add_argument(
        "--sources", type=str, nargs="+",
        default=["defactify", "shanmuk"],
        choices=["defactify", "shanmuk"],
        help="Which sources to download (default: both)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducible splits"
    )
    args = parser.parse_args()

    random.seed(args.seed)

    print("\n" + "=" * 60)
    print("  Multi-Generator Dataset Downloader")
    print("=" * 60)
    print(f"  Output:     {DATA_DIR}")
    print(f"  Sources:    {args.sources}")
    print(f"  Train/class/source: {args.train_size}")
    print(f"  Test/class/source:  {args.test_size}")
    print(f"  Seed:       {args.seed}")

    combined_manifest = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "sources": [],
        "train_size_target": args.train_size,
        "test_size_target": args.test_size,
    }

    if "defactify" in args.sources:
        m = download_defactify(args.train_size, args.test_size)
        combined_manifest["sources"].append(m)

    if "shanmuk" in args.sources:
        m = download_shanmuk(args.train_size, args.test_size)
        combined_manifest["sources"].append(m)

    # Count final totals
    train_real = len(list((DATA_DIR / "train" / "REAL").glob("*.png"))) if (DATA_DIR / "train" / "REAL").exists() else 0
    train_fake = len(list((DATA_DIR / "train" / "FAKE").glob("*.png"))) if (DATA_DIR / "train" / "FAKE").exists() else 0
    test_real = len(list((DATA_DIR / "test" / "REAL").glob("*.png"))) if (DATA_DIR / "test" / "REAL").exists() else 0
    test_fake = len(list((DATA_DIR / "test" / "FAKE").glob("*.png"))) if (DATA_DIR / "test" / "FAKE").exists() else 0

    combined_manifest["totals"] = {
        "train_real": train_real,
        "train_fake": train_fake,
        "test_real": test_real,
        "test_fake": test_fake,
        "total": train_real + train_fake + test_real + test_fake,
    }

    # Save manifest
    manifest_path = DATA_DIR / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w") as f:
        json.dump(combined_manifest, f, indent=2)

    print("\n" + "=" * 60)
    print("  DOWNLOAD COMPLETE")
    print("=" * 60)
    print(f"  Train: {train_real} REAL + {train_fake} FAKE")
    print(f"  Test:  {test_real} REAL + {test_fake} FAKE")
    print(f"  Total: {combined_manifest['totals']['total']} images")
    print(f"  Manifest: {manifest_path}")
    print("\n  Next steps:")
    print("    python -m training.train_classifier --multigen --img-size 224")
    print("=" * 60)


if __name__ == "__main__":
    main()
