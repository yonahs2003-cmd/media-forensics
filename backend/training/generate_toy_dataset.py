"""
Generate a small local toy dataset to test the training loop.
Creates synthetic images:
- "REAL": Random noise and structures (simulating real photos).
- "FAKE": Soft, blurry, or flat patterns (simulating smoothed/synthetic images).

Creates train and test sets in data/cifake/.
"""

import os
from pathlib import Path
import numpy as np
from PIL import Image

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "cifake"

def generate_image(label: str, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    # Generate a 32x32 image (like CIFAKE)
    arr = rng.integers(100, 200, (32, 32, 3), dtype=np.uint8)
    
    if label == "REAL":
        # Add high-frequency noise and some lines
        noise = rng.normal(0, 15, arr.shape)
        arr = np.clip(arr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    else:
        # FAKE: Smooth the image (Gaussian blur) and add low-frequency patterns
        # Use simple block smoothing
        for i in range(0, 32, 4):
            for j in range(0, 32, 4):
                arr[i:i+4, j:j+4] = rng.integers(80, 220, (3,))
        # Blur it
        img = Image.fromarray(arr, "RGB")
        from PIL import ImageFilter
        return img.filter(ImageFilter.GaussianBlur(1.5))
        
    return Image.fromarray(arr, "RGB")

def main():
    print("Generating toy dataset for local testing...")
    
    splits = {
        "train": 100,  # 100 real, 100 fake
        "test": 20   # 20 real, 20 fake
    }
    
    seed = 42
    for split_name, count in splits.items():
        for label in ["REAL", "FAKE"]:
            out_dir = DATA_DIR / split_name / label
            out_dir.mkdir(parents=True, exist_ok=True)
            
            print(f"  Generating {count} images for {split_name}/{label}...")
            for i in range(count):
                img = generate_image(label, seed)
                img.save(out_dir / f"toy_{i:04d}.png")
                seed += 1
                
    print("[OK] Toy dataset generated successfully at data/cifake/")

if __name__ == "__main__":
    main()
