"""
Quick offline sanity check: generates a synthetic test image and runs it
through every detector + the aggregator, printing the resulting report.
Run: python3 test_pipeline.py
"""
import json
import os
import tempfile
import numpy as np
from PIL import Image

from detectors.metadata import MetadataDetector
from detectors.frequency import FrequencyDetector
from detectors.ela import ELADetector
from detectors.ai_model_placeholder import PlaceholderAIDetector
from evidence.aggregator import aggregate

tmp_dir = tempfile.gettempdir()
sample_real_path = os.path.join(tmp_dir, "sample_real.jpg")
sample_smooth_path = os.path.join(tmp_dir, "sample_smooth.png")

# Build a synthetic "photo-like" image with noise (to mimic camera sensor noise)
rng = np.random.default_rng(42)
base = np.zeros((512, 512, 3), dtype=np.uint8)
for c in range(3):
    base[:, :, c] = np.linspace(30, 220, 512).astype(np.uint8)[None, :]
noise = rng.normal(0, 8, base.shape)
noisy = np.clip(base.astype(np.float32) + noise, 0, 255).astype(np.uint8)
img = Image.fromarray(noisy, mode="RGB")
img.save(sample_real_path, quality=92)

# Build a synthetic "AI-like" image: smooth, no noise, no EXIF
smooth = np.zeros((512, 512, 3), dtype=np.uint8)
for c in range(3):
    smooth[:, :, c] = np.linspace(30, 220, 512).astype(np.uint8)[None, :]
img2 = Image.fromarray(smooth, mode="RGB")
img2.save(sample_smooth_path)

DETECTORS = [MetadataDetector(), FrequencyDetector(), ELADetector(), PlaceholderAIDetector()]

for label, path in [("NOISY/JPEG (real-ish)", sample_real_path),
                     ("SMOOTH/PNG (ai-ish)", sample_smooth_path)]:
    print(f"\n{'='*60}\n{label}: {path}\n{'='*60}")
    all_evidence = []
    for d in DETECTORS:
        ev = d.analyze(path)
        all_evidence.extend(ev)
        for e in ev:
            print(f"  [{e.detector:10s}] {e.finding:30s} sev={e.severity:6s} "
                  f"conf={e.confidence:.2f} dir={e.direction}")

    report = aggregate(all_evidence)
    print(f"\n  VERDICT: {report.verdict}")
    print(f"  AI likelihood: {report.ai_likelihood:.1f}%  |  Confidence: {report.confidence:.1f}%")
    print(f"  Summary: {report.summary}")
