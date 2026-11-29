"""
Formal Evaluation Dashboard — runs the full forensic pipeline on curated
test sets and produces a comprehensive metrics report.

Usage:
    python evaluate.py --dataset data/cifake/test --limit 50
    python evaluate.py --dataset data/highres/test --limit 100
    python evaluate.py --dataset data/multigen/test --no-adversarial

Output:
    evaluation_report.md  (or --output PATH)
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import time
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# Ensure backend modules are importable
sys.path.insert(0, str(Path(__file__).resolve().parent))

from detectors.metadata import MetadataDetector
from detectors.frequency import FrequencyDetector
from detectors.ela import ELADetector
from detectors.ai_model import AIModelDetector
from detectors.reverse_image import ReverseImageDetector
from detectors.face import FaceDetector
from detectors.noise_residual import NoiseResidualDetector
from detectors.jpeg_forensics import JPEGForensicsDetector
from detectors.lighting import LightingDetector
from detectors.copy_move import CopyMoveDetector
from detectors.prnu import PRNUDetector
from evidence.aggregator import aggregate

# ---------------------------------------------------------------------------
# Detector registry (same order as main.py)
# ---------------------------------------------------------------------------
DETECTORS = [
    MetadataDetector(),
    FrequencyDetector(),
    ELADetector(),
    AIModelDetector(),
    ReverseImageDetector(),
    FaceDetector(),
    NoiseResidualDetector(),
    JPEGForensicsDetector(),
    LightingDetector(),
    CopyMoveDetector(),
    PRNUDetector(),
]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


# ---------------------------------------------------------------------------
# Run pipeline on a single image
# ---------------------------------------------------------------------------
def analyze_single(image_path: str) -> dict:
    """Run all detectors + aggregator, return result dict."""
    all_evidence = []
    detector_results = {}

    for det in DETECTORS:
        try:
            if det.name == "metadata":
                evs = det.analyze(image_path, original_filename=Path(image_path).name)
            else:
                evs = det.analyze(image_path)
        except Exception as e:
            evs = []
        all_evidence.extend(evs)
        # Track per-detector directions
        directions = [e.direction for e in evs if e.direction != "neutral"]
        if directions:
            ai_count = sum(1 for d in directions if d == "toward_ai")
            real_count = sum(1 for d in directions if d == "toward_real")
            detector_results[det.name] = "toward_ai" if ai_count >= real_count else "toward_real"
        else:
            detector_results[det.name] = "neutral"

    report = aggregate(all_evidence)
    return {
        "verdict": report.verdict,
        "ai_likelihood": report.ai_likelihood,
        "confidence": report.confidence,
        "editing_likelihood": report.editing_likelihood,
        "detector_directions": detector_results,
        "evidence_count": len(all_evidence),
    }


# ---------------------------------------------------------------------------
# Collect test images
# ---------------------------------------------------------------------------
def collect_images(dataset_path: str, limit: int | None = None) -> tuple[list, list]:
    """Collect images from REAL/ and FAKE/ subdirectories.
    Returns (list_of_(path, label), class_names).
    """
    root = Path(dataset_path)
    real_dir = root / "REAL"
    fake_dir = root / "FAKE"

    if not real_dir.exists() or not fake_dir.exists():
        print(f"ERROR: Expected REAL/ and FAKE/ subdirectories in {root}")
        sys.exit(1)

    samples = []
    for label, folder in [("real", real_dir), ("ai", fake_dir)]:
        files = sorted([
            f for f in folder.iterdir()
            if f.is_file() and f.suffix.lower() in IMAGE_EXTS
        ])
        if limit:
            files = files[:limit]
        for f in files:
            samples.append((str(f), label))

    return samples


# ---------------------------------------------------------------------------
# Adversarial perturbations
# ---------------------------------------------------------------------------
def apply_jpeg_compression(img_path: str, quality: int = 50) -> str:
    """Re-save image as JPEG at given quality."""
    img = Image.open(img_path).convert("RGB")
    tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    img.save(tmp.name, "JPEG", quality=quality)
    return tmp.name


def apply_resize(img_path: str, scale: float = 0.5) -> str:
    """Resize image down then back up."""
    img = cv2.imread(img_path)
    if img is None:
        return img_path
    h, w = img.shape[:2]
    small = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    restored = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    cv2.imwrite(tmp.name, restored)
    return tmp.name


def apply_blur(img_path: str, sigma: float = 1.5) -> str:
    """Apply Gaussian blur."""
    img = cv2.imread(img_path)
    if img is None:
        return img_path
    ksize = int(sigma * 4) | 1  # ensure odd
    blurred = cv2.GaussianBlur(img, (ksize, ksize), sigma)
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    cv2.imwrite(tmp.name, blurred)
    return tmp.name


# ---------------------------------------------------------------------------
# Metrics computation
# ---------------------------------------------------------------------------
def compute_metrics(results: list[dict]) -> dict:
    """Compute accuracy, precision, recall, F1, confusion matrix."""
    # Binary classification: AI vs non-AI
    tp = fp = tn = fn = 0
    confusion = defaultdict(lambda: defaultdict(int))
    ai_likelihoods_ai = []
    ai_likelihoods_real = []
    confidence_correct = []
    confidence_incorrect = []
    per_detector = defaultdict(lambda: {"correct": 0, "total": 0, "confidences": []})

    for r in results:
        gt = r["ground_truth"]
        verdict = r["verdict"]
        predicted_ai = verdict == "likely_ai_generated"
        is_ai = gt == "ai"

        # Confusion matrix (4-way)
        gt_label = "AI" if is_ai else "Real"
        pred_label = {
            "likely_ai_generated": "AI",
            "likely_authentic": "Real",
            "likely_edited": "Edited",
            "inconclusive": "Inconclusive",
        }.get(verdict, "Inconclusive")
        confusion[gt_label][pred_label] += 1

        # Binary metrics
        if is_ai and predicted_ai:
            tp += 1
        elif is_ai and not predicted_ai:
            fn += 1
        elif not is_ai and predicted_ai:
            fp += 1
        else:
            tn += 1

        # Likelihood distributions
        if is_ai:
            ai_likelihoods_ai.append(r["ai_likelihood"])
        else:
            ai_likelihoods_real.append(r["ai_likelihood"])

        # Confidence for correct vs incorrect
        is_correct = (is_ai and predicted_ai) or (not is_ai and not predicted_ai)
        if is_correct:
            confidence_correct.append(r["confidence"])
        else:
            confidence_incorrect.append(r["confidence"])

        # Per-detector accuracy
        expected_direction = "toward_ai" if is_ai else "toward_real"
        for det_name, det_dir in r["detector_directions"].items():
            if det_dir != "neutral":
                per_detector[det_name]["total"] += 1
                if det_dir == expected_direction:
                    per_detector[det_name]["correct"] += 1

    total = tp + fp + tn + fn
    accuracy = (tp + tn) / total if total else 0
    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0

    return {
        "total": total,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "confusion": dict(confusion),
        "ai_likelihoods_ai": ai_likelihoods_ai,
        "ai_likelihoods_real": ai_likelihoods_real,
        "confidence_correct": confidence_correct,
        "confidence_incorrect": confidence_incorrect,
        "per_detector": dict(per_detector),
    }


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------
def generate_report(
    metrics: dict,
    dataset_name: str,
    elapsed: float,
    adversarial_results: dict | None = None,
) -> str:
    """Generate a markdown evaluation report."""
    lines = []
    lines.append(f"# Evaluation Report")
    lines.append(f"")
    lines.append(f"**Generated**: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"**Dataset**: `{dataset_name}`")
    lines.append(f"**Images Evaluated**: {metrics['total']}")
    lines.append(f"**Processing Time**: {elapsed:.1f}s ({elapsed/max(metrics['total'],1):.2f}s per image)")
    lines.append(f"**Detectors Used**: {len(DETECTORS)}")
    lines.append("")

    # Overall metrics
    lines.append("## Overall Metrics (Binary: AI vs Non-AI)")
    lines.append("")
    lines.append("| Metric | Score |")
    lines.append("|--------|-------|")
    lines.append(f"| Accuracy | {metrics['accuracy']*100:.1f}% |")
    lines.append(f"| Precision | {metrics['precision']*100:.1f}% |")
    lines.append(f"| Recall | {metrics['recall']*100:.1f}% |")
    lines.append(f"| F1 Score | {metrics['f1']*100:.1f}% |")
    lines.append(f"| True Positives (AI→AI) | {metrics['tp']} |")
    lines.append(f"| True Negatives (Real→Real) | {metrics['tn']} |")
    lines.append(f"| False Positives (Real→AI) | {metrics['fp']} |")
    lines.append(f"| False Negatives (AI→Real) | {metrics['fn']} |")
    lines.append("")

    # Confusion matrix
    lines.append("## Confusion Matrix")
    lines.append("")
    pred_labels = ["AI", "Real", "Edited", "Inconclusive"]
    lines.append("| Ground Truth \\ Predicted | " + " | ".join(pred_labels) + " |")
    lines.append("|" + "|".join(["---"] * (len(pred_labels) + 1)) + "|")
    for gt in ["AI", "Real"]:
        row = [str(metrics["confusion"].get(gt, {}).get(p, 0)) for p in pred_labels]
        lines.append(f"| **{gt}** | " + " | ".join(row) + " |")
    lines.append("")

    # AI Likelihood distribution
    lines.append("## AI Likelihood Distribution")
    lines.append("")
    ai_ai = metrics["ai_likelihoods_ai"]
    ai_real = metrics["ai_likelihoods_real"]
    if ai_ai:
        lines.append(f"- **AI images**: mean {np.mean(ai_ai):.1f}%, median {np.median(ai_ai):.1f}%, std {np.std(ai_ai):.1f}%")
    if ai_real:
        lines.append(f"- **Real images**: mean {np.mean(ai_real):.1f}%, median {np.median(ai_real):.1f}%, std {np.std(ai_real):.1f}%")
    if ai_ai and ai_real:
        separation = abs(np.mean(ai_ai) - np.mean(ai_real))
        quality = "excellent" if separation > 40 else "good" if separation > 25 else "moderate" if separation > 15 else "poor"
        lines.append(f"- **Separation**: {separation:.1f}pp ({quality})")
    lines.append("")

    # Confidence analysis
    lines.append("## Confidence Analysis")
    lines.append("")
    if metrics["confidence_correct"]:
        lines.append(f"- **Correct predictions**: mean confidence {np.mean(metrics['confidence_correct']):.1f}%")
    if metrics["confidence_incorrect"]:
        lines.append(f"- **Incorrect predictions**: mean confidence {np.mean(metrics['confidence_incorrect']):.1f}%")
    lines.append("")

    # Per-detector accuracy
    lines.append("## Per-Detector Accuracy")
    lines.append("")
    lines.append("| Detector | Correct Direction | Total Directional | Accuracy |")
    lines.append("|----------|------------------|-------------------|----------|")
    det_items = sorted(
        metrics["per_detector"].items(),
        key=lambda x: x[1]["correct"] / max(x[1]["total"], 1),
        reverse=True,
    )
    for det_name, det_data in det_items:
        total = det_data["total"]
        correct = det_data["correct"]
        acc = correct / total * 100 if total else 0
        lines.append(f"| {det_name} | {correct} | {total} | {acc:.1f}% |")
    lines.append("")

    # Adversarial robustness
    if adversarial_results:
        lines.append("## Adversarial Robustness")
        lines.append("")
        lines.append("Tests whether the verdict remains stable after image degradation.")
        lines.append("")
        lines.append("| Perturbation | Tested | Verdict Unchanged | Stability |")
        lines.append("|-------------|--------|-------------------|-----------|")
        for name, data in adversarial_results.items():
            total = data["total"]
            stable = data["stable"]
            pct = stable / total * 100 if total else 0
            quality = "🟢" if pct >= 80 else "🟡" if pct >= 60 else "🔴"
            lines.append(f"| {name} | {total} | {stable} ({pct:.0f}%) | {quality} |")
        lines.append("")

    # Footer
    lines.append("---")
    lines.append(f"*Report generated by Media Authenticity Engine evaluation framework.*")
    lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Media Forensics Evaluation Dashboard")
    parser.add_argument("--dataset", required=True, help="Path to test dataset (must contain REAL/ and FAKE/ subdirs)")
    parser.add_argument("--limit", type=int, default=None, help="Max images per class (for speed)")
    parser.add_argument("--no-adversarial", action="store_true", help="Skip adversarial robustness tests")
    parser.add_argument("--adversarial-count", type=int, default=10, help="Images per class for adversarial tests")
    parser.add_argument("--output", default="evaluation_report.md", help="Output report path")
    parser.add_argument("--workers", type=int, default=1, help="Parallel workers (1=serial, safer for GPU)")
    args = parser.parse_args()

    dataset_path = args.dataset
    print(f"=" * 60)
    print(f"MEDIA FORENSICS — EVALUATION DASHBOARD")
    print(f"=" * 60)
    print(f"Dataset: {dataset_path}")

    # Collect images
    samples = collect_images(dataset_path, args.limit)
    n_ai = sum(1 for _, l in samples if l == "ai")
    n_real = sum(1 for _, l in samples if l == "real")
    print(f"Images: {len(samples)} total ({n_ai} AI, {n_real} real)")
    print(f"Detectors: {len(DETECTORS)}")
    print()

    # Run pipeline
    results = []
    start = time.time()

    for i, (path, label) in enumerate(samples):
        pct = (i + 1) / len(samples) * 100
        print(f"\r  [{i+1}/{len(samples)}] ({pct:.0f}%) Analyzing: {Path(path).name[:40]}...", end="", flush=True)
        try:
            result = analyze_single(path)
            result["ground_truth"] = label
            result["path"] = path
            results.append(result)
        except Exception as e:
            print(f"\n  ERROR on {path}: {e}")

    elapsed = time.time() - start
    print(f"\n\nPipeline complete: {len(results)} images in {elapsed:.1f}s\n")

    # Compute metrics
    metrics = compute_metrics(results)
    print(f"  Accuracy:  {metrics['accuracy']*100:.1f}%")
    print(f"  Precision: {metrics['precision']*100:.1f}%")
    print(f"  Recall:    {metrics['recall']*100:.1f}%")
    print(f"  F1:        {metrics['f1']*100:.1f}%")

    # Adversarial robustness
    adversarial_results = None
    if not args.no_adversarial:
        print(f"\n{'='*60}")
        print("ADVERSARIAL ROBUSTNESS TESTS")
        print(f"{'='*60}")

        # Pick a subset for adversarial testing
        adv_count = args.adversarial_count
        adv_samples = []
        ai_samples = [r for r in results if r["ground_truth"] == "ai"][:adv_count]
        real_samples = [r for r in results if r["ground_truth"] == "real"][:adv_count]
        adv_samples = ai_samples + real_samples

        perturbations = {
            "JPEG Q50": apply_jpeg_compression,
            "Resize 50%": apply_resize,
            "Blur sigma=1.5": apply_blur,
        }

        adversarial_results = {}
        for pert_name, pert_fn in perturbations.items():
            stable = 0
            total = 0
            print(f"\n  Testing: {pert_name}")
            for r in adv_samples:
                try:
                    perturbed_path = pert_fn(r["path"])
                    perturbed_result = analyze_single(perturbed_path)
                    if perturbed_result["verdict"] == r["verdict"]:
                        stable += 1
                    total += 1
                    # Clean up temp file
                    try:
                        os.unlink(perturbed_path)
                    except Exception:
                        pass
                    print(f"\r    [{total}/{len(adv_samples)}]", end="", flush=True)
                except Exception as e:
                    print(f"\n    ERROR: {e}")
            adversarial_results[pert_name] = {"total": total, "stable": stable}
            pct = stable / total * 100 if total else 0
            print(f" — {pct:.0f}% stable")

    # Generate report
    dataset_name = str(Path(dataset_path).resolve())
    report_md = generate_report(metrics, dataset_name, elapsed, adversarial_results)

    output_path = Path(args.output)
    output_path.write_text(report_md, encoding="utf-8")
    print(f"\n{'='*60}")
    print(f"Report saved to: {output_path.resolve()}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
