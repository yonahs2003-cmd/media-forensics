"""
Phase 2 — Baseline AI detector — PLACEHOLDER.

IMPORTANT / HONESTY NOTE:
This is NOT a trained AI-image classifier. Building a real one requires:
  - a labeled dataset of thousands of real vs AI images across multiple
    generators (project notes section 7-8)
  - GPU time to fine-tune a pretrained backbone (EfficientNet/ConvNeXt/ViT)
  - a held-out generalization test set (unseen generators)
None of that exists yet in this environment.

What this file DOES do: implement the exact same Detector interface your
real model will use, so the rest of the pipeline (evidence schema,
aggregator, API, frontend) never has to change when you plug in a real
model later. It produces a rough heuristic score from noise-residual
statistics purely so the end-to-end demo has something to show — treat
its output as illustrative only, and replace `_placeholder_score()` with
a real model call (see README "Next steps") before using this on
anything that matters.
"""

from __future__ import annotations
import numpy as np
import cv2

from .base import Detector, Evidence


def _noise_residual_stats(image_path: str) -> dict:
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return {}
    img = img.astype(np.float32)
    blurred = cv2.GaussianBlur(img, (3, 3), 0)
    residual = img - blurred
    return {
        "residual_std": float(residual.std()),
        "residual_mean_abs": float(np.abs(residual).mean()),
    }


def _placeholder_score(stats: dict) -> float:
    """Toy heuristic: very low sensor-noise residual sometimes correlates
    with over-smoothed synthetic images, but this is FAR too weak to be
    a real detector — it exists only to exercise the pipeline end-to-end.
    """
    if not stats:
        return 0.5
    residual_std = stats.get("residual_std", 5.0)
    # Map roughly: low noise -> higher "AI-ish" score, clipped to [0.1, 0.9]
    score = 1.0 - min(residual_std / 12.0, 1.0)
    return max(0.1, min(0.9, score))


class PlaceholderAIDetector(Detector):
    name = "ai_model"

    def analyze(self, image_path: str) -> list[Evidence]:
        stats = _noise_residual_stats(image_path)
        score = _placeholder_score(stats)

        direction = "toward_ai" if score > 0.5 else "toward_real"
        severity = "high" if abs(score - 0.5) > 0.3 else "medium"

        return [Evidence(
            detector=self.name,
            finding="placeholder_noise_heuristic",
            description=(
                f"[PLACEHOLDER MODEL] Noise-residual heuristic score: {score:.2f}. "
                "This is NOT a trained classifier — it is a stand-in so the "
                "pipeline runs end-to-end. Replace with a fine-tuned "
                "EfficientNet/ConvNeXt/ViT classifier before relying on this."
            ),
            severity=severity,
            confidence=0.3,  # deliberately low — it's a placeholder
            direction=direction,
            details=stats,
        )]
