"""
Phase 5 (extension) — Noise Residual Analysis.

Extracts the noise residual (image minus denoised version) and analyzes
its statistical properties. Real camera sensors produce characteristic
noise with specific statistical distributions (approximately Gaussian,
spatially consistent). AI-generated images tend to have:

  - Abnormally low noise variance (over-smoothed)
  - Non-Gaussian noise distribution (unusual kurtosis)
  - Spatially inconsistent noise (some regions denoised, others not)

This detector bridges toward future PRNU/sensor fingerprinting (Phase 6)
by establishing the noise extraction pipeline.

Noise extraction method:
  1. Convert to grayscale float
  2. Apply bilateral or median filter (edge-preserving denoising)
  3. Residual = original - denoised
  4. Analyze residual statistics globally and per-region

Evidence produced (not verdicts):
  - noise_residual_statistics: global noise profile
  - noise_spatial_inconsistency: regional variance mismatch (if detected)
"""

from __future__ import annotations
import numpy as np
import cv2
from pathlib import Path
from .base import Detector, Evidence
from logger import get_logger

log = get_logger("noise_residual")

# Whether scipy is available for advanced statistics
_HAS_SCIPY = True
try:
    from scipy import stats as sp_stats
    from scipy.stats import kurtosis as _scipy_kurtosis
except ImportError:
    _HAS_SCIPY = False
    sp_stats = None  # type: ignore
    log.warning("scipy not available — noise residual detector will use basic statistics only")


def _extract_noise_residual(gray: np.ndarray) -> np.ndarray:
    """
    Extract noise residual using median filter (robust edge-preserving denoiser).

    Median filter preserves edges better than Gaussian blur, making the
    residual a cleaner estimate of sensor noise vs. image content.
    """
    denoised = cv2.medianBlur(gray, 3)
    residual = gray.astype(np.float64) - denoised.astype(np.float64)
    return residual


def _compute_global_stats(residual: np.ndarray) -> dict:
    """Compute global statistical properties of the noise residual."""
    flat = residual.flatten()

    stats = {
        "mean": float(np.mean(flat)),
        "std": float(np.std(flat)),
        "variance": float(np.var(flat)),
        "min": float(np.min(flat)),
        "max": float(np.max(flat)),
        "median": float(np.median(flat)),
        "mean_abs": float(np.mean(np.abs(flat))),
    }

    # Kurtosis: Gaussian noise has kurtosis ≈ 0 (excess kurtosis).
    # AI-generated images often have kurtosis significantly different from 0.
    if _HAS_SCIPY:
        stats["kurtosis"] = float(_scipy_kurtosis(flat, fisher=True))  # excess kurtosis
        stats["skewness"] = float(sp_stats.skew(flat))
    else:
        # Manual excess kurtosis calculation
        n = len(flat)
        if n > 4 and stats["std"] > 1e-9:
            centered = flat - stats["mean"]
            m4 = np.mean(centered ** 4)
            m2 = np.mean(centered ** 2)
            stats["kurtosis"] = float(m4 / (m2 ** 2) - 3.0)
            m3 = np.mean(centered ** 3)
            stats["skewness"] = float(m3 / (m2 ** 1.5))
        else:
            stats["kurtosis"] = 0.0
            stats["skewness"] = 0.0

    return stats


def _compute_regional_stats(residual: np.ndarray, grid_size: int = 4) -> list[dict]:
    """
    Compute noise statistics per grid region.

    Spatially inconsistent noise (high variance in some regions, low in others)
    can indicate compositing, local editing, or AI generation artifacts.
    """
    h, w = residual.shape
    cell_h = h // grid_size
    cell_w = w // grid_size

    if cell_h < 4 or cell_w < 4:
        return []

    regions = []
    for r in range(grid_size):
        for c in range(grid_size):
            cell = residual[r * cell_h:(r + 1) * cell_h, c * cell_w:(c + 1) * cell_w]
            cell_flat = cell.flatten()
            regions.append({
                "row": r,
                "col": c,
                "std": float(np.std(cell_flat)),
                "variance": float(np.var(cell_flat)),
                "mean_abs": float(np.mean(np.abs(cell_flat))),
            })

    return regions


def _detect_spatial_inconsistency(regions: list[dict]) -> tuple[bool, float, list[dict]]:
    """
    Detect if noise variance is spatially inconsistent across the image.

    Returns (is_inconsistent, inconsistency_score, outlier_regions).

    Method: compute coefficient of variation of regional std values.
    High CV means some regions are much noisier than others.
    """
    if len(regions) < 4:
        return False, 0.0, []

    stds = [r["std"] for r in regions]
    mean_std = np.mean(stds)
    std_of_stds = np.std(stds)

    if mean_std < 1e-9:
        return False, 0.0, []

    # Coefficient of variation of regional noise levels
    cv = float(std_of_stds / mean_std)

    # Find outlier regions (z-score > 1.5 from the mean)
    outliers = []
    for r in regions:
        if std_of_stds > 1e-9:
            z = abs(r["std"] - mean_std) / std_of_stds
            if z > 1.5:
                outliers.append({**r, "z_score": round(z, 2)})

    # Threshold: CV > 0.35 indicates meaningful spatial inconsistency
    is_inconsistent = cv > 0.35 and len(outliers) >= 2

    return is_inconsistent, cv, outliers


class NoiseResidualDetector(Detector):
    name = "noise_residual"

    def analyze(self, image_path: str, original_filename: str | None = None) -> list[Evidence]:
        evidence: list[Evidence] = []

        # Load image as grayscale
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return [Evidence(
                detector=self.name,
                finding="read_error",
                description="Could not decode image for noise residual analysis.",
                severity="low",
                confidence=1.0,
                direction="neutral",
            )]

        # Downscale very large images for speed
        max_dim = 1024
        h, w = img.shape
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            img = cv2.resize(img, (int(w * scale), int(h * scale)))

        # ── Step 1: Extract noise residual ──
        residual = _extract_noise_residual(img)

        # ── Step 2: Global statistics ──
        global_stats = _compute_global_stats(residual)

        # ── Step 3: Classify noise profile ──
        noise_std = global_stats["std"]
        noise_kurtosis = global_stats["kurtosis"]
        noise_mean_abs = global_stats["mean_abs"]

        # Thresholds calibrated against typical camera noise vs AI outputs:
        #
        # Real camera photos (uncompressed): std typically 3-15
        # Real camera photos (JPEG compressed): std typically 2-8
        # AI-generated (diffusion): std typically 0.5-3 (over-smoothed)
        # AI-generated (GAN): std typically 1-4 (more variable)
        #
        # Kurtosis:
        # Gaussian noise (real sensors): kurtosis ≈ 0 (excess)
        # AI noise patterns: kurtosis often > 3 or < -1 (non-Gaussian)

        # Context detection for media format
        fn_lower = (original_filename or Path(image_path).name).lower()
        is_jpeg = fn_lower.endswith((".jpg", ".jpeg"))
        is_screenshot = any(s in fn_lower for s in ["screenshot", "screen_shot", "screen shot", "snip"])

        # Noise level assessment
        if noise_std < 0.8:
            if is_jpeg:
                level_direction = "neutral"
                level_confidence = 0.30
                level_description = (
                    f"Low noise residual (std={noise_std:.2f}). Consistent with mobile ISP "
                    "denoising or social-media JPEG compression."
                )
            elif is_screenshot:
                level_direction = "neutral"
                level_confidence = 0.30
                level_description = (
                    f"Low noise residual (std={noise_std:.2f}). Expected for digital screen capture / UI graphics."
                )
            else:
                level_direction = "toward_ai"
                level_confidence = 0.35
                level_description = (
                    f"Extremely low noise residual (std={noise_std:.2f}). Unusually smooth for a "
                    "non-compressed photographic capture, characteristic of synthetic generation."
                )
            level_severity = "low"
        elif noise_std > 10.0:
            level_direction = "toward_real"
            level_confidence = 0.50
            level_description = (
                f"High noise residual (std={noise_std:.2f}). Rich sensor noise "
                "pattern consistent with natural camera capture."
            )
            level_severity = "low"
        else:
            level_direction = "neutral"
            level_confidence = 0.25
            level_description = (
                f"Moderate noise residual (std={noise_std:.2f}). Within the normal "
                "range for photographic images, compressed media, and synthetic generators."
            )
            level_severity = "low"

        # Kurtosis assessment (separate evidence)
        kurtosis_note = ""
        if abs(noise_kurtosis) > 5.0:
            if is_jpeg:
                kurtosis_direction = "neutral"
                kurtosis_confidence = 0.20
                kurtosis_note = (
                    f"Elevated noise kurtosis ({noise_kurtosis:.2f}) consistent with standard JPEG 8x8 DCT block quantization."
                )
            elif is_screenshot:
                kurtosis_direction = "neutral"
                kurtosis_confidence = 0.20
                kurtosis_note = (
                    f"Non-Gaussian noise distribution ({noise_kurtosis:.2f}) typical of flat digital UI panels and vector graphics in screenshots."
                )
            else:
                kurtosis_direction = "toward_ai"
                kurtosis_confidence = 0.35
                kurtosis_note = (
                    f"Non-Gaussian noise distribution (excess kurtosis={noise_kurtosis:.2f}). "
                    "Natural camera sensor noise is approximately Gaussian (kurtosis ≈ 0). "
                    "Highly non-Gaussian residuals in uncompressed photos can indicate synthetic generation."
                )
        elif abs(noise_kurtosis) < 1.5 and noise_std > 2.0:
            kurtosis_direction = "toward_real"
            kurtosis_confidence = 0.40
            kurtosis_note = (
                f"Near-Gaussian noise distribution (excess kurtosis={noise_kurtosis:.2f}). "
                "Consistent with natural camera sensor noise characteristics."
            )
        else:
            kurtosis_direction = "neutral"
            kurtosis_confidence = 0.20
            kurtosis_note = ""

        evidence.append(Evidence(
            detector=self.name,
            finding="noise_residual_statistics",
            description=level_description,
            severity=level_severity,
            confidence=level_confidence,
            direction=level_direction,
            details={
                "noise_std": round(noise_std, 4),
                "noise_variance": round(global_stats["variance"], 4),
                "noise_mean_abs": round(noise_mean_abs, 4),
                "noise_kurtosis": round(noise_kurtosis, 4),
                "noise_skewness": round(global_stats["skewness"], 4),
                "denoising_method": "median_3x3",
            },
        ))

        # Add kurtosis evidence if noteworthy
        if kurtosis_note:
            evidence.append(Evidence(
                detector=self.name,
                finding="noise_distribution_analysis",
                description=kurtosis_note,
                severity="low",
                confidence=kurtosis_confidence,
                direction=kurtosis_direction,
                details={
                    "kurtosis": round(noise_kurtosis, 4),
                    "skewness": round(global_stats["skewness"], 4),
                    "noise_std": round(noise_std, 4),
                },
            ))

        # ── Step 4: Spatial consistency analysis ──
        regions = _compute_regional_stats(residual, grid_size=4)
        if regions:
            is_inconsistent, cv_score, outliers = _detect_spatial_inconsistency(regions)

            if is_inconsistent:
                outlier_labels = [
                    f"row {o['row']+1}/4, col {o['col']+1}/4 (z={o['z_score']:.1f})"
                    for o in outliers[:4]
                ]
                evidence.append(Evidence(
                    detector=self.name,
                    finding="noise_spatial_inconsistency",
                    description=(
                        f"Spatially inconsistent noise detected (CV={cv_score:.2f}, "
                        f"{len(outliers)} outlier region(s): {', '.join(outlier_labels)}). "
                        "Different noise levels across the image can indicate compositing, "
                        "localized editing, inpainting, or splicing from multiple sources."
                    ),
                    severity="medium",
                    confidence=min(0.70, 0.35 + cv_score * 0.5),
                    direction="neutral",
                    details={
                        "coefficient_of_variation": round(cv_score, 4),
                        "outlier_count": len(outliers),
                        "outlier_regions": outliers,
                        "all_regions": regions,
                    },
                ))

        return evidence
