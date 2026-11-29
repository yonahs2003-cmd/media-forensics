"""
Phase 7 (extension) — Lighting Consistency Analysis.

Analyzes lighting/illumination patterns across the image to detect
inconsistencies that may indicate compositing or AI generation:

  1. Shadow Direction Estimation:
     - Detects strong edges/gradients and estimates dominant light direction
     - Inconsistent shadow directions across regions suggest compositing

  2. Illumination Map Analysis:
     - Builds a low-frequency illumination map (downscaled + blurred)
     - Analyzes spatial distribution of brightness
     - Unnatural illumination gradients can indicate AI generation or editing

  3. Highlight/Specular Analysis:
     - Detects specular highlights (very bright spots)
     - Analyzes their spatial consistency and distribution
     - AI-generated images often have inconsistent or missing specular highlights

  4. Regional Brightness Consistency:
     - Divides image into quadrants and compares brightness statistics
     - Large unexpected differences can indicate compositing from
       images taken under different lighting conditions
"""

from __future__ import annotations
import numpy as np
import cv2

from .base import Detector, Evidence
from logger import get_logger

log = get_logger("lighting")


def _estimate_light_direction(gray: np.ndarray) -> dict:
    """
    Estimate dominant light direction from gradient analysis.

    Uses Sobel gradients to find the dominant direction of brightness
    transitions (shadows → lit areas). The gradient histogram reveals
    the primary illumination angle.
    """
    # Compute gradients
    grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=5)
    grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=5)

    # Compute gradient magnitude and angle
    magnitude = np.sqrt(grad_x**2 + grad_y**2)
    angles = np.arctan2(grad_y, grad_x) * (180.0 / np.pi)  # -180 to 180

    # Only consider strong gradients (top 30% by magnitude)
    threshold = np.percentile(magnitude, 70)
    strong_mask = magnitude > threshold

    if np.sum(strong_mask) < 100:
        return {"dominant_angle": 0.0, "consistency": 0.0, "strong_gradients": 0}

    strong_angles = angles[strong_mask]
    strong_mags = magnitude[strong_mask]

    # Weighted circular mean of gradient angles
    # Convert to radians for circular statistics
    rad_angles = np.deg2rad(strong_angles)
    weighted_sin = np.sum(strong_mags * np.sin(rad_angles))
    weighted_cos = np.sum(strong_mags * np.cos(rad_angles))
    dominant_angle = float(np.rad2deg(np.arctan2(weighted_sin, weighted_cos)))

    # Consistency: how concentrated are gradients around the dominant direction
    # High consistency = single light source, low = diffuse/multi-source
    angle_diffs = np.abs(strong_angles - dominant_angle)
    angle_diffs = np.minimum(angle_diffs, 360 - angle_diffs)
    consistency = float(1.0 - np.std(angle_diffs) / 180.0)
    consistency = max(0.0, min(1.0, consistency))

    return {
        "dominant_angle": round(dominant_angle, 2),
        "consistency": round(consistency, 4),
        "strong_gradients": int(np.sum(strong_mask)),
    }


def _analyze_illumination_map(gray: np.ndarray) -> dict:
    """
    Analyze the low-frequency illumination map.

    Method: heavily blur the grayscale image to extract the illumination
    component (removing texture detail). Analyze the spatial distribution
    of this map for naturalness.
    """
    h, w = gray.shape

    # Create illumination map via heavy Gaussian blur
    ksize = max(31, min(h, w) // 4) | 1  # ensure odd
    illum_map = cv2.GaussianBlur(gray.astype(np.float64), (ksize, ksize), 0)

    # Normalize to 0-1 range
    imin = illum_map.min()
    imax = illum_map.max()
    if imax - imin < 1e-6:
        return {"range": 0.0, "gradient_smoothness": 1.0, "symmetry": 1.0}

    illum_norm = (illum_map - imin) / (imax - imin)

    # Dynamic range of illumination
    illum_range = float(imax - imin)

    # Gradient smoothness: natural lighting has smooth gradients
    grad_x = cv2.Sobel(illum_norm, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(illum_norm, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.sqrt(grad_x**2 + grad_y**2)

    # Smoothness: low gradient magnitude std relative to mean = smooth
    grad_mean = grad_mag.mean()
    grad_std = grad_mag.std()
    if grad_mean > 1e-9:
        smoothness = float(1.0 - min(1.0, grad_std / grad_mean))
    else:
        smoothness = 1.0

    # Left-right symmetry of illumination (natural scenes are often asymmetric)
    mid = w // 2
    left_mean = float(illum_norm[:, :mid].mean())
    right_mean = float(illum_norm[:, mid:].mean())
    lr_diff = abs(left_mean - right_mean)

    # Top-bottom symmetry
    mid_h = h // 2
    top_mean = float(illum_norm[:mid_h, :].mean())
    bottom_mean = float(illum_norm[mid_h:, :].mean())
    tb_diff = abs(top_mean - bottom_mean)

    return {
        "range": round(illum_range, 2),
        "gradient_smoothness": round(smoothness, 4),
        "lr_difference": round(lr_diff, 4),
        "tb_difference": round(tb_diff, 4),
        "left_mean": round(left_mean, 4),
        "right_mean": round(right_mean, 4),
        "top_mean": round(top_mean, 4),
        "bottom_mean": round(bottom_mean, 4),
    }


def _analyze_specular_highlights(gray: np.ndarray) -> dict:
    """
    Analyze specular highlights — very bright spots caused by light reflections.

    Real photos with glossy surfaces have characteristic specular highlight
    patterns. AI-generated images often have inconsistent or physically
    implausible highlight distributions.
    """
    h, w = gray.shape

    # Detect bright spots (top 2% brightness)
    threshold = np.percentile(gray, 98)
    highlight_mask = gray >= threshold

    highlight_pixels = int(np.sum(highlight_mask))
    highlight_fraction = highlight_pixels / (h * w)

    if highlight_pixels < 10:
        return {
            "highlight_fraction": round(highlight_fraction, 6),
            "highlight_clusters": 0,
            "mean_cluster_size": 0.0,
        }

    # Find connected components (clusters) of highlights
    highlight_binary = highlight_mask.astype(np.uint8) * 255
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        highlight_binary, connectivity=8
    )

    # Exclude background label (0)
    cluster_sizes = stats[1:, cv2.CC_STAT_AREA] if num_labels > 1 else np.array([])
    n_clusters = len(cluster_sizes)

    if n_clusters == 0:
        return {
            "highlight_fraction": round(highlight_fraction, 6),
            "highlight_clusters": 0,
            "mean_cluster_size": 0.0,
        }

    mean_cluster_size = float(np.mean(cluster_sizes))
    max_cluster_size = float(np.max(cluster_sizes))

    # Cluster size variance — very uniform clusters are unusual (natural highlights vary)
    if n_clusters > 2:
        cluster_cv = float(np.std(cluster_sizes) / (np.mean(cluster_sizes) + 1e-9))
    else:
        cluster_cv = 0.0

    return {
        "highlight_fraction": round(highlight_fraction, 6),
        "highlight_clusters": n_clusters,
        "mean_cluster_size": round(mean_cluster_size, 2),
        "max_cluster_size": round(max_cluster_size, 2),
        "cluster_size_cv": round(cluster_cv, 4),
    }


def _regional_brightness_consistency(gray: np.ndarray, grid: int = 3) -> dict:
    """
    Check brightness consistency across a grid of regions.

    Different lighting conditions in different regions can indicate compositing.
    """
    h, w = gray.shape
    cell_h = h // grid
    cell_w = w // grid

    if cell_h < 8 or cell_w < 8:
        return {"brightness_cv": 0.0, "contrast_cv": 0.0, "overall_mean_brightness": 0.0, "regions": []}

    region_means = []
    region_stds = []
    regions = []

    for r in range(grid):
        for c in range(grid):
            cell = gray[r * cell_h:(r + 1) * cell_h, c * cell_w:(c + 1) * cell_w]
            mean_val = float(np.mean(cell))
            std_val = float(np.std(cell))
            region_means.append(mean_val)
            region_stds.append(std_val)
            regions.append({
                "row": r, "col": c,
                "mean": round(mean_val, 2),
                "std": round(std_val, 2),
            })

    overall_mean = np.mean(region_means)
    brightness_cv = float(np.std(region_means) / (overall_mean + 1e-9))

    # Contrast consistency: check if local contrast varies too much across regions
    contrast_cv = float(np.std(region_stds) / (np.mean(region_stds) + 1e-9))

    return {
        "brightness_cv": round(brightness_cv, 4),
        "contrast_cv": round(contrast_cv, 4),
        "overall_mean_brightness": round(float(overall_mean), 2),
        "regions": regions,
    }


class LightingDetector(Detector):
    name = "lighting"

    def analyze(self, image_path: str) -> list[Evidence]:
        evidence: list[Evidence] = []

        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return [Evidence(
                detector=self.name,
                finding="read_error",
                description="Could not decode image for lighting analysis.",
                severity="low",
                confidence=1.0,
                direction="neutral",
            )]

        # Downscale for speed
        max_dim = 1024
        h, w = img.shape
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            img = cv2.resize(img, (int(w * scale), int(h * scale)))

        # ── 1. Light direction estimation ──
        light_dir = _estimate_light_direction(img)

        if light_dir["strong_gradients"] > 100:
            consistency = light_dir["consistency"]
            if consistency < 0.35:
                evidence.append(Evidence(
                    detector=self.name,
                    finding="inconsistent_light_direction",
                    description=(
                        f"Light direction analysis shows low consistency "
                        f"({consistency:.2f}). Gradient directions are scattered, "
                        f"which may indicate multiple light sources, compositing "
                        f"from images with different lighting, or certain AI "
                        f"generation artifacts."
                    ),
                    severity="medium",
                    confidence=0.45,
                    direction="toward_ai",
                    details=light_dir,
                ))
            elif consistency > 0.70:
                evidence.append(Evidence(
                    detector=self.name,
                    finding="consistent_light_direction",
                    description=(
                        f"Light direction is highly consistent "
                        f"(consistency={consistency:.2f}, dominant angle="
                        f"{light_dir['dominant_angle']:.0f}°). Single dominant "
                        f"light source detected, consistent with natural photography."
                    ),
                    severity="low",
                    confidence=0.40,
                    direction="toward_real",
                    details=light_dir,
                ))
            else:
                evidence.append(Evidence(
                    detector=self.name,
                    finding="moderate_light_consistency",
                    description=(
                        f"Moderate light direction consistency ({consistency:.2f}). "
                        f"Within normal range for both photographs and AI-generated images."
                    ),
                    severity="low",
                    confidence=0.25,
                    direction="neutral",
                    details=light_dir,
                ))

        # ── 2. Illumination map analysis ──
        illum = _analyze_illumination_map(img)

        # Very flat illumination (no gradient) can indicate AI generation or studio photos
        if illum["range"] < 30:
            evidence.append(Evidence(
                detector=self.name,
                finding="flat_illumination",
                description=(
                    f"Very flat/uniform illumination detected (range={illum['range']:.0f}). "
                    f"The image has minimal brightness variation across its area. This can "
                    f"indicate AI generation (many generators produce evenly-lit scenes) "
                    f"or controlled studio lighting."
                ),
                severity="low",
                confidence=0.35,
                direction="toward_ai",
                details=illum,
            ))

        # ── 3. Specular highlight analysis ──
        spec = _analyze_specular_highlights(img)

        if spec["highlight_clusters"] > 0:
            # Many tiny uniform clusters = potentially artificial
            if spec["highlight_clusters"] > 20 and spec.get("cluster_size_cv", 1.0) < 0.3:
                evidence.append(Evidence(
                    detector=self.name,
                    finding="uniform_specular_highlights",
                    description=(
                        f"Specular highlights appear unusually uniform "
                        f"({spec['highlight_clusters']} clusters with CV="
                        f"{spec.get('cluster_size_cv', 0):.2f}). Natural specular "
                        f"reflections typically vary in size and intensity. "
                        f"Uniform patterns can indicate AI generation."
                    ),
                    severity="low",
                    confidence=0.40,
                    direction="toward_ai",
                    details=spec,
                ))

        # ── 4. Regional brightness consistency ──
        regional = _regional_brightness_consistency(img, grid=3)
        brightness_cv = regional["brightness_cv"]
        contrast_cv = regional["contrast_cv"]

        if contrast_cv > 0.5:
            evidence.append(Evidence(
                detector=self.name,
                finding="inconsistent_regional_contrast",
                description=(
                    f"Regional contrast varies significantly across the image "
                    f"(contrast CV={contrast_cv:.2f}). Different areas of the image "
                    f"have very different levels of local contrast, which can indicate "
                    f"compositing from multiple source images with different "
                    f"lighting/processing."
                ),
                severity="medium",
                confidence=min(0.55, 0.30 + contrast_cv * 0.3),
                direction="neutral",  # Compositing / contrast adjustment is editing evidence, not AI generation
                details=regional,
            ))

        # If no specific findings, provide a neutral summary
        if not evidence:
            evidence.append(Evidence(
                detector=self.name,
                finding="lighting_analysis_neutral",
                description=(
                    "Lighting analysis did not reveal significant inconsistencies. "
                    "Light direction, illumination gradients, specular highlights, "
                    "and regional brightness are within normal ranges."
                ),
                severity="low",
                confidence=0.30,
                direction="neutral",
                details={
                    "light_direction": light_dir,
                    "illumination": illum,
                    "specular": spec,
                    "regional_brightness": {
                        "brightness_cv": brightness_cv,
                        "contrast_cv": contrast_cv,
                    },
                },
            ))

        return evidence
