"""
Phase 8 — Face Forensics Detector.

Implements face detection (using YuNet ONNX or YCbCr skin-segmentation fallback)
and face texture analysis.
AI-generated faces (especially GANs or diffusion-based deepfakes) often have
unnatural skin smoothing or blending artifacts along facial boundaries, which
can be identified via frequency and edge analysis of localized face crops.
"""

from __future__ import annotations
import os
import urllib.request
from pathlib import Path
import numpy as np
import cv2

from logger import get_logger
from .base import Detector, Evidence

log = get_logger("face")

YUNET_MODEL_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "face_detection_yunet.onnx"

# Global flag to track YuNet model presence
_YUNET_LOADED = False
_YUNET_DETECTOR = None

def _try_download_yunet() -> bool:
    """Attempts to download the YuNet model with a short timeout. Returns True if available."""
    global _YUNET_LOADED, _YUNET_DETECTOR
    if _YUNET_LOADED:
        return True

    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 10000:
        _YUNET_LOADED = True
        return True

    try:
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        # Delete if it exists but is corrupted/pointer
        if MODEL_PATH.exists():
            MODEL_PATH.unlink()
        # Short timeout to avoid hanging if offline or slow
        req = urllib.request.Request(YUNET_MODEL_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as response:
            with open(MODEL_PATH, "wb") as out_file:
                out_file.write(response.read())
        _YUNET_LOADED = True
        return True
    except Exception as e:
        log.warning(f"Could not download YuNet model for Face Forensics ({e}). Falling back to skin segmentation.")
        return False


def _detect_faces_yunet(img: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Detects faces using YuNet ONNX model."""
    global _YUNET_DETECTOR
    if not _try_download_yunet():
        return []

    h, w = img.shape[:2]
    try:
        # YuNet expects specific dimensions, (320, 320) is standard for lightweight detection
        if _YUNET_DETECTOR is None:
            # We instantiate once with default target sizes, we can set them on detection time
            _YUNET_DETECTOR = cv2.FaceDetectorYN_create(str(MODEL_PATH), "", (320, 320))
        
        # Set input size matching the image
        _YUNET_DETECTOR.setInputSize((w, h))
        _, faces = _YUNET_DETECTOR.detect(img)
        
        results = []
        if faces is not None:
            for face in faces:
                # face contains [x, y, w, h, x_re, y_re, ...]
                fx, fy, fw, fh = map(int, face[:4])
                # Ensure within bounds
                fx = max(0, fx)
                fy = max(0, fy)
                fw = min(fw, w - fx)
                fh = min(fh, h - fy)
                if fw > 10 and fh > 10:
                    results.append((fx, fy, fw, fh))
        return results
    except Exception as e:
        log.warning(f"YuNet face detection failed: {e}")
        return []


def _detect_faces_skin_fallback(img: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Segments skin regions using YCbCr thresholds as a fallback face-region isolator."""
    h, w = img.shape[:2]
    # Convert to YCbCr
    ycbcr = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    
    # Standard YCbCr skin bounds: Y (0-255), Cr (133-173), Cb (77-127)
    lower_skin = np.array([0, 133, 77], dtype=np.uint8)
    upper_skin = np.array([255, 173, 127], dtype=np.uint8)
    
    mask = cv2.inRange(ycbcr, lower_skin, upper_skin)
    
    # Morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    results = []
    for c in contours:
        area = cv2.contourArea(c)
        # Filter by minimum area relative to image dimensions
        if area > (h * w * 0.01): # Skin region represents at least 1% of the image
            x, y, w_box, h_box = cv2.boundingRect(c)
            # Filter aspect ratio to resemble faces (approx square to tall rectangle)
            ratio = w_box / h_box if h_box > 0 else 0
            if 0.4 < ratio < 1.6:
                results.append((x, y, w_box, h_box))
    return results


def _analyze_face_regions(gray_face: np.ndarray, color_face: np.ndarray) -> dict:
    """
    Analyze specific facial sub-regions for deepfake artifacts.

    AI-generated faces often show:
    - Inconsistent detail levels: smooth skin but artifacts around eyes/teeth
    - Unnatural symmetry in texture quality
    - Blurred or distorted ear/hairline boundaries
    """
    h, w = gray_face.shape
    if h < 120 or w < 120:
        return {"analyzable": False}

    regions = {
        "forehead":  gray_face[0:h//3, w//4:3*w//4],
        "left_eye":  gray_face[h//4:h//2, 0:w//2],
        "right_eye": gray_face[h//4:h//2, w//2:w],
        "nose":      gray_face[h//3:2*h//3, w//3:2*w//3],
        "mouth":     gray_face[2*h//3:h, w//4:3*w//4],
    }

    region_stats = {}
    sharpness_values = []

    for name, region in regions.items():
        if region.size < 100:
            continue
        lap_var = float(cv2.Laplacian(region, cv2.CV_64F).var())
        contrast = float(region.std())
        region_stats[name] = {
            "sharpness": round(lap_var, 2),
            "contrast": round(contrast, 2),
        }
        sharpness_values.append(lap_var)

    if len(sharpness_values) < 3:
        return {"analyzable": False}

    mean_sharp = np.mean(sharpness_values)
    std_sharp = np.std(sharpness_values)
    consistency_cv = float(std_sharp / (mean_sharp + 1e-9))

    # Eye symmetry check
    symmetry_diff = 0.0
    if "left_eye" in region_stats and "right_eye" in region_stats:
        l_sharp = region_stats["left_eye"]["sharpness"]
        r_sharp = region_stats["right_eye"]["sharpness"]
        avg_eye = (l_sharp + r_sharp) / 2.0
        if avg_eye > 1e-6:
            symmetry_diff = abs(l_sharp - r_sharp) / avg_eye

    return {
        "analyzable": True,
        "regions": region_stats,
        "sharpness_consistency_cv": round(consistency_cv, 4),
        "mean_sharpness": round(float(mean_sharp), 2),
        "eye_symmetry_diff": round(symmetry_diff, 4),
    }


# ---------------------------------------------------------------------------
# Boundary band width (pixels on each side of the face edge)
# ---------------------------------------------------------------------------
_BOUNDARY_BAND_PX = 15
_MIN_FACE_FOR_BOUNDARY = 50  # skip boundary analysis for faces smaller than this


def _extract_boundary_bands(
    img: np.ndarray, bbox: tuple[int, int, int, int], band: int = _BOUNDARY_BAND_PX
) -> tuple[np.ndarray | None, np.ndarray | None, dict]:
    """
    Extract inner and outer bands around a face bounding box.

    Returns (inner_band_mask, outer_band_mask, info).
    Masks are boolean arrays the same shape as img[:2].
    info contains clipping details for diagnostics.
    """
    ih, iw = img.shape[:2]
    x, y, w, h = bbox

    # Inner rectangle (shrunk inward by `band`)
    ix1 = min(x + band, x + w)
    iy1 = min(y + band, y + h)
    ix2 = max(x + w - band, x)
    iy2 = max(y + h - band, y)

    # Outer rectangle (expanded outward by `band`, clipped to image)
    ox1 = max(x - band, 0)
    oy1 = max(y - band, 0)
    ox2 = min(x + w + band, iw)
    oy2 = min(y + h + band, ih)

    # Full face mask
    face_mask = np.zeros((ih, iw), dtype=bool)
    face_mask[y:y + h, x:x + w] = True

    # Inner core mask (the interior, excluding the boundary ring)
    inner_core = np.zeros((ih, iw), dtype=bool)
    if ix2 > ix1 and iy2 > iy1:
        inner_core[iy1:iy2, ix1:ix2] = True

    # Outer envelope mask
    outer_envelope = np.zeros((ih, iw), dtype=bool)
    outer_envelope[oy1:oy2, ox1:ox2] = True

    # Inner band = face pixels NOT in the inner core
    inner_band = face_mask & ~inner_core
    # Outer band = outer envelope pixels NOT in the face
    outer_band = outer_envelope & ~face_mask

    inner_count = int(inner_band.sum())
    outer_count = int(outer_band.sum())

    if inner_count < 20 or outer_count < 20:
        return None, None, {"skipped": True, "reason": "insufficient_band_pixels"}

    return inner_band, outer_band, {
        "skipped": False,
        "inner_pixels": inner_count,
        "outer_pixels": outer_count,
        "clipped_sides": {
            "top": y - band < 0,
            "left": x - band < 0,
            "bottom": y + h + band > ih,
            "right": x + w + band > iw,
        },
    }


def _boundary_gradient_sharpness(
    gray: np.ndarray, bbox: tuple[int, int, int, int], band: int = _BOUNDARY_BAND_PX
) -> dict:
    """
    Compute Sobel gradient magnitude along the face boundary ring.

    Returns mean gradient and coefficient of variation.
    Natural faces have moderate, irregular gradients. AI composites often
    show unnaturally uniform (low-CV) or unnaturally sharp gradients.
    """
    ih, iw = gray.shape
    x, y, w, h = bbox

    # Extract the boundary region (union of inner + outer bands)
    oy1 = max(y - band, 0)
    ox1 = max(x - band, 0)
    oy2 = min(y + h + band, ih)
    ox2 = min(x + w + band, iw)

    region = gray[oy1:oy2, ox1:ox2].astype(np.float32)
    if region.size < 100:
        return {"analyzable": False}

    gx = cv2.Sobel(region, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(region, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx ** 2 + gy ** 2)

    # Create a ring mask within this sub-image
    local_face_y1 = y - oy1
    local_face_x1 = x - ox1
    local_face_y2 = local_face_y1 + h
    local_face_x2 = local_face_x1 + w

    ring_mask = np.zeros(region.shape, dtype=bool)
    ring_mask[max(local_face_y1 - band // 2, 0):min(local_face_y2 + band // 2, region.shape[0]),
              max(local_face_x1 - band // 2, 0):min(local_face_x2 + band // 2, region.shape[1])] = True
    # Exclude the interior
    interior_y1 = min(local_face_y1 + band // 2, region.shape[0])
    interior_x1 = min(local_face_x1 + band // 2, region.shape[1])
    interior_y2 = max(local_face_y2 - band // 2, 0)
    interior_x2 = max(local_face_x2 - band // 2, 0)
    if interior_y2 > interior_y1 and interior_x2 > interior_x1:
        ring_mask[interior_y1:interior_y2, interior_x1:interior_x2] = False

    ring_vals = mag[ring_mask]
    if ring_vals.size < 20:
        return {"analyzable": False}

    mean_grad = float(np.mean(ring_vals))
    std_grad = float(np.std(ring_vals))
    cv_grad = std_grad / (mean_grad + 1e-9)

    return {
        "analyzable": True,
        "mean_gradient": round(mean_grad, 2),
        "gradient_cv": round(cv_grad, 4),
        # Low CV (< 0.5) = suspiciously uniform blending
        # Very high mean (> 80) with low CV = hard unnatural edge
        "suspicious": cv_grad < 0.5 or (mean_grad > 80 and cv_grad < 0.7),
    }


def _boundary_color_discontinuity(
    color_img: np.ndarray, inner_band: np.ndarray, outer_band: np.ndarray,
    bbox: tuple[int, int, int, int]
) -> dict:
    """
    Compare LAB color statistics between inner and outer boundary bands on
    each side (top, bottom, left, right). Deepfakes show asymmetric color bleed.

    Returns max delta-E across the 4 sides.
    """
    ih, iw = color_img.shape[:2]
    x, y, w, h = bbox

    lab = cv2.cvtColor(color_img, cv2.COLOR_BGR2LAB).astype(np.float32)

    # Split into 4 sides
    mid_x = x + w // 2
    mid_y = y + h // 2

    side_deltas = []
    for side_name, condition_inner, condition_outer in [
        ("top",    lambda r, c: r < mid_y, lambda r, c: r < mid_y),
        ("bottom", lambda r, c: r >= mid_y, lambda r, c: r >= mid_y),
        ("left",   lambda r, c: c < mid_x, lambda r, c: c < mid_x),
        ("right",  lambda r, c: c >= mid_x, lambda r, c: c >= mid_x),
    ]:
        rows, cols = np.where(inner_band)
        side_mask_inner = np.array([condition_inner(r, c) for r, c in zip(rows, cols)])
        inner_pts = lab[rows[side_mask_inner], cols[side_mask_inner]]

        rows_o, cols_o = np.where(outer_band)
        side_mask_outer = np.array([condition_outer(r, c) for r, c in zip(rows_o, cols_o)])
        outer_pts = lab[rows_o[side_mask_outer], cols_o[side_mask_outer]]

        if inner_pts.shape[0] < 5 or outer_pts.shape[0] < 5:
            continue

        inner_mean = inner_pts.mean(axis=0)
        outer_mean = outer_pts.mean(axis=0)
        delta_e = float(np.sqrt(np.sum((inner_mean - outer_mean) ** 2)))
        side_deltas.append({"side": side_name, "delta_e": round(delta_e, 2)})

    if not side_deltas:
        return {"analyzable": False}

    max_delta = max(d["delta_e"] for d in side_deltas)
    min_delta = min(d["delta_e"] for d in side_deltas)
    asymmetry = max_delta - min_delta

    return {
        "analyzable": True,
        "side_deltas": side_deltas,
        "max_delta_e": round(max_delta, 2),
        "delta_asymmetry": round(asymmetry, 2),
        # High asymmetry (> 15) = one side blends very differently → suspicious
        "suspicious": asymmetry > 15.0 or max_delta > 35.0,
    }


def _boundary_frequency_discontinuity(
    gray: np.ndarray, inner_band: np.ndarray, outer_band: np.ndarray
) -> dict:
    """
    Compare Laplacian variance (texture energy) between inner and outer bands.
    A large ratio means the face has very different texture frequency than background.
    """
    lap = cv2.Laplacian(gray, cv2.CV_64F)

    inner_vals = lap[inner_band]
    outer_vals = lap[outer_band]

    if inner_vals.size < 20 or outer_vals.size < 20:
        return {"analyzable": False}

    inner_var = float(np.var(inner_vals))
    outer_var = float(np.var(outer_vals))

    ratio = inner_var / (outer_var + 1e-9)
    # Natural images: ratio ≈ 0.5–2.0; composites can show ratio > 3 or < 0.3
    suspicious = ratio > 3.0 or ratio < 0.3

    return {
        "analyzable": True,
        "inner_laplacian_var": round(inner_var, 2),
        "outer_laplacian_var": round(outer_var, 2),
        "frequency_ratio": round(ratio, 4),
        "suspicious": suspicious,
    }


def _boundary_smoothness(
    gray: np.ndarray, bbox: tuple[int, int, int, int]
) -> dict:
    """
    Walk the perimeter of the face bbox. For each perimeter pixel, measure the
    cross-boundary intensity gradient (inside vs outside). Low std of these
    gradients = unnaturally uniform blending (suspicious).
    """
    ih, iw = gray.shape
    x, y, w, h = bbox
    gray_f = gray.astype(np.float32)

    perimeter_grads = []

    # Top edge
    if y > 0 and y < ih - 1:
        for cx in range(max(x, 0), min(x + w, iw)):
            inner_val = gray_f[min(y + 1, ih - 1), cx]
            outer_val = gray_f[max(y - 1, 0), cx]
            perimeter_grads.append(abs(float(inner_val - outer_val)))

    # Bottom edge
    by = y + h - 1
    if by > 0 and by < ih - 1:
        for cx in range(max(x, 0), min(x + w, iw)):
            inner_val = gray_f[max(by - 1, 0), cx]
            outer_val = gray_f[min(by + 1, ih - 1), cx]
            perimeter_grads.append(abs(float(inner_val - outer_val)))

    # Left edge
    if x > 0 and x < iw - 1:
        for cy in range(max(y, 0), min(y + h, ih)):
            inner_val = gray_f[cy, min(x + 1, iw - 1)]
            outer_val = gray_f[cy, max(x - 1, 0)]
            perimeter_grads.append(abs(float(inner_val - outer_val)))

    # Right edge
    rx = x + w - 1
    if rx > 0 and rx < iw - 1:
        for cy in range(max(y, 0), min(y + h, ih)):
            inner_val = gray_f[cy, max(rx - 1, 0)]
            outer_val = gray_f[cy, min(rx + 1, iw - 1)]
            perimeter_grads.append(abs(float(inner_val - outer_val)))

    if len(perimeter_grads) < 10:
        return {"analyzable": False}

    grads = np.array(perimeter_grads)
    mean_g = float(np.mean(grads))
    std_g = float(np.std(grads))
    cv_g = std_g / (mean_g + 1e-9)

    return {
        "analyzable": True,
        "perimeter_gradient_mean": round(mean_g, 2),
        "perimeter_gradient_std": round(std_g, 2),
        "perimeter_gradient_cv": round(cv_g, 4),
        # Very low std (< 3) or very low CV (< 0.3) = suspiciously uniform blending
        "suspicious": std_g < 3.0 or cv_g < 0.3,
    }


def _analyze_face_boundary(
    gray: np.ndarray, color_img: np.ndarray, bbox: tuple[int, int, int, int]
) -> dict:
    """
    Run all 4 boundary metrics on a single face.

    Returns a dict with per-metric results and an overall anomaly count.
    """
    x, y, w, h = bbox
    if w < _MIN_FACE_FOR_BOUNDARY or h < _MIN_FACE_FOR_BOUNDARY:
        return {"analyzable": False, "reason": "face_too_small"}

    # Extract bands
    inner_band, outer_band, band_info = _extract_boundary_bands(gray, bbox)
    if band_info.get("skipped"):
        return {"analyzable": False, "reason": band_info.get("reason", "band_extraction_failed")}

    # Run all 4 metrics
    gradient = _boundary_gradient_sharpness(gray, bbox)
    color = _boundary_color_discontinuity(color_img, inner_band, outer_band, bbox)
    frequency = _boundary_frequency_discontinuity(gray, inner_band, outer_band)
    smoothness = _boundary_smoothness(gray, bbox)

    metrics = {
        "gradient_sharpness": gradient,
        "color_discontinuity": color,
        "frequency_discontinuity": frequency,
        "boundary_smoothness": smoothness,
    }

    # Count how many metrics flagged as suspicious
    anomaly_count = sum(
        1 for m in metrics.values()
        if m.get("analyzable") and m.get("suspicious")
    )
    analyzable_count = sum(1 for m in metrics.values() if m.get("analyzable"))

    return {
        "analyzable": analyzable_count >= 2,
        "metrics": metrics,
        "anomaly_count": anomaly_count,
        "analyzable_metrics": analyzable_count,
        "band_info": band_info,
    }


class FaceDetector(Detector):
    name = "face"

    def analyze(self, image_path: str, original_filename: str | None = None) -> list[Evidence]:
        evidence: list[Evidence] = []
        
        img = cv2.imread(image_path)
        if img is None:
            return [Evidence(
                detector=self.name,
                finding="read_error",
                description="Could not decode image for face forensics.",
                severity="low",
                confidence=1.0,
            )]

        faces = _detect_faces_yunet(img)
        fallback_used = False
        if not faces:
            faces = _detect_faces_skin_fallback(img)
            fallback_used = True

        if not faces:
            return [Evidence(
                detector=self.name,
                finding="no_faces_detected",
                description="No face structures or major skin-tone regions were detected in this image.",
                severity="low",
                confidence=0.6,
                direction="neutral",
            )]

        total_blur_score = 0.0
        smooth_faces_count = 0
        face_details = []
        region_anomalies = []

        for idx, (x, y, w, h) in enumerate(faces):
            face_img = img[y:y+h, x:x+w]
            face_crop = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
            blur_score = float(cv2.Laplacian(face_crop, cv2.CV_64F).var())
            total_blur_score += blur_score

            is_smooth = blur_score < 60.0
            if is_smooth:
                smooth_faces_count += 1

            region_analysis = _analyze_face_regions(face_crop, face_img)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            boundary_analysis = _analyze_face_boundary(gray, img, (x, y, w, h))

            face_detail = {
                "face_index": idx,
                "bbox": [x, y, w, h],
                "sharpness_score": round(blur_score, 2),
                "is_smoothed": is_smooth,
            }

            if region_analysis.get("analyzable"):
                face_detail["region_analysis"] = region_analysis
                cv_score = region_analysis["sharpness_consistency_cv"]
                eye_sym = region_analysis["eye_symmetry_diff"]

                if cv_score > 1.5:
                    region_anomalies.append({
                        "face_index": idx,
                        "type": "inconsistent_region_detail",
                        "cv_score": cv_score,
                    })
                if eye_sym > 1.8:
                    region_anomalies.append({
                        "face_index": idx,
                        "type": "asymmetric_eye_detail",
                        "symmetry_diff": eye_sym,
                    })

            if boundary_analysis.get("analyzable"):
                face_detail["boundary_analysis"] = boundary_analysis

            face_details.append(face_detail)

        avg_sharpness = total_blur_score / len(faces)
        
        fn_lower = (original_filename or Path(image_path).name).lower()
        is_compressed = any(s in fn_lower for s in ["wa0", "wa-", "whatsapp", "signal", "telegram", "facebook", "screenshot"])

        if smooth_faces_count > 0:
            if is_compressed:
                direction = "neutral"
                severity = "low"
                confidence = 0.25
                description = (
                    f"Detected {len(faces)} face-like region(s). Facial skin detail softening "
                    f"(average sharpness score {avg_sharpness:.1f}) is consistent with platform compression."
                )
            elif avg_sharpness < 15.0:
                direction = "toward_ai"
                severity = "medium"
                confidence = 0.40
                description = (
                    f"Detected {len(faces)} face-like region(s). Facial skin texture analysis shows "
                    f"unusually smooth detail (average sharpness score {avg_sharpness:.1f}), "
                    "characteristic of AI generative diffusion models."
                )
            else:
                direction = "toward_ai"
                severity = "low"
                confidence = 0.25
                description = (
                    f"Detected {len(faces)} face-like region(s). Facial skin texture analysis shows "
                    f"smoothed detail (average sharpness score {avg_sharpness:.1f}). "
                    "Common in smartphone portrait modes, beauty filters, and synthetic rendering."
                )
            finding = "suspicious_face_smoothing"
        else:
            direction = "neutral"
            confidence = 0.35
            description = (
                f"Detected {len(faces)} face-like region(s). Facial skin textures show normal, "
                f"sharp micro-detail (average sharpness score {avg_sharpness:.1f}), "
                "consistent with both high-resolution synthetic rendering and natural camera capture."
            )
            finding = "normal_face_textures"

        evidence.append(Evidence(
            detector=self.name,
            finding=finding,
            description=description,
            severity=severity if direction == "toward_ai" else "low",
            confidence=confidence,
            direction=direction,
            details={
                "faces_count": len(faces),
                "avg_sharpness": round(avg_sharpness, 2),
                "faces": face_details,
                "fallback_used": fallback_used
            }
        ))

        # Per-region anomaly evidence
        if region_anomalies:
            inconsistent = [a for a in region_anomalies if a["type"] == "inconsistent_region_detail"]
            asymmetric = [a for a in region_anomalies if a["type"] == "asymmetric_eye_detail"]

            if inconsistent:
                avg_cv = np.mean([a["cv_score"] for a in inconsistent])
                evidence.append(Evidence(
                    detector=self.name,
                    finding="face_region_inconsistency",
                    description=(
                        f"Facial sub-region analysis reveals inconsistent detail levels across "
                        f"{len(inconsistent)} face(s) (avg CV={avg_cv:.2f}). "
                        f"The forehead, eyes, nose, and mouth regions have very different "
                        f"sharpness levels — characteristic of AI-generated or deepfake faces."
                    ),
                    severity="medium",
                    confidence=min(0.65, 0.35 + avg_cv * 0.3),
                    direction="toward_ai",
                    details={"anomalies": inconsistent},
                ))

            if asymmetric:
                avg_sym = np.mean([a["symmetry_diff"] for a in asymmetric])
                evidence.append(Evidence(
                    detector=self.name,
                    finding="asymmetric_eye_detail",
                    description=(
                        f"Left and right eye regions show significantly different detail "
                        f"levels (avg diff={avg_sym:.2f}) in {len(asymmetric)} face(s). "
                        f"Natural faces typically have symmetric eye detail. Asymmetry "
                        f"can indicate GAN artifacts or face-swap blending issues."
                    ),
                    severity="medium",
                    confidence=min(0.60, 0.30 + avg_sym * 0.4),
                    direction="toward_ai",
                    details={"anomalies": asymmetric},
                ))

        # Facial boundary artifact evidence
        boundary_results = [
            fd.get("boundary_analysis")
            for fd in face_details
            if fd.get("boundary_analysis", {}).get("analyzable")
        ]
        if boundary_results:
            max_anomaly = max(br["anomaly_count"] for br in boundary_results)
            if max_anomaly >= 2:
                # Suspicious boundary — ≥2 metrics flagged
                severity = "high" if max_anomaly >= 3 else "medium"
                flagged_metrics = []
                for br in boundary_results:
                    for metric_name, metric_data in br.get("metrics", {}).items():
                        if metric_data.get("analyzable") and metric_data.get("suspicious"):
                            flagged_metrics.append(metric_name)
                unique_flags = sorted(set(flagged_metrics))
                evidence.append(Evidence(
                    detector=self.name,
                    finding="face_boundary_artifacts",
                    description=(
                        f"Face-to-background boundary analysis detected artifacts in "
                        f"{len(boundary_results)} face(s). {max_anomaly} of 4 boundary "
                        f"metrics flagged anomalies ({', '.join(unique_flags)}). "
                        f"AI-generated and deepfake faces often show unnatural transitions "
                        f"at the face edge — blurred boundaries, color bleeding, or frequency "
                        f"discontinuities where the generated face meets the scene."
                    ),
                    severity=severity,
                    confidence=min(0.75, 0.30 + max_anomaly * 0.15),
                    direction="toward_ai",
                    details={
                        "faces_analyzed": len(boundary_results),
                        "max_anomaly_count": max_anomaly,
                        "flagged_metrics": unique_flags,
                        "boundary_details": boundary_results,
                    },
                ))
            else:
                # Clean boundary (no splicing cut-and-paste seams detected)
                evidence.append(Evidence(
                    detector=self.name,
                    finding="clean_face_boundary",
                    description=(
                        f"Face-to-background boundary analysis of {len(boundary_results)} "
                        f"face(s) shows seamless edge blending without manual splicing seams. "
                        f"Note: Modern generative diffusion models (DALL-E, Midjourney, Flux) "
                        f"render faces directly into full scenes with seamless boundaries."
                    ),
                    severity="low",
                    confidence=0.35,
                    direction="neutral",
                    details={
                        "faces_analyzed": len(boundary_results),
                        "max_anomaly_count": max_anomaly,
                        "boundary_details": boundary_results,
                    },
                ))


        return evidence

