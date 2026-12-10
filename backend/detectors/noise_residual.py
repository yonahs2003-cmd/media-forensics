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


def _best_bridged_span(row_mask: np.ndarray, min_len: int, max_gap: int = 6) -> tuple[int, int, int]:
    """Return (longest_run, start, end) of 1D boolean hits allowing tiny matching-intensity gaps."""
    idx = np.flatnonzero(row_mask)
    if len(idx) < min_len:
        return 0, 0, 0
    best_len, best_s, best_e = 1, int(idx[0]), int(idx[0]) + 1
    cur_s = int(idx[0])
    for i in range(1, len(idx)):
        if idx[i] - idx[i - 1] <= (max_gap + 1):
            cur_len = int(idx[i]) - cur_s + 1
            if cur_len > best_len:
                best_len, best_s, best_e = cur_len, cur_s, int(idx[i]) + 1
        else:
            cur_s = int(idx[i])
    return (best_len, best_s, best_e) if best_len >= min_len else (0, 0, 0)


def _detect_lossless_splice_seam(color_img: np.ndarray) -> dict:
    """Detect closed rectangular 1-pixel razor paste boundaries on uncompressed/lossless images.

    Physical camera lenses and diffusion generators spread object edges over 2-3 pixels.
    An un-feathered copy-paste splice creates axis-aligned 1px step discontinuities aligned
    along a consistent (x0, y0, x1, y1) bounding rectangle verified across all 4 sides
    (either 4 strong edges or 3 strong + partner-confirmed 4th edge), avoiding false hits on
    natural architectural corners or unrelated line segments.
    """
    h, w = color_img.shape[:2]
    if min(h, w) < 128:
        return {"rect_edges": 0, "box_score": 0.0, "max_seg_ratio": 0.0}

    f = color_img.astype(np.float32)
    dv = np.abs(f[1:, :, :] - f[:-1, :, :]).max(axis=2)
    dh = np.abs(f[:, 1:, :] - f[:, :-1, :]).max(axis=2).T

    def scan_lines(d: np.ndarray, d_prev: np.ndarray, d_next: np.ndarray, length_dim: int):
        nbr = np.maximum(d_prev, d_next)
        razor = (d >= 4.0) & (d > 1.9 * (nbr + 1.0))
        min_run = max(18, int(length_dim * 0.14))
        i0, i1 = max(2, int(razor.shape[0] * 0.04)), min(razor.shape[0] - 2, int(razor.shape[0] * 0.96))
        candidates = []
        for idx in range(i0, i1):
            ln, s, e = _best_bridged_span(razor[idx], min_run, max_gap=6)
            if ln > 0 and float(razor[idx, s:e].mean()) >= 0.56:
                seg_ratio = float(np.median(d[idx, s:e])) / (float(np.median(nbr[idx, s:e])) + 1.0)
                if seg_ratio >= 2.1:
                    candidates.append((idx + 1, s, e, ln / float(length_dim), seg_ratio))
        return candidates

    h_cands = scan_lines(dv[1:-1, :], dv[:-2, :], dv[2:, :], w)
    v_cands = scan_lines(dh[1:-1, :], dh[:-2, :], dh[2:, :], h)

    nbr_h = np.maximum(dv[:-2, :], dv[2:, :])
    rz_h = (dv[1:-1, :] >= 4.0) & (dv[1:-1, :] > 1.85 * (nbr_h + 1.0))
    nbr_v = np.maximum(dh[:-2, :], dh[2:, :])
    rz_v = (dh[1:-1, :] >= 4.0) & (dh[1:-1, :] > 1.85 * (nbr_v + 1.0))

    tol = max(6, int(0.025 * max(h, w)))
    rect_edges_best = 0
    box_score = 0.0
    max_seg_ratio = 0.0

    for y, xs, xe, hf, hr in h_cands:
        band_above = f[max(0, y - 6) : y, xs:xe, :]
        band_below = f[y + 1 : min(h, y + 7), xs:xe, :]
        if band_above.size == 0 or band_below.size == 0:
            continue
        if float(band_above.std()) < 3.0 or float(band_below.std()) < 3.0:
            continue

        left_vs = [
            (vx, vys, vye, vf, vr) for vx, vys, vye, vf, vr in v_cands
            if abs(vx - xs) <= tol and (abs(vys - y) <= tol or abs(vye - y) <= tol or (vys <= y <= vye))
        ]
        right_vs = [
            (vx, vys, vye, vf, vr) for vx, vys, vye, vf, vr in v_cands
            if abs(vx - xe) <= tol and (abs(vys - y) <= tol or abs(vye - y) <= tol or (vys <= y <= vye))
        ]
        if not left_vs and not right_vs:
            continue

        for vx, vys, vye, vf, vr in (left_vs + right_vs):
            opp_y = vye if abs(vys - y) <= tol else vys
            if abs(opp_y - y) < max(24, int(0.14 * h)):
                continue
            opp_hs = [
                (hy2, hxs2, hxe2, hf2) for hy2, hxs2, hxe2, hf2, _ in h_cands
                if abs(hy2 - opp_y) <= tol and abs(hxs2 - xs) <= tol * 2 and abs(hxe2 - xe) <= tol * 2
            ]
            y_lo, y_hi = min(y, opp_y), max(y, opp_y)
            has_left = bool(left_vs)
            has_right = bool(right_vs)
            has_opp_h = bool(opp_hs)

            weak_4th = False
            if has_left and has_right and not has_opp_h:
                r0, r1 = max(0, opp_y - 4), min(rz_h.shape[0], opp_y + 3)
                if r1 > r0 and xe > xs:
                    max_dens = float(np.max(rz_h[r0:r1, xs:xe].mean(axis=1)))
                    max_rat = float(np.max(dv[1:-1][r0:r1, xs:xe].mean(axis=1) / (nbr_h[r0:r1, xs:xe].mean(axis=1) + 1.0)))
                    weak_4th = (max_dens >= 0.24) or (max_rat >= 1.65)
            elif has_opp_h and (has_left ^ has_right):
                miss_x = xe if has_left else xs
                c0, c1 = max(0, miss_x - 4), min(rz_v.shape[0], miss_x + 3)
                if c1 > c0 and y_hi > y_lo:
                    max_dens = float(np.max(rz_v[c0:c1, y_lo:y_hi].mean(axis=1)))
                    max_rat = float(np.max(dh[1:-1][c0:c1, y_lo:y_hi].mean(axis=1) / (nbr_v[c0:c1, y_lo:y_hi].mean(axis=1) + 1.0)))
                    weak_4th = (max_dens >= 0.24) or (max_rat >= 1.65)

            n_sides = 1 + int(has_left) + int(has_right) + int(has_opp_h)
            effective_sides = 4 if (n_sides == 4 or (n_sides == 3 and weak_4th)) else n_sides
            if effective_sides >= 4:
                rect_edges_best = max(rect_edges_best, effective_sides)
                box_score = max(box_score, min(hf, vf))
                max_seg_ratio = max(max_seg_ratio, min(hr, vr))

    return {
        "rect_edges": rect_edges_best,
        "box_score": round(float(box_score), 4),
        "max_seg_ratio": round(float(max_seg_ratio), 3),
    }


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
        spatial_flagged = False
        if regions:
            is_inconsistent, cv_score, outliers = _detect_spatial_inconsistency(regions)

            if is_inconsistent:
                spatial_flagged = True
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

        # ── Step 5: Lossless PNG / Uncompressed Partner-Confirmed Splice Check ──
        if (not is_jpeg) and (not is_screenshot) and min(h, w) >= 128:
            color_img = cv2.imread(image_path, cv2.IMREAD_COLOR)
            if color_img is not None:
                ch, cw = color_img.shape[:2]
                if max(ch, cw) > max_dim:
                    csc = max_dim / max(ch, cw)
                    color_img = cv2.resize(color_img, (int(cw * csc), int(ch * csc)))
                seam = _detect_lossless_splice_seam(color_img)
                if seam["rect_edges"] >= 4 and seam["box_score"] >= 0.24:
                    evidence.append(Evidence(
                        detector=self.name,
                        finding="splicing_detected",
                        description=(
                            f"Lossless closed-rectangle 1-pixel splice boundary detected "
                            f"({seam['rect_edges']} verified rectangle edges, span={seam['box_score']:.0%}, "
                            f"step_ratio={seam['max_seg_ratio']:.1f}x). Strong indicator of copy-paste compositing."
                        ),
                        severity="high",
                        confidence=round(min(0.92, 0.74 + 0.35 * seam["box_score"]), 2),
                        direction="neutral",
                        details={"method": "partner_confirmed_razor_box", **seam},
                    ))

        return evidence
