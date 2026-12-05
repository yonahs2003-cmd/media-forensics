"""
Phase 5 (extension) — JPEG Forensics: Double Compression Detection.

Detects whether a JPEG image has been saved (compressed) more than once.
Each re-save through JPEG compression leaves characteristic artifacts:

  1. Quantization Table Analysis:
     - Standard JPEG quantization tables follow well-known patterns
       (e.g., IJG/libjpeg defaults). Non-standard tables suggest
       the image was re-saved by editing software with custom settings.
     - Very low quality factors combined with camera EXIF metadata
       is suspicious (cameras rarely save below q=85).

  2. DCT Coefficient Histogram Analysis:
     - Single-compressed JPEGs have smooth DCT coefficient distributions
     - Double-compressed JPEGs develop periodic "combing" artifacts
       in their DCT coefficient histograms due to quantization/
       dequantization/requantization cycles.
     - We measure this periodicity using autocorrelation peaks.

  3. Block Artifact Grid Analysis:
     - JPEG compression operates on 8×8 blocks. If an image is cropped
       (not on 8×8 boundaries) and re-saved, the new 8×8 grid misaligns
       with the original, creating detectable artifacts.

This module handles JPEG only — PNG/WebP/BMP are reported as N/A
(since they use different compression schemes).
"""

from __future__ import annotations
import struct
import numpy as np
import cv2

from .base import Detector, Evidence
from logger import get_logger

log = get_logger("jpeg_forensics")


# ISO/IEC 10918-1 JPEG zig-zag scan order mapping DQT stream index -> 8x8 raster index
_JPEG_ZIGZAG_ORDER = [
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
]

# Standard IJG/libjpeg luminance quantization table (quality 50 baseline)
_IJG_LUMINANCE_Q50 = np.array([
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99,
], dtype=np.float64)

# Standard IJG chrominance quantization table (quality 50 baseline)
_IJG_CHROMINANCE_Q50 = np.array([
    17, 18, 24, 47, 99, 99, 99, 99,
    18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
], dtype=np.float64)


def _estimate_quality_from_qtable(qtable: np.ndarray, standard: np.ndarray) -> int:
    """
    Estimate the JPEG quality factor from a quantization table by
    reverse-engineering the IJG quality scaling formula.

    IJG formula:
      if quality < 50: scale = 5000 / quality
      if quality >= 50: scale = 200 - 2 * quality
      qtable[i] = max(1, min(255, (standard[i] * scale + 50) / 100))

    Returns estimated quality (1-100) or -1 if estimation fails.
    """
    if len(qtable) < 64 or len(standard) < 64:
        return -1

    # Compute per-element quality estimates and take the median
    qualities = []
    for i in range(64):
        s = standard[i]
        q = qtable[i]
        if s == 0 or q == 0:
            continue
        # Reverse: scale = (q * 100 - 50) / s (approximate)
        scale = (q * 100.0 - 50.0) / s
        if scale <= 0:
            continue
        if scale < 100:
            est_q = int(round((200.0 - scale) / 2.0))
        else:
            est_q = int(round(5000.0 / scale))
        est_q = max(1, min(100, est_q))
        qualities.append(est_q)

    if not qualities:
        return -1

    return int(np.median(qualities))


def _extract_qtables_raw(filepath: str) -> list[np.ndarray]:
    """
    Extract JPEG quantization tables by parsing JPEG markers directly.
    Returns a list of 8×8 quantization tables (usually 1-2 for Y and CbCr).
    """
    tables = []
    try:
        with open(filepath, "rb") as f:
            data = f.read()

        # JPEG must start with SOI marker FF D8
        if len(data) < 4 or data[0] != 0xFF or data[1] != 0xD8:
            return tables

        pos = 2
        while pos < len(data) - 1:
            if data[pos] != 0xFF:
                pos += 1
                continue

            marker = data[pos + 1]
            pos += 2

            # DQT marker = 0xDB
            if marker == 0xDB:
                if pos + 2 > len(data):
                    break
                length = struct.unpack(">H", data[pos:pos + 2])[0]
                segment = data[pos + 2:pos + length]
                seg_pos = 0

                while seg_pos < len(segment):
                    info_byte = segment[seg_pos]
                    precision = (info_byte >> 4) & 0x0F  # 0 = 8-bit, 1 = 16-bit
                    # table_id = info_byte & 0x0F
                    seg_pos += 1

                    if precision == 0:
                        # 8-bit values, 64 entries
                        if seg_pos + 64 > len(segment):
                            break
                        table = np.array(list(segment[seg_pos:seg_pos + 64]), dtype=np.float64)
                        seg_pos += 64
                    else:
                        # 16-bit values, 64 entries
                        if seg_pos + 128 > len(segment):
                            break
                        table = np.array(
                            [struct.unpack(">H", segment[seg_pos + i * 2:seg_pos + i * 2 + 2])[0]
                             for i in range(64)],
                            dtype=np.float64
                        )
                        seg_pos += 128

                    unzig = np.empty(64, dtype=np.float64)
                    for zi, raster_idx in enumerate(_JPEG_ZIGZAG_ORDER):
                        unzig[raster_idx] = table[zi]
                    tables.append(unzig)

                pos += length

            elif marker == 0xDA:
                # SOS marker — start of scan data, stop parsing
                break
            elif marker in (0x00, 0x01) or 0xD0 <= marker <= 0xD7:
                # Standalone markers (RST, padding), no length field
                continue
            else:
                # Skip marker segment
                if pos + 2 > len(data):
                    break
                length = struct.unpack(">H", data[pos:pos + 2])[0]
                pos += length

    except Exception as e:
        log.warning(f"Failed to parse JPEG markers: {e}")

    return tables


def _is_standard_qtable(qtable: np.ndarray, standard: np.ndarray, tolerance: float = 0.05) -> bool:
    """Check if a quantization table is a scaled version of the IJG standard table."""
    if len(qtable) < 64:
        return False

    # Find the scaling factor from the first non-trivial element
    ratios = []
    for i in range(64):
        if standard[i] > 0 and qtable[i] > 0:
            ratios.append(qtable[i] / standard[i])

    if not ratios:
        return False

    median_ratio = np.median(ratios)
    if median_ratio <= 0:
        return False

    # Check if all ratios are within tolerance of the median
    deviations = [abs(r / median_ratio - 1.0) for r in ratios]
    return bool(np.mean(deviations) < tolerance)


def _dct_histogram_periodicity(gray: np.ndarray, block: int = 8, coeff_idx: int = 1) -> dict:
    """
    Analyze DCT coefficient histogram for periodic artifacts (double compression signature).

    For a specific DCT coefficient position, build a histogram of values
    across all 8×8 blocks, then measure periodicity via autocorrelation.

    Double-compressed JPEGs show periodic peaks in the histogram at intervals
    related to the ratio of the two quantization steps.

    Returns dict with periodicity metrics.
    """
    h, w = gray.shape
    h = h - (h % block)
    w = w - (w % block)

    if h < block or w < block:
        return {"periodicity_score": 0.0, "n_blocks": 0}

    gray_crop = gray[:h, :w].astype(np.float32)

    # Collect the specified DCT coefficient from all blocks
    coefficients = []
    for by in range(0, h, block):
        for bx in range(0, w, block):
            patch = gray_crop[by:by + block, bx:bx + block]
            dct = cv2.dct(patch)
            # Convert linear index to 2D position in the 8×8 block
            row = coeff_idx // block
            col = coeff_idx % block
            if row < block and col < block:
                coefficients.append(float(dct[row, col]))

    if len(coefficients) < 100:
        return {"periodicity_score": 0.0, "n_blocks": len(coefficients)}

    coefficients = np.array(coefficients)

    # Build histogram
    hist_range = (-50, 50)
    n_bins = 101
    hist, bin_edges = np.histogram(coefficients, bins=n_bins, range=hist_range)
    hist = hist.astype(np.float64)

    # Normalize histogram
    hist_sum = hist.sum()
    if hist_sum > 0:
        hist_norm = hist / hist_sum
    else:
        return {"periodicity_score": 0.0, "n_blocks": len(coefficients)}

    # Compute autocorrelation of the histogram to detect periodicity
    hist_centered = hist_norm - hist_norm.mean()
    autocorr = np.correlate(hist_centered, hist_centered, mode='full')
    autocorr = autocorr[len(autocorr) // 2:]  # keep only positive lags

    # Normalize autocorrelation
    if autocorr[0] > 1e-12:
        autocorr = autocorr / autocorr[0]
    else:
        return {"periodicity_score": 0.0, "n_blocks": len(coefficients)}

    # Look for secondary peaks (lag > 2) indicating periodicity
    # Skip lag 0 (always 1.0) and lag 1 (often high due to smoothness)
    secondary_peaks = []
    for lag in range(3, min(30, len(autocorr) - 1)):
        if autocorr[lag] > autocorr[lag - 1] and autocorr[lag] > autocorr[lag + 1]:
            if autocorr[lag] > 0.1:  # meaningful peak threshold
                secondary_peaks.append({
                    "lag": lag,
                    "strength": round(float(autocorr[lag]), 4)
                })

    # Periodicity score: strongest secondary peak strength
    periodicity_score = max((p["strength"] for p in secondary_peaks), default=0.0)

    return {
        "periodicity_score": round(periodicity_score, 4),
        "n_blocks": len(coefficients),
        "secondary_peaks": secondary_peaks[:5],  # top 5 peaks
        "histogram_std": round(float(hist_norm.std()), 6),
    }


def _dct_header_monotonicity(
    gray: np.ndarray,
    lum_table: np.ndarray,
    block: int = 8,
    min_hist_sum: int = 20,
) -> dict:
    """
    Detect double JPEG compression via header-normalized DCT monotonicity.

    On a single-compressed JPEG, normalizing decompressed 8x8 DCT coefficients
    by the image's own header quantization step q[r, c] restores integer bins
    whose magnitude histogram decays monotonically. Prior coarser compression
    followed by finer re-encoding introduces periodic attenuated bins and sharp
    positive histogram reversals.
    """
    h, w = gray.shape
    h = h - (h % block)
    w = w - (w % block)
    if h < block or w < block or len(lum_table) < 64:
        return {"reversal_score": 0.0, "max_reversal": 0.0, "n_blocks": 0, "coeff_scores": {}}

    qmat = lum_table.reshape(block, block)
    gray_f = gray[:h, :w].astype(np.float32) - 128.0
    blocks = (
        gray_f.reshape(h // block, block, w // block, block)
        .transpose(0, 2, 1, 3)
        .reshape(-1, block, block)
    )
    if len(blocks) < 100:
        return {"reversal_score": 0.0, "max_reversal": 0.0, "n_blocks": len(blocks), "coeff_scores": {}}

    stride = max(1, len(blocks) // 2500)
    sample_blocks = blocks[::stride][:2500]
    dcts = np.array([cv2.dct(b) for b in sample_blocks], dtype=np.float64)

    coeff_scores = {}
    for r, c in [(0, 1), (1, 0), (1, 1), (0, 2), (2, 0), (0, 3), (1, 2)]:
        q = float(qmat[r, c])
        if q < 2.0:
            continue
        qvals = np.round(dcts[:, r, c] / q).astype(int)
        pos_hist = np.array([np.sum(np.abs(qvals) == k) for k in range(1, 13)], dtype=np.float64)
        if pos_hist[:4].sum() < min_hist_sum:
            continue
        reversals = np.maximum(0.0, np.diff(pos_hist))
        score = float(np.sum(reversals) / (pos_hist.sum() + 1e-6))
        coeff_scores[f"({r},{c})"] = round(score, 4)

    if not coeff_scores:
        return {"reversal_score": 0.0, "max_reversal": 0.0, "n_blocks": len(sample_blocks), "coeff_scores": {}}

    vals = list(coeff_scores.values())
    return {
        "reversal_score": round(float(np.mean(vals)), 4),
        "max_reversal": round(float(max(vals)), 4),
        "n_blocks": len(sample_blocks),
        "coeff_scores": coeff_scores,
    }


def _dct_spatial_splice_divergence(gray: np.ndarray, lum_table: np.ndarray) -> dict:
    """
    Detect localized JPEG splicing via spatial quadrant DCT monotonicity spread.

    Uniform recompression affects all quadrants similarly, whereas pasting a
    region with a prior distinct compression history creates strong divergence
    between tampered and untouched ROIs even when whole-image ELA is blind.
    """
    h, w = gray.shape
    if min(h, w) < 192 or len(lum_table) < 64:
        return {"is_spliced": False, "q_max": 0.0, "q_spread": 0.0, "roi_scores": []}

    rois = [
        gray[0 : h // 2, 0 : w // 2],
        gray[0 : h // 2, w // 2 : w],
        gray[h // 2 : h, 0 : w // 2],
        gray[h // 2 : h, w // 2 : w],
        gray[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4],
    ]
    roi_scores = []
    for roi in rois:
        res = _dct_header_monotonicity(roi, lum_table, min_hist_sum=20)
        if res["coeff_scores"]:
            roi_scores.append(res["max_reversal"])

    if len(roi_scores) < 4:
        return {"is_spliced": False, "q_max": 0.0, "q_spread": 0.0, "roi_scores": roi_scores}

    q_max = float(max(roi_scores))
    q_min = float(min(roi_scores))
    q_spread = q_max - q_min
    is_spliced = q_max > 0.45 and q_spread > 0.28
    return {
        "is_spliced": bool(is_spliced),
        "q_max": round(q_max, 4),
        "q_min": round(q_min, 4),
        "q_spread": round(q_spread, 4),
        "roi_scores": roi_scores,
    }


def _detect_block_artifact_grid(gray: np.ndarray) -> dict:
    """
    Detect 8×8 block artifact grid strength.

    Real single-compressed JPEGs have uniform block artifacts.
    Cropped-and-recompressed images may show misaligned grid artifacts.

    Method: compute average absolute difference at 8-pixel boundaries
    vs. non-boundary positions.
    """
    h, w = gray.shape
    if h < 24 or w < 24:
        return {"grid_strength": 0.0}

    gray_f = gray.astype(np.float64)

    # Horizontal boundary differences (every 8th column)
    h_boundary_diffs = []
    h_non_boundary_diffs = []
    for col in range(1, w):
        diff = np.abs(gray_f[:, col] - gray_f[:, col - 1]).mean()
        if col % 8 == 0:
            h_boundary_diffs.append(diff)
        else:
            h_non_boundary_diffs.append(diff)

    # Vertical boundary differences (every 8th row)
    v_boundary_diffs = []
    v_non_boundary_diffs = []
    for row in range(1, h):
        diff = np.abs(gray_f[row, :] - gray_f[row - 1, :]).mean()
        if row % 8 == 0:
            v_boundary_diffs.append(diff)
        else:
            v_non_boundary_diffs.append(diff)

    if not h_boundary_diffs or not h_non_boundary_diffs:
        return {"grid_strength": 0.0}

    h_ratio = np.mean(h_boundary_diffs) / (np.mean(h_non_boundary_diffs) + 1e-9)
    v_ratio = np.mean(v_boundary_diffs) / (np.mean(v_non_boundary_diffs) + 1e-9)

    # Grid strength: ratio > 1 means boundaries are more prominent than expected
    grid_strength = (h_ratio + v_ratio) / 2.0

    return {
        "grid_strength": round(float(grid_strength), 4),
        "horizontal_ratio": round(float(h_ratio), 4),
        "vertical_ratio": round(float(v_ratio), 4),
    }


class JPEGForensicsDetector(Detector):
    name = "jpeg_forensics"

    def analyze(self, image_path: str) -> list[Evidence]:
        evidence: list[Evidence] = []

        # Only meaningful for JPEG files
        ext = image_path.lower()
        if not (ext.endswith(".jpg") or ext.endswith(".jpeg")):
            return [Evidence(
                detector=self.name,
                finding="jpeg_analysis_not_applicable",
                description=(
                    "JPEG forensics (quantization table analysis, double compression "
                    "detection) is only applicable to JPEG files. Skipping for this format."
                ),
                severity="low",
                confidence=1.0,
                direction="neutral",
            )]

        # ── Step 1: Extract and analyze quantization tables ──
        qtables = _extract_qtables_raw(image_path)

        if not qtables:
            evidence.append(Evidence(
                detector=self.name,
                finding="no_quantization_tables",
                description=(
                    "No JPEG quantization tables could be extracted. The file may be "
                    "corrupted or use an unusual JPEG variant."
                ),
                severity="low",
                confidence=0.5,
                direction="neutral",
            ))
        else:
            # Analyze luminance table (first table)
            lum_table = qtables[0]
            est_quality = _estimate_quality_from_qtable(lum_table, _IJG_LUMINANCE_Q50)
            is_standard = _is_standard_qtable(lum_table, _IJG_LUMINANCE_Q50)

            qtable_details = {
                "num_tables": len(qtables),
                "estimated_quality": est_quality,
                "is_standard_table": is_standard,
                "luminance_table_mean": round(float(lum_table.mean()), 2),
                "luminance_table_max": round(float(lum_table.max()), 2),
            }

            # Non-standard quantization tables suggest re-saving by editing software
            if not is_standard and est_quality > 0:
                evidence.append(Evidence(
                    detector=self.name,
                    finding="non_standard_quantization",
                    description=(
                        f"Non-standard JPEG quantization table detected (estimated quality: "
                        f"{est_quality}). The quantization table does not match the standard "
                        f"IJG/libjpeg pattern, suggesting the image was saved by specialized "
                        f"software (e.g., Photoshop, camera firmware) rather than a generic "
                        f"JPEG encoder."
                    ),
                    severity="low",
                    confidence=0.45,
                    direction="neutral",
                    details=qtable_details,
                ))
            elif est_quality > 0:
                evidence.append(Evidence(
                    detector=self.name,
                    finding="quantization_table_analysis",
                    description=(
                        f"Standard IJG quantization table detected (estimated quality: "
                        f"{est_quality}). Consistent with standard JPEG encoding."
                    ),
                    severity="low",
                    confidence=0.40,
                    direction="neutral",
                    details=qtable_details,
                ))

            # Very low quality + camera metadata = suspicious
            if est_quality > 0 and est_quality < 60:
                evidence.append(Evidence(
                    detector=self.name,
                    finding="low_jpeg_quality",
                    description=(
                        f"Low JPEG quality factor detected ({est_quality}). Digital cameras "
                        f"typically save at quality 85-98. Quality below 60 suggests the image "
                        f"was re-saved with aggressive compression, possibly to reduce file "
                        f"size or strip forensic traces."
                    ),
                    severity="medium",
                    confidence=0.55,
                    direction="neutral",  # low quality alone doesn't mean AI
                    details={"estimated_quality": est_quality},
                ))

        # ── Step 2: DCT coefficient histogram periodicity ──
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            # Downscale for speed
            max_dim = 1024
            h, w = img.shape
            if max(h, w) > max_dim:
                scale = max_dim / max(h, w)
                img = cv2.resize(img, (int(w * scale), int(h * scale)))

            # Use header-calibrated DCT monotonicity when DQT is present to avoid
            # false double-compression positives on single-compressed JPEGs.
            if qtables:
                mono = _dct_header_monotonicity(img, qtables[0])
                max_metric = mono["max_reversal"]
                avg_metric = mono["reversal_score"]
                is_double = max_metric > 0.35 and avg_metric > 0.22
                metric_details = {
                    "method": "header_normalized_monotonicity",
                    "max_reversal": max_metric,
                    "avg_reversal": avg_metric,
                    "coeff_scores": mono["coeff_scores"],
                    "n_blocks": mono["n_blocks"],
                }
            else:
                periodicities = [
                    _dct_histogram_periodicity(img, coeff_idx=coeff_idx)
                    for coeff_idx in [1, 2, 8, 9]
                ]
                avg_metric = float(np.mean([p["periodicity_score"] for p in periodicities]))
                max_metric = float(max(p["periodicity_score"] for p in periodicities))
                is_double = max_metric > 0.40 and avg_metric > 0.30
                metric_details = {
                    "method": "raw_histogram_periodicity",
                    "max_periodicity": round(max_metric, 4),
                    "avg_periodicity": round(avg_metric, 4),
                    "coefficient_results": periodicities,
                }

            if is_double:
                dc_confidence = min(0.75, 0.42 + max_metric * 0.40)
                evidence.append(Evidence(
                    detector=self.name,
                    finding="double_compression_detected",
                    description=(
                        f"Header-normalized DCT coefficient histograms show non-monotonic "
                        f"comb artifacts (max score: {max_metric:.3f}, avg: {avg_metric:.3f}). "
                        f"This is consistent with double JPEG compression after prior editing "
                        f"or re-saving at a different quantization factor."
                    ),
                    severity="medium" if max_metric > 0.50 else "low",
                    confidence=round(dc_confidence, 2),
                    direction="neutral",  # double compression = editing evidence, not AI
                    details=metric_details,
                ))
            else:
                evidence.append(Evidence(
                    detector=self.name,
                    finding="single_compression_consistent",
                    description=(
                        f"Quantized DCT coefficient histograms decay monotonically with the "
                        f"header table (max anomaly: {max_metric:.3f}). Consistent with single "
                        f"JPEG compression — no evidence of editor re-saving detected."
                    ),
                    severity="low",
                    confidence=0.45,
                    direction="neutral",
                    details=metric_details,
                ))

                if qtables:
                    splice = _dct_spatial_splice_divergence(img, qtables[0])
                    if splice["is_spliced"]:
                        sp_conf = round(min(0.80, 0.48 + splice["q_spread"] * 0.45), 2)
                        evidence.append(Evidence(
                            detector=self.name,
                            finding="splicing_detected",
                            description=(
                                f"Spatial quadrant DCT monotonicity divergence detected "
                                f"(max={splice['q_max']:.3f}, spread={splice['q_spread']:.3f}). "
                                "Heterogeneous quantization comb signatures across image regions "
                                "indicate localized composite splicing."
                            ),
                            severity="high",
                            confidence=sp_conf,
                            direction="neutral",
                            details=splice,
                        ))

            # ── Step 3: Block artifact grid analysis ──
            grid_result = _detect_block_artifact_grid(img)
            grid_strength = grid_result["grid_strength"]

            if grid_strength > 1.15:
                evidence.append(Evidence(
                    detector=self.name,
                    finding="block_artifact_grid_detected",
                    description=(
                        f"JPEG 8×8 block boundary artifacts are prominently visible "
                        f"(grid strength: {grid_strength:.3f}). Strong block artifacts "
                        f"can indicate heavy compression or possible grid misalignment "
                        f"from cropping and re-saving."
                    ),
                    severity="low",
                    confidence=0.40,
                    direction="neutral",
                    details=grid_result,
                ))

        return evidence
