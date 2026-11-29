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

                    tables.append(table)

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

            # Test multiple DCT coefficient positions for robustness
            periodicities = []
            for coeff_idx in [1, 2, 8, 9]:  # Low-frequency AC coefficients
                result = _dct_histogram_periodicity(img, coeff_idx=coeff_idx)
                periodicities.append(result)

            # Average periodicity score across tested coefficients
            avg_periodicity = float(np.mean([p["periodicity_score"] for p in periodicities]))
            max_periodicity = float(max(p["periodicity_score"] for p in periodicities))

            if max_periodicity > 0.15:
                # Strong periodic signature → double compression likely
                dc_confidence = min(0.75, 0.40 + max_periodicity * 0.8)
                evidence.append(Evidence(
                    detector=self.name,
                    finding="double_compression_detected",
                    description=(
                        f"DCT coefficient histogram shows periodic artifacts "
                        f"(max periodicity score: {max_periodicity:.3f}, "
                        f"avg: {avg_periodicity:.3f}). This is a characteristic signature "
                        f"of double JPEG compression — the image was likely saved as JPEG, "
                        f"edited or processed, and saved as JPEG again. This is a common "
                        f"indicator of image manipulation."
                    ),
                    severity="medium" if max_periodicity > 0.25 else "low",
                    confidence=round(dc_confidence, 2),
                    direction="neutral",  # double compression = editing evidence, not AI
                    details={
                        "max_periodicity": round(max_periodicity, 4),
                        "avg_periodicity": round(avg_periodicity, 4),
                        "coefficient_results": periodicities,
                    },
                ))
            else:
                evidence.append(Evidence(
                    detector=self.name,
                    finding="single_compression_consistent",
                    description=(
                        f"DCT coefficient histograms show no significant periodic artifacts "
                        f"(max periodicity: {max_periodicity:.3f}). Consistent with single "
                        f"JPEG compression — no evidence of re-saving detected."
                    ),
                    severity="low",
                    confidence=0.45,
                    direction="neutral",
                    details={
                        "max_periodicity": round(max_periodicity, 4),
                        "avg_periodicity": round(avg_periodicity, 4),
                    },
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

        # If we found double compression, add it to editing findings
        dc_findings = [e for e in evidence if e.finding == "double_compression_detected"]
        if dc_findings:
            evidence.append(Evidence(
                detector=self.name,
                finding="editing_software",
                description=(
                    "Double JPEG compression signature detected — this image has been "
                    "through at least two rounds of JPEG encoding, which typically occurs "
                    "when an image is opened in an editor and re-saved."
                ),
                severity="medium",
                confidence=dc_findings[0].confidence,
                direction="neutral",
            ))

        return evidence
