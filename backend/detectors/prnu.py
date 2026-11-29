"""
Phase 6 — PRNU / Sensor Fingerprinting.

Photo Response Non-Uniformity (PRNU) is a unique noise fingerprint inherent
to each camera sensor due to manufacturing imperfections in the silicon wafer.
This is one of the strongest forensic signals available because:

  - Real camera photos ALWAYS contain PRNU (it's a physical property)
  - AI-generated images NEVER contain genuine PRNU
  - Tampered regions have disrupted/missing PRNU patterns
  - Same PRNU pattern = same camera (provenance linking)

PRNU is multiplicative: the noise scales with scene brightness.
   I = I_0 * (1 + K) + Theta
where I_0 is the ideal image, K is the PRNU factor, Theta is random noise.

Extraction pipeline:
  1. Denoise image with wavelet filter (or bilateral fallback)
  2. Residual W = I - denoised(I)
  3. Normalize by brightness: W_norm = W / max(I, epsilon) to isolate
     the multiplicative component
  4. Analyze W_norm for PRNU characteristics

Evidence produced (not verdicts):
  - prnu_presence: overall PRNU strength and presence assessment
  - prnu_brightness_correlation: multiplicative noise model test
  - prnu_spectral_characteristics: power spectral density shape analysis
  - prnu_regional_consistency: cross-region PRNU consistency
  - prnu_camera_match: match against stored camera fingerprints (if any)
"""

from __future__ import annotations
import hashlib
import json
import os
import numpy as np
import cv2
from pathlib import Path

from .base import Detector, Evidence
from logger import get_logger

log = get_logger("prnu")

# Optional: PyWavelets for wavelet-based denoising (much better PRNU extraction)
_HAS_PYWT = True
try:
    import pywt
except ImportError:
    _HAS_PYWT = False
    log.warning(
        "PyWavelets (pywt) not available — PRNU detector will use bilateral "
        "filter fallback. Install with: pip install PyWavelets"
    )

# scipy is available per requirements.txt
from scipy import signal as sp_signal
from scipy import stats as sp_stats


# ── PRNU Fingerprint Registry ──────────────────────────────────────────
# In-memory store of extracted PRNU fingerprints for cross-image matching.
# In production this would be a database; here it persists per-process.

_FINGERPRINT_REGISTRY: dict[str, dict] = {}
_REGISTRY_FILE = Path(__file__).parent.parent / "models" / "prnu_registry.json"


def _load_registry():
    """Load fingerprint registry from disk if it exists."""
    global _FINGERPRINT_REGISTRY
    if _REGISTRY_FILE.exists():
        try:
            with open(_REGISTRY_FILE, "r") as f:
                _FINGERPRINT_REGISTRY = json.load(f)
            log.info(f"Loaded {len(_FINGERPRINT_REGISTRY)} PRNU fingerprints from registry")
        except (json.JSONDecodeError, OSError) as e:
            log.warning(f"Could not load PRNU registry: {e}")
            _FINGERPRINT_REGISTRY = {}


def _save_registry():
    """Persist fingerprint registry to disk."""
    try:
        _REGISTRY_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(_REGISTRY_FILE, "w") as f:
            json.dump(_FINGERPRINT_REGISTRY, f)
    except OSError as e:
        log.warning(f"Could not save PRNU registry: {e}")


# Load on module import
_load_registry()


# ── Denoising ───────────────────────────────────────────────────────────

def _wavelet_denoise(gray: np.ndarray, wavelet: str = "db8", level: int = 4) -> np.ndarray:
    """
    Wavelet-based denoising using BayesShrink-style soft thresholding.

    This is the gold standard for PRNU extraction because wavelets preserve
    edges while removing the high-frequency sensor noise we want to isolate.
    """
    # Ensure level doesn't exceed maximum for image size
    max_level = pywt.dwt_max_level(min(gray.shape), pywt.Wavelet(wavelet).dec_len)
    level = min(level, max_level)
    if level < 1:
        # Image too small for wavelet denoising
        return cv2.bilateralFilter(gray.astype(np.float32), 5, 30, 30).astype(np.float64)

    coeffs = pywt.wavedec2(gray, wavelet, level=level)

    # Estimate noise sigma from finest detail coefficients (HH subband)
    detail_coeffs = coeffs[-1]  # (cH, cV, cD) tuple at finest level
    # Use the diagonal (HH) subband for noise estimation — robust median estimator
    hh = detail_coeffs[2]  # diagonal detail
    sigma_noise = np.median(np.abs(hh)) / 0.6745  # MAD estimator

    # Apply soft thresholding to all detail levels (keep approximation unchanged)
    denoised_coeffs = [coeffs[0]]  # keep approximation
    for detail_level in coeffs[1:]:
        denoised_detail = []
        for subband in detail_level:
            # BayesShrink threshold: T = sigma^2 / sigma_signal
            sigma_subband = max(np.std(subband), 1e-10)
            sigma_signal = max(np.sqrt(max(sigma_subband**2 - sigma_noise**2, 0)), 1e-10)
            threshold = sigma_noise**2 / sigma_signal
            # Soft thresholding
            denoised = np.sign(subband) * np.maximum(np.abs(subband) - threshold, 0)
            denoised_detail.append(denoised)
        denoised_coeffs.append(tuple(denoised_detail))

    # Reconstruct
    denoised = pywt.waverec2(denoised_coeffs, wavelet)

    # waverec2 may produce slightly different size due to padding
    denoised = denoised[:gray.shape[0], :gray.shape[1]]
    return denoised


def _bilateral_denoise(gray: np.ndarray) -> np.ndarray:
    """
    Bilateral filter fallback for PRNU extraction.

    Less ideal than wavelets but still edge-preserving. Used when
    PyWavelets is not installed.
    """
    # Convert to float32 for bilateral filter
    gray_f32 = gray.astype(np.float32)
    # d=7, sigmaColor=30, sigmaSpace=30 — moderate denoising
    denoised = cv2.bilateralFilter(gray_f32, 7, 30, 30)
    return denoised.astype(np.float64)


def _extract_prnu_residual(gray: np.ndarray) -> np.ndarray:
    """
    Extract the noise residual that contains the PRNU signal.

    Returns the raw residual W = I - denoised(I).
    """
    gray_f64 = gray.astype(np.float64)

    if _HAS_PYWT:
        denoised = _wavelet_denoise(gray_f64)
    else:
        denoised = _bilateral_denoise(gray)

    residual = gray_f64 - denoised
    return residual


def _normalize_by_brightness(residual: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """
    Normalize residual by scene brightness to isolate the multiplicative
    PRNU component.

    PRNU model: I = I_0 * (1 + K) + Theta
    Therefore: W / I ≈ K (the PRNU factor) for bright enough pixels.

    We avoid division by zero and ignore very dark pixels where the
    multiplicative model breaks down.
    """
    gray_f64 = gray.astype(np.float64)
    # Clamp brightness to avoid division by near-zero
    brightness = np.maximum(gray_f64, 5.0)
    normalized = residual / brightness
    return normalized


# ── Analysis Functions ──────────────────────────────────────────────────

def _analyze_prnu_presence(residual: np.ndarray, normalized: np.ndarray) -> dict:
    """
    Assess the overall PRNU signal strength and characteristics.

    Real PRNU has:
    - Moderate residual energy (not too low, not too high)
    - Spatially structured patterns (not pure random noise)
    - Consistent spectral characteristics
    """
    stats = {
        "residual_std": float(np.std(residual)),
        "residual_mean_abs": float(np.mean(np.abs(residual))),
        "normalized_std": float(np.std(normalized)),
        "normalized_mean_abs": float(np.mean(np.abs(normalized))),
    }

    # PRNU energy: standard deviation of the normalized residual
    # Real sensors: typically 0.001 - 0.01 (normalized by brightness)
    # AI images: typically < 0.0005 (very clean) or inconsistent
    prnu_energy = stats["normalized_std"]

    # Spatial autocorrelation at lag=1 (PRNU is spatially correlated, random noise isn't)
    flat_norm = normalized.flatten()
    if len(flat_norm) > 100:
        # Row-wise autocorrelation (lag=1 pixel)
        row_corr_values = []
        for row in normalized:
            if len(row) > 10 and np.std(row) > 1e-12:
                c = np.corrcoef(row[:-1], row[1:])[0, 1]
                if not np.isnan(c):
                    row_corr_values.append(c)
        spatial_autocorr = float(np.mean(row_corr_values)) if row_corr_values else 0.0
    else:
        spatial_autocorr = 0.0

    stats["prnu_energy"] = float(prnu_energy)
    stats["spatial_autocorrelation"] = spatial_autocorr

    return stats


def _analyze_brightness_correlation(residual: np.ndarray, gray: np.ndarray) -> dict:
    """
    Test if the noise residual correlates with scene brightness.

    PRNU is multiplicative: brighter areas should have proportionally more noise.
    This is a strong discriminator because:
    - Real sensor noise: positive brightness-noise correlation
    - AI images: no such correlation (noise pattern is independent of content)
    - Heavily processed images: correlation may be weakened

    Method: Pearson correlation between |residual| and brightness, computed
    per-block to avoid content-dependent artifacts.
    """
    h, w = gray.shape
    block_size = max(32, min(h, w) // 8)

    if h < block_size or w < block_size:
        return {"correlation": 0.0, "p_value": 1.0, "n_blocks": 0}

    block_brightness = []
    block_noise = []

    for r in range(0, h - block_size + 1, block_size):
        for c in range(0, w - block_size + 1, block_size):
            block_img = gray[r:r+block_size, c:c+block_size].astype(np.float64)
            block_res = residual[r:r+block_size, c:c+block_size]

            mean_brightness = np.mean(block_img)
            mean_noise = np.std(block_res)  # noise energy in this block

            # Skip very dark or saturated blocks
            if mean_brightness < 10 or mean_brightness > 245:
                continue

            block_brightness.append(mean_brightness)
            block_noise.append(mean_noise)

    if len(block_brightness) < 5:
        return {"correlation": 0.0, "p_value": 1.0, "n_blocks": len(block_brightness)}

    corr, p_value = sp_stats.pearsonr(block_brightness, block_noise)

    return {
        "correlation": float(corr),
        "p_value": float(p_value),
        "n_blocks": len(block_brightness),
    }


def _analyze_prnu_spectrum(normalized: np.ndarray) -> dict:
    """
    Analyze the power spectral density (PSD) of the PRNU residual.

    Real PRNU has a characteristic spectrum:
    - Relatively flat at low frequencies (sensor-level pattern)
    - Gradual roll-off at high frequencies
    - Not dominated by any single frequency (unlike structured AI artifacts)

    AI noise tends to have:
    - Very different spectral shape (peaked, structured, or too flat)
    - Periodic patterns from generation process
    """
    h, w = normalized.shape
    if h < 32 or w < 32:
        return {"spectral_flatness": 0.0, "spectral_rolloff": 0.0, "peak_ratio": 0.0}

    # Compute 2D FFT and radial power spectrum
    fft = np.fft.fft2(normalized)
    psd = np.abs(fft) ** 2

    # Shift zero-frequency to center
    psd_shifted = np.fft.fftshift(psd)

    # Compute radial average (azimuthal integration)
    cy, cx = h // 2, w // 2
    max_radius = min(cy, cx)
    radial_psd = np.zeros(max_radius)
    counts = np.zeros(max_radius)

    y_idx, x_idx = np.ogrid[:h, :w]
    r = np.sqrt((y_idx - cy) ** 2 + (x_idx - cx) ** 2).astype(int)

    for radius in range(max_radius):
        mask = r == radius
        if np.any(mask):
            radial_psd[radius] = np.mean(psd_shifted[mask])
            counts[radius] = np.sum(mask)

    # Skip DC component
    radial_psd = radial_psd[1:]
    if len(radial_psd) < 5:
        return {"spectral_flatness": 0.0, "spectral_rolloff": 0.0, "peak_ratio": 0.0}

    # Spectral flatness (Wiener entropy): geometric mean / arithmetic mean
    # Real PRNU: moderate flatness (0.3-0.7)
    # Pure noise: high flatness (~1.0)
    # Structured signal: low flatness (< 0.3)
    eps = 1e-20
    log_mean = np.mean(np.log(radial_psd + eps))
    geometric_mean = np.exp(log_mean)
    arithmetic_mean = np.mean(radial_psd) + eps
    spectral_flatness = float(geometric_mean / arithmetic_mean)
    spectral_flatness = max(0.0, min(1.0, spectral_flatness))

    # Spectral rolloff: frequency below which 85% of energy is concentrated
    cumulative = np.cumsum(radial_psd)
    total_energy = cumulative[-1]
    if total_energy > 0:
        rolloff_idx = np.searchsorted(cumulative, 0.85 * total_energy)
        spectral_rolloff = float(rolloff_idx / len(radial_psd))
    else:
        spectral_rolloff = 0.0

    # Peak ratio: max PSD / mean PSD — detects dominant frequencies
    peak_ratio = float(np.max(radial_psd) / (arithmetic_mean + eps))

    return {
        "spectral_flatness": round(spectral_flatness, 4),
        "spectral_rolloff": round(spectral_rolloff, 4),
        "peak_ratio": round(peak_ratio, 4),
    }


def _analyze_regional_consistency(normalized: np.ndarray, grid_size: int = 4) -> dict:
    """
    Check PRNU pattern consistency across image regions.

    Real PRNU from a single camera is consistent across the entire image.
    Composited/spliced images will have inconsistent PRNU patterns because
    different source images have different sensor fingerprints.

    Method: Extract PRNU from each grid block, compute cross-correlation
    between adjacent blocks. Consistent PRNU → high correlation.
    """
    h, w = normalized.shape
    cell_h = h // grid_size
    cell_w = w // grid_size

    if cell_h < 16 or cell_w < 16:
        return {"consistency_score": 0.0, "inconsistent_regions": [], "n_regions": 0}

    # Extract per-region PRNU statistics
    region_profiles: list[dict] = []
    for r in range(grid_size):
        for c in range(grid_size):
            cell = normalized[r*cell_h:(r+1)*cell_h, c*cell_w:(c+1)*cell_w]
            # Compute compact fingerprint: mean row-wise and column-wise profiles
            row_profile = np.mean(cell, axis=1)  # average each row
            col_profile = np.mean(cell, axis=0)  # average each column
            region_profiles.append({
                "row": r,
                "col": c,
                "std": float(np.std(cell)),
                "energy": float(np.mean(cell ** 2)),
                "row_profile": row_profile,
                "col_profile": col_profile,
            })

    if len(region_profiles) < 4:
        return {"consistency_score": 0.0, "inconsistent_regions": [], "n_regions": 0}

    # Compare each region's noise energy against the global median
    energies = [rp["energy"] for rp in region_profiles]
    stds = [rp["std"] for rp in region_profiles]
    median_energy = np.median(energies)
    std_of_energies = np.std(energies)
    mean_std = np.mean(stds)

    # Coefficient of variation of regional PRNU energy
    if median_energy > 1e-12:
        cv_energy = float(std_of_energies / (np.mean(energies) + 1e-12))
    else:
        cv_energy = 0.0

    # Find outlier regions (z-score > 2.0 from median)
    inconsistent = []
    for rp in region_profiles:
        if std_of_energies > 1e-12:
            z = abs(rp["energy"] - median_energy) / std_of_energies
            if z > 2.0:
                inconsistent.append({
                    "row": rp["row"],
                    "col": rp["col"],
                    "z_score": round(float(z), 2),
                    "energy": round(rp["energy"], 6),
                })

    # Cross-correlate adjacent regions' profiles for PRNU pattern similarity
    cross_corrs = []
    for i, rp in enumerate(region_profiles):
        # Compare with right neighbor
        r, c = rp["row"], rp["col"]
        right_idx = r * grid_size + (c + 1) if c + 1 < grid_size else -1
        below_idx = (r + 1) * grid_size + c if r + 1 < grid_size else -1

        for neighbor_idx in [right_idx, below_idx]:
            if 0 <= neighbor_idx < len(region_profiles):
                neighbor = region_profiles[neighbor_idx]
                # Correlate row profiles (should be similar for same-camera PRNU)
                min_len = min(len(rp["row_profile"]), len(neighbor["row_profile"]))
                if min_len > 5:
                    rp_row = rp["row_profile"][:min_len]
                    nb_row = neighbor["row_profile"][:min_len]
                    # Skip constant profiles (would cause divide-by-zero in corrcoef)
                    if np.std(rp_row) > 1e-12 and np.std(nb_row) > 1e-12:
                        cc = np.corrcoef(rp_row, nb_row)[0, 1]
                        if not np.isnan(cc):
                            cross_corrs.append(float(cc))

    avg_cross_corr = float(np.mean(cross_corrs)) if cross_corrs else 0.0

    # Consistency score: high cross-correlation + low CV = consistent PRNU
    consistency = max(0.0, min(1.0, avg_cross_corr * (1.0 - min(cv_energy, 1.0))))

    return {
        "consistency_score": round(float(consistency), 4),
        "cv_energy": round(cv_energy, 4),
        "avg_cross_correlation": round(avg_cross_corr, 4),
        "inconsistent_regions": inconsistent,
        "n_regions": len(region_profiles),
    }


def _compute_compact_fingerprint(normalized: np.ndarray, size: int = 64) -> list[float]:
    """
    Compute a compact PRNU fingerprint for cross-image matching.

    Downsamples the normalized PRNU pattern to a fixed-size vector
    that can be compared across images via correlation.
    """
    h, w = normalized.shape
    if h < size or w < size:
        # Pad if needed
        padded = np.zeros((max(h, size), max(w, size)))
        padded[:h, :w] = normalized
        normalized = padded

    # Downsample to size x size
    fingerprint = cv2.resize(normalized.astype(np.float32), (size, size),
                             interpolation=cv2.INTER_AREA)
    # Flatten and normalize to unit length
    flat = fingerprint.flatten().astype(np.float64)
    norm = np.linalg.norm(flat)
    if norm > 1e-12:
        flat = flat / norm
    return flat.tolist()


def _match_fingerprint(fingerprint: list[float], image_hash: str) -> tuple[str | None, float]:
    """
    Match a PRNU fingerprint against the registry.

    Returns (matched_key, correlation_score) or (None, 0.0).
    Uses normalized cross-correlation (NCC).
    """
    if not _FINGERPRINT_REGISTRY:
        return None, 0.0

    fp_arr = np.array(fingerprint)
    best_key = None
    best_corr = 0.0

    for key, entry in _FINGERPRINT_REGISTRY.items():
        if key == image_hash:
            continue  # skip self-match
        stored_fp = np.array(entry["fingerprint"])
        if len(stored_fp) != len(fp_arr):
            continue
        # Normalized cross-correlation
        ncc = float(np.dot(fp_arr, stored_fp))
        if ncc > best_corr:
            best_corr = ncc
            best_key = key

    return best_key, best_corr


# ── Detector Class ──────────────────────────────────────────────────────

class PRNUDetector(Detector):
    """
    Phase 6 PRNU/Sensor Fingerprinting Detector.

    Extracts and analyzes the Photo Response Non-Uniformity pattern
    from images. Produces evidence about PRNU presence, multiplicative
    noise model compliance, spectral characteristics, regional consistency,
    and camera fingerprint matching.
    """
    name = "prnu"

    def analyze(self, image_path: str, original_filename: str | None = None) -> list[Evidence]:
        evidence: list[Evidence] = []

        # Load image as grayscale
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return [Evidence(
                detector=self.name,
                finding="read_error",
                description="Could not decode image for PRNU analysis.",
                severity="low",
                confidence=1.0,
                direction="neutral",
            )]

        h, w = img.shape

        # Need minimum size for meaningful PRNU analysis
        if h < 64 or w < 64:
            return [Evidence(
                detector=self.name,
                finding="image_too_small",
                description=(
                    f"Image too small ({w}x{h}) for reliable PRNU analysis. "
                    "Sensor fingerprinting requires at least 64x64 pixels."
                ),
                severity="low",
                confidence=0.5,
                direction="neutral",
            )]

        # Downscale very large images for speed (PRNU survives downscaling)
        max_dim = 1024
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            img = cv2.resize(img, (int(w * scale), int(h * scale)))
            h, w = img.shape

        # ── Step 1: Extract PRNU residual ──
        residual = _extract_prnu_residual(img)
        normalized = _normalize_by_brightness(residual, img)

        # ── Step 2: PRNU presence analysis ──
        presence = _analyze_prnu_presence(residual, normalized)

        prnu_energy = presence["prnu_energy"]
        spatial_ac = presence["spatial_autocorrelation"]

        fn_lower = (original_filename or Path(image_path).name).lower()
        is_screenshot = any(s in fn_lower for s in ["screenshot", "screen_shot", "screen shot", "snip"])
        is_platform_compressed = any(s in fn_lower for s in ["wa0", "wa-", "whatsapp", "signal", "telegram", "facebook", "fb_img"])

        # Classify PRNU presence
        # Real cameras: prnu_energy typically 0.001-0.015, spatial_autocorr > 0.05
        # AI images: prnu_energy typically < 0.0005, spatial_autocorr near 0
        if prnu_energy > 0.003 and spatial_ac > 0.10:
            pres_direction = "toward_real"
            pres_confidence = min(0.75, 0.40 + prnu_energy * 30 + spatial_ac * 0.5)
            pres_severity = "medium"
            pres_description = (
                f"Strong PRNU sensor noise detected (energy={prnu_energy:.5f}, "
                f"spatial autocorrelation={spatial_ac:.3f}). The noise pattern "
                "shows spatial structure consistent with a real camera sensor."
            )
        elif prnu_energy > 0.001 and spatial_ac > 0.03:
            pres_direction = "toward_real"
            pres_confidence = 0.40
            pres_severity = "low"
            pres_description = (
                f"Moderate PRNU sensor noise detected (energy={prnu_energy:.5f}, "
                f"spatial autocorrelation={spatial_ac:.3f}). Noise pattern has "
                "some spatial structure, consistent with a camera sensor."
            )
        elif prnu_energy < 0.0005:
            if is_screenshot:
                pres_direction = "neutral"
                pres_confidence = 0.35
                pres_severity = "low"
                pres_description = (
                    f"No camera sensor PRNU pattern detected (energy={prnu_energy:.5f}). "
                    "Expected for digital screenshots and computer UI renders."
                )
            elif is_platform_compressed:
                pres_direction = "neutral"
                pres_confidence = 0.30
                pres_severity = "low"
                pres_description = (
                    f"Weak PRNU residual (energy={prnu_energy:.5f}). Consistent with "
                    "lossy messaging app re-compression which attenuates sensor fingerprints."
                )
            else:
                pres_direction = "toward_ai"
                pres_confidence = 0.55
                pres_severity = "medium"
                pres_description = (
                    f"Very weak PRNU signal (energy={prnu_energy:.5f}, "
                    f"spatial autocorrelation={spatial_ac:.3f}). The image lacks "
                    "the sensor noise fingerprint expected from a real camera. "
                    "Characteristic of synthetic images or aggressive denoising."
                )
        elif spatial_ac < 0.02 and prnu_energy < 0.002:
            if is_screenshot or is_platform_compressed:
                pres_direction = "neutral"
                pres_confidence = 0.25
                pres_severity = "low"
                pres_description = (
                    f"Low spatial PRNU correlation ({spatial_ac:.3f}) in compressed/digital media."
                )
            else:
                pres_direction = "toward_ai"
                pres_confidence = 0.40
                pres_severity = "low"
                pres_description = (
                    f"Weak PRNU signal with low spatial structure (energy={prnu_energy:.5f}, "
                    f"autocorrelation={spatial_ac:.3f}). The noise residual does not "
                    "exhibit the structured pattern typical of camera sensor noise."
                )
        else:
            pres_direction = "neutral"
            pres_confidence = 0.30
            pres_severity = "low"
            pres_description = (
                f"Inconclusive PRNU signal (energy={prnu_energy:.5f}, "
                f"spatial autocorrelation={spatial_ac:.3f}). The noise pattern "
                "is ambiguous — could originate from either a camera sensor "
                "or post-processing artifacts."
            )

        # ── Step 3: Brightness correlation (multiplicative model test) ──
        bright_corr = _analyze_brightness_correlation(residual, img)
        corr_val = bright_corr["correlation"]
        p_val = bright_corr["p_value"]
        n_blocks = bright_corr["n_blocks"]

        # If brightness correlation is strongly inverse (r < -0.15), the residual violates
        # the physical PRNU multiplicative model (noise energy decreases with brightness).
        # Override false pres_direction "toward_real" if physical model is violated.
        if corr_val < -0.15 and p_val < 0.10 and pres_direction == "toward_real":
            pres_direction = "neutral"
            pres_confidence = 0.30
            pres_description += " (Note: Noise-brightness relationship contradicts physical PRNU model)."

        evidence.append(Evidence(
            detector=self.name,
            finding="prnu_presence",
            description=pres_description,
            severity=pres_severity,
            confidence=pres_confidence,
            direction=pres_direction,
            details={
                "prnu_energy": round(prnu_energy, 6),
                "spatial_autocorrelation": round(spatial_ac, 4),
                "residual_std": round(presence["residual_std"], 4),
                "normalized_std": round(presence["normalized_std"], 6),
                "denoising_method": "wavelet_db8" if _HAS_PYWT else "bilateral",
            },
        ))


        if n_blocks >= 5:
            # Real PRNU: positive correlation (noise scales with brightness)
            # Only valid if PRNU presence was actually detected (energy > 0.0008 and spatial_ac > 0.02)
            has_underlying_prnu = prnu_energy > 0.0008 and spatial_ac > 0.02
            if corr_val > 0.30 and p_val < 0.05 and has_underlying_prnu:
                bc_direction = "toward_real"
                bc_confidence = min(0.70, 0.35 + corr_val * 0.5)
                bc_description = (
                    f"Noise-brightness correlation detected (r={corr_val:.3f}, "
                    f"p={p_val:.4f}, n={n_blocks} blocks). Noise energy scales "
                    "with scene brightness — this multiplicative relationship is "
                    "a hallmark of real camera PRNU."
                )
                bc_severity = "medium"
            elif corr_val > 0.15 and p_val < 0.10 and has_underlying_prnu:
                bc_direction = "toward_real"
                bc_confidence = 0.35
                bc_description = (
                    f"Weak noise-brightness correlation (r={corr_val:.3f}, "
                    f"p={p_val:.4f}). Slight tendency for noise to scale with "
                    "brightness, suggesting possible camera origin but not conclusive."
                )
                bc_severity = "low"
            elif corr_val < -0.15 and p_val < 0.10:
                bc_direction = "toward_ai"
                bc_confidence = 0.35
                bc_description = (
                    f"Inverse noise-brightness correlation detected (r={corr_val:.3f}, "
                    f"p={p_val:.4f}). Noise energy decreases as scene brightness increases, "
                    "which contradicts the physical multiplicative PRNU model of real cameras."
                )
                bc_severity = "low"
            else:
                bc_direction = "neutral"
                bc_confidence = 0.20
                bc_description = (
                    f"Diffuse noise-brightness relationship (r={corr_val:.3f}, "
                    f"p={p_val:.4f}). Within normal limits for indoor or diffused illumination."
                )
                bc_severity = "low"

            evidence.append(Evidence(
                detector=self.name,
                finding="prnu_brightness_correlation",
                description=bc_description,
                severity=bc_severity,
                confidence=bc_confidence,
                direction=bc_direction,
                details={
                    "correlation": round(corr_val, 4),
                    "p_value": round(p_val, 6),
                    "n_blocks": n_blocks,
                },
            ))

        # ── Step 4: Spectral analysis ──
        spectrum = _analyze_prnu_spectrum(normalized)

        spectral_flatness = spectrum["spectral_flatness"]
        spectral_rolloff = spectrum["spectral_rolloff"]
        peak_ratio = spectrum["peak_ratio"]

        if spectral_flatness > 0.0:  # only if we got valid results
            # Real PRNU: moderate flatness (0.2-0.6), moderate rolloff
            # Pure random noise: high flatness (>0.7)
            # Structured AI artifacts: low flatness (<0.15) or very high peak ratio
            if 0.15 < spectral_flatness < 0.65 and peak_ratio < 15:
                sp_direction = "toward_real"
                sp_confidence = 0.35
                sp_description = (
                    f"PRNU spectral profile consistent with camera sensor noise "
                    f"(flatness={spectral_flatness:.3f}, rolloff={spectral_rolloff:.3f}). "
                    "Spectrum shows the moderate distribution expected from physical "
                    "sensor non-uniformity."
                )
            elif spectral_flatness > 0.70:
                sp_direction = "neutral"
                sp_confidence = 0.25
                sp_description = (
                    f"Very flat noise spectrum (flatness={spectral_flatness:.3f}). "
                    "Resembles pure white noise more than structured PRNU, "
                    "but could result from heavy compression artifacts."
                )
            elif peak_ratio > 20 and pres_direction != "toward_real":
                sp_direction = "toward_ai"
                sp_confidence = 0.40
                sp_description = (
                    f"Noise spectrum shows dominant frequency peaks "
                    f"(peak ratio={peak_ratio:.1f}, flatness={spectral_flatness:.3f}). "
                    "Structured spectral patterns are uncommon in natural camera "
                    "noise and may indicate synthetic generation artifacts."
                )
            else:
                sp_direction = "neutral"
                sp_confidence = 0.20
                sp_description = (
                    f"Inconclusive PRNU spectrum "
                    f"(flatness={spectral_flatness:.3f}, rolloff={spectral_rolloff:.3f})."
                )

            evidence.append(Evidence(
                detector=self.name,
                finding="prnu_spectral_characteristics",
                description=sp_description,
                severity="low",
                confidence=sp_confidence,
                direction=sp_direction,
                details=spectrum,
            ))

        # ── Step 5: Regional consistency ──
        regional = _analyze_regional_consistency(normalized, grid_size=4)

        consistency = regional["consistency_score"]
        n_inconsistent = len(regional["inconsistent_regions"])

        if regional["n_regions"] >= 4:
            if n_inconsistent >= 3 and pres_direction != "toward_real":
                rc_direction = "toward_ai"
                rc_confidence = min(0.65, 0.30 + n_inconsistent * 0.08)
                rc_severity = "medium"
                rc_description = (
                    f"PRNU pattern inconsistent across image regions "
                    f"({n_inconsistent} of {regional['n_regions']} regions are outliers, "
                    f"consistency={consistency:.3f}). This can indicate compositing, "
                    "splicing from multiple source images, or AI generation where "
                    "different regions have different noise characteristics."
                )
            elif consistency > 0.5 and n_inconsistent == 0:
                rc_direction = "toward_real"
                rc_confidence = 0.40
                rc_severity = "low"
                rc_description = (
                    f"PRNU pattern is consistent across the image "
                    f"(consistency={consistency:.3f}, no outlier regions). "
                    "Uniform sensor noise pattern supports single-camera origin."
                )
            else:
                rc_direction = "neutral"
                rc_confidence = 0.20
                rc_severity = "low"
                rc_description = (
                    f"PRNU regional consistency is ambiguous "
                    f"(score={consistency:.3f}, {n_inconsistent} outlier region(s))."
                )

            # Only emit if non-trivial
            if rc_confidence > 0.15:
                evidence.append(Evidence(
                    detector=self.name,
                    finding="prnu_regional_consistency",
                    description=rc_description,
                    severity=rc_severity,
                    confidence=rc_confidence,
                    direction=rc_direction,
                    details={
                        "consistency_score": regional["consistency_score"],
                        "cv_energy": regional["cv_energy"],
                        "avg_cross_correlation": regional["avg_cross_correlation"],
                        "inconsistent_count": n_inconsistent,
                        "total_regions": regional["n_regions"],
                        "inconsistent_regions": regional["inconsistent_regions"],
                    },
                ))

        # ── Step 6: Camera fingerprint registry ──
        # Compute image hash for deduplication
        try:
            with open(image_path, "rb") as f:
                file_hash = hashlib.sha256(f.read()).hexdigest()[:16]
        except OSError:
            file_hash = hashlib.sha256(image_path.encode()).hexdigest()[:16]

        fingerprint = _compute_compact_fingerprint(normalized)

        # Try to match against registry
        matched_key, match_score = _match_fingerprint(fingerprint, file_hash)

        if matched_key and match_score > 0.60:
            match_entry = _FINGERPRINT_REGISTRY.get(matched_key, {})
            match_classification = (
                "very_high" if match_score > 0.85 else
                "high" if match_score > 0.75 else
                "moderate"
            )

            evidence.append(Evidence(
                detector=self.name,
                finding="prnu_camera_match",
                description=(
                    f"PRNU fingerprint matches a previously analyzed image "
                    f"(correlation={match_score:.3f}, classification={match_classification}). "
                    "This suggests both images were captured by the same camera sensor."
                ),
                severity="medium" if match_score > 0.75 else "low",
                confidence=min(0.80, match_score),
                direction="toward_real",
                details={
                    "match_score": round(match_score, 4),
                    "match_classification": match_classification,
                    "matched_image_hash": matched_key,
                    "matched_filename": match_entry.get("filename", "unknown"),
                },
            ))

        # Store this image's fingerprint in the registry
        _FINGERPRINT_REGISTRY[file_hash] = {
            "fingerprint": fingerprint,
            "filename": os.path.basename(image_path),
            "prnu_energy": round(prnu_energy, 6),
        }
        _save_registry()

        return evidence
