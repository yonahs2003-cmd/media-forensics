"""
Phase 6 — PRNU / Sensor Fingerprinting & Bayer Chromatic-Luminance Coupling.

Photo Response Non-Uniformity (PRNU) is a unique noise fingerprint inherent
to each camera sensor due to manufacturing imperfections in the silicon wafer,
and physical Bayer Color Filter Array (CFA) optics impose strong inter-channel
coupling alongside ISP chrominance noise suppression:

  I = I_0 * (1 + K) + Theta

Extraction pipeline:
  1. Compute spatially adaptive Mihcak multi-window Wiener residual W = I - Wiener(I)
     with Chen et al. row/column zero-mean normalization (robust across CPU platforms
     without PyWavelets bilateral energy explosion)
  2. Mask flat low-gradient midtones and normalize by brightness: W_norm = W / max(I, 15.0)
  3. Analyze W_norm for PRNU energy, directional autocorrelation, brightness correlation,
     spectral flatness, and regional energy consistency
  4. Analyze cross-channel RGB Bayer residual correlation (R-G, CFA difference-to-luma)
     and YCbCr chromatic-to-luminance residual ratio (chroma_y)
  5. Match compact 64x64 PRNU fingerprint against persisted camera registry

Evidence produced (not verdicts):
  - prnu_presence: overall PRNU strength and spatial structure assessment
  - prnu_brightness_correlation: multiplicative noise model test
  - prnu_spectral_characteristics: power spectral density shape analysis
  - prnu_regional_consistency: cross-region PRNU uniformity check
  - prnu_bayer_channel_coupling: cross-channel Bayer CFA & chroma-luma coupling
  - prnu_camera_match: match against stored camera fingerprints (if any)
"""

from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
from scipy import stats as sp_stats

from .base import Detector, Evidence
from logger import get_logger

log = get_logger("prnu")

# Optional: PyWavelets kept for reference helpers; primary extraction uses
# deterministic zero-dependency Mihcak multi-window Wiener filtering.
_HAS_PYWT = True
try:
    import pywt
except ImportError:
    _HAS_PYWT = False


# ── PRNU Fingerprint Registry ──────────────────────────────────────────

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


_load_registry()


# ── Denoising & Mask Helpers ────────────────────────────────────────────

def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Variance-guarded Pearson correlation returning 0.0 on degenerate inputs."""
    af, bf = a.ravel(), b.ravel()
    if len(af) < 30:
        return 0.0
    sa, sb = float(np.std(af)), float(np.std(bf))
    if sa < 1e-12 or sb < 1e-12:
        return 0.0
    val = float(np.corrcoef(af, bf)[0, 1])
    return 0.0 if np.isnan(val) else val


def _wavelet_denoise(gray: np.ndarray, wavelet: str = "db8", level: int = 4) -> np.ndarray:
    """Wavelet BayesShrink denoising retained for environments with PyWavelets."""
    max_level = pywt.dwt_max_level(min(gray.shape), pywt.Wavelet(wavelet).dec_len)
    level = min(level, max_level)
    if level < 1:
        return cv2.bilateralFilter(gray.astype(np.float32), 5, 30, 30).astype(np.float64)

    coeffs = pywt.wavedec2(gray, wavelet, level=level)
    hh = coeffs[-1][2]
    sigma_noise = np.median(np.abs(hh)) / 0.6745
    denoised_coeffs = [coeffs[0]]
    for detail_level in coeffs[1:]:
        denoised_detail = []
        for subband in detail_level:
            sigma_subband = max(np.std(subband), 1e-10)
            sigma_signal = max(np.sqrt(max(sigma_subband**2 - sigma_noise**2, 0)), 1e-10)
            threshold = sigma_noise**2 / sigma_signal
            denoised_detail.append(np.sign(subband) * np.maximum(np.abs(subband) - threshold, 0))
        denoised_coeffs.append(tuple(denoised_detail))
    denoised = pywt.waverec2(denoised_coeffs, wavelet)
    return denoised[:gray.shape[0], :gray.shape[1]]


def _mihcak_wiener_residual(channel: np.ndarray) -> np.ndarray:
    """
    Extract spatially adaptive Mihcak multi-window Wiener noise residual with
    Chen et al. zero-mean row/column normalization.

    Prevents scene-edge leakage into W while keeping physical PRNU energy scale
    consistent without external PyWavelets C extensions.
    """
    ch = channel.astype(np.float64)
    hh_kernel = np.array([[0.5, -0.5], [-0.5, 0.5]], dtype=np.float64)
    hh = cv2.filter2D(ch, cv2.CV_64F, hh_kernel, borderType=cv2.BORDER_REFLECT)
    sigma_n = max(float(np.median(np.abs(hh)) / 0.6745), 0.25)
    nvar = sigma_n ** 2

    v_min = np.full_like(ch, np.inf)
    for w in (3, 5, 7):
        mu = cv2.blur(ch, (w, w))
        mu2 = cv2.blur(ch * ch, (w, w))
        loc_v = np.maximum(0.0, mu2 - mu * mu - nvar)
        v_min = np.minimum(v_min, loc_v)

    mu3 = cv2.blur(ch, (3, 3))
    residual = (ch - mu3) * (nvar / (v_min + nvar + 1e-12))
    residual = residual - np.mean(residual, axis=1, keepdims=True)
    residual = residual - np.mean(residual, axis=0, keepdims=True)
    return residual


def _extract_prnu_residual(gray: np.ndarray) -> np.ndarray:
    """Extract zero-mean Mihcak Wiener PRNU residual W."""
    return _mihcak_wiener_residual(gray)


def _low_gradient_mask(
    gray: np.ndarray,
    percentile: float = 45.0,
    min_lum: float = 15.0,
    max_lum: float = 240.0,
) -> np.ndarray:
    """Return boolean mask of smooth midtone pixels free of hard texture edges."""
    gray_f = gray.astype(np.float64)
    gx = cv2.Sobel(gray_f, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_64F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy)
    valid = (gray_f >= min_lum) & (gray_f <= max_lum)
    if np.sum(valid) < 50:
        valid = np.ones_like(gray_f, dtype=bool)
    thresh = float(np.percentile(gmag[valid], percentile))
    mask = (gmag <= thresh) & valid
    return mask if np.sum(mask) >= 50 else valid


def _normalize_by_brightness(residual: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """Normalize residual W by clamped brightness to isolate multiplicative K."""
    brightness = np.maximum(gray.astype(np.float64), 15.0)
    return residual / brightness


# ── Analysis Functions ──────────────────────────────────────────────────

def _analyze_prnu_presence(
    residual: np.ndarray,
    normalized: np.ndarray,
    flat_mask: np.ndarray,
) -> dict:
    """Assess flat-region PRNU energy and directional lag-1 autocorrelation."""
    flat_res = residual[flat_mask]
    flat_norm = normalized[flat_mask]
    prnu_energy = float(np.std(flat_norm))
    ac_row = _safe_corr(residual[:, :-1], residual[:, 1:])
    ac_col = _safe_corr(residual[:-1, :], residual[1:, :])

    return {
        "residual_std": float(np.std(flat_res)),
        "residual_mean_abs": float(np.mean(np.abs(flat_res))),
        "normalized_std": prnu_energy,
        "normalized_mean_abs": float(np.mean(np.abs(flat_norm))),
        "prnu_energy": prnu_energy,
        "spatial_autocorrelation": ac_row,
        "vertical_autocorrelation": ac_col,
    }


def _analyze_brightness_correlation(
    residual: np.ndarray,
    gray: np.ndarray,
    flat_mask: np.ndarray,
) -> dict:
    """Test multiplicative brightness-noise scaling inside low-gradient blocks."""
    h, w = gray.shape
    block_size = max(32, min(h, w) // 8)
    if h < block_size or w < block_size:
        return {"correlation": 0.0, "p_value": 1.0, "n_blocks": 0}

    block_brightness = []
    block_noise = []
    min_pixels = int(block_size * block_size * 0.20)

    for r in range(0, h - block_size + 1, block_size):
        for c in range(0, w - block_size + 1, block_size):
            m = flat_mask[r:r + block_size, c:c + block_size]
            if int(np.sum(m)) < min_pixels:
                continue
            b_mean = float(np.mean(gray[r:r + block_size, c:c + block_size][m]))
            if b_mean < 12.0 or b_mean > 242.0:
                continue
            n_std = float(np.std(residual[r:r + block_size, c:c + block_size][m]))
            block_brightness.append(b_mean)
            block_noise.append(n_std)

    if len(block_brightness) < 5 or np.std(block_brightness) < 1e-6 or np.std(block_noise) < 1e-10:
        return {"correlation": 0.0, "p_value": 1.0, "n_blocks": len(block_brightness)}

    corr, p_value = sp_stats.pearsonr(block_brightness, block_noise)
    return {
        "correlation": 0.0 if np.isnan(corr) else float(corr),
        "p_value": 1.0 if np.isnan(p_value) else float(p_value),
        "n_blocks": len(block_brightness),
    }


def _analyze_prnu_spectrum(normalized: np.ndarray) -> dict:
    """Analyze radial PSD flatness (Wiener entropy), rolloff, and peak ratio."""
    h, w = normalized.shape
    if h < 32 or w < 32:
        return {"spectral_flatness": 0.0, "spectral_rolloff": 0.0, "peak_ratio": 0.0}

    psd_shifted = np.fft.fftshift(np.abs(np.fft.fft2(normalized)) ** 2)
    cy, cx = h // 2, w // 2
    max_radius = min(cy, cx)
    y_idx, x_idx = np.ogrid[:h, :w]
    r_map = np.sqrt((y_idx - cy) ** 2 + (x_idx - cx) ** 2).astype(int)

    radial_psd = np.array([
        float(np.mean(psd_shifted[r_map == rad])) if np.any(r_map == rad) else 0.0
        for rad in range(1, max_radius)
    ])
    if len(radial_psd) < 5:
        return {"spectral_flatness": 0.0, "spectral_rolloff": 0.0, "peak_ratio": 0.0}

    eps = 1e-20
    geometric_mean = float(np.exp(np.mean(np.log(radial_psd + eps))))
    arithmetic_mean = float(np.mean(radial_psd) + eps)
    spectral_flatness = max(0.0, min(1.0, geometric_mean / arithmetic_mean))

    cumulative = np.cumsum(radial_psd)
    total_energy = float(cumulative[-1])
    spectral_rolloff = (
        float(np.searchsorted(cumulative, 0.85 * total_energy) / len(radial_psd))
        if total_energy > 0 else 0.0
    )
    peak_ratio = float(np.max(radial_psd) / arithmetic_mean)

    return {
        "spectral_flatness": round(spectral_flatness, 4),
        "spectral_rolloff": round(spectral_rolloff, 4),
        "peak_ratio": round(peak_ratio, 4),
    }


def _analyze_regional_consistency(
    normalized: np.ndarray,
    flat_mask: np.ndarray,
    grid_size: int = 4,
) -> dict:
    """Assess flat-region PRNU energy consistency across a grid_size x grid_size layout."""
    h, w = normalized.shape
    cell_h, cell_w = h // grid_size, w // grid_size
    if cell_h < 16 or cell_w < 16:
        return {
            "consistency_score": 0.0,
            "cv_energy": 0.0,
            "avg_cross_correlation": 0.0,
            "inconsistent_regions": [],
            "n_regions": 0,
        }

    region_profiles: list[dict] = []
    for r in range(grid_size):
        for c in range(grid_size):
            sl_r = slice(r * cell_h, (r + 1) * cell_h)
            sl_c = slice(c * cell_w, (c + 1) * cell_w)
            cell = normalized[sl_r, sl_c]
            cmask = flat_mask[sl_r, sl_c]
            vals = cell[cmask] if int(np.sum(cmask)) >= 20 else cell.ravel()
            region_profiles.append({
                "row": r,
                "col": c,
                "energy": float(np.mean(vals ** 2)),
                "row_profile": np.mean(cell, axis=1),
            })

    energies = np.array([rp["energy"] for rp in region_profiles], dtype=np.float64)
    median_energy = float(np.median(energies))
    std_energies = float(np.std(energies))
    cv_energy = float(std_energies / (float(np.mean(energies)) + 1e-12)) if median_energy > 1e-12 else 0.0
    iqr_energy = float(np.percentile(energies, 75) - np.percentile(energies, 25))
    cv_robust = float(iqr_energy / (median_energy + 1e-12)) if median_energy > 1e-12 else 0.0

    inconsistent = []
    if std_energies > 1e-12:
        for rp in region_profiles:
            z = abs(rp["energy"] - median_energy) / std_energies
            if z > 2.0:
                inconsistent.append({
                    "row": rp["row"],
                    "col": rp["col"],
                    "z_score": round(float(z), 2),
                    "energy": round(rp["energy"], 6),
                })

    cross_corrs = []
    for rp in region_profiles:
        r, c = rp["row"], rp["col"]
        for nb_r, nb_c in ((r, c + 1), (r + 1, c)):
            if nb_r < grid_size and nb_c < grid_size:
                nb = region_profiles[nb_r * grid_size + nb_c]
                cc = _safe_corr(rp["row_profile"], nb["row_profile"])
                if cc != 0.0:
                    cross_corrs.append(cc)

    avg_cc = float(np.mean(cross_corrs)) if cross_corrs else 0.0
    iqr_stability = max(0.0, 1.0 - min(cv_robust * 0.45, 1.0))
    consistency = max(0.0, min(1.0, 0.75 * iqr_stability + 0.25 * max(0.0, avg_cc)))

    return {
        "consistency_score": round(consistency, 4),
        "cv_energy": round(cv_energy, 4),
        "avg_cross_correlation": round(avg_cc, 4),
        "inconsistent_regions": inconsistent,
        "n_regions": len(region_profiles),
    }


def _analyze_bayer_channel_coupling(
    bgr: np.ndarray,
    flat_mask: np.ndarray,
    raw_gray_std: float,
    is_jpeg: bool,
) -> dict | None:
    """
    Quantify Bayer CFA inter-channel residual coupling and chromatic-to-luminance
    Wiener noise balance across R, G, B and YCbCr components.

    Returns None on pure grayscale inputs lacking chrominance channels.
    """
    bf = bgr.astype(np.float64)
    b, g, r = bf[:, :, 0], bf[:, :, 1], bf[:, :, 2]
    if np.allclose(b, g, atol=1.0) and np.allclose(g, r, atol=1.0):
        return None

    wr = _mihcak_wiener_residual(r)
    wgr = _mihcak_wiener_residual(g)
    wb = _mihcak_wiener_residual(b)

    rgb_rg = _safe_corr(wr[flat_mask], wgr[flat_mask])
    rgb_rb = _safe_corr(wr[flat_mask], wb[flat_mask])
    cfa_diff = wgr - 0.5 * (wr + wb)
    cfa_luma = float(np.std(cfa_diff[flat_mask]) / (raw_gray_std + 1e-12))

    chroma_y: float | None = None
    if not is_jpeg:
        yc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb).astype(np.float64)
        wcr = _mihcak_wiener_residual(yc[:, :, 1])
        wcb = _mihcak_wiener_residual(yc[:, :, 2])
        wy = _mihcak_wiener_residual(yc[:, :, 0])
        chroma_y = float((np.std(wcr) + np.std(wcb)) / (2.0 * np.std(wy) + 1e-12))

    z_rg = float(np.clip((0.79 - rgb_rg) / 0.16, -1.0, 1.0))
    z_cfa = float(np.clip((cfa_luma - 0.55) / 0.20, -1.0, 1.0))
    if chroma_y is not None:
        z_cy = float(np.clip((chroma_y - 0.145) / 0.07, -1.0, 1.0))
        p_bayer = 0.5 + 0.5 * (0.48 * z_cy + 0.30 * z_rg + 0.22 * z_cfa)
    else:
        p_bayer = 0.5 + 0.5 * (0.58 * z_rg + 0.42 * z_cfa)

    return {
        "p_bayer": round(float(np.clip(p_bayer, 0.0, 1.0)), 4),
        "rgb_rg": round(rgb_rg, 4),
        "rgb_rb": round(rgb_rb, 4),
        "cfa_luma": round(cfa_luma, 4),
        "chroma_y": round(chroma_y, 4) if chroma_y is not None else None,
        "is_jpeg": is_jpeg,
    }


def _compute_compact_fingerprint(normalized: np.ndarray, size: int = 64) -> list[float]:
    """Compute a compact unit-normalized 64x64 PRNU vector for registry matching."""
    h, w = normalized.shape
    if h < size or w < size:
        padded = np.zeros((max(h, size), max(w, size)), dtype=np.float64)
        padded[:h, :w] = normalized
        normalized = padded
    fingerprint = cv2.resize(normalized.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
    flat = fingerprint.flatten().astype(np.float64)
    norm = float(np.linalg.norm(flat))
    if norm > 1e-12:
        flat = flat / norm
    return flat.tolist()


def _match_fingerprint(fingerprint: list[float], image_hash: str) -> tuple[str | None, float]:
    """Match a unit-norm fingerprint against stored camera profiles via NCC."""
    if not _FINGERPRINT_REGISTRY:
        return None, 0.0
    fp_arr = np.array(fingerprint)
    best_key = None
    best_corr = 0.0
    for key, entry in _FINGERPRINT_REGISTRY.items():
        if key == image_hash:
            continue
        stored_fp = np.array(entry["fingerprint"])
        if len(stored_fp) != len(fp_arr):
            continue
        ncc = float(np.dot(fp_arr, stored_fp))
        if ncc > best_corr:
            best_corr = ncc
            best_key = key
    return best_key, best_corr


# ── Detector Class ──────────────────────────────────────────────────────

class PRNUDetector(Detector):
    """
    Phase 6 PRNU/Sensor Fingerprinting & Bayer Coupling Detector.
    """
    name = "prnu"

    def analyze(self, image_path: str, original_filename: str | None = None) -> list[Evidence]:
        evidence: list[Evidence] = []

        bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if bgr is None:
            return [Evidence(
                detector=self.name,
                finding="read_error",
                description="Could not decode image for PRNU analysis.",
                severity="low",
                confidence=1.0,
                direction="neutral",
            )]

        h, w = bgr.shape[:2]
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

        if max(h, w) > 1024:
            scale = 1024 / max(h, w)
            bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)))

        bf = bgr.astype(np.float64)
        gray = 0.299 * bf[:, :, 2] + 0.587 * bf[:, :, 1] + 0.114 * bf[:, :, 0]

        fn_lower = (original_filename or Path(image_path).name).lower()
        is_screenshot = any(s in fn_lower for s in ["screenshot", "screen_shot", "screen shot", "snip"])
        is_platform_compressed = any(
            s in fn_lower for s in ["wa0", "wa-", "whatsapp", "signal", "telegram", "facebook", "fb_img"]
        )
        is_jpeg = fn_lower.endswith((".jpg", ".jpeg"))
        if not is_jpeg:
            try:
                with open(image_path, "rb") as f:
                    is_jpeg = f.read(3) == b"\xff\xd8\xff"
            except OSError:
                pass

        # ── Step 1: Extract Mihcak Wiener residual & smooth-region mask ──
        residual = _extract_prnu_residual(gray)
        normalized = _normalize_by_brightness(residual, gray)
        flat_mask = _low_gradient_mask(gray, percentile=45.0, min_lum=15.0, max_lum=240.0)
        flat_mask60 = _low_gradient_mask(gray, percentile=60.0, min_lum=12.0, max_lum=242.0)

        # ── Step 2: PRNU presence analysis (Mihcak scale ~ 0.004 - 0.025) ──
        presence = _analyze_prnu_presence(residual, normalized, flat_mask)
        prnu_energy = presence["prnu_energy"]
        spatial_ac = presence["spatial_autocorrelation"]
        vertical_ac = presence["vertical_autocorrelation"]

        if prnu_energy > 0.015 and vertical_ac < 0.08:
            pres_direction = "toward_real"
            pres_confidence = min(0.55, 0.30 + prnu_energy * 8.0)
            pres_severity = "low"
            pres_description = (
                f"Structured camera-scale residual noise detected (energy={prnu_energy:.5f}, "
                f"row_ac={spatial_ac:.3f})."
            )
        elif prnu_energy < 0.0045:
            if is_screenshot or is_platform_compressed:
                pres_direction = "neutral"
                pres_confidence = 0.30
                pres_severity = "low"
                pres_description = (
                    f"Low PRNU residual (energy={prnu_energy:.5f}) expected for "
                    "screenshots or compressed messaging uploads."
                )
            else:
                pres_direction = "toward_ai"
                pres_confidence = 0.50
                pres_severity = "medium"
                pres_description = (
                    f"Very weak sensor noise residual (energy={prnu_energy:.5f}). "
                    "Consistent with smooth synthetic rendering or heavy denoising."
                )
        elif vertical_ac > 0.13 and not (is_screenshot or is_platform_compressed):
            pres_direction = "toward_ai"
            pres_confidence = 0.35
            pres_severity = "low"
            pres_description = (
                f"Elevated vertical residual correlation (ac_col={vertical_ac:.3f}, "
                f"energy={prnu_energy:.5f}) atypical of isotropic physical sensors."
            )
        else:
            pres_direction = "neutral"
            pres_confidence = 0.25
            pres_severity = "low"
            pres_description = (
                f"Moderate sensor residual energy (energy={prnu_energy:.5f}, "
                f"vertical_ac={vertical_ac:.3f}) within overlapping bounds."
            )

        # ── Step 3: Brightness correlation on flat midtones ──
        bright_corr = _analyze_brightness_correlation(residual, gray, flat_mask60)
        corr_val = bright_corr["correlation"]
        p_val = bright_corr["p_value"]
        n_blocks = bright_corr["n_blocks"]

        if corr_val < -0.20 and p_val < 0.05 and pres_direction == "toward_real":
            pres_direction = "neutral"
            pres_confidence = 0.25
            pres_description += " (Inverse noise-brightness slope contradicts camera model.)"

        evidence.append(Evidence(
            detector=self.name,
            finding="prnu_presence",
            description=pres_description,
            severity=pres_severity,
            confidence=round(pres_confidence, 3),
            direction=pres_direction,
            details={
                "prnu_energy": round(prnu_energy, 6),
                "spatial_autocorrelation": round(spatial_ac, 4),
                "vertical_autocorrelation": round(vertical_ac, 4),
                "residual_std": round(presence["residual_std"], 4),
                "normalized_std": round(presence["normalized_std"], 6),
                "denoising_method": "mihcak_wiener",
            },
        ))

        if n_blocks >= 5:
            has_underlying_prnu = prnu_energy > 0.005
            if corr_val > 0.30 and p_val < 0.05 and has_underlying_prnu:
                bc_dir = "toward_real"
                bc_conf = min(0.65, 0.30 + corr_val * 0.45)
                bc_sev = "medium"
                bc_desc = (
                    f"Positive noise-brightness correlation (r={corr_val:.3f}, "
                    f"p={p_val:.4f}, n={n_blocks} blocks)."
                )
            elif corr_val < -0.22 and p_val < 0.05:
                bc_dir = "toward_ai"
                bc_conf = 0.30
                bc_sev = "low"
                bc_desc = (
                    f"Inverse noise-brightness correlation (r={corr_val:.3f}, "
                    f"p={p_val:.4f}) inconsistent with physical sensor noise."
                )
            else:
                bc_dir = "neutral"
                bc_conf = 0.20
                bc_sev = "low"
                bc_desc = (
                    f"Diffuse noise-brightness relationship (r={corr_val:.3f}, "
                    f"p={p_val:.4f})."
                )
            evidence.append(Evidence(
                detector=self.name,
                finding="prnu_brightness_correlation",
                description=bc_desc,
                severity=bc_sev,
                confidence=round(bc_conf, 3),
                direction=bc_dir,
                details={
                    "correlation": round(corr_val, 4),
                    "p_value": round(p_val, 6),
                    "n_blocks": n_blocks,
                },
            ))

        # ── Step 4: Spectral analysis ──
        spectrum = _analyze_prnu_spectrum(normalized)
        spectral_flatness = spectrum["spectral_flatness"]
        peak_ratio = spectrum["peak_ratio"]
        if spectral_flatness > 0.0:
            if 0.20 < spectral_flatness < 0.60 and peak_ratio < 15.0:
                sp_dir, sp_conf = "toward_real", 0.30
                sp_desc = f"PRNU spectrum within physical band (flatness={spectral_flatness:.3f})."
            elif peak_ratio > 20.0 and pres_direction != "toward_real":
                sp_dir, sp_conf = "toward_ai", 0.35
                sp_desc = f"Periodic peaks in noise spectrum (peak_ratio={peak_ratio:.1f})."
            else:
                sp_dir, sp_conf = "neutral", 0.20
                sp_desc = f"Neutral noise spectral flatness ({spectral_flatness:.3f})."

            evidence.append(Evidence(
                detector=self.name,
                finding="prnu_spectral_characteristics",
                description=sp_desc,
                severity="low",
                confidence=sp_conf,
                direction=sp_dir,
                details=spectrum,
            ))

        # ── Step 5: Regional consistency ──
        regional = _analyze_regional_consistency(normalized, flat_mask, grid_size=4)
        if regional["n_regions"] >= 4:
            n_inc = len(regional["inconsistent_regions"])
            cons = regional["consistency_score"]
            if n_inc >= 3 and pres_direction != "toward_real":
                rc_dir, rc_sev = "toward_ai", "medium"
                rc_conf = min(0.55, 0.25 + n_inc * 0.06)
                rc_desc = f"Regional PRNU energy inconsistent ({n_inc}/{regional['n_regions']} outliers)."
            elif cons > 0.55 and n_inc == 0:
                rc_dir, rc_sev, rc_conf = "toward_real", "low", 0.30
                rc_desc = f"Uniform regional PRNU energy (consistency={cons:.3f})."
            else:
                rc_dir, rc_sev, rc_conf = "neutral", "low", 0.20
                rc_desc = f"Neutral regional PRNU uniformity (consistency={cons:.3f})."

            evidence.append(Evidence(
                detector=self.name,
                finding="prnu_regional_consistency",
                description=rc_desc,
                severity=rc_sev,
                confidence=round(rc_conf, 3),
                direction=rc_dir,
                details={
                    "consistency_score": cons,
                    "cv_energy": regional["cv_energy"],
                    "avg_cross_correlation": regional["avg_cross_correlation"],
                    "inconsistent_count": n_inc,
                    "total_regions": regional["n_regions"],
                    "inconsistent_regions": regional["inconsistent_regions"],
                },
            ))

        # ── Step 6: Cross-Channel Bayer CFA & Chromatic-Luminance Coupling ──
        bayer = _analyze_bayer_channel_coupling(
            bgr, flat_mask, presence["residual_std"], is_jpeg=is_jpeg
        )
        if bayer is not None:
            p_bayer = bayer["p_bayer"]
            if is_screenshot:
                by_dir, by_conf, by_sev = "neutral", 0.25, "low"
                by_desc = "Digital screenshot bypasses camera Bayer optics; channel coupling neutral."
            elif p_bayer > 0.62:
                by_dir = "toward_ai"
                by_conf = min(0.85, 0.25 + (p_bayer - 0.5) * 1.4)
                by_sev = "high" if p_bayer > 0.74 else "medium"
                by_desc = (
                    f"Decoupled RGB/chromatic Wiener noise detected (p_bayer={p_bayer:.3f}, "
                    f"rho_RG={bayer['rgb_rg']:.3f}, CFA_ratio={bayer['cfa_luma']:.3f}). "
                    "Indicates latent neural synthesis without hardware Bayer ISP filtering."
                )
            elif p_bayer < 0.40:
                by_dir = "toward_real"
                by_conf = min(0.75, 0.25 + (0.5 - p_bayer) * 1.2)
                by_sev = "medium" if p_bayer < 0.34 else "low"
                by_desc = (
                    f"Coherent Bayer RGB-luminance noise coupling detected (p_bayer={p_bayer:.3f}, "
                    f"rho_RG={bayer['rgb_rg']:.3f}). Consistent with camera CFA demosaicing."
                )
            else:
                by_dir, by_conf, by_sev = "neutral", 0.20, "low"
                by_desc = (
                    f"Ambiguous inter-channel noise coupling (p_bayer={p_bayer:.3f}, "
                    f"rho_RG={bayer['rgb_rg']:.3f})."
                )

            evidence.append(Evidence(
                detector=self.name,
                finding="prnu_bayer_channel_coupling",
                description=by_desc,
                severity=by_sev,
                confidence=round(float(by_conf), 3),
                direction=by_dir,
                details=bayer,
            ))

        # ── Step 7: Camera fingerprint registry matching ──
        try:
            with open(image_path, "rb") as f:
                file_hash = hashlib.sha256(f.read()).hexdigest()[:16]
        except OSError:
            file_hash = hashlib.sha256(image_path.encode()).hexdigest()[:16]

        fingerprint = _compute_compact_fingerprint(normalized)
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
                    f"(correlation={match_score:.3f}, classification={match_classification})."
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

        _FINGERPRINT_REGISTRY[file_hash] = {
            "fingerprint": fingerprint,
            "filename": os.path.basename(image_path),
            "prnu_energy": round(prnu_energy, 6),
        }
        _save_registry()

        return evidence
