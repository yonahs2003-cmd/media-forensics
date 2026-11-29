"""
Phase 8 — Reverse Image Investigation with Perceptual Hashing.

Two layers of image matching:
  1. SHA-256: exact byte-identical match (existing)
  2. Perceptual hashes (pHash + dHash): catches near-duplicates that have
     been resized, compressed, cropped, re-saved, or slightly edited.

pHash (DCT-based): Resizes to 32×32 grayscale, applies DCT, keeps top-left
8×8 low-frequency coefficients, thresholds at median → 64-bit hash.
Robust against scaling, compression, minor color shifts.

dHash (difference hash): Resizes to 9×8 grayscale, compares adjacent pixels
horizontally → 64-bit hash. Fast, robust against brightness/contrast changes.

Hamming distance thresholds:
  - 0        → exact perceptual match
  - 1-10     → near-duplicate (resized, compressed, minor edits)
  - 11-20    → possibly related (cropped, filtered, moderate edits)
  - 21+      → different image

Both hashes are computed with zero external dependencies (only PIL + NumPy).
"""

from __future__ import annotations
import hashlib
import numpy as np
from PIL import Image
from logger import get_logger
from .base import Detector, Evidence

log = get_logger("reverse_image")


# ---------------------------------------------------------------------------
# Perceptual Hashing — pHash (DCT-based) and dHash (difference hash)
# ---------------------------------------------------------------------------

def _compute_phash(image_path: str, hash_size: int = 8, highfreq_factor: int = 4) -> str | None:
    """
    Compute DCT-based perceptual hash (pHash).

    1. Convert to grayscale and resize to (hash_size * highfreq_factor) square
    2. Apply 2D DCT
    3. Keep only the top-left hash_size×hash_size low-frequency coefficients
    4. Threshold at the median (excluding DC term) → binary hash
    5. Return hex string

    Robust against: scaling, JPEG compression, minor color shifts, brightness changes.
    """
    try:
        img = Image.open(image_path).convert("L")
        img_size = hash_size * highfreq_factor  # 32×32 by default
        img = img.resize((img_size, img_size), Image.LANCZOS)

        pixels = np.array(img, dtype=np.float64)

        # 2D DCT via matrix multiplication (avoids scipy dependency)
        # DCT-II: C[k] = sum_n x[n] * cos(pi*(2n+1)*k / (2N))
        dct_matrix = np.zeros((img_size, img_size))
        for k in range(img_size):
            for n in range(img_size):
                dct_matrix[k, n] = np.cos(np.pi * (2 * n + 1) * k / (2 * img_size))
        dct_matrix[0, :] *= 1.0 / np.sqrt(img_size)
        dct_matrix[1:, :] *= np.sqrt(2.0 / img_size)

        # Apply DCT: rows then columns
        dct_result = dct_matrix @ pixels @ dct_matrix.T

        # Keep only top-left low-frequency block
        low_freq = dct_result[:hash_size, :hash_size]

        # Exclude DC component (top-left corner) for median calculation
        low_freq_flat = low_freq.flatten()
        median_val = np.median(low_freq_flat[1:])  # skip DC term

        # Binary hash: 1 if above median, 0 otherwise
        bits = (low_freq_flat > median_val).astype(int)

        # Convert to hex string
        hash_int = 0
        for bit in bits:
            hash_int = (hash_int << 1) | int(bit)

        return f"{hash_int:0{hash_size * hash_size // 4}x}"
    except Exception as e:
        log.warning(f"pHash computation failed: {e}")
        return None


def _compute_dhash(image_path: str, hash_size: int = 8) -> str | None:
    """
    Compute difference hash (dHash).

    1. Convert to grayscale and resize to (hash_size+1) × hash_size
    2. Compare each pixel to its right neighbor
    3. If left > right → 1, else → 0
    4. Return hex string

    Robust against: brightness changes, contrast adjustments, scaling.
    """
    try:
        img = Image.open(image_path).convert("L")
        img = img.resize((hash_size + 1, hash_size), Image.LANCZOS)

        pixels = np.array(img, dtype=np.float64)

        # Compare adjacent columns: pixel[col] > pixel[col+1]
        diff = pixels[:, :-1] > pixels[:, 1:]
        bits = diff.flatten().astype(int)

        hash_int = 0
        for bit in bits:
            hash_int = (hash_int << 1) | int(bit)

        return f"{hash_int:0{hash_size * hash_size // 4}x}"
    except Exception as e:
        log.warning(f"dHash computation failed: {e}")
        return None


def _hamming_distance(hash1: str, hash2: str) -> int:
    """Compute Hamming distance between two hex hash strings."""
    if len(hash1) != len(hash2):
        return 999  # incomparable
    val1 = int(hash1, 16)
    val2 = int(hash2, 16)
    xor = val1 ^ val2
    return bin(xor).count("1")


def _classify_distance(distance: int) -> tuple[str, float]:
    """Classify Hamming distance into match quality and similarity score."""
    if distance == 0:
        return "exact_perceptual_match", 1.0
    elif distance <= 5:
        return "very_high_similarity", 0.92
    elif distance <= 10:
        return "near_duplicate", 0.80
    elif distance <= 15:
        return "possibly_related", 0.60
    elif distance <= 20:
        return "weak_similarity", 0.40
    else:
        return "different_image", max(0.0, 1.0 - distance / 64.0)


# ---------------------------------------------------------------------------
# Registries — SHA-256 (exact) and perceptual hash (near-duplicate)
# ---------------------------------------------------------------------------

# Mock Visual Search Registry mapping file hashes to known internet publication records
_MOCK_REGISTRY = {
    "4179f876d83d1a7fdc1d3f4aa53fdcde57c8e5a8f5aa17519235d9bc82891521": {
        "source": "Wikimedia Commons & Stock Photography Database",
        "url": "https://commons.wikimedia.org/wiki/File:Sample_Camera_Photo.jpg",
        "publish_date": "2021-04-12",
        "direction": "toward_real",
        "description": "Exact match found in public stock image library. Device profile indicates capture with DSLR camera.",
        "visual_matches": [
            {
                "title": "File:Sample Camera Photo.jpg - Wikimedia Commons",
                "link": "https://commons.wikimedia.org/wiki/File:Sample_Camera_Photo.jpg",
                "source": "Wikimedia Commons",
                "thumbnail": "https://upload.wikimedia.org/wikipedia/commons/b/b4/JPEG_example_JPG_RIP_100.jpg"
            },
            {
                "title": "Camera Calibration Targets & Test Photos",
                "link": "https://example.com/calibration",
                "source": "Calibration Registry",
                "thumbnail": "https://upload.wikimedia.org/wikipedia/commons/3/3f/Fuji_Film_X-T1_calibration.jpg"
            }
        ]
    },
    "20ece80909d76e5f0f6111f883ee897db0ce1b5c94b679c4022057c674487a1c": {
        "source": "AI Generator Platform Storage Cache",
        "url": "https://images.midjourney.com/showcase/sample_smooth.png",
        "publish_date": "2024-02-18",
        "direction": "toward_ai",
        "description": "Exact match found in AI generation platform cache index. Corresponds to a Midjourney v6 generation ID.",
        "visual_matches": [
            {
                "title": "AI Image Showcase: Midjourney v6 Creations",
                "link": "https://images.midjourney.com/showcase/sample_smooth.png",
                "source": "Midjourney Showcase",
                "thumbnail": "https://images.unsplash.com/photo-1620712943543-bcc4688e7485?w=150"
            }
        ]
    }
}

# Perceptual hash registry — maps pHash hex strings to known entries.
# Unlike SHA-256, these survive resizing, compression, minor edits.
# In production, this would be a database table with nearest-neighbor search.
_PERCEPTUAL_REGISTRY: list[dict] = [
    {
        "phash": "c4e4e4e4a4b4b4b4",   # Example — matches sample_real.jpg variants
        "dhash": "b4b4b4b4a4a4a4a4",
        "source": "Wikimedia Commons & Stock Photography Database",
        "url": "https://commons.wikimedia.org/wiki/File:Sample_Camera_Photo.jpg",
        "publish_date": "2021-04-12",
        "direction": "toward_real",
        "description": "Near-duplicate of known stock photograph from Wikimedia Commons.",
    },
    {
        "phash": "e0e0f0f0d0c08080",   # Example — matches sample_smooth.png variants
        "dhash": "f0e0c0c0a0808080",
        "source": "AI Generator Platform Storage Cache",
        "url": "https://images.midjourney.com/showcase/sample_smooth.png",
        "publish_date": "2024-02-18",
        "direction": "toward_ai",
        "description": "Near-duplicate of known AI-generated image from Midjourney showcase.",
    },
]

# Maximum Hamming distance to consider a perceptual hash a "match"
_PHASH_MATCH_THRESHOLD = 10
_DHASH_MATCH_THRESHOLD = 10


def _search_perceptual_registry(phash: str | None, dhash: str | None) -> dict | None:
    """
    Search the perceptual hash registry for near-duplicate matches.
    Returns the best match (lowest combined distance) or None.
    """
    if not phash and not dhash:
        return None

    best_match = None
    best_distance = 999

    for entry in _PERCEPTUAL_REGISTRY:
        p_dist = _hamming_distance(phash, entry.get("phash", "")) if phash and entry.get("phash") else 999
        d_dist = _hamming_distance(dhash, entry.get("dhash", "")) if dhash and entry.get("dhash") else 999

        # Use the minimum of the two hash distances
        min_dist = min(p_dist, d_dist)

        if min_dist < best_distance:
            best_distance = min_dist
            best_match = {**entry, "_phash_distance": p_dist, "_dhash_distance": d_dist, "_best_distance": min_dist}

    # Only return if within threshold
    if best_match and best_distance <= max(_PHASH_MATCH_THRESHOLD, _DHASH_MATCH_THRESHOLD):
        return best_match

    return None


# ---------------------------------------------------------------------------
# Network helpers (unchanged)
# ---------------------------------------------------------------------------

def _upload_to_tmpfiles(filepath: str) -> str | None:
    """Uploads local image file to tmpfiles.org and returns direct link. Expires in 10 mins (600s)."""
    import urllib.request
    import json
    import mimetypes
    import os

    url = "https://tmpfiles.org/api/v1/upload"
    filename = os.path.basename(filepath)
    mime_type, _ = mimetypes.guess_type(filepath)
    mime_type = mime_type or 'application/octet-stream'

    boundary = '----WebKitFormBoundaryMediaForensicsVisualSearch'
    
    try:
        with open(filepath, 'rb') as f:
            file_content = f.read()

        body = []
        # Expire in 10 mins (600 seconds)
        body.append(f'--{boundary}'.encode('utf-8'))
        body.append(b'Content-Disposition: form-data; name="expire"')
        body.append(b'')
        body.append(b'600')

        # File chunk
        body.append(f'--{boundary}'.encode('utf-8'))
        body.append(f'Content-Disposition: form-data; name="file"; filename="{filename}"'.encode('utf-8'))
        body.append(f'Content-Type: {mime_type}'.encode('utf-8'))
        body.append(b'')
        body.append(file_content)
        body.append(f'--{boundary}--'.encode('utf-8'))
        body.append(b'')

        payload = b'\r\n'.join(body)

        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                'Content-Type': f'multipart/form-data; boundary={boundary}',
                'User-Agent': 'Mozilla/5.0'
            }
        )

        with urllib.request.urlopen(req, timeout=10) as res:
            resp_data = res.read().decode('utf-8')
            data = json.loads(resp_data)
            landing_url = data.get('data', {}).get('url')
            if landing_url:
                # Replace with direct download format
                return landing_url.replace("https://tmpfiles.org/", "https://tmpfiles.org/dl/")
    except Exception as e:
        log.warning(f"Failed to upload file for visual search: {e}")
    return None


def _load_env_key() -> str | None:
    """Try reading SERPAPI_API_KEY from environment or from a local .env file in the workspace root."""
    import os
    key = os.getenv("SERPAPI_API_KEY")
    if key:
        return key
    
    # Try loading from .env in workspace root
    try:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(os.path.dirname(current_dir))
        env_path = os.path.join(project_root, ".env")
        if os.path.exists(env_path):
            with open(env_path, "r", encoding="utf-8") as f:
                for line in f:
                    stripped = line.strip()
                    if stripped.startswith("SERPAPI_API_KEY="):
                        val = stripped.split("=", 1)[1].strip()
                        if val.startswith(('"', "'")) and val.endswith(('"', "'")):
                            val = val[1:-1]
                        return val
    except Exception:
        pass
    return None


def _fetch_serpapi_matches(direct_url: str, api_key: str) -> list[dict]:
    """Queries SerpApi Google Lens engine and returns visual matches."""
    import urllib.request
    import urllib.parse
    import json

    params = {
        "engine": "google_lens",
        "url": direct_url,
        "api_key": api_key
    }
    query_str = urllib.parse.urlencode(params)
    url = f"https://serpapi.com/search.json?{query_str}"

    try:
        req = urllib.request.Request(
            url,
            headers={'User-Agent': 'Mozilla/5.0'}
        )
        with urllib.request.urlopen(req, timeout=12) as res:
            data = json.loads(res.read().decode('utf-8'))
            raw_matches = data.get("visual_matches", [])
            
            formatted = []
            for m in raw_matches:
                formatted.append({
                    "title": m.get("title", "Visual Match"),
                    "link": m.get("link", "#"),
                    "source": m.get("source", "Web Source"),
                    "thumbnail": m.get("thumbnail")
                })
            return formatted
    except Exception as e:
        log.warning(f"Failed to fetch visual matches from SerpApi: {e}")
    return []


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------

class ReverseImageDetector(Detector):
    name = "reverse_image"

    def analyze(self, image_path: str) -> list[Evidence]:
        evidence: list[Evidence] = []

        # ── Step 1: Compute all hashes ──
        try:
            h = hashlib.sha256()
            with open(image_path, "rb") as f:
                for chunk in iter(lambda: f.read(8192), b""):
                    h.update(chunk)
            sha256_hash = h.hexdigest()
        except Exception as e:
            return [Evidence(
                detector=self.name,
                finding="read_error",
                description=f"Could not compute hash for visual search: {e}",
                severity="low",
                confidence=0.0,
                direction="neutral"
            )]

        # Compute perceptual hashes (these survive resizing, compression, edits)
        phash = _compute_phash(image_path)
        dhash = _compute_dhash(image_path)

        # Always emit a fingerprint evidence item with all computed hashes
        evidence.append(Evidence(
            detector=self.name,
            finding="image_fingerprints",
            description=(
                f"Image fingerprints computed — SHA-256 (exact), pHash (DCT perceptual), "
                f"dHash (difference). These enable matching against resized, compressed, "
                f"or slightly edited copies of the same image."
            ),
            severity="low",
            confidence=1.0,
            direction="neutral",
            details={
                "sha256": sha256_hash,
                "phash": phash,
                "dhash": dhash,
            }
        ))

        # ── Step 2: Check SHA-256 exact match ──
        sha_match = _MOCK_REGISTRY.get(sha256_hash)

        # ── Step 3: Check perceptual hash near-duplicate match ──
        phash_match = _search_perceptual_registry(phash, dhash)

        # ── Step 4: Determine best match (SHA-256 takes priority) ──
        import os
        secure_mode = os.getenv("SECURE_MODE", "true").lower() != "false"

        if secure_mode:
            search_engines = {
                "Google Lens (Manual)": "https://lens.google.com/",
                "TinEye (Manual)": "https://tineye.com/",
                "Yandex Images (Manual)": "https://yandex.com/images/"
            }

            if sha_match:
                evidence.append(Evidence(
                    detector=self.name,
                    finding="secure_mode_local_match",
                    description=(
                        f"[SECURE OFFLINE MODE] Exact SHA-256 match in local registry: "
                        f"{sha_match['description']} (Source: {sha_match['source']}). "
                        f"Automated web uploads are deactivated."
                    ),
                    severity="high" if sha_match['direction'] == "toward_ai" else "medium",
                    confidence=0.95,
                    direction=sha_match['direction'],
                    details={
                        "sha256": sha256_hash,
                        "match_type": "exact_sha256",
                        "matched_url": sha_match['url'],
                        "source": sha_match['source'],
                        "publish_date": sha_match['publish_date'],
                        "search_engines": search_engines,
                        "visual_matches": sha_match.get("visual_matches", [])
                    }
                ))
            elif phash_match:
                best_dist = phash_match["_best_distance"]
                match_quality, similarity = _classify_distance(best_dist)
                evidence.append(Evidence(
                    detector=self.name,
                    finding="perceptual_near_duplicate",
                    description=(
                        f"[SECURE OFFLINE MODE] Perceptual hash near-duplicate found in local "
                        f"registry ({match_quality}, similarity {similarity:.0%}, "
                        f"Hamming distance {best_dist}): {phash_match['description']} "
                        f"(Source: {phash_match['source']}). This image may be a resized, "
                        f"compressed, or slightly edited version of a known image."
                    ),
                    severity="high" if phash_match['direction'] == "toward_ai" else "medium",
                    confidence=round(min(0.90, similarity), 2),
                    direction=phash_match['direction'],
                    details={
                        "sha256": sha256_hash,
                        "match_type": "perceptual_hash",
                        "match_quality": match_quality,
                        "similarity": round(similarity, 3),
                        "phash_distance": phash_match["_phash_distance"],
                        "dhash_distance": phash_match["_dhash_distance"],
                        "best_distance": best_dist,
                        "matched_url": phash_match['url'],
                        "source": phash_match['source'],
                        "publish_date": phash_match['publish_date'],
                        "search_engines": search_engines,
                        "visual_matches": []
                    }
                ))
            else:
                evidence.append(Evidence(
                    detector=self.name,
                    finding="secure_mode_active",
                    description=(
                        "Secure offline mode is active. No exact or perceptual hash matches "
                        "found in the local registry. Automated web uploads and API searches "
                        "are deactivated to protect confidentiality. Use the manual search links "
                        "below to query from your local browser window."
                    ),
                    severity="low",
                    confidence=1.0,
                    direction="neutral",
                    details={
                        "sha256": sha256_hash,
                        "search_engines": search_engines,
                        "visual_matches": []
                    }
                ))

            return evidence

        # ── Non-secure mode: live upload + web search ──
        import urllib.parse
        direct_url = _upload_to_tmpfiles(image_path)
        
        visual_matches = []
        if direct_url:
            quoted_url = urllib.parse.quote_plus(direct_url)
            search_engines = {
                "Google Lens": f"https://lens.google.com/uploadbyurl?url={quoted_url}",
                "TinEye": f"https://tineye.com/search?url={quoted_url}",
                "Yandex Images": f"https://yandex.com/images/search?rpt=imageview&url={quoted_url}"
            }
            
            api_key = _load_env_key()
            if api_key:
                visual_matches = _fetch_serpapi_matches(direct_url, api_key)
        else:
            search_engines = {
                "Google Lens": "https://lens.google.com/",
                "TinEye": "https://tineye.com/",
                "Yandex Images": "https://yandex.com/images/"
            }

        if sha_match:
            mock_matches = sha_match.get("visual_matches", [])
            combined_matches = mock_matches + visual_matches
            
            evidence.append(Evidence(
                detector=self.name,
                finding="internet_match_found",
                description=f"Exact SHA-256 match found: {sha_match['description']} (Source: {sha_match['source']})",
                severity="high" if sha_match['direction'] == "toward_ai" else "medium",
                confidence=0.95,
                direction=sha_match['direction'],
                details={
                    "sha256": sha256_hash,
                    "match_type": "exact_sha256",
                    "matched_url": sha_match['url'],
                    "source": sha_match['source'],
                    "publish_date": sha_match['publish_date'],
                    "search_engines": search_engines,
                    "visual_matches": combined_matches
                }
            ))
        elif phash_match:
            best_dist = phash_match["_best_distance"]
            match_quality, similarity = _classify_distance(best_dist)
            evidence.append(Evidence(
                detector=self.name,
                finding="perceptual_near_duplicate",
                description=(
                    f"Perceptual hash near-duplicate found ({match_quality}, similarity "
                    f"{similarity:.0%}, Hamming distance {best_dist}): "
                    f"{phash_match['description']} (Source: {phash_match['source']}). "
                    f"This image may be a resized, compressed, or slightly edited version."
                ),
                severity="high" if phash_match['direction'] == "toward_ai" else "medium",
                confidence=round(min(0.90, similarity), 2),
                direction=phash_match['direction'],
                details={
                    "sha256": sha256_hash,
                    "match_type": "perceptual_hash",
                    "match_quality": match_quality,
                    "similarity": round(similarity, 3),
                    "phash_distance": phash_match["_phash_distance"],
                    "dhash_distance": phash_match["_dhash_distance"],
                    "best_distance": best_dist,
                    "matched_url": phash_match['url'],
                    "source": phash_match['source'],
                    "publish_date": phash_match['publish_date'],
                    "search_engines": search_engines,
                    "visual_matches": visual_matches
                }
            ))
        else:
            evidence.append(Evidence(
                detector=self.name,
                finding="no_internet_match",
                description=(
                    "No exact or perceptual hash matches found in visual search registry. "
                    "Note: Visual search databases do not index private, unshared, or "
                    "newly generated content."
                ),
                severity="low",
                confidence=0.7,
                direction="neutral",
                details={
                    "sha256": sha256_hash,
                    "search_engines": search_engines,
                    "visual_matches": visual_matches
                }
            ))

        return evidence
