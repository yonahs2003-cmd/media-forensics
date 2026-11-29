"""
Phase 5 (extension) — Copy-Move Forgery Detection.

Detects regions of an image that have been copied from one location
and pasted to another (clone stamp, object duplication, cover-up).

Algorithm overview:
  1. Divide the image into overlapping blocks of size B×B
  2. Extract a compact feature vector from each block (DCT-based)
  3. Lexicographically sort feature vectors to bring similar blocks together
  4. Compare adjacent entries in sorted list; if feature distance < threshold
     AND spatial distance > minimum, flag as a copy-move pair
  5. Cluster matched pairs by shift vector to find coherent forgery regions
  6. Report findings with location details

This is a classic block-matching approach (Fridrich et al., 2003) adapted
for practical use with DCT feature reduction for efficiency.

Limitations:
  - May miss copy-moves with heavy post-processing (rotation, scaling)
  - Small copied regions (< block size) won't be detected
  - JPEG compression can create false positives at very low thresholds
"""

from __future__ import annotations
import numpy as np
import cv2
from collections import defaultdict

from .base import Detector, Evidence
from logger import get_logger

log = get_logger("copy_move")

# Detection parameters
BLOCK_SIZE = 16          # Size of each block (pixels)
BLOCK_STEP = 4           # Step between blocks (smaller = more thorough, slower)
DCT_KEEP = 6             # Keep top-left DCT coefficients per block (6x6 = 36 features)
MATCH_THRESHOLD = 40.0   # Maximum L2 distance between block features to be a match
MIN_SPATIAL_DIST = 32    # Minimum pixel distance between matched blocks
MIN_MATCHES = 8          # Minimum matched block pairs to declare copy-move
MAX_IMAGE_DIM = 512      # Downscale large images for speed
SHIFT_TOLERANCE = 3      # Pixels of tolerance when grouping by shift vector


def _extract_block_features(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract DCT-based feature vectors from overlapping blocks.

    Returns:
        features: (N, DCT_KEEP*DCT_KEEP) array of block features
        positions: (N, 2) array of (row, col) block positions
    """
    h, w = gray.shape
    gray_f = gray.astype(np.float32)

    features = []
    positions = []

    for y in range(0, h - BLOCK_SIZE + 1, BLOCK_STEP):
        for x in range(0, w - BLOCK_SIZE + 1, BLOCK_STEP):
            block = gray_f[y:y + BLOCK_SIZE, x:x + BLOCK_SIZE]

            # Skip textureless/flat regions (walls, ceiling, sky) to prevent false matches
            if float(np.std(block)) < 6.0:
                continue

            # Apply DCT and keep low-frequency coefficients
            dct_block = cv2.dct(block)
            # Take top-left DCT_KEEP × DCT_KEEP coefficients (low frequency)
            feat = dct_block[:DCT_KEEP, :DCT_KEEP].flatten()

            features.append(feat)
            positions.append((y, x))

    if not features:
        return np.empty((0, DCT_KEEP * DCT_KEEP)), np.empty((0, 2), dtype=np.int32)

    return np.array(features, dtype=np.float32), np.array(positions, dtype=np.int32)


def _find_matches(features: np.ndarray, positions: np.ndarray) -> list[dict]:
    """
    Find matching block pairs using lexicographic sorting.

    Sort feature vectors, then compare adjacent entries in sorted order.
    Similar features end up adjacent after sorting, making this O(N log N)
    instead of O(N²).
    """
    n = len(features)
    if n < 2:
        return []

    # Lexicographic sort by feature vectors
    # Use quantized features for sorting stability
    quantized = np.round(features / 2.0).astype(np.int32)
    sort_keys = [quantized[:, i] for i in range(quantized.shape[1] - 1, -1, -1)]
    sort_idx = np.lexsort(sort_keys)

    sorted_features = features[sort_idx]
    sorted_positions = positions[sort_idx]

    matches = []

    # Compare each pair of adjacent sorted blocks
    # Also check a small window (not just immediate neighbors) for robustness
    window = min(5, n - 1)

    for i in range(n - 1):
        for j in range(1, window + 1):
            if i + j >= n:
                break

            # Feature distance
            feat_dist = np.linalg.norm(sorted_features[i] - sorted_features[i + j])

            if feat_dist > MATCH_THRESHOLD:
                # Since sorted, further entries will be even more different
                if j == 1:
                    break
                continue

            # Spatial distance
            pos_a = sorted_positions[i]
            pos_b = sorted_positions[i + j]
            spatial_dist = np.sqrt((pos_a[0] - pos_b[0])**2 + (pos_a[1] - pos_b[1])**2)

            if spatial_dist < MIN_SPATIAL_DIST:
                continue

            # Shift vector (displacement between matched blocks)
            shift = (int(pos_b[0] - pos_a[0]), int(pos_b[1] - pos_a[1]))

            matches.append({
                "pos_a": (int(pos_a[0]), int(pos_a[1])),
                "pos_b": (int(pos_b[0]), int(pos_b[1])),
                "feature_distance": round(float(feat_dist), 2),
                "spatial_distance": round(float(spatial_dist), 2),
                "shift": shift,
            })

    return matches


def _cluster_by_shift(matches: list[dict]) -> list[dict]:
    """
    Cluster matched pairs by their shift vectors.

    Genuine copy-move forgeries produce many block matches with the SAME
    shift vector (since a whole region is displaced). Random false positives
    have scattered shift vectors.

    Groups matches whose shift vectors are within SHIFT_TOLERANCE pixels.
    """
    if not matches:
        return []

    # Group by approximate shift vector
    clusters: dict[tuple[int, int], list[dict]] = defaultdict(list)

    for m in matches:
        shift = m["shift"]
        # Quantize shift to tolerance grid
        key = (shift[0] // SHIFT_TOLERANCE * SHIFT_TOLERANCE,
               shift[1] // SHIFT_TOLERANCE * SHIFT_TOLERANCE)
        clusters[key].append(m)

    # Convert to list of cluster summaries, sorted by size
    result = []
    for shift_key, members in clusters.items():
        if len(members) < 3:
            continue

        # Compute bounding box of source and destination regions
        src_rows = [m["pos_a"][0] for m in members]
        src_cols = [m["pos_a"][1] for m in members]
        dst_rows = [m["pos_b"][0] for m in members]
        dst_cols = [m["pos_b"][1] for m in members]

        result.append({
            "shift": shift_key,
            "match_count": len(members),
            "source_bbox": {
                "top": min(src_rows),
                "left": min(src_cols),
                "bottom": max(src_rows) + BLOCK_SIZE,
                "right": max(src_cols) + BLOCK_SIZE,
            },
            "destination_bbox": {
                "top": min(dst_rows),
                "left": min(dst_cols),
                "bottom": max(dst_rows) + BLOCK_SIZE,
                "right": max(dst_cols) + BLOCK_SIZE,
            },
            "avg_feature_distance": round(
                float(np.mean([m["feature_distance"] for m in members])), 2
            ),
        })

    result.sort(key=lambda c: c["match_count"], reverse=True)
    return result


class CopyMoveDetector(Detector):
    name = "copy_move"

    def analyze(self, image_path: str) -> list[Evidence]:
        evidence: list[Evidence] = []

        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return [Evidence(
                detector=self.name,
                finding="read_error",
                description="Could not decode image for copy-move analysis.",
                severity="low",
                confidence=1.0,
                direction="neutral",
            )]

        h, w = img.shape

        # Skip very small images
        if h < BLOCK_SIZE * 3 or w < BLOCK_SIZE * 3:
            return [Evidence(
                detector=self.name,
                finding="image_too_small",
                description=(
                    f"Image too small ({w}×{h}) for copy-move detection. "
                    f"Minimum useful size is approximately {BLOCK_SIZE*3}×{BLOCK_SIZE*3} pixels."
                ),
                severity="low",
                confidence=1.0,
                direction="neutral",
            )]

        # Track scale factor for reporting original coordinates
        scale = 1.0
        if max(h, w) > MAX_IMAGE_DIM:
            scale = MAX_IMAGE_DIM / max(h, w)
            img = cv2.resize(img, (int(w * scale), int(h * scale)))

        # ── Step 1: Extract block features ──
        features, positions = _extract_block_features(img)
        n_blocks = len(features)

        if n_blocks < 20:
            return [Evidence(
                detector=self.name,
                finding="insufficient_blocks",
                description="Not enough image blocks for meaningful copy-move analysis.",
                severity="low",
                confidence=1.0,
                direction="neutral",
            )]

        # ── Step 2: Find matching block pairs ──
        matches = _find_matches(features, positions)

        # ── Step 3: Cluster by shift vector ──
        clusters = _cluster_by_shift(matches)

        # ── Step 4: Classify results ──
        total_matches = len(matches)
        significant_clusters = [c for c in clusters if c["match_count"] >= MIN_MATCHES]

        if significant_clusters:
            # Copy-move detected!
            top_cluster = significant_clusters[0]
            n_matches = top_cluster["match_count"]

            # Scale bounding boxes back to original image coordinates
            if scale < 1.0:
                inv_scale = 1.0 / scale
                for key in ["source_bbox", "destination_bbox"]:
                    for dim in ["top", "left", "bottom", "right"]:
                        top_cluster[key][dim] = int(top_cluster[key][dim] * inv_scale)

            # Confidence scales with number of matching blocks
            conf = min(0.85, 0.45 + (n_matches / 50) * 0.30)

            evidence.append(Evidence(
                detector=self.name,
                finding="copy_move_detected",
                description=(
                    f"Copy-move forgery detected with {n_matches} matching block pairs "
                    f"sharing shift vector ({top_cluster['shift'][0]}, {top_cluster['shift'][1]}). "
                    f"A region of the image appears to have been copied and pasted to a "
                    f"different location (clone stamp or duplicate). Source region: "
                    f"({top_cluster['source_bbox']['left']},{top_cluster['source_bbox']['top']}) → "
                    f"({top_cluster['source_bbox']['right']},{top_cluster['source_bbox']['bottom']}). "
                    f"Destination region: "
                    f"({top_cluster['destination_bbox']['left']},{top_cluster['destination_bbox']['top']}) → "
                    f"({top_cluster['destination_bbox']['right']},{top_cluster['destination_bbox']['bottom']})."
                ),
                severity="high" if n_matches > 30 else "medium",
                confidence=round(conf, 2),
                direction="neutral",  # copy-move = editing evidence, not AI vs real
                details={
                    "total_raw_matches": total_matches,
                    "significant_clusters": len(significant_clusters),
                    "top_cluster": top_cluster,
                    "all_clusters": significant_clusters[:5],
                    "blocks_analyzed": n_blocks,
                    "scale_factor": round(scale, 3),
                },
            ))

            # Add explicit editing evidence
            evidence.append(Evidence(
                detector=self.name,
                finding="clone_editing_detected",
                description=(
                    f"Image contains cloned/duplicated regions — {len(significant_clusters)} "
                    f"distinct copy-move region(s) detected. This is strong evidence of "
                    f"intentional image manipulation (not typical of camera originals or "
                    f"AI-generated images)."
                ),
                severity="high" if n_matches > 30 else "medium",
                confidence=round(conf, 2),
                direction="neutral",
            ))

        elif total_matches > 3:
            # Some weak matches but not enough for a confident detection
            evidence.append(Evidence(
                detector=self.name,
                finding="possible_copy_move",
                description=(
                    f"Found {total_matches} similar block pairs but no coherent "
                    f"copy-move region (no consistent shift vector with ≥{MIN_MATCHES} "
                    f"matches). This could indicate minor self-similar textures, "
                    f"heavy JPEG compression artifacts, or very small copied regions."
                ),
                severity="low",
                confidence=0.25,
                direction="neutral",
                details={
                    "total_raw_matches": total_matches,
                    "clusters_found": len(clusters),
                    "blocks_analyzed": n_blocks,
                },
            ))
        else:
            evidence.append(Evidence(
                detector=self.name,
                finding="no_copy_move_detected",
                description=(
                    f"No copy-move forgery detected. Analyzed {n_blocks} blocks — "
                    f"no significant region duplication found. Note: this does not "
                    f"rule out other forms of manipulation (splicing from external "
                    f"sources, AI generation, etc.)."
                ),
                severity="low",
                confidence=0.50,
                direction="neutral",
                details={"blocks_analyzed": n_blocks, "total_raw_matches": total_matches},
            ))

        return evidence
