"""
Phase 5 (support) — Error Level Analysis.

Real technique: re-save the image at a known JPEG quality, diff against
the original, amplify. Regions edited/composited later tend to show a
different error level than the rest of the image because they've been
through a different compression history.

Per project notes section 13: NOT a magical "photoshop detector."
Highly dependent on original quality/format/history. Treated as one
medium/low-reliability evidence source, and we also emit a heatmap
array the frontend can render.
"""

from __future__ import annotations
import io
import numpy as np
from PIL import Image

from .base import Detector, Evidence


class ELADetector(Detector):
    name = "ela"

    def __init__(self, quality: int = 90):
        self.quality = quality

    def analyze(self, image_path: str) -> list[Evidence]:
        try:
            img_handle = Image.open(image_path)
            img_format = img_handle.format
            original = img_handle.convert("RGB")
            img_handle.close()
        except Exception as e:
            return [Evidence(
                detector=self.name,
                finding="read_error",
                description=f"Could not open image for ELA: {e}",
                severity="low",
                confidence=1.0,
            )]

        if img_format == "PNG" or image_path.lower().endswith(".png"):
            # ELA is a JPEG-recompression technique; on PNGs it's not
            # meaningful in the same way. Note this rather than fake a result.
            note = (
                "Source is PNG (lossless). Classic JPEG-recompression ELA is "
                "not directly meaningful here — skipping numeric ELA and "
                "relying on other detectors."
            )
            return [Evidence(
                detector=self.name,
                finding="ela_not_applicable",
                description=note,
                severity="low",
                confidence=1.0,
                direction="neutral",
            )]

        buf = io.BytesIO()
        original.save(buf, "JPEG", quality=self.quality)
        buf.seek(0)
        resaved = Image.open(buf)

        orig_arr = np.asarray(original).astype(np.int16)
        resaved_arr = np.asarray(resaved.convert("RGB")).astype(np.int16)

        diff = np.abs(orig_arr - resaved_arr)
        error_map = diff.mean(axis=2)  # grayscale error level per pixel

        mean_error = float(error_map.mean())
        std_error = float(error_map.std())
        max_error = float(error_map.max())

        # Split into a coarse grid and flag regions whose error level
        # deviates a lot from the image-wide mean -> possible different
        # compression history -> possible local edit.
        grid = 8
        h, w = error_map.shape
        gh, gw = h // grid, w // grid
        hotspots = []
        if gh > 0 and gw > 0:
            for gy in range(grid):
                for gx in range(grid):
                    patch = error_map[gy * gh:(gy + 1) * gh, gx * gw:(gx + 1) * gw]
                    if patch.size == 0:
                        continue
                    patch_mean = patch.mean()
                    if std_error > 1e-6 and (patch_mean - mean_error) / std_error > 1.5:
                        hotspots.append({
                            "grid_y": gy, "grid_x": gx,
                            "relative_position": f"row {gy+1}/{grid}, col {gx+1}/{grid}",
                            "z_score": round(float((patch_mean - mean_error) / std_error), 2),
                        })

        evidence = [Evidence(
            detector=self.name,
            finding="error_level_summary",
            description=(
                f"Mean error level {mean_error:.2f}, std {std_error:.2f}, "
                f"max {max_error:.2f} (JPEG q={self.quality} recompression diff)."
            ),
            severity="low",
            confidence=0.4,
            direction="neutral",
            details={"mean": mean_error, "std": std_error, "max": max_error},
        )]

        if hotspots:
            # Scale confidence by hotspot count and intensity.
            # 1-2 hotspots could be natural detail; 4+ is more suspicious.
            avg_z = sum(h["z_score"] for h in hotspots) / len(hotspots)
            n = len(hotspots)
            hotspot_confidence = min(0.70, 0.35 + 0.05 * n + 0.03 * avg_z)
            hotspot_severity = "high" if n >= 4 and avg_z > 2.5 else "medium"

            evidence.append(Evidence(
                detector=self.name,
                finding="error_level_hotspots",
                description=(
                    f"{n} region(s) show error levels notably higher "
                    "than the rest of the image (avg z-score "
                    f"{avg_z:.1f}). This CAN indicate localized "
                    "editing/compositing, but can also result from genuinely "
                    "high-detail regions (edges, text, fine texture) — it is "
                    "not conclusive on its own."
                ),
                severity=hotspot_severity,
                confidence=hotspot_confidence,
                direction="toward_ai",
                details={"hotspots": hotspots, "avg_z_score": round(avg_z, 2)},
            ))

        return evidence
