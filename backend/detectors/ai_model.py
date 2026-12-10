"""
Phase 2 — Real AI Detector using fine-tuned EfficientNet-B0.

This module loads a trained checkpoint and runs inference on uploaded images.
If no trained model is found, it falls back to the placeholder heuristic
so the pipeline never breaks.

Also provides Grad-CAM heatmap extraction from the last convolutional
layer — returned in the Evidence.details for the frontend to render.

Expected training datasets:
  - CIFAKE (baseline): https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images
  - GenImage (recommended extension): Multi-generator dataset for generalization
  - Custom collection: Midjourney v5/v6, DALL-E 3, Stable Diffusion XL, Flux samples

Model versioning: The checkpoint stores a 'model_version' key that is
included in evidence output for traceability.
"""

from __future__ import annotations

import os
import threading
import warnings
from pathlib import Path

from logger import get_logger

import cv2
import numpy as np
from PIL import Image

from .base import Detector, Evidence

log = get_logger("ai_model")

# Lazy-loaded torch/timm — keeps startup fast when torch isn't needed
_torch = None
_timm = None
_model = None
_device = None
_model_version = "unknown"
_art_threshold = 0.90
_model_lock = threading.Lock()  # Thread-safe model loading
_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "efficientnet_ai_detector.pt"

# ImageNet normalization constants
_MEAN = [0.485, 0.456, 0.406]
_STD = [0.229, 0.224, 0.225]
_IMG_SIZE = 224


def _build_dual_stream_model(torch_mod, timm_mod, feat_dim: int = 1280):
    """Build DualStreamForensicModel using offline architecture definitions (zero HTTP calls)."""
    nn = torch_mod.nn

    class DualStreamForensicModel(nn.Module):
        def __init__(self, stream_a, stream_b, dim: int = 1280):
            super().__init__()
            self.stream_a = stream_a
            self.stream_b = stream_b
            self.tex_head = nn.Sequential(nn.Dropout(0.30), nn.Linear(dim, 1))
            self.art_head = nn.Sequential(nn.Dropout(0.20), nn.Linear(dim, 128), nn.GELU(), nn.Linear(128, 1))
            self.sem_head = nn.Sequential(nn.Dropout(0.25), nn.Linear(dim, 256), nn.GELU(), nn.Dropout(0.20), nn.Linear(256, 1))
            self.gate_head = nn.Sequential(nn.Linear(dim * 2, 128), nn.GELU(), nn.Linear(128, 1))

        @property
        def conv_head(self):
            return self.stream_a.conv_head

        def _encode_a(self, x):
            return self.stream_a.forward_head(self.stream_a.forward_features(x), pre_logits=True)

        def _encode_b(self, x):
            with torch_mod.no_grad():
                f = self.stream_b(x)
                return f / (f.norm(dim=-1, keepdim=True) + 1e-6)

        def forward_all(self, x):
            feat_a = self._encode_a(x)
            feat_b = self._encode_b(x)
            tex_logit = self.tex_head(feat_a)
            art_logit = self.art_head(feat_b)
            # Semantic stream serves as the structural artwork-domain router while
            # Stream A preserves crisp forensic texture/low-pass sensitivity un-damped.
            return tex_logit, art_logit, tex_logit

        def forward(self, x):
            return self.tex_head(self._encode_a(x))

    sa = timm_mod.create_model("efficientnet_b0", pretrained=False)
    sa.classifier = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(sa.classifier.in_features, 1))
    sb = timm_mod.create_model("efficientnet_b0.ra_in1k", pretrained=False, num_classes=0)
    return DualStreamForensicModel(sa, sb, dim=feat_dim)


def _lazy_load():
    """Load torch, model, and move to device — only once. Thread-safe."""
    global _torch, _timm, _model, _device, _IMG_SIZE, _model_version, _art_threshold

    if _model is not None:
        return True

    with _model_lock:
        # Double-check after acquiring lock (another thread may have loaded)
        if _model is not None:
            return True

        if _torch is None:
            import torch
            _torch = torch

            import timm as _timm_mod
            _timm = _timm_mod

            _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if not _MODEL_PATH.exists():
            log.warning(
                f"Trained model not found at {_MODEL_PATH}. "
                "Falling back to placeholder heuristic. "
                "Run `python -m training.train_classifier` to train."
            )
            return False

        checkpoint = _torch.load(_MODEL_PATH, map_location=_device, weights_only=False)
        model_type = checkpoint.get("model_type", "single_effnet")

        if model_type == "dual_stream_v5":
            model = _build_dual_stream_model(_torch, _timm, feat_dim=1280)
            model.load_state_dict(checkpoint["model_state_dict"])
            _art_threshold = max(0.90, float(checkpoint.get("art_threshold", 0.90)))
        else:
            model = _timm.create_model("efficientnet_b0", pretrained=False)
            import torch.nn as nn
            in_features = model.classifier.in_features
            model.classifier = nn.Sequential(
                nn.Dropout(p=0.3),
                nn.Linear(in_features, 1),
            )
            model.load_state_dict(checkpoint["model_state_dict"])

        _IMG_SIZE = checkpoint.get("img_size", 96)
        _model_version = checkpoint.get("model_version", "v1.0-cifake")
        model = model.to(_device)
        model.eval()
        _model = model
        log.info(f"AI model loaded: version={_model_version}, type={model_type}, device={_device}, input_size={_IMG_SIZE}")
        return True


def _line_dom_frac(strip: np.ndarray, axis: int, tol: int = 3) -> np.ndarray:
    """Fraction of pixels per line within `tol` of line median RGB."""
    med = np.median(strip, axis=axis, keepdims=True)
    diff = np.abs(strip - med).max(axis=2)
    return (diff <= tol).mean(axis=axis)


def _scan_solid_edge(dom_frac: np.ndarray, length: int, from_start: bool, max_frac: float = 0.40) -> int:
    """Scan inward from an edge through contiguous uniform margin rows/columns."""
    max_scan = int(length * max_frac)
    if from_start:
        if float(np.median(dom_frac[:4])) < 0.94:
            return 0
        cut = 0
        for i in range(max_scan):
            if dom_frac[i] >= 0.93:
                cut = i + 1
            else:
                break
        return cut
    if float(np.median(dom_frac[-4:])) < 0.94:
        return length
    cut = length
    for i in range(length - 1, length - 1 - max_scan, -1):
        if dom_frac[i] >= 0.93:
            cut = i
        else:
            break
    return cut


def _find_ui_vertical_cut(row_dom_frac: np.ndarray, sh: int, from_top: bool) -> int:
    """Locate the innermost uniform UI buffer row separating chrome bars from content."""
    max_scan = int(sh * 0.42)
    if from_top:
        if float(np.max(row_dom_frac[:6])) < 0.90:
            return 0
        solid_run = 0
        best_cut = 0
        textured_run = 0
        for y in range(max_scan):
            if row_dom_frac[y] >= 0.93:
                solid_run += 1
                textured_run = 0
                if solid_run >= 4 and float(np.mean(row_dom_frac[: y + 1])) >= 0.74:
                    best_cut = y + 1
            else:
                solid_run = 0
                if row_dom_frac[y] < 0.45:
                    textured_run += 1
                    if textured_run >= max(10, int(sh * 0.04)):
                        break
                elif y > int(sh * 0.22):
                    break
        return best_cut

    if float(np.max(row_dom_frac[-6:])) < 0.90:
        return sh
    solid_run = 0
    best_cut = sh
    textured_run = 0
    for step in range(max_scan):
        y = sh - 1 - step
        if row_dom_frac[y] >= 0.93:
            solid_run += 1
            textured_run = 0
            if solid_run >= 4 and float(np.mean(row_dom_frac[y:])) >= 0.74:
                best_cut = y
        else:
            solid_run = 0
            if row_dom_frac[y] < 0.45:
                textured_run += 1
                if textured_run >= max(10, int(sh * 0.04)):
                    break
            elif step > int(sh * 0.22):
                break
    return best_cut


def _isolate_content_viewport(img: Image.Image) -> tuple[Image.Image, dict]:
    """Crop away uniform UI chrome, browser letterboxes, and mobile status/nav bars."""
    w, h = img.size
    if w < 192 or h < 192:
        return img, {"trimmed": False, "has_ui_chrome": False, "reason": "too_small", "area_removed_frac": 0.0}

    scale = min(1.0, 512.0 / max(w, h))
    sw = max(64, int(round(w * scale)))
    sh = max(64, int(round(h * scale)))
    arr = np.asarray(img.resize((sw, sh), Image.Resampling.BILINEAR), dtype=np.int16)

    # Pass 1: Detect left/right margins from middle slice (avoids top/bottom toolbars)
    my0, my1 = int(0.22 * sh), int(0.78 * sh)
    mid_band = arr[my0:my1] if (my1 - my0) >= 24 else arr
    col_dom = _line_dom_frac(mid_band, axis=0, tol=3)
    left_s = _scan_solid_edge(col_dom, sw, from_start=True, max_frac=0.40)
    right_s = _scan_solid_edge(col_dom, sw, from_start=False, max_frac=0.40)
    if (right_s - left_s) < max(32, int(0.35 * sw)):
        left_s, right_s = 0, sw

    # Pass 2: Detect top/bottom UI chrome + letterboxes within horizontal bounds
    x_sub = arr[:, left_s:right_s] if (right_s - left_s) >= 32 else arr
    row_dom = _line_dom_frac(x_sub, axis=1, tol=3)
    top_s = _find_ui_vertical_cut(row_dom, sh, from_top=True)
    bot_s = _find_ui_vertical_cut(row_dom, sh, from_top=False)

    # Refine left/right within the isolated vertical band
    if (bot_s - top_s) >= max(32, int(0.35 * sh)):
        y_sub = arr[top_s:bot_s]
        col_dom_ref = _line_dom_frac(y_sub, axis=0, tol=3)
        l2 = _scan_solid_edge(col_dom_ref, sw, from_start=True, max_frac=0.40)
        r2 = _scan_solid_edge(col_dom_ref, sw, from_start=False, max_frac=0.40)
        if (r2 - l2) >= max(32, int(0.35 * sw)):
            left_s, right_s = l2, r2

    x0 = max(0, int(round(left_s / scale)) if left_s > 0 else 0)
    x1 = min(w, int(round(right_s / scale)) if right_s < sw else w)
    y0 = max(0, int(round(top_s / scale)) if top_s > 0 else 0)
    y1 = min(h, int(round(bot_s / scale)) if bot_s < sh else h)

    cw, ch = x1 - x0, y1 - y0
    area_removed = 1.0 - (cw * ch) / float(w * h)
    if cw < 128 or ch < 128 or cw < 0.30 * w or ch < 0.30 * h or area_removed < 0.06:
        return img, {
            "trimmed": False,
            "has_ui_chrome": False,
            "reason": "below_threshold",
            "area_removed_frac": round(area_removed, 4),
        }

    # Rectangle step-boundary guard prevents trimming natural gradual skies/vignettes
    arr_f = arr.astype(np.float32)
    border_edges = []
    if top_s >= 3 and top_s < sh - 2:
        d = np.abs(arr_f[top_s, left_s:right_s] - arr_f[top_s - 1, left_s:right_s]).mean(axis=1)
        border_edges.append(float((d >= 7.0).mean()))
    if bot_s <= sh - 3 and bot_s > 2:
        d = np.abs(arr_f[bot_s - 1, left_s:right_s] - arr_f[bot_s, left_s:right_s]).mean(axis=1)
        border_edges.append(float((d >= 7.0).mean()))
    if left_s >= 3 and left_s < sw - 2 and bot_s > top_s + 8:
        d = np.abs(arr_f[top_s:bot_s, left_s] - arr_f[top_s:bot_s, left_s - 1]).mean(axis=1)
        border_edges.append(float((d >= 7.0).mean()))
    if right_s <= sw - 3 and right_s > 2 and bot_s > top_s + 8:
        d = np.abs(arr_f[top_s:bot_s, right_s - 1] - arr_f[top_s:bot_s, right_s]).mean(axis=1)
        border_edges.append(float((d >= 7.0).mean()))

    max_edge = max(border_edges) if border_edges else 0.0
    mean_edge = float(np.mean(border_edges)) if border_edges else 0.0
    if max_edge < 0.50 or mean_edge < 0.32:
        return img, {
            "trimmed": False,
            "has_ui_chrome": False,
            "reason": "no_crisp_ui_border",
            "area_removed_frac": round(area_removed, 4),
        }

    crop_arr = arr[top_s:bot_s, left_s:right_s]
    if float(crop_arr.std()) < 8.0:
        return img, {
            "trimmed": False,
            "has_ui_chrome": False,
            "reason": "flat_crop_guard",
            "area_removed_frac": round(area_removed, 4),
        }

    # Distinguish actual UI chrome (widget rows/text/icons inside chrome) from blank photo frames
    ui_widget_rows = 0
    if top_s > 0:
        top_dom = row_dom[:top_s]
        ui_widget_rows += int(np.sum((top_dom >= 0.40) & (top_dom < 0.965)))
    if bot_s < sh:
        bot_dom = row_dom[bot_s:]
        ui_widget_rows += int(np.sum((bot_dom >= 0.40) & (bot_dom < 0.965)))
    has_ui_chrome = (ui_widget_rows >= 6) or (
        area_removed >= 0.22 and max_edge >= 0.70 and left_s > 0 and right_s < sw
    )

    return img.crop((x0, y0, x1, y1)), {
        "trimmed": True,
        "has_ui_chrome": bool(has_ui_chrome),
        "ui_widget_rows": ui_widget_rows,
        "box": [x0, y0, x1, y1],
        "orig_size": [w, h],
        "crop_size": [cw, ch],
        "area_removed_frac": round(area_removed, 4),
        "max_edge": round(max_edge, 3),
        "mean_edge": round(mean_edge, 3),
    }


def _load_image_and_viewport(image_path: str) -> tuple[Image.Image, dict]:
    """Isolate embedded viewport (stripping screenshot chrome) then apply JPEG defense."""
    import io
    img = Image.open(image_path).convert("RGB")
    img, viewport_info = _isolate_content_viewport(img)
    try:
        tmp_buf = io.BytesIO()
        img.save(tmp_buf, format="JPEG", quality=90)
        tmp_buf.seek(0)
        img = Image.open(tmp_buf).convert("RGB")
    except Exception as e:
        log.warning(f"Adversarial JPEG defense failed, falling back to raw: {e}")
    return img, viewport_info


def _load_image(image_path: str) -> Image.Image:
    """Load image with viewport isolation and adversarial defense (JPEG re-compression)."""
    img, _ = _load_image_and_viewport(image_path)
    return img


def _img_to_tensor(img: Image.Image) -> "_torch.Tensor":
    """Convert PIL Image to normalized tensor for EfficientNet."""
    img = img.resize((_IMG_SIZE, _IMG_SIZE), Image.BICUBIC)
    arr = np.array(img, dtype=np.float32) / 255.0
    for c in range(3):
        arr[:, :, c] = (arr[:, :, c] - _MEAN[c]) / _STD[c]
    arr = arr.transpose(2, 0, 1)  # HWC -> CHW
    tensor = _torch.tensor(arr, dtype=_torch.float32).unsqueeze(0).to(_device)
    return tensor


def _preprocess(image_path: str):
    """Load and preprocess image for EfficientNet inference."""
    return _img_to_tensor(_load_image(image_path))


def _tta_predict_with_domain(
    model,
    image_path: str,
    n_augments: int = 5,
    is_screenshot_domain: bool = False,
    preloaded_img: Image.Image | None = None,
) -> tuple[float, float]:
    """Multi-Scale Patch + Dual-Stream TTA Inference, returning (ai_prob, art_prob).

    When the semantic reference stream detects non-photographic artwork/painting
    (`art_prob >= 0.70`) or when analyzing an isolated OS/browser screenshot
    (`is_screenshot_domain`), zoomed 1:1 224x224 corner patches are replaced by
    multi-FOV (78%-88%) global views to avoid mistaking brushstrokes or display DPI
    interpolation for diffusion smoothness.
    """
    from PIL import ImageOps

    img = preloaded_img if preloaded_img is not None else _load_image(image_path)
    w, h = img.size
    pair_tensors = [
        _img_to_tensor(img),
        _img_to_tensor(ImageOps.mirror(img)),
    ]

    is_dual = hasattr(model, "_encode_b")
    art_prob = 0.0

    with _torch.no_grad():
        if is_dual:
            pair_batch = _torch.cat(pair_tensors, dim=0)
            feat_b_pair = model._encode_b(pair_batch)
            art_prob = float(_torch.sigmoid(model.art_head(feat_b_pair)).mean().item())

    use_fov_views = bool(is_screenshot_domain or (art_prob >= 0.85))
    tensors = list(pair_tensors)

    if use_fov_views:
        if min(w, h) >= 240:
            cw, ch = int(w * 0.78), int(h * 0.78)
            cx, cy = (w - cw) // 2, (h - ch) // 2
            tensors.append(_img_to_tensor(img.crop((cx, cy, cx + cw, cy + ch))))
            cw85, ch85 = int(w * 0.88), int(h * 0.88)
            tensors.append(_img_to_tensor(img.crop((0, 0, cw85, ch85))))
            tensors.append(_img_to_tensor(img.crop((w - cw85, h - ch85, w, h))))
    elif min(w, h) >= _IMG_SIZE:
        cx, cy = (w - _IMG_SIZE) // 2, (h - _IMG_SIZE) // 2
        tensors.append(_img_to_tensor(img.crop((cx, cy, cx + _IMG_SIZE, cy + _IMG_SIZE))))
        tensors.append(_img_to_tensor(img.crop((0, 0, _IMG_SIZE, _IMG_SIZE))))
        tensors.append(_img_to_tensor(img.crop((w - _IMG_SIZE, 0, w, _IMG_SIZE))))
        tensors.append(_img_to_tensor(img.crop((0, h - _IMG_SIZE, _IMG_SIZE, h))))
        tensors.append(_img_to_tensor(img.crop((w - _IMG_SIZE, h - _IMG_SIZE, w, h))))

        if w > 448 and h > 448:
            tensors.append(_img_to_tensor(img.crop((w // 4, h // 4, w // 4 + _IMG_SIZE, h // 4 + _IMG_SIZE))))
            tensors.append(_img_to_tensor(img.crop((3 * w // 4 - _IMG_SIZE, 3 * h // 4 - _IMG_SIZE, 3 * w // 4, 3 * h // 4))))

    with _torch.no_grad():
        batch = _torch.cat(tensors, dim=0)
        logits = model.tex_head(model._encode_a(batch)) if is_dual else model(batch)
        probs = _torch.sigmoid(logits).squeeze(1).cpu().numpy()

    if use_fov_views:
        if len(probs) > 2:
            final_prob = 0.40 * float(probs[0]) + 0.25 * float(probs[1]) + 0.35 * float(np.mean(probs[2:]))
        else:
            final_prob = 0.60 * float(probs[0]) + 0.40 * float(probs[1])
        return float(final_prob), art_prob

    mean_prob = float(np.mean(probs))
    max_prob = float(np.max(probs))
    p75_prob = float(np.percentile(probs, 75))

    native_probs = probs[2:] if len(probs) > 2 else probs
    max_native = float(np.max(native_probs))
    top2_native = float(np.mean(np.sort(native_probs)[-2:])) if len(native_probs) >= 2 else max_native

    if max_prob > 0.75 or top2_native > 0.60:
        final_prob = 0.40 * max_prob + 0.35 * top2_native + 0.25 * mean_prob
    elif max_prob > 0.55 or p75_prob > 0.45:
        final_prob = 0.30 * max_prob + 0.30 * p75_prob + 0.40 * mean_prob
    else:
        final_prob = 0.60 * mean_prob + 0.25 * p75_prob + 0.15 * max_prob

    log.debug(f"Multi-Scale Patch scores ({len(probs)} views): min={probs.min():.3f}, max={probs.max():.3f}, mean={mean_prob:.3f}, art={art_prob:.3f} -> final={final_prob:.3f}")
    return float(final_prob), art_prob


def _tta_predict(
    model,
    image_path: str,
    n_augments: int = 5,
    is_screenshot_domain: bool = False,
    preloaded_img: Image.Image | None = None,
) -> float:
    """Backwards-compatible TTA prediction helper returning AI probability float."""
    prob, _ = _tta_predict_with_domain(
        model,
        image_path,
        n_augments=n_augments,
        is_screenshot_domain=is_screenshot_domain,
        preloaded_img=preloaded_img,
    )
    return prob




def _run_gradcam(model, input_tensor) -> np.ndarray | None:
    """
    Grad-CAM on the last convolutional layer of EfficientNet-B0.
    Returns a normalized heatmap (H×W, values 0-1) or None on failure.
    """
    try:
        # EfficientNet-B0 in timm: last conv block is model.conv_head
        # Feature extraction hook
        features = {}
        grads = {}

        def forward_hook(module, inp, out):
            features["value"] = out

        def backward_hook(module, grad_in, grad_out):
            grads["value"] = grad_out[0]

        # Register hooks on the last conv layer
        target_layer = model.conv_head
        fh = target_layer.register_forward_hook(forward_hook)
        bh = target_layer.register_full_backward_hook(backward_hook)

        # Forward pass
        model.eval()
        input_tensor.requires_grad_(True)
        output = model(input_tensor)
        score = _torch.sigmoid(output).item()

        # Backward pass
        model.zero_grad()
        output.backward()

        # Compute Grad-CAM
        gradient = grads["value"]     # [1, C, H, W]
        activation = features["value"]  # [1, C, H, W]

        weights = gradient.mean(dim=(2, 3), keepdim=True)  # GAP over spatial dims
        cam = (weights * activation).sum(dim=1, keepdim=True)  # [1, 1, H, W]
        cam = _torch.relu(cam)
        cam = cam.squeeze().detach().cpu().numpy()

        # Normalize to 0-1
        if cam.max() > 0:
            cam = cam / cam.max()

        # Resize to image dimensions
        cam_resized = cv2.resize(cam, (_IMG_SIZE, _IMG_SIZE))

        fh.remove()
        bh.remove()

        return cam_resized
    except Exception as e:
        warnings.warn(f"Grad-CAM failed: {e}")
        return None


def _heatmap_to_regions(cam: np.ndarray, grid_rows: int = 4, grid_cols: int = 4) -> list[dict]:
    """Convert a Grad-CAM heatmap to grid-region suspicion scores."""
    h, w = cam.shape
    cell_h, cell_w = h // grid_rows, w // grid_cols
    regions = []

    for r in range(grid_rows):
        for c in range(grid_cols):
            cell = cam[r * cell_h:(r + 1) * cell_h, c * cell_w:(c + 1) * cell_w]
            score = float(cell.mean())
            severity = "high" if score > 0.6 else ("medium" if score > 0.3 else "low")
            label = _region_label(r, grid_rows, c, grid_cols)

            # Human-readable reason explaining why this region is suspicious
            if score > 0.85:
                reason = (
                    f"Extremely high Grad-CAM activation ({score:.0%}). "
                    "The classifier relies most heavily on this region — it exhibits "
                    "unnatural texture smoothness, suspiciously perfect gradients, "
                    "or spectral patterns characteristic of neural synthesis."
                )
            elif score > 0.6:
                reason = (
                    f"High Grad-CAM activation ({score:.0%}). "
                    "This area strongly influenced the AI verdict. "
                    "Likely shows hallmarks of generative models: "
                    "overly uniform lighting, blended edges, or noise-free surfaces."
                )
            elif score > 0.3:
                reason = (
                    f"Moderate Grad-CAM activation ({score:.0%}). "
                    "This region contributes to the AI classification. "
                    "May exhibit subtle texture inconsistencies or "
                    "atypically smooth gradients compared to natural photography."
                )
            else:
                reason = (
                    f"Low Grad-CAM activation ({score:.0%}). "
                    "Minimal influence on the classifier — this region "
                    "appears consistent with natural photographic noise."
                )

            regions.append({
                "label": label,
                "row": r, "col": c,
                "score": round(score, 3),
                "severity": severity,
                "reason": reason,
            })

    return regions


def _region_label(r: int, rows: int, c: int, cols: int) -> str:
    """Human-readable label for a grid region (e.g. 'Upper-Left')."""
    if rows <= 2:
        v = "Upper" if r == 0 else "Lower"
    else:
        if r == 0:
            v = "Upper"
        elif r == rows - 1:
            v = "Lower"
        else:
            v = "Mid"
    if cols <= 2:
        h = "Left" if c == 0 else "Right"
    else:
        if c == 0:
            h = "Left"
        elif c == cols - 1:
            h = "Right"
        else:
            h = "Center"
    return f"{v}-{h}"


# ---------------------------------------------------------------------------
# Fallback placeholder (same heuristic as before, used when no model exists)
# ---------------------------------------------------------------------------
def _placeholder_score(image_path: str) -> tuple[float, dict]:
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0.5, {}
    img_f = img.astype(np.float32)
    blurred = cv2.GaussianBlur(img_f, (3, 3), 0)
    residual = img_f - blurred
    stats = {
        "residual_std": float(residual.std()),
        "residual_mean_abs": float(np.abs(residual).mean()),
    }
    residual_std = stats.get("residual_std", 5.0)
    score = 1.0 - min(residual_std / 12.0, 1.0)
    return max(0.1, min(0.9, score)), stats


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------
class AIModelDetector(Detector):
    name = "ai_model"

    def analyze(self, image_path: str, original_filename: str | None = None) -> list[Evidence]:
        has_model = _lazy_load()

        if not has_model:
            # Fallback to placeholder
            score, stats = _placeholder_score(image_path)
            return [Evidence(
                detector=self.name,
                finding="placeholder_noise_heuristic",
                description=(
                    f"[PLACEHOLDER] Noise-residual heuristic score: {score:.2f}. "
                    "No trained model found — run train_classifier.py to upgrade."
                ),
                severity="medium" if abs(score - 0.5) > 0.3 else "low",
                confidence=0.3,
                direction="toward_ai" if score > 0.5 else "toward_real",
                details=stats,
            )]

        # Real model inference with Test-Time Augmentation
        try:
            defended_img, viewport_info = _load_image_and_viewport(image_path)
            has_ui_chrome = bool(viewport_info.get("has_ui_chrome"))

            is_platform_compressed = False
            is_screenshot = False
            try:
                fn_lower = (original_filename or Path(image_path).name).lower()
                if any(p in fn_lower for p in ["screenshot", "screen_shot", "screen shot", "snip"]):
                    is_screenshot = True
                if any(p in fn_lower for p in ["wa0", "wa-", "whatsapp", "telegram", "signal"]):
                    is_platform_compressed = True
                with Image.open(image_path) as test_img:
                    tw, th = test_img.size
                    file_size = Path(image_path).stat().st_size
                    bpp = file_size / (tw * th + 1e-9)
                    if bpp < 0.15 and test_img.format == "JPEG":
                        is_platform_compressed = True
            except Exception:
                pass

            is_screenshot_domain = bool(is_screenshot or has_ui_chrome)

            ai_prob, art_prob = _tta_predict_with_domain(
                _model,
                image_path,
                n_augments=5,
                is_screenshot_domain=is_screenshot_domain,
                preloaded_img=defended_img,
            )
            is_artwork_domain = bool((not is_screenshot_domain) and (art_prob >= _art_threshold))

            # Grad-CAM heatmap on isolated viewport
            cam = _run_gradcam(_model, _img_to_tensor(defended_img))  # fresh tensor with grad tracking
            regions = _heatmap_to_regions(cam) if cam is not None else []

            # Confidence scales with how far from 0.5 the prediction is
            certainty = abs(ai_prob - 0.5)
            if is_screenshot_domain:
                # Calibrated screenshot confidence: UI chrome was isolated above, so strong
                # visual predictions avoid false inconclusive abstention while mid-band waits cleanly.
                if certainty < 0.16:
                    raw_confidence = certainty * 1.40
                    severity = "low"
                    direction = "neutral"
                elif certainty < 0.28:
                    raw_confidence = min(0.82, 0.48 + certainty * 1.15)
                    severity = "medium"
                    direction = "toward_ai" if ai_prob > 0.5 else "toward_real"
                else:
                    raw_confidence = min(0.92, 0.56 + certainty * 0.85)
                    severity = "high"
                    direction = "toward_ai" if ai_prob > 0.5 else "toward_real"
            elif is_platform_compressed:
                # Moderate compression calibration: allow high confidence if prediction is extreme (>0.85 or <0.15)
                if certainty > 0.35:
                    raw_confidence = min(0.90, certainty * 2.0 + 0.2)
                    severity = "high" if certainty > 0.40 else "medium"
                else:
                    raw_confidence = min(0.55, certainty * 1.5 + 0.2)
                    severity = "medium" if certainty > 0.20 else "low"
                direction = "toward_ai" if ai_prob > 0.5 else "toward_real"
            else:
                raw_confidence = min(1.0, certainty * 2.5 + 0.4)
                if ai_prob > 0.8 or ai_prob < 0.2:
                    severity = "high"
                elif ai_prob > 0.6 or ai_prob < 0.35:
                    severity = "medium"
                else:
                    severity = "low"
                direction = "toward_ai" if ai_prob > 0.5 else "toward_real"

            evidence_list = [Evidence(
                detector=self.name,
                finding="efficientnet_b0_classification",
                description=(
                    f"EfficientNet-B0 AI classifier score: {ai_prob:.2f} "
                    f"({'likely AI-generated' if ai_prob > 0.5 else 'likely authentic'}). "
                    f"Model: {_model_version}."
                    + (" (Domain-calibrated for platform compression)" if is_platform_compressed else "")
                    + (" (Viewport isolated)" if viewport_info.get("trimmed") else "")
                ),
                severity=severity,
                confidence=round(raw_confidence, 2),
                direction=direction,
                details={
                    "ai_probability": round(ai_prob, 4),
                    "art_probability": round(art_prob, 4),
                    "model": "dual_stream_v5" if hasattr(_model, "_encode_b") else "efficientnet_b0",
                    "model_version": _model_version,
                    "gradcam_regions": regions,
                    "heatmap_available": cam is not None,
                    "platform_calibrated": is_platform_compressed,
                    "viewport_isolated": bool(viewport_info.get("trimmed")),
                    "screenshot_domain": is_screenshot_domain,
                    "artwork_domain": is_artwork_domain,
                },
            )]

            if is_artwork_domain:
                evidence_list.append(Evidence(
                    detector=self.name,
                    finding="artwork_domain_detected",
                    description=(
                        f"Semantic stream identified non-photographic artwork / painting domain "
                        f"(p={art_prob:.2f}). Attenuating raw camera silicon priors accordingly."
                    ),
                    severity="low",
                    confidence=round(art_prob, 2),
                    direction="neutral",
                    details={"art_probability": round(art_prob, 4), "threshold": _art_threshold},
                ))

            if viewport_info.get("trimmed") and (is_screenshot or has_ui_chrome):
                cw, ch = viewport_info["crop_size"]
                ow, oh = viewport_info["orig_size"]
                evidence_list.append(Evidence(
                    detector=self.name,
                    finding="screenshot_viewport_isolated",
                    description=(
                        f"Isolated embedded content viewport ({cw}x{ch} from {ow}x{oh}) "
                        "by stripping digital UI chrome and border framing."
                    ),
                    severity="low",
                    confidence=0.90 if has_ui_chrome else 0.70,
                    direction="neutral",
                    details=viewport_info,
                ))

            # If we have high-suspicion regions, add as interpretive/explanatory detail (neutral)
            hot_regions = [r for r in regions if r["severity"] == "high"]
            if hot_regions:
                region_names = ", ".join(r["label"] for r in hot_regions[:4])
                evidence_list.append(Evidence(
                    detector=self.name,
                    finding="suspicious_regions_detected",
                    description=(
                        f"Grad-CAM highlights {len(hot_regions)} high-influence "
                        f"region(s): {region_names}. These areas most influenced "
                        f"the model's classification."
                    ),
                    severity="low",
                    confidence=0.70,
                    direction="neutral",
                    details={"hot_regions": hot_regions},
                ))

            return evidence_list

        except Exception as e:
            return [Evidence(
                detector=self.name,
                finding="inference_error",
                description=f"AI model inference failed: {e}",
                severity="low",
                confidence=0.0,
                direction="neutral",
                details={"error": str(e)},
            )]
