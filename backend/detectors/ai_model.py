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
_model_lock = threading.Lock()  # Thread-safe model loading
_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "efficientnet_ai_detector.pt"

# ImageNet normalization constants
_MEAN = [0.485, 0.456, 0.406]
_STD = [0.229, 0.224, 0.225]
_IMG_SIZE = 224


def _lazy_load():
    """Load torch, model, and move to device — only once. Thread-safe."""
    global _torch, _timm, _model, _device, _IMG_SIZE, _model_version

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

        # Build model architecture
        model = _timm.create_model("efficientnet_b0", pretrained=False)
        import torch.nn as nn
        in_features = model.classifier.in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, 1),
        )

        # Load weights
        checkpoint = _torch.load(_MODEL_PATH, map_location=_device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        _IMG_SIZE = checkpoint.get("img_size", 96)
        _model_version = checkpoint.get("model_version", "v1.0-cifake")
        model = model.to(_device)
        model.eval()
        _model = model
        log.info(f"AI model loaded: version={_model_version}, device={_device}, input_size={_IMG_SIZE}")
        return True


def _load_image(image_path: str) -> Image.Image:
    """Load image with adversarial defense (JPEG re-compression)."""
    import io
    img = Image.open(image_path).convert("RGB")
    try:
        tmp_buf = io.BytesIO()
        img.save(tmp_buf, format="JPEG", quality=90)
        tmp_buf.seek(0)
        img = Image.open(tmp_buf).convert("RGB")
    except Exception as e:
        log.warning(f"Adversarial JPEG defense failed, falling back to raw: {e}")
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


def _tta_predict(model, image_path: str, n_augments: int = 5) -> float:
    """Multi-Scale Patch + TTA Inference:
    Evaluates global image views, mirrored views, and native-resolution 224x224
    sub-patches. Native patches ensure fine-grained diffusion/GAN artifacts are
    not blurred away by full-image downscaling.
    """
    img = _load_image(image_path)
    w, h = img.size
    tensors = []

    # 1. Global image view
    tensors.append(_img_to_tensor(img))

    # 2. Global horizontal flip
    from PIL import ImageOps
    tensors.append(_img_to_tensor(ImageOps.mirror(img)))

    # 3. Native 1:1 resolution 224x224 patches (if image is larger than 224px)
    if min(w, h) >= _IMG_SIZE:
        # Center patch
        cx, cy = (w - _IMG_SIZE) // 2, (h - _IMG_SIZE) // 2
        tensors.append(_img_to_tensor(img.crop((cx, cy, cx + _IMG_SIZE, cy + _IMG_SIZE))))

        # 4 corners
        tensors.append(_img_to_tensor(img.crop((0, 0, _IMG_SIZE, _IMG_SIZE))))
        tensors.append(_img_to_tensor(img.crop((w - _IMG_SIZE, 0, w, _IMG_SIZE))))
        tensors.append(_img_to_tensor(img.crop((0, h - _IMG_SIZE, _IMG_SIZE, h))))
        tensors.append(_img_to_tensor(img.crop((w - _IMG_SIZE, h - _IMG_SIZE, w, h))))

        # Sub-quadrant interior patches for large images
        if w > 448 and h > 448:
            tensors.append(_img_to_tensor(img.crop((w // 4, h // 4, w // 4 + _IMG_SIZE, h // 4 + _IMG_SIZE))))
            tensors.append(_img_to_tensor(img.crop((3 * w // 4 - _IMG_SIZE, 3 * h // 4 - _IMG_SIZE, 3 * w // 4, 3 * h // 4))))

    with _torch.no_grad():
        batch = _torch.cat(tensors, dim=0)
        probs = _torch.sigmoid(model(batch)).squeeze(1).cpu().numpy()

    mean_prob = float(np.mean(probs))
    max_prob = float(np.max(probs))
    p75_prob = float(np.percentile(probs, 75))

    native_probs = probs[2:] if len(probs) > 2 else probs
    max_native = float(np.max(native_probs))
    top2_native = float(np.mean(np.sort(native_probs)[-2:])) if len(native_probs) >= 2 else max_native

    if max_prob > 0.75 or top2_native > 0.60:
        # Native resolution patches show strong generative synthesis artifacts
        final_prob = 0.40 * max_prob + 0.35 * top2_native + 0.25 * mean_prob
    elif max_prob > 0.55 or p75_prob > 0.45:
        final_prob = 0.30 * max_prob + 0.30 * p75_prob + 0.40 * mean_prob
    else:
        final_prob = 0.60 * mean_prob + 0.25 * p75_prob + 0.15 * max_prob

    log.debug(f"Multi-Scale Patch scores ({len(probs)} views): min={probs.min():.3f}, max={probs.max():.3f}, mean={mean_prob:.3f}, top2_native={top2_native:.3f} -> final={final_prob:.3f}")
    return float(final_prob)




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
            ai_prob = _tta_predict(_model, image_path, n_augments=5)

            # Grad-CAM heatmap
            cam = _run_gradcam(_model, _preprocess(image_path))  # fresh tensor with grad tracking
            regions = _heatmap_to_regions(cam) if cam is not None else []

            # Check if image exhibits platform compression or is a screenshot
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

            # Confidence scales with how far from 0.5 the prediction is
            certainty = abs(ai_prob - 0.5)
            if is_screenshot:
                # Digital UI screenshots are out-of-domain for photographic generative models
                raw_confidence = min(0.30, certainty * 0.8)
                severity = "low"
                direction = "neutral" if certainty < 0.35 else ("toward_ai" if ai_prob > 0.5 else "toward_real")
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
                ),
                severity=severity,
                confidence=round(raw_confidence, 2),
                direction=direction,
                details={
                    "ai_probability": round(ai_prob, 4),
                    "model": "efficientnet_b0",
                    "model_version": _model_version,
                    "gradcam_regions": regions,
                    "heatmap_available": cam is not None,
                    "platform_calibrated": is_platform_compressed,
                },
            )]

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
