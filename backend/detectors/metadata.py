"""
Phase 1 — Metadata Analyzer.

Extracts file-level info + EXIF + PNG metadata + raw binary header patterns.
Produces EVIDENCE, not verdicts.

Explicitly does NOT treat "no EXIF" as proof of AI generation. If the filename
matches messaging apps (WhatsApp, Telegram) or screenshots, the missing EXIF is
classified as neutral (explainable platform stripping).
"""

from __future__ import annotations
import hashlib
import os
import re
from datetime import datetime, timezone

from PIL import Image, ExifTags

from .base import Detector, Evidence

# Software strings that indicate an editing tool touched the file.
_EDITING_SOFTWARE_MARKERS = [
    "photoshop", "gimp", "lightroom", "affinity", "pixlr",
    "canva", "snapseed", "picsart", "capture one",
]

# Software/tags that suggest AI generation tools specifically.
_AI_SOFTWARE_MARKERS = [
    "midjourney", "dall-e", "dalle", "stable diffusion", "firefly",
    "leonardo.ai", "ideogram", "runway", "sora",
]

# Filename regex patterns for social media platforms, system screenshots, and camera captures
_WHATSAPP_PATTERN = re.compile(r"^(IMG-\d{8}-WA\d+|WhatsApp\s*(Image|Video|File)?\s*\d{4}[-_]\d{2}[-_]\d{2})", re.IGNORECASE)
_TELEGRAM_PATTERN = re.compile(r"^(photo_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}|Telegram)", re.IGNORECASE)
_SIGNAL_PATTERN = re.compile(r"^signal-\d{4}-\d{2}-\d{2}", re.IGNORECASE)
_FACEBOOK_PATTERN = re.compile(r"^(fb_img_|received_\d+)", re.IGNORECASE)
_SCREENSHOT_PATTERN = re.compile(r"^(screenshot|screen[-_\s]shot)", re.IGNORECASE)
_SCREENSHOT_DATE_PATTERN = re.compile(r"^Screenshot_\d{8}[-_]\d{6}", re.IGNORECASE)
_CAMERA_CAPTURE_PATTERN = re.compile(r"^(WIN_\d{8}_\d{2}_\d{2}_\d{2}_Pro|IMG_\d{4,5}|DSC[F_]?\d{4,5}|PXL_\d{8}_\d{6}|DJI_\d{4}|GOPR\d{4})", re.IGNORECASE)
_AI_FILENAME_PATTERN = re.compile(r"^(ChatGPT[-_\s]Image|DALL[-_·]?E|Midjourney|Stable[-_\s]?Diffusion|Flux[-_\s]?|Bing[-_\s]?Image|Ideogram|Leonardo[-_\s]?AI|Playground[-_\s]?AI|Craiyon|DeepAI|Sora[-_\s]|Generate[-_\s]?Image)", re.IGNORECASE)


def _sha256_of_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_json_safe(value):
    if isinstance(value, bytes):
        try:
            return value.decode(errors="replace")
        except Exception:
            return str(value)
    if hasattr(value, "numerator") and hasattr(value, "denominator"):
        try:
            if value.denominator == 0:
                return 0.0
            val = value.numerator / value.denominator
            return int(val) if val.is_integer() else val
        except Exception:
            return str(value)
    if isinstance(value, (tuple, list)):
        return [_make_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _make_json_safe(v) for k, v in value.items()}
    if not isinstance(value, (int, float, str, bool, type(None))):
        return str(value)
    return value


def _extract_exif(img: Image.Image) -> dict:
    raw = img.getexif()
    if not raw:
        return {}
    tags = {}
    for tag_id, value in raw.items():
        tag = ExifTags.TAGS.get(tag_id, tag_id)
        tags[str(tag)] = _make_json_safe(value)
    return tags


def _scan_binary_headers(path: str) -> list[str]:
    """Scans the first 128KB of the file for binary software signature markers."""
    markers = {
        "Adobe Photoshop": b"Adobe Photoshop",
        "Midjourney": b"Midjourney",
        "Stable Diffusion": b"Stable Diffusion",
        "DALL-E": b"DALL-E",
        "Canva": b"Canva",
        "GIMP": b"GIMP",
    }
    found = []
    try:
        with open(path, "rb") as f:
            header = f.read(128 * 1024)
            for name, signature in markers.items():
                if signature in header:
                    found.append(name)
    except Exception:
        pass
    return found


class MetadataDetector(Detector):
    name = "metadata"

    def analyze(self, image_path: str, original_filename: str | None = None) -> list[Evidence]:
        evidence: list[Evidence] = []

        try:
            stat = os.stat(image_path)
            filename = os.path.basename(original_filename) if original_filename else os.path.basename(image_path)
            file_info = {
                "filename": filename,
                "size_bytes": stat.st_size,
                "modified": datetime.fromtimestamp(
                    stat.st_mtime, tz=timezone.utc
                ).isoformat(),
                "sha256": _sha256_of_file(image_path),
            }
        except OSError as e:
            return [Evidence(
                detector=self.name,
                finding="file_read_error",
                description=f"Could not read file: {e}",
                severity="low",
                confidence=1.0,
            )]

        # --- Filename Platform Analysis ---
        is_whatsapp = bool(_WHATSAPP_PATTERN.match(filename))
        is_telegram = bool(_TELEGRAM_PATTERN.match(filename))
        is_signal = bool(_SIGNAL_PATTERN.match(filename))
        is_facebook = bool(_FACEBOOK_PATTERN.match(filename))
        is_screenshot = bool(_SCREENSHOT_PATTERN.match(filename) or _SCREENSHOT_DATE_PATTERN.match(filename))
        is_camera_capture = bool(_CAMERA_CAPTURE_PATTERN.match(filename))
        is_ai_filename = bool(_AI_FILENAME_PATTERN.match(filename))

        platform_source = None
        if is_whatsapp:
            platform_source = "WhatsApp"
        elif is_telegram:
            platform_source = "Telegram"
        elif is_signal:
            platform_source = "Signal"
        elif is_facebook:
            platform_source = "Facebook/Messenger"
        elif is_screenshot:
            platform_source = "Screenshot"

        if is_ai_filename:
            evidence.append(Evidence(
                detector=self.name,
                finding="ai_generator_filename",
                description=f"Filename '{filename}' matches standard naming convention used by AI image generation platforms "
                            f"(e.g. OpenAI ChatGPT, DALL-E, Midjourney, Flux, Stable Diffusion).",
                severity="high",
                confidence=0.95,
                direction="toward_ai",
                details={"filename": filename}
            ))

        if platform_source:
            evidence.append(Evidence(
                detector=self.name,
                finding="platform_source_identified",
                description=f"Filename matches standard pattern for {platform_source}. "
                            f"Messaging services and screenshots strip standard EXIF metadata "
                            f"to preserve privacy and optimize file size.",
                severity="low",
                confidence=0.85,
                direction="neutral",
                details={"platform": platform_source, "filename": filename}
            ))

        if is_camera_capture:
            evidence.append(Evidence(
                detector=self.name,
                finding="camera_capture_filename",
                description=f"Filename '{filename}' matches standard native camera capture pattern "
                            f"(e.g. Windows Camera Pro, iPhone, Google Pixel, or DSLR/Mirrorless camera).",
                severity="medium",
                confidence=0.75,
                direction="toward_real",
                details={"filename": filename}
            ))


        # --- Image Header Parsing ---
        png_params = {}
        try:
            with Image.open(image_path) as img:
                file_info["format"] = img.format
                file_info["mode"] = img.mode
                file_info["dimensions"] = f"{img.width}x{img.height}"
                exif = _extract_exif(img)
                
                # Retrieve PNG auxiliary text chunks (common for AI generator prompts)
                if img.format == "PNG":
                    info = img.info or {}
                    if "parameters" in info:
                        png_params["parameters"] = str(info["parameters"])
        except Exception as e:
            return [Evidence(
                detector=self.name,
                finding="unreadable_image",
                description=f"File could not be parsed as an image: {e}",
                severity="medium",
                confidence=0.9,
            )]

        evidence.append(Evidence(
            detector=self.name,
            finding="file_info",
            description=f"{file_info['format']} image, {file_info['dimensions']}, "
                        f"{file_info['size_bytes']} bytes",
            severity="low",
            confidence=1.0,
            direction="neutral",
            details={**file_info, **png_params},
        ))

        # --- Metadata Consistency Checks (EXIF Forgery & Splicing) ---
        has_camera_metadata = bool(exif.get("Make") or exif.get("Model")) if exif else False
        if has_camera_metadata:
            # 1. Format mismatch: PNG with camera EXIF tags
            if file_info.get("format") == "PNG":
                evidence.append(Evidence(
                    detector=self.name,
                    finding="metadata_format_mismatch",
                    description=(
                        "Metadata inconsistency detected: Camera EXIF tags are present, "
                        "but the file is a PNG. Physical digital cameras and smartphones "
                        "capture in JPEG, HEIC, or RAW formats, not PNG. This suggests "
                        "the metadata was copied or the image was heavily processed."
                    ),
                    severity="medium",
                    confidence=0.85,
                    direction="neutral",
                    details={
                        "format": file_info.get("format"),
                        "make": exif.get("Make"),
                        "model": exif.get("Model"),
                    }
                ))

            # 2. Mode mismatch: Camera EXIF tags on transparent image
            if "A" in file_info.get("mode", ""):
                evidence.append(Evidence(
                    detector=self.name,
                    finding="metadata_transparency_mismatch",
                    description=(
                        "Metadata inconsistency detected: Camera EXIF tags are present, "
                        "but the image contains transparent channels (Alpha mode). Physical "
                        "camera sensors do not capture transparent pixels. This strongly "
                        "indicates a graphic composite, splicing, or spoofed metadata."
                    ),
                    severity="high",
                    confidence=0.90,
                    direction="toward_ai",
                    details={
                        "mode": file_info.get("mode"),
                        "make": exif.get("Make"),
                        "model": exif.get("Model"),
                    }
                ))

        # --- PNG Parameters AI Prompt Check ---
        if "parameters" in png_params:
            params_text = png_params["parameters"]
            prompt_match = re.search(r"^(.*?)(?=\n|Negative prompt:|$)", params_text, re.DOTALL)
            prompt = prompt_match.group(1).strip() if prompt_match else "Unknown Prompt"
            
            evidence.append(Evidence(
                detector=self.name,
                finding="ai_generation_parameters_found",
                description="Found embedded AI generation parameters in PNG metadata chunks. "
                            f"Prompt excerpt: \"{prompt[:80]}...\"",
                severity="high",
                confidence=1.0,
                direction="toward_ai",
                details={
                    "parameters_raw": params_text,
                    "parsed_prompt": prompt[:300] + ("..." if len(prompt) > 300 else "")
                }
            ))

        # --- EXIF Evaluation ---
        if not exif:
            if platform_source:
                evidence.append(Evidence(
                    detector=self.name,
                    finding="no_exif",
                    description=(
                        f"No EXIF metadata present. This is fully explained by the filename signature "
                        f"matching a {platform_source} transfer, which strips metadata automatically. "
                        f"Treating as neutral evidence."
                    ),
                    severity="low",
                    confidence=0.85,
                    direction="neutral",
                    details={"platform": platform_source},
                ))
            else:
                # NOT proof of AI. Just noted as an evidentiary gap.
                evidence.append(Evidence(
                    detector=self.name,
                    finding="no_exif",
                    description=(
                        "No EXIF metadata present. This is common for AI-generated "
                        "images, but also extremely common for real photos that have "
                        "passed through messaging apps, social media, screenshots, "
                        "or format conversion. Treat as weak, non-diagnostic evidence."
                    ),
                    severity="low",
                    confidence=0.20,
                    direction="toward_ai",
                    details={},
                ))
        else:
            # Camera make/model present = fairly strong signal of a real camera photo
            make = exif.get("Make")
            model = exif.get("Model")
            if make or model:
                evidence.append(Evidence(
                    detector=self.name,
                    finding="camera_identified",
                    description=f"EXIF identifies capture device: {make or ''} {model or ''}".strip(),
                    severity="medium",
                    confidence=0.8,
                    direction="toward_real",
                    details={"make": make, "model": model},
                ))

            software = str(exif.get("Software", ""))
            software_lower = software.lower()

            if any(marker in software_lower for marker in _AI_SOFTWARE_MARKERS):
                evidence.append(Evidence(
                    detector=self.name,
                    finding="ai_generation_software",
                    description=f"EXIF Software field references an AI generation tool: '{software}'",
                    severity="high",
                    confidence=0.95,
                    direction="toward_ai",
                    details={"software": software},
                ))
            elif any(marker in software_lower for marker in _EDITING_SOFTWARE_MARKERS):
                evidence.append(Evidence(
                    detector=self.name,
                    finding="editing_software",
                    description=f"EXIF Software field indicates the file was processed by "
                                f"an editing tool: '{software}'",
                    severity="medium",
                    confidence=0.85,
                    direction="neutral",  # editing != AI generation
                    details={"software": software},
                ))

            elif any(marker in software_lower for marker in ["windows", "ios", "android", "canon", "nikon", "sony", "apple", "samsung", "fujifilm", "panasonic", "google"]):
                evidence.append(Evidence(
                    detector=self.name,
                    finding="camera_os_firmware_identified",
                    description=f"EXIF Software field identifies standard physical camera/OS capture firmware: '{software}'",
                    severity="medium",
                    confidence=0.75,
                    direction="toward_real",
                    details={"software": software},
                ))

            gps_present = any(k.startswith("GPS") for k in exif.keys())
            evidence.append(Evidence(
                detector=self.name,
                finding="gps_present" if gps_present else "gps_absent",
                description="Physical GPS satellite positioning data present in EXIF (strong camera hardware indicator)." if gps_present
                            else "No GPS data in EXIF (common — many cameras/phones "
                                 "have location services disabled).",
                severity="medium" if gps_present else "low",
                confidence=0.80 if gps_present else 0.40,
                direction="toward_real" if gps_present else "neutral",
                details={},
            ))

            evidence.append(Evidence(
                detector=self.name,
                finding="exif_dump",
                description=f"{len(exif)} EXIF fields extracted.",
                severity="low",
                confidence=1.0,
                direction="neutral",
                details={"exif": exif},
            ))

        # --- Binary Header Signature Scans ---
        header_markers = _scan_binary_headers(image_path)
        if header_markers:
            exif_software = str(exif.get("Software", "")).lower() if exif else ""
            for marker in header_markers:
                # Add evidence if the tool signature exists but wasn't caught in the standard EXIF Software string
                if marker.lower() not in exif_software:
                    if marker in ("Midjourney", "Stable Diffusion", "DALL-E"):
                        evidence.append(Evidence(
                            detector=self.name,
                            finding="ai_generation_software",
                            description=f"Raw file headers contain embedded signature for AI generator: '{marker}'",
                            severity="high",
                            confidence=0.95,
                            direction="toward_ai",
                            details={"software": marker, "detected_in": "binary_header"},
                        ))
                    elif marker in ("Adobe Photoshop", "Canva", "GIMP"):
                        evidence.append(Evidence(
                            detector=self.name,
                            finding="editing_software",
                            description=f"Raw file headers contain embedded signature for editing tool: '{marker}'",
                            severity="medium",
                            confidence=0.85,
                            direction="neutral",
                            details={"software": marker, "detected_in": "binary_header"},
                        ))

        return evidence
