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


_C2PA_UUID = bytes.fromhex("d8fec3d61b0e483c92975828877ec481")
_C2PA_AI_SOURCES = (
    "trainedalgorithmicmedia",
    "compositewithtrainedalgorithmicmedia",
    "openai",
    "dall-e",
    "chatgpt",
    "adobe firefly",
    "midjourney",
    "stable diffusion",
    "imagen",
    "google deepmind",
    "microsoft designer",
    "bing image creator",
)
_C2PA_EDIT_MARKERS = (
    "c2pa.edited",
    "adobe photoshop",
    "lightroom",
    "compositecapture",
    "cropped",
)
_C2PA_CAMERA_MARKERS = (
    "digitalcapture",
    "computationalcapture",
    "leica",
    "sony",
    "nikon",
    "canon",
    "truepic",
    "fujifilm",
)


def _extract_c2pa_chunks(path: str, max_bytes: int = 2 * 1024 * 1024) -> tuple[str | None, list[bytes]]:
    """Extract raw JUMBF/C2PA boxes from JPEG APP11, PNG caBX/iTXt, or container headers."""
    chunks: list[bytes] = []
    container_fmt: str | None = None
    try:
        with open(path, "rb") as f:
            magic = f.read(8)
            f.seek(0)
            if magic.startswith(b"\xff\xd8"):
                # Parse JPEG markers cleanly until SOS (0xFF 0xDA) or EOI (0xFF 0xD9)
                f.read(2)
                total_read = 0
                while total_read < max_bytes:
                    b = f.read(1)
                    if not b:
                        break
                    if b != b"\xff":
                        continue
                    marker = f.read(1)
                    while marker == b"\xff":
                        marker = f.read(1)
                    if not marker or marker in (b"\xd9", b"\xda"):
                        break
                    m_val = marker[0]
                    if 0xD0 <= m_val <= 0xD7 or m_val == 0x01:
                        continue
                    seg_len_b = f.read(2)
                    if len(seg_len_b) < 2:
                        break
                    seg_len = int.from_bytes(seg_len_b, "big") - 2
                    if seg_len < 0:
                        break
                    total_read += seg_len + 4
                    if m_val == 0xEB and seg_len <= 1024 * 1024:  # APP11 (JUMBF / JPEG-XT)
                        payload = f.read(seg_len)
                        if (
                            payload.startswith(b"JP")
                            or b"jumb" in payload[:64].lower()
                            or b"c2pa" in payload[:64].lower()
                            or _C2PA_UUID in payload[:128]
                        ):
                            container_fmt = "JPEG APP11 JUMBF"
                            chunks.append(payload)
                    else:
                        f.seek(seg_len, 1)

            elif magic == b"\x89PNG\r\n\x1a\n":
                f.read(8)
                total_read = 0
                while total_read < max_bytes:
                    hdr = f.read(8)
                    if len(hdr) < 8:
                        break
                    c_len = int.from_bytes(hdr[:4], "big")
                    c_type = hdr[4:8]
                    if c_type == b"IEND":
                        break
                    total_read += c_len + 12
                    if c_type == b"caBX" and c_len <= max_bytes:
                        container_fmt = "PNG caBX"
                        chunks.append(f.read(c_len))
                        f.read(4)  # CRC
                    elif c_type in (b"iTXt", b"tEXt", b"zTXt") and c_len <= 512 * 1024:
                        data = f.read(c_len)
                        f.read(4)
                        if b"c2pa" in data.lower() or b"jumb" in data.lower():
                            container_fmt = container_fmt or "PNG text-JUMBF"
                            chunks.append(data)
                    else:
                        f.seek(c_len + 4, 1)
            else:
                # WebP/HEIC/AVIF/JXL fallback binary JUMBF UUID/box header scan (first 512KB)
                buf = f.read(min(max_bytes, 512 * 1024))
                low = buf.lower()
                if _C2PA_UUID in buf or (b"jumb" in low and b"c2pa" in low):
                    container_fmt = "ISO/RIFF JUMBF"
                    chunks.append(buf)
    except Exception:
        pass
    return container_fmt, chunks


def _scan_c2pa_jumbf(path: str) -> dict | None:
    """Zero-dependency C2PA / Content Credentials binary box scanner.

    Inspects JPEG APP11 (`0xFF 0xEB`), PNG `caBX`, and ISO/RIFF JUMBF headers
    for C2PA claim assertions and digitalSourceType tags. Does not perform
    offline X.509/COSE certificate chain verification (`c2pa-python` optional).
    """
    container_fmt, chunks = _extract_c2pa_chunks(path)
    if not chunks:
        return None

    blob = b"".join(chunks)
    low_blob = blob.lower()
    # Require explicit C2PA UUID or JUMBF/C2PA structural tag before claiming a manifest
    if not (
        _C2PA_UUID in blob
        or b"c2pa" in low_blob
        or b"trainedalgorithmicmedia" in low_blob
        or b"digitalcapture" in low_blob
    ):
        return None

    text_decoded = blob.decode("utf-8", errors="ignore").lower()
    known_tags = [
        "c2pa.claim",
        "c2pa.assertions",
        "c2pa.actions",
        "c2pa.signature",
        "c2pa.hash.data",
        "c2pa.ingredient",
        "c2pa.edited",
        "c2pa.created",
        "c2pa.training-mining",
    ]
    assertions = [t for t in known_tags if t in text_decoded]

    ai_hits = [m for m in _C2PA_AI_SOURCES if m in text_decoded]
    edit_hits = [m for m in _C2PA_EDIT_MARKERS if m in text_decoded]
    cam_hits = [m for m in _C2PA_CAMERA_MARKERS if m in text_decoded]

    # Classify provenance claim type carefully
    if ai_hits:
        claim_origin = "ai_generated"
        matched = ai_hits[:5]
    elif cam_hits and not edit_hits:
        claim_origin = "camera_capture"
        matched = cam_hits[:5]
    elif edit_hits:
        claim_origin = "edited"
        matched = edit_hits[:5]
    else:
        claim_origin = "unspecified"
        matched = assertions[:5]

    return {
        "container_format": container_fmt or "JUMBF",
        "claim_origin": claim_origin,
        "assertions_found": assertions,
        "matched_tokens": matched,
        "payload_bytes": len(blob),
        "cryptographic_signature_verified": False,
    }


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

        # --- C2PA / JUMBF Content Credentials Manifest Scan ---
        c2pa_info = _scan_c2pa_jumbf(image_path)
        if c2pa_info is not None:
            origin = c2pa_info["claim_origin"]
            fmt_label = c2pa_info["container_format"]
            tokens_str = ", ".join(c2pa_info["matched_tokens"]) or "c2pa"
            if origin == "ai_generated":
                c2pa_dir, c2pa_sev, c2pa_conf = "toward_ai", "high", 0.92
                c2pa_desc = (
                    f"C2PA / JUMBF Content Credentials manifest found in {fmt_label} "
                    f"asserting generative AI provenance ({tokens_str}). "
                    "Parsed structurally (offline header scan without X.509 signature verification)."
                )
            elif origin == "camera_capture":
                c2pa_dir, c2pa_sev, c2pa_conf = "toward_real", "medium", 0.78
                c2pa_desc = (
                    f"C2PA / JUMBF Content Credentials manifest found in {fmt_label} "
                    f"asserting physical camera capture ({tokens_str}). "
                    "Parsed structurally (offline header scan without X.509 signature verification)."
                )
            elif origin == "edited":
                c2pa_dir, c2pa_sev, c2pa_conf = "neutral", "medium", 0.82
                c2pa_desc = (
                    f"C2PA / JUMBF Content Credentials manifest found in {fmt_label} "
                    f"recording editorial processing assertions ({tokens_str})."
                )
            else:
                c2pa_dir, c2pa_sev, c2pa_conf = "neutral", "low", 0.70
                c2pa_desc = (
                    f"C2PA / JUMBF Content Credentials manifest detected in {fmt_label} "
                    f"({c2pa_info['payload_bytes']} bytes, cryptographic chain unverified offline)."
                )

            evidence.append(Evidence(
                detector=self.name,
                finding="c2pa_manifest_detected",
                description=c2pa_desc,
                severity=c2pa_sev,
                confidence=c2pa_conf,
                direction=c2pa_dir,
                details=c2pa_info,
            ))

        return evidence
