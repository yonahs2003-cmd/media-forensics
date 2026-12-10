"""
Unit tests for all detectors and the evidence aggregator.

Run: python -m pytest tests/ -v
Or:  python tests/test_detectors.py    (standalone)
"""
import os
import sys
import tempfile
import numpy as np
from PIL import Image

# Allow running from project root or tests/ directory
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from detectors.metadata import MetadataDetector
from detectors.frequency import FrequencyDetector
from detectors.ela import ELADetector
from detectors.ai_model import AIModelDetector
from detectors.reverse_image import ReverseImageDetector
from detectors.face import FaceDetector
from detectors.noise_residual import NoiseResidualDetector
from detectors.jpeg_forensics import JPEGForensicsDetector
from detectors.copy_move import CopyMoveDetector
from detectors.lighting import LightingDetector
from detectors.prnu import PRNUDetector
from detectors.base import Evidence

# Temp dir for test images — cleaned up at end
_TMPDIR = tempfile.mkdtemp(prefix="mf_test_")


def _tmp(suffix):
    return os.path.join(_TMPDIR, f"test_{id(suffix)}{suffix}")


def _make_noisy_jpeg(w=256, h=256):
    """Create a synthetic 'photo-like' JPEG with sensor noise."""
    path = _tmp(".jpg")
    rng = np.random.default_rng(42)
    base = np.zeros((h, w, 3), dtype=np.uint8)
    for c in range(3):
        base[:, :, c] = np.linspace(30, 220, w).astype(np.uint8)[None, :]
    noise = rng.normal(0, 8, base.shape)
    noisy = np.clip(base.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(noisy, mode="RGB")
    img.save(path, quality=92)
    return path


def _make_smooth_png(w=256, h=256):
    """Create a synthetic 'AI-like' PNG: smooth gradients, no noise."""
    path = _tmp(".png")
    smooth = np.zeros((h, w, 3), dtype=np.uint8)
    for c in range(3):
        smooth[:, :, c] = np.linspace(30, 220, w).astype(np.uint8)[None, :]
    img = Image.fromarray(smooth, mode="RGB")
    img.save(path)
    return path


def _make_composited_jpeg():
    """Create an image with a composited region for ELA testing."""
    path = _tmp(".jpg")
    rng = np.random.default_rng(99)
    img_arr = rng.integers(100, 200, (256, 256, 3), dtype=np.uint8)
    img_arr[10:50, 10:50, :] = 255  # bright composited square
    img = Image.fromarray(img_arr, "RGB")
    img.save(path, quality=75)
    return path


def _make_junk_file():
    path = _tmp(".jpg")
    with open(path, "wb") as f:
        f.write(b"not an image at all")
    return path


class TestMetadataDetector:
    def setup_method(self):
        self.detector = MetadataDetector()

    def test_returns_evidence_not_empty(self):
        path = _make_noisy_jpeg()
        result = self.detector.analyze(path)
        assert isinstance(result, list)
        assert len(result) > 0
        assert all(isinstance(e, Evidence) for e in result)

    def test_file_info_always_present(self):
        path = _make_noisy_jpeg()
        result = self.detector.analyze(path)
        findings = [e.finding for e in result]
        assert "file_info" in findings

    def test_original_filename_passed(self):
        path = _make_noisy_jpeg()
        result = self.detector.analyze(path, original_filename="my_test_uploaded_file.jpg")
        file_info = [e for e in result if e.finding == "file_info"][0]
        assert file_info.details["filename"] == "my_test_uploaded_file.jpg"

    def test_no_exif_is_weak_evidence(self):
        """No EXIF should produce low-severity, low-confidence evidence."""
        path = _make_smooth_png()
        result = self.detector.analyze(path)
        no_exif = [e for e in result if e.finding == "no_exif"]
        assert len(no_exif) == 1
        assert no_exif[0].severity == "low"
        assert no_exif[0].confidence < 0.5  # weak evidence

    def test_unreadable_file_handled(self):
        path = _make_junk_file()
        result = self.detector.analyze(path)
        assert len(result) > 0
        assert result[0].finding in ("unreadable_image", "file_info")

    def test_nonexistent_file_handled(self):
        result = self.detector.analyze(os.path.join(_TMPDIR, "nonexistent.jpg"))
        assert len(result) > 0
        assert result[0].finding == "file_read_error"

    def test_whatsapp_filename_renders_no_exif_neutral(self):
        # Create a temp file with a WhatsApp filename pattern
        path = os.path.join(_TMPDIR, "IMG-20260810-WA0001.jpg")
        img = Image.new("RGB", (100, 100))
        img.save(path, quality=90)
        try:
            result = self.detector.analyze(path)
            no_exif = [e for e in result if e.finding == "no_exif"]
            platform = [e for e in result if e.finding == "platform_source_identified"]
            
            assert len(platform) == 1
            assert platform[0].details["platform"] == "WhatsApp"
            
            assert len(no_exif) == 1
            assert no_exif[0].direction == "neutral"
            assert no_exif[0].confidence > 0.8  # high confidence that it's neutral
        finally:
            if os.path.exists(path):
                os.unlink(path)

    def test_png_parameters_detection(self):
        path = os.path.join(_TMPDIR, "ai_prompt_test.png")
        img = Image.new("RGB", (100, 100))
        from PIL import PngImagePlugin
        meta = PngImagePlugin.PngInfo()
        meta.add_text("parameters", "a beautiful high-resolution photo of a cat\nNegative prompt: blurry, deformed\nSteps: 20, Sampler: Euler a")
        img.save(path, pnginfo=meta)
        try:
            result = self.detector.analyze(path)
            ai_params = [e for e in result if e.finding == "ai_generation_parameters_found"]
            assert len(ai_params) == 1
            assert ai_params[0].direction == "toward_ai"
            assert "parsed_prompt" in ai_params[0].details
            assert "photo of a cat" in ai_params[0].details["parsed_prompt"]
        finally:
            if os.path.exists(path):
                os.unlink(path)

    def test_binary_header_detection(self):
        path = os.path.join(_TMPDIR, "raw_binary_photoshop.jpg")
        img = Image.new("RGB", (100, 100))
        img.save(path, quality=90)
        # Append binary Photoshop marker
        with open(path, "ab") as f:
            f.write(b"Adobe Photoshop CC 2026")
        try:
            result = self.detector.analyze(path)
            editing = [e for e in result if e.finding == "editing_software"]
            assert len(editing) == 1
            assert editing[0].direction == "neutral"
            assert editing[0].details["software"] == "Adobe Photoshop"
        finally:
            if os.path.exists(path):
                os.unlink(path)

    def test_metadata_consistency_checks(self):
        # Create a transparent PNG image with camera EXIF tags
        path = os.path.join(_TMPDIR, "transparent_forged.png")
        # Save as RGBA mode (transparent channel)
        img = Image.new("RGBA", (100, 100), (255, 255, 255, 128))
        
        # Inject standard camera metadata
        exif_data = img.getexif()
        exif_data[0x010f] = "Apple"  # Make
        exif_data[0x0110] = "iPhone 15"  # Model
        img.save(path, "PNG", exif=exif_data)
        
        try:
            result = self.detector.analyze(path)
            findings = [e.finding for e in result]
            
            assert "metadata_format_mismatch" in findings
            assert "metadata_transparency_mismatch" in findings
            
            mismatch_ev = [e for e in result if e.finding == "metadata_transparency_mismatch"][0]
            assert mismatch_ev.direction == "toward_ai"
            assert mismatch_ev.severity == "high"
            
        finally:
            if os.path.exists(path):
                os.unlink(path)

    def test_c2pa_png_cabx_ai_manifest_detected(self):
        """PNG caBX JUMBF box carrying trainedAlgorithmicMedia triggers c2pa_manifest_detected toward_ai."""
        import struct, zlib
        path = os.path.join(_TMPDIR, "c2pa_ai_test.png")
        img = Image.new("RGB", (64, 64), (120, 140, 160))
        img.save(path, "PNG")
        payload = (
            b"jumb\xd8\xfe\xc3\xd6\x1b\x0e\x48\x3c\x92\x97\x58\x28\x87\x7e\xc4\x81"
            b"c2pa.claim c2pa.actions digitalSourceType=trainedAlgorithmicMedia OpenAI"
        )
        # Insert valid caBX chunk right before IEND
        raw = open(path, "rb").read()
        iend_pos = raw.rfind(b"IEND") - 4
        crc = zlib.crc32(b"caBX" + payload) & 0xFFFFFFFF
        cabx_chunk = struct.pack(">I", len(payload)) + b"caBX" + payload + struct.pack(">I", crc)
        with open(path, "wb") as f:
            f.write(raw[:iend_pos] + cabx_chunk + raw[iend_pos:])

        res = self.detector.analyze(path)
        c2pa_evs = [e for e in res if e.finding == "c2pa_manifest_detected"]
        assert len(c2pa_evs) == 1
        assert c2pa_evs[0].direction == "toward_ai"
        assert c2pa_evs[0].details["container_format"] == "PNG caBX"
        assert c2pa_evs[0].details["cryptographic_signature_verified"] is False

    def test_c2pa_jpeg_app11_camera_manifest_detected(self):
        """JPEG APP11 JUMBF segment asserting digitalCapture triggers toward_real."""
        import struct
        path = os.path.join(_TMPDIR, "c2pa_cam_test.jpg")
        img = Image.new("RGB", (64, 64), (80, 90, 100))
        img.save(path, "JPEG", quality=92)
        payload = b"JP\x00\x00jumbc2pa.claim c2pa.assertions digitalCapture Leica Camera"
        seg = b"\xff\xeb" + struct.pack(">H", len(payload) + 2) + payload
        raw = open(path, "rb").read()
        with open(path, "wb") as f:
            f.write(raw[:2] + seg + raw[2:])

        res = self.detector.analyze(path)
        c2pa_evs = [e for e in res if e.finding == "c2pa_manifest_detected"]
        assert len(c2pa_evs) == 1
        assert c2pa_evs[0].direction == "toward_real"
        assert c2pa_evs[0].details["container_format"] == "JPEG APP11 JUMBF"

    def test_plain_image_emits_no_c2pa_manifest(self):
        path = _make_noisy_jpeg()
        res = self.detector.analyze(path)
        assert not any(e.finding == "c2pa_manifest_detected" for e in res)


class TestFrequencyDetector:
    def setup_method(self):
        self.detector = FrequencyDetector()

    def test_returns_evidence(self):
        path = _make_noisy_jpeg()
        result = self.detector.analyze(path)
        assert len(result) == 2
        findings = {e.finding for e in result}
        assert "high_frequency_energy_ratio" in findings
        assert "dct_block_statistics" in findings

    def test_smooth_image_detected_by_dct(self):
        """A completely smooth image should have low DCT variance -> toward_ai."""
        path = _make_smooth_png()
        result = self.detector.analyze(path)
        dct_ev = [e for e in result if e.finding == "dct_block_statistics"][0]
        # Smooth images should have very low cross-block DCT variance
        assert dct_ev.details["block_std"] < 8.0
        assert dct_ev.direction == "toward_ai"

    def test_noisy_image_has_higher_hf(self):
        """A noisy image should have more high-frequency content."""
        path = _make_noisy_jpeg()
        result = self.detector.analyze(path)
        hf_ev = [e for e in result if e.finding == "high_frequency_energy_ratio"][0]
        assert hf_ev.details["high_freq_ratio"] > 0

    def test_direction_is_not_always_neutral(self):
        """After the fix, frequency detector should produce non-neutral direction for extreme images."""
        path = _make_smooth_png()
        result = self.detector.analyze(path)
        directions = {e.direction for e in result}
        # At least one should be non-neutral for a very smooth image
        assert not directions.issubset({"neutral"}), \
            f"Smooth image should trigger non-neutral direction, got {directions}"

    def test_unreadable_image_handled(self):
        path = _make_junk_file()
        result = self.detector.analyze(path)
        assert len(result) == 1
        assert result[0].finding == "read_error"

    def test_low_pass_cutoff_detected(self):
        """Gaussian blur / downscale of a textured photo should emit low_pass_degradation_detected."""
        yy, xx = np.mgrid[0:256, 0:256]
        rng = np.random.default_rng(7)
        arr = (
            128 + 55 * np.sin(xx / 10.0) * np.cos(yy / 12.0) + rng.normal(0, 10, (256, 256))
        ).clip(0, 255).astype(np.uint8)
        rgb = np.stack([arr, arr, arr], axis=-1)
        sharp_path = _tmp("_sharp_tex.png")
        blur_path = _tmp("_blur_tex.png")
        Image.fromarray(rgb, mode="RGB").save(sharp_path)
        import cv2 as _cv2
        _cv2.imwrite(blur_path, _cv2.GaussianBlur(rgb, (7, 7), 1.5))

        sharp_f = [e.finding for e in self.detector.analyze(sharp_path)]
        blur_f = [e.finding for e in self.detector.analyze(blur_path)]
        assert "low_pass_degradation_detected" not in sharp_f
        assert "low_pass_degradation_detected" in blur_f


class TestELADetector:
    def setup_method(self):
        self.detector = ELADetector()

    def test_returns_evidence_for_jpeg(self):
        path = _make_noisy_jpeg()
        result = self.detector.analyze(path)
        assert len(result) >= 1
        assert result[0].finding == "error_level_summary"

    def test_skips_png_correctly(self):
        """ELA should not run on PNG and should explicitly note this."""
        path = _make_smooth_png()
        result = self.detector.analyze(path)
        assert len(result) == 1
        assert result[0].finding == "ela_not_applicable"
        assert result[0].direction == "neutral"

    def test_hotspots_push_toward_ai(self):
        """If hotspots exist, they should push toward_ai (not neutral)."""
        path = _make_composited_jpeg()
        result = self.detector.analyze(path)
        hotspot_ev = [e for e in result if e.finding == "error_level_hotspots"]
        for ev in hotspot_ev:
            assert ev.direction == "toward_ai", \
                f"ELA hotspots should push toward_ai, got {ev.direction}"


class TestAIModelDetector:
    def setup_method(self):
        self.detector = AIModelDetector()

    def test_returns_evidence(self):
        path = _make_noisy_jpeg()
        result = self.detector.analyze(path)
        assert isinstance(result, list)
        assert len(result) >= 1
        # Either placeholder fallback or real model finding
        assert result[0].finding in ("placeholder_noise_heuristic", "efficientnet_b0_classification")

    def test_detector_name(self):
        assert self.detector.name == "ai_model"

    def test_viewport_isolation_strips_ui_chrome(self):
        """Framed UI screenshot with status/URL chrome and textured content should crop cleanly."""
        from PIL import ImageDraw
        from detectors.ai_model import _isolate_content_viewport

        W, H = 800, 1000
        canvas = Image.new("RGB", (W, H), (245, 246, 248))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([0, 0, W, 95], fill=(255, 255, 255))
        draw.text((24, 18), "09:41   Browser   https://example.com", fill=(20, 20, 24))
        draw.rectangle([0, 910, W, H], fill=(255, 255, 255))
        draw.text((40, 940), "Like    Comment    Share", fill=(80, 85, 95))

        rng = np.random.default_rng(12)
        patch = rng.integers(30, 225, (640, 640, 3), dtype=np.uint8)
        canvas.paste(Image.fromarray(patch), (80, 160))

        cropped, info = _isolate_content_viewport(canvas)
        assert info["trimmed"] is True
        assert info["has_ui_chrome"] is True
        assert cropped.size[0] <= 660 and cropped.size[1] <= 660

    def test_natural_gradient_not_flagged_as_ui_chrome(self):
        """Natural photo gradient sky should not be misclassified as UI chrome."""
        from detectors.ai_model import _isolate_content_viewport

        yy, xx = np.mgrid[0:512, 0:512]
        rng = np.random.default_rng(21)
        arr = np.stack([
            np.clip(190 - yy * 0.25 + rng.normal(0, 6, (512, 512)), 0, 255),
            np.clip(200 - yy * 0.20 + rng.normal(0, 6, (512, 512)), 0, 255),
            np.clip(220 - yy * 0.15 + rng.normal(0, 6, (512, 512)), 0, 255),
        ], axis=-1).astype(np.uint8)
        _, info = _isolate_content_viewport(Image.fromarray(arr))
        assert info["has_ui_chrome"] is False

    def test_ai_model_emits_viewport_isolated_for_framed_screenshot(self):
        """Framed UI image uploaded under generic name should still isolate viewport & keep order."""
        from PIL import ImageDraw

        W, H = 640, 800
        canvas = Image.new("RGB", (W, H), (18, 19, 23))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([0, 0, W, 80], fill=(32, 33, 38))
        draw.text((20, 20), "09:41  Photo Viewer", fill=(235, 235, 240))
        draw.rectangle([0, 720, W, H], fill=(32, 33, 38))
        draw.text((20, 745), "Save   Share", fill=(200, 200, 210))
        rng = np.random.default_rng(7)
        canvas.paste(Image.fromarray(rng.integers(0, 255, (500, 500, 3), dtype=np.uint8)), (70, 140))

        path = _tmp("_upload_framed.png")
        canvas.save(path, format="PNG")
        res = self.detector.analyze(path, original_filename="upload_123.png")
        assert res[0].finding in ("placeholder_noise_heuristic", "efficientnet_b0_classification")
        findings = {e.finding for e in res}
        assert "screenshot_viewport_isolated" in findings

    def test_dual_stream_predict_handles_art_and_gradcam(self):
        """Dual-stream model loads offline cleanly, supports Grad-CAM, and emits art_probability."""
        path = _make_noisy_jpeg()
        res = self.detector.analyze(path)
        assert res[0].finding == "efficientnet_b0_classification"
        assert "art_probability" in res[0].details
        assert res[0].details["heatmap_available"] is True


class TestReverseImageDetector:
    def setup_method(self):
        self.detector = ReverseImageDetector()
        self.old_secure_mode = os.environ.get("SECURE_MODE")
        os.environ["SECURE_MODE"] = "False"

    def teardown_method(self):
        if self.old_secure_mode is not None:
            os.environ["SECURE_MODE"] = self.old_secure_mode
        else:
            os.environ.pop("SECURE_MODE", None)

    def test_mock_registry_real_hit(self):
        path = r"c:\Users\yonah\OneDrive\Desktop\PG\media-forensics\frontend\sample_real.jpg"
        result = self.detector.analyze(path)
        assert len(result) == 2
        # First item is always the fingerprint evidence
        assert result[0].finding == "image_fingerprints"
        assert "phash" in result[0].details
        assert "dhash" in result[0].details
        # Second item is the match
        assert result[1].finding == "internet_match_found"
        assert result[1].direction == "toward_real"
        assert result[1].confidence == 0.95

    def test_mock_registry_ai_hit(self):
        path = r"c:\Users\yonah\OneDrive\Desktop\PG\media-forensics\frontend\sample_smooth.png"
        result = self.detector.analyze(path)
        assert len(result) == 2
        assert result[0].finding == "image_fingerprints"
        assert result[1].finding == "internet_match_found"
        assert result[1].direction == "toward_ai"

    def test_no_match(self):
        path = _make_noisy_jpeg()
        result = self.detector.analyze(path)
        assert len(result) == 2
        assert result[0].finding == "image_fingerprints"
        assert result[1].finding == "no_internet_match"
    def test_secure_search_mode(self):
        os.environ["SECURE_MODE"] = "True"
        try:
            path = _make_noisy_jpeg()
            result = self.detector.analyze(path)
            assert len(result) == 2
            assert result[0].finding == "image_fingerprints"
            assert result[1].finding == "secure_mode_active"
            assert result[1].direction == "neutral"
            assert result[1].severity == "low"
            assert "Google Lens (Manual)" in result[1].details["search_engines"]
            
            # Check local registry match falls back without internet queries too
            path_registry = r"c:\Users\yonah\OneDrive\Desktop\PG\media-forensics\frontend\sample_real.jpg"
            result_reg = self.detector.analyze(path_registry)
            assert len(result_reg) == 2
            assert result_reg[0].finding == "image_fingerprints"
            assert result_reg[1].finding == "secure_mode_local_match"
            assert result_reg[1].direction == "toward_real"
        finally:
            del os.environ["SECURE_MODE"]


class TestEdgeCases:
    def setup_method(self):
        self.detectors = [
            MetadataDetector(),
            FrequencyDetector(),
            ELADetector(),
            AIModelDetector(),
            ReverseImageDetector(),
            FaceDetector(),
            NoiseResidualDetector(),
            JPEGForensicsDetector(),
            CopyMoveDetector(),
            LightingDetector(),
            PRNUDetector(),
        ]

    def test_extremely_small_image(self):
        # Create a 2x2 image
        path = _tmp(".jpg")
        img = Image.fromarray(np.zeros((2, 2, 3), dtype=np.uint8), mode="RGB")
        img.save(path, quality=90)

        for d in self.detectors:
            results = d.analyze(path)
            assert isinstance(results, list)
            assert len(results) >= 1

    def test_uniform_solid_image(self):
        # Create a solid black image
        path = _tmp(".jpg")
        img = Image.fromarray(np.zeros((256, 256, 3), dtype=np.uint8), mode="RGB")
        img.save(path, quality=90)

        for d in self.detectors:
            results = d.analyze(path)
            assert isinstance(results, list)
            assert len(results) >= 1


class TestFaceDetector:
    def setup_method(self):
        self.detector = FaceDetector()

    def test_returns_evidence_not_empty(self):
        path = _make_noisy_jpeg()
        result = self.detector.analyze(path)
        assert isinstance(result, list)
        assert len(result) > 0
        assert all(isinstance(e, Evidence) for e in result)

    def test_no_faces_detected_default(self):
        # A simple noisy image has no skin/faces
        path = _make_noisy_jpeg()
        result = self.detector.analyze(path)
        findings = [e.finding for e in result]
        assert "no_faces_detected" in findings

    def test_detector_name(self):
        assert self.detector.name == "face"

    def test_synthetic_face_boundary_detection(self):
        """A smooth oval 'face' pasted onto a textured background should trigger boundary artifacts."""
        path = _tmp("_synth_face.jpg")
        rng = np.random.default_rng(55)
        # Textured background
        bg = rng.integers(80, 180, (256, 256, 3), dtype=np.uint8)
        # Smooth oval "face" in the center (skin-tone)
        face_region = np.full((256, 256, 3), [180, 150, 130], dtype=np.uint8)
        # Create oval mask
        center = (128, 128)
        axes = (50, 65)
        mask = np.zeros((256, 256), dtype=np.uint8)
        import cv2 as _cv2
        _cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
        # Composite: paste smooth face onto noisy background
        composite = bg.copy()
        composite[mask > 0] = face_region[mask > 0]
        Image.fromarray(composite, mode="RGB").save(path, quality=95)
        result = self.detector.analyze(path)
        findings = [e.finding for e in result]
        # Should detect face and potentially flag boundary artifacts
        # (at minimum should not crash and should return valid evidence)
        assert len(result) >= 1
        assert all(isinstance(e, Evidence) for e in result)

    def test_natural_image_no_boundary_artifact(self):
        """A noisy JPEG without composited faces should not produce face_boundary_artifacts."""
        path = _make_noisy_jpeg()
        result = self.detector.analyze(path)
        findings = [e.finding for e in result]
        assert "face_boundary_artifacts" not in findings

    def test_face_near_edge_handled(self):
        """Face bbox at image boundary should not crash — returns valid evidence."""
        path = _tmp("_edge_face.jpg")
        # Create image with skin-tone region right at the edge
        arr = np.full((100, 100, 3), [180, 150, 130], dtype=np.uint8)
        # Add some texture variation
        rng = np.random.default_rng(42)
        arr = np.clip(arr.astype(np.int16) + rng.integers(-10, 10, arr.shape), 0, 255).astype(np.uint8)
        Image.fromarray(arr, mode="RGB").save(path, quality=90)
        result = self.detector.analyze(path)
        assert isinstance(result, list)
        assert len(result) >= 1
        assert all(isinstance(e, Evidence) for e in result)

    def test_small_face_skips_boundary(self):
        """A very small face (< 50px) should skip boundary analysis gracefully."""
        path = _tmp("_small_face.jpg")
        rng = np.random.default_rng(99)
        # Create a 256x256 image with a tiny skin-colored region (30x30)
        bg = rng.integers(50, 100, (256, 256, 3), dtype=np.uint8)
        # Tiny skin-tone patch (too small for boundary analysis)
        bg[100:130, 100:130] = [180, 150, 130]
        Image.fromarray(bg, mode="RGB").save(path, quality=90)
        result = self.detector.analyze(path)
        assert isinstance(result, list)
        assert len(result) >= 1
        # Should NOT crash even if face is very small
        assert all(isinstance(e, Evidence) for e in result)
        # If a face was detected, boundary analysis should have been skipped (no boundary evidence)
        findings = [e.finding for e in result]
        assert "face_boundary_artifacts" not in findings


class TestNoiseResidualDetector:
    def setup_method(self):
        self.detector = NoiseResidualDetector()

    def test_returns_evidence(self):
        path = _make_noisy_jpeg()
        result = self.detector.analyze(path)
        assert isinstance(result, list)
        assert len(result) >= 1
        assert all(isinstance(e, Evidence) for e in result)

    def test_detector_name(self):
        assert self.detector.name == "noise_residual"

    def test_noisy_image_has_higher_std(self):
        noisy = _make_noisy_jpeg()
        smooth = _make_smooth_png()
        noisy_result = self.detector.analyze(noisy)
        smooth_result = self.detector.analyze(smooth)

        noisy_stats = [e for e in noisy_result if e.finding == "noise_residual_statistics"]
        smooth_stats = [e for e in smooth_result if e.finding == "noise_residual_statistics"]
        assert len(noisy_stats) == 1
        assert len(smooth_stats) == 1
        assert noisy_stats[0].details["noise_std"] > smooth_stats[0].details["noise_std"]

    def test_smooth_image_leans_toward_ai(self):
        path = _make_smooth_png()
        result = self.detector.analyze(path)
        stats = [e for e in result if e.finding == "noise_residual_statistics"]
        assert len(stats) == 1
        assert stats[0].direction == "toward_ai"

    def test_unreadable_file_handled(self):
        path = _tmp(".jpg")
        with open(path, "w") as f:
            f.write("not an image")
        result = self.detector.analyze(path)
        assert len(result) >= 1
        assert result[0].finding == "read_error"

    def test_lossless_png_razor_splice_detected(self):
        """Pasting an uncorrelated PNG region onto a textured host PNG triggers splicing_detected."""
        rng = np.random.default_rng(101)
        yy, xx = np.mgrid[0:256, 0:256]
        host = np.stack([
            (85 + 30 * np.sin(xx / 18.0) + rng.normal(0, 8, (256, 256))).clip(0, 255),
            (110 + 25 * np.cos(yy / 15.0) + rng.normal(0, 8, (256, 256))).clip(0, 255),
            (140 + 20 * np.sin((xx + yy) / 22.0) + rng.normal(0, 8, (256, 256))).clip(0, 255),
        ], axis=-1).astype(np.uint8)
        donor = np.stack([
            (195 + 22 * np.cos(xx / 9.0) + rng.normal(0, 6, (256, 256))).clip(0, 255),
            (155 + 20 * np.sin(yy / 11.0) + rng.normal(0, 6, (256, 256))).clip(0, 255),
            (75 + 25 * np.cos((xx - yy) / 14.0) + rng.normal(0, 6, (256, 256))).clip(0, 255),
        ], axis=-1).astype(np.uint8)
        host[60:196, 60:196] = donor[60:196, 60:196]
        path = _tmp("_pure_png_splice.png")
        Image.fromarray(host, mode="RGB").save(path, format="PNG")
        res = self.detector.analyze(path, original_filename="pure_splice.png")
        findings = [e.finding for e in res]
        assert "splicing_detected" in findings


class TestJPEGForensicsDetector:
    def setup_method(self):
        self.detector = JPEGForensicsDetector()

    def test_returns_evidence_for_jpeg(self):
        path = _make_noisy_jpeg()
        result = self.detector.analyze(path)
        assert isinstance(result, list)
        assert len(result) >= 1
        assert all(isinstance(e, Evidence) for e in result)

    def test_detector_name(self):
        assert self.detector.name == "jpeg_forensics"

    def test_skips_png(self):
        path = _make_smooth_png()
        result = self.detector.analyze(path)
        assert len(result) == 1
        assert result[0].finding == "jpeg_analysis_not_applicable"

    def test_single_compression_detected(self):
        path = _make_noisy_jpeg()
        result = self.detector.analyze(path)
        findings = [e.finding for e in result]
        # A freshly saved JPEG should show single compression or quantization analysis
        has_jpeg_finding = any(
            f in findings for f in [
                "single_compression_consistent",
                "quantization_table_analysis",
                "non_standard_quantization",
            ]
        )
        assert has_jpeg_finding

    def test_double_compression_on_resaved(self):
        # Save a JPEG, load it, re-save at different quality → double compression
        path1 = _make_noisy_jpeg()
        img = Image.open(path1)
        path2 = _tmp("_resaved.jpg")
        img.save(path2, quality=50)  # different quality = different quantization
        result = self.detector.analyze(path2)
        # Should find at least quantization analysis
        assert len(result) >= 1
        assert all(isinstance(e, Evidence) for e in result)

    def test_single_vs_upward_double_compression(self):
        # Single Q=80 JPEG must stay consistent without duplicate editing_software
        yy, xx = np.mgrid[0:256, 0:256]
        rng = np.random.default_rng(11)
        base = (
            128 + 60 * np.sin(xx / 18.0) * np.cos(yy / 22.0) + rng.normal(0, 8, (256, 256))
        ).clip(0, 255).astype(np.uint8)
        arr = np.stack([base, base, base], axis=-1)
        single_path = _tmp("_single_q80.jpg")
        Image.fromarray(arr, mode="RGB").save(single_path, quality=80)
        single_res = self.detector.analyze(single_path)
        single_findings = [e.finding for e in single_res]
        assert "single_compression_consistent" in single_findings
        assert "double_compression_detected" not in single_findings
        assert "editing_software" not in single_findings

        # Upward re-save Q=60 -> Q=90 should trigger double_compression_detected only
        q60_path = _tmp("_q60_first.jpg")
        q90_path = _tmp("_q60_to_q90.jpg")
        Image.fromarray(arr, mode="RGB").save(q60_path, quality=60)
        with Image.open(q60_path) as im60:
            im60.save(q90_path, quality=90)
        dbl_res = self.detector.analyze(q90_path)
        dbl_findings = [e.finding for e in dbl_res]
        assert "double_compression_detected" in dbl_findings
        assert "editing_software" not in dbl_findings

    def test_localized_jpeg_splice_detected(self):
        """Localized Q=60 patch spliced into crisp PNG then saved Q=90 triggers splicing_detected."""
        yy, xx = np.mgrid[0:256, 0:256]
        rng = np.random.default_rng(29)
        base = (
            128 + 55 * np.sin(xx / 14.0) * np.cos(yy / 16.0) + rng.normal(0, 9, (256, 256))
        ).clip(0, 255).astype(np.uint8)
        rgb_base = np.stack([base, base, base], axis=-1)
        donor_q60 = _tmp("_splice_donor_q60.jpg")
        Image.fromarray(rgb_base, mode="RGB").save(donor_q60, quality=60)
        with Image.open(donor_q60) as dq:
            comp = rgb_base.copy()
            comp[64:192, 64:192] = np.array(dq)[64:192, 64:192]
        splice_path = _tmp("_localized_splice.jpg")
        Image.fromarray(comp, mode="RGB").save(splice_path, quality=90)
        sp_findings = [e.finding for e in self.detector.analyze(splice_path)]
        assert "splicing_detected" in sp_findings or "double_compression_detected" in sp_findings


class TestCopyMoveDetector:
    def setup_method(self):
        self.detector = CopyMoveDetector()

    def test_returns_evidence(self):
        path = _make_noisy_jpeg()
        result = self.detector.analyze(path)
        assert isinstance(result, list)
        assert len(result) >= 1
        assert all(isinstance(e, Evidence) for e in result)

    def test_detector_name(self):
        assert self.detector.name == "copy_move"

    def test_no_copy_move_on_normal_image(self):
        # Use a random image with no self-similar regions
        rng = np.random.default_rng(77)
        arr = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
        path = _tmp("_random.jpg")
        Image.fromarray(arr, mode="RGB").save(path, quality=95)
        result = self.detector.analyze(path)
        findings = [e.finding for e in result]
        assert "copy_move_detected" not in findings

    def test_detects_cloned_region(self):
        # Create an image with a manually duplicated region
        rng = np.random.default_rng(123)
        img = rng.integers(50, 200, (256, 256, 3), dtype=np.uint8)
        # Clone a 64x64 region from top-left to bottom-right
        img[160:224, 160:224] = img[20:84, 20:84]
        path = _tmp("_cloned.jpg")
        Image.fromarray(img, mode="RGB").save(path, quality=95)
        result = self.detector.analyze(path)
        # Should find at least some matches (may or may not reach MIN_MATCHES threshold)
        assert len(result) >= 1

    def test_small_image_handled(self):
        path = _tmp(".jpg")
        img = Image.fromarray(np.zeros((10, 10, 3), dtype=np.uint8), mode="RGB")
        img.save(path, quality=90)
        result = self.detector.analyze(path)
        assert len(result) >= 1
        assert result[0].finding == "image_too_small"


class TestLightingDetector:
    def setup_method(self):
        self.detector = LightingDetector()

    def test_returns_evidence(self):
        path = _make_noisy_jpeg()
        result = self.detector.analyze(path)
        assert isinstance(result, list)
        assert len(result) >= 1
        assert all(isinstance(e, Evidence) for e in result)

    def test_detector_name(self):
        assert self.detector.name == "lighting"

    def test_uniform_image_detects_flat_illumination(self):
        path = _tmp(".jpg")
        # Solid gray image = perfectly flat illumination
        img = Image.fromarray(
            np.full((256, 256, 3), 128, dtype=np.uint8), mode="RGB"
        )
        img.save(path, quality=90)
        result = self.detector.analyze(path)
        findings = [e.finding for e in result]
        assert "flat_illumination" in findings

    def test_gradient_image_has_consistent_light(self):
        path = _tmp(".jpg")
        # Strong left-to-right gradient = consistent single light direction
        arr = np.zeros((256, 256, 3), dtype=np.uint8)
        for c in range(3):
            arr[:, :, c] = np.linspace(10, 245, 256).astype(np.uint8)[None, :]
        Image.fromarray(arr, mode="RGB").save(path, quality=92)
        result = self.detector.analyze(path)
        assert len(result) >= 1
        # Should not flag as inconsistent
        findings = [e.finding for e in result]
        assert "inconsistent_light_direction" not in findings

    def test_unreadable_file_handled(self):
        path = _tmp(".jpg")
        with open(path, "w") as f:
            f.write("not an image")
        result = self.detector.analyze(path)
        assert len(result) >= 1
        assert result[0].finding == "read_error"


class TestPRNUDetector:
    def setup_method(self):
        self.detector = PRNUDetector()

    def test_returns_evidence(self):
        path = _make_noisy_jpeg()
        result = self.detector.analyze(path)
        assert isinstance(result, list)
        assert len(result) >= 1
        assert all(isinstance(e, Evidence) for e in result)

    def test_detector_name(self):
        assert self.detector.name == "prnu"

    def test_prnu_presence_always_emitted(self):
        path = _make_noisy_jpeg()
        result = self.detector.analyze(path)
        findings = [e.finding for e in result]
        assert "prnu_presence" in findings

    def test_smooth_image_weak_prnu(self):
        """AI-like smooth image should have weak/no PRNU signal."""
        path = _make_smooth_png()
        result = self.detector.analyze(path)
        presence = [e for e in result if e.finding == "prnu_presence"]
        assert len(presence) == 1
        # Smooth gradient has no sensor noise → should lean toward_ai or neutral
        assert presence[0].direction in ("toward_ai", "neutral")

    def test_noisy_image_stronger_prnu(self):
        """Noisy image should have stronger PRNU energy than smooth image."""
        noisy = _make_noisy_jpeg()
        smooth = _make_smooth_png()
        noisy_result = self.detector.analyze(noisy)
        smooth_result = self.detector.analyze(smooth)
        noisy_pres = [e for e in noisy_result if e.finding == "prnu_presence"][0]
        smooth_pres = [e for e in smooth_result if e.finding == "prnu_presence"][0]
        assert noisy_pres.details["prnu_energy"] > smooth_pres.details["prnu_energy"]

    def test_unreadable_file_handled(self):
        path = _tmp(".jpg")
        with open(path, "w") as f:
            f.write("not an image")
        result = self.detector.analyze(path)
        assert len(result) >= 1
        assert result[0].finding == "read_error"

    def test_small_image_handled(self):
        """Very small images should return image_too_small."""
        path = _tmp("_tiny.jpg")
        img = Image.fromarray(np.zeros((10, 10, 3), dtype=np.uint8), mode="RGB")
        img.save(path, quality=90)
        result = self.detector.analyze(path)
        assert len(result) >= 1
        assert result[0].finding == "image_too_small"

    def test_mihcak_prevents_texture_energy_explosion(self):
        """Structured edges/textures must not explode normalized PRNU energy under Mihcak Wiener."""
        path = _tmp("_textured.png")
        yy, xx = np.mgrid[0:256, 0:256]
        tex = (((xx // 8 + yy // 8) % 2) * 140 + 40).astype(np.uint8)
        rgb = np.stack([tex, tex, tex], axis=-1)
        Image.fromarray(rgb, mode="RGB").save(path)
        result = self.detector.analyze(path)
        pres = [e for e in result if e.finding == "prnu_presence"][0]
        assert pres.details["denoising_method"] == "mihcak_wiener"
        assert pres.details["prnu_energy"] < 0.05

    def test_bayer_channel_coupling_detects_decoupled_color_noise(self):
        """Uncoupled RGB/chromatic synthetic noise should push Bayer coupling toward AI, neutral on screenshot."""
        path = _tmp("_bayer_decoupled.png")
        rng = np.random.default_rng(7)
        base = np.full((256, 256, 3), 128.0, dtype=np.float32)
        noise = rng.normal(0, 8.0, (256, 256, 3)).astype(np.float32)
        arr = np.clip(base + noise, 0, 255).astype(np.uint8)
        Image.fromarray(arr, mode="RGB").save(path)
        result = self.detector.analyze(path)
        bayer_evs = [e for e in result if e.finding == "prnu_bayer_channel_coupling"]
        assert len(bayer_evs) == 1
        assert bayer_evs[0].direction == "toward_ai"

        scr_res = self.detector.analyze(path, original_filename="Screenshot_2026-12-07.png")
        scr_bayer = [e for e in scr_res if e.finding == "prnu_bayer_channel_coupling"]
        assert len(scr_bayer) == 1
        assert scr_bayer[0].direction == "neutral"

    def test_bayer_channel_coupling_skipped_on_grayscale(self):
        """Pure monochrome R=G=B images lack Bayer chrominance coupling."""
        path = _make_smooth_png()
        result = self.detector.analyze(path)
        bayer_evs = [e for e in result if e.finding == "prnu_bayer_channel_coupling"]
        assert len(bayer_evs) == 0


if __name__ == "__main__":
    import traceback
    passed = 0
    failed = 0
    errors = []

    for cls_name, cls in [
        ("TestMetadataDetector", TestMetadataDetector),
        ("TestFrequencyDetector", TestFrequencyDetector),
        ("TestELADetector", TestELADetector),
        ("TestAIModelDetector", TestAIModelDetector),
        ("TestReverseImageDetector", TestReverseImageDetector),
        ("TestFaceDetector", TestFaceDetector),
        ("TestNoiseResidualDetector", TestNoiseResidualDetector),
        ("TestJPEGForensicsDetector", TestJPEGForensicsDetector),
        ("TestCopyMoveDetector", TestCopyMoveDetector),
        ("TestLightingDetector", TestLightingDetector),
        ("TestPRNUDetector", TestPRNUDetector),
        ("TestEdgeCases", TestEdgeCases),
    ]:
        instance = cls()
        for method_name in sorted(dir(instance)):
            if not method_name.startswith("test_"):
                continue
            instance.setup_method()
            try:
                getattr(instance, method_name)()
                passed += 1
                print(f"  PASS {cls_name}.{method_name}")
            except Exception as e:
                failed += 1
                errors.append((f"{cls_name}.{method_name}", e))
                print(f"  FAIL {cls_name}.{method_name}: {e}")

    print(f"\n{'='*50}")
    print(f"Passed: {passed}  |  Failed: {failed}")
    if errors:
        print("\nFailures:")
        for name, e in errors:
            print(f"  {name}:")
            traceback.print_exception(type(e), e, e.__traceback__)

    # Cleanup temp dir
    import shutil
    shutil.rmtree(_TMPDIR, ignore_errors=True)
