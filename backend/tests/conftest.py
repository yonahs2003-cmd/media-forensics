"""
Shared pytest fixtures for the Media Authenticity Engine test suite.

Provides reusable image factories and evidence builders so individual
test files stay focused on their specific domain logic.
"""

import os
import sys
import tempfile

import numpy as np
import pytest
from PIL import Image

# Allow imports from the backend root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from detectors.base import Evidence  # noqa: E402


# ── Temporary directory for test artifacts ──
_TMPDIR = tempfile.mkdtemp(prefix="mf_test_")


@pytest.fixture
def tmp_dir():
    """Return the shared temporary directory path for test files."""
    return _TMPDIR


# ── Image Factory Fixtures ──

@pytest.fixture
def noisy_jpeg_path():
    """Create a synthetic 'photo-like' JPEG with sensor noise."""
    path = os.path.join(_TMPDIR, "noisy_photo.jpg")
    rng = np.random.default_rng(42)
    base = np.zeros((256, 256, 3), dtype=np.uint8)
    for c in range(3):
        base[:, :, c] = np.linspace(30, 220, 256).astype(np.uint8)[None, :]
    noise = rng.normal(0, 8, base.shape)
    noisy = np.clip(base.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(noisy, mode="RGB")
    img.save(path, quality=92)
    return path


@pytest.fixture
def smooth_png_path():
    """Create a synthetic 'AI-like' PNG: smooth gradients, no noise."""
    path = os.path.join(_TMPDIR, "smooth_ai.png")
    smooth = np.zeros((256, 256, 3), dtype=np.uint8)
    for c in range(3):
        smooth[:, :, c] = np.linspace(30, 220, 256).astype(np.uint8)[None, :]
    img = Image.fromarray(smooth, mode="RGB")
    img.save(path)
    return path


@pytest.fixture
def composited_jpeg_path():
    """Create an image with a composited region for ELA testing."""
    path = os.path.join(_TMPDIR, "composited.jpg")
    rng = np.random.default_rng(99)
    img_arr = rng.integers(100, 200, (256, 256, 3), dtype=np.uint8)
    img_arr[10:50, 10:50, :] = 255  # bright composited square
    img = Image.fromarray(img_arr, "RGB")
    img.save(path, quality=75)
    return path


@pytest.fixture
def junk_file_path():
    """Create a non-image file with a .jpg extension."""
    path = os.path.join(_TMPDIR, "junk.jpg")
    with open(path, "wb") as f:
        f.write(b"not an image at all")
    return path


# ── Evidence Factory Fixtures ──

def make_evidence(
    detector="ai_model",
    finding="test_finding",
    severity="medium",
    confidence=0.8,
    direction="toward_ai",
    description="test evidence",
    details=None,
) -> Evidence:
    """Build an Evidence object quickly for testing."""
    return Evidence(
        detector=detector,
        finding=finding,
        description=description,
        severity=severity,
        confidence=confidence,
        direction=direction,
        details=details or {},
    )


@pytest.fixture
def evidence_factory():
    """Fixture that returns the make_evidence helper function."""
    return make_evidence


@pytest.fixture
def ai_evidence_set(evidence_factory):
    """A set of evidence that should produce a 'likely_ai_generated' verdict."""
    return [
        evidence_factory(direction="toward_ai", confidence=0.9, severity="high"),
        evidence_factory(direction="toward_ai", confidence=0.8, severity="medium"),
        evidence_factory(direction="toward_ai", confidence=0.7, severity="medium"),
    ]


@pytest.fixture
def real_evidence_set(evidence_factory):
    """A set of evidence that should produce a 'likely_authentic' verdict."""
    return [
        evidence_factory(direction="toward_real", confidence=0.9, severity="high"),
        evidence_factory(direction="toward_real", confidence=0.8, severity="medium"),
        evidence_factory(direction="toward_real", confidence=0.7, severity="medium"),
    ]


@pytest.fixture
def mixed_evidence_set(evidence_factory):
    """Conflicting evidence that should produce 'inconclusive'."""
    return [
        evidence_factory(direction="toward_ai", confidence=0.9, severity="high"),
        evidence_factory(direction="toward_real", confidence=0.9, severity="high"),
    ]
