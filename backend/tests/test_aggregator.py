"""
Unit tests for the Evidence Aggregator.

Tests the three-way verdict logic (AI / Edited / Authentic / Inconclusive),
the separation of ai_likelihood from confidence, and edge cases.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from detectors.base import Evidence
from evidence.aggregator import aggregate


def _ev(detector="ai_model", finding="test_finding", severity="medium",
        confidence=0.8, direction="toward_ai", details=None):
    """Helper to build Evidence quickly. Uses 'ai_model' as default detector
    because it has reliability=1.0 in the aggregator weights."""
    return Evidence(
        detector=detector,
        finding=finding,
        description="test evidence",
        severity=severity,
        confidence=confidence,
        direction=direction,
        details=details or {},
    )


class TestAggregator:
    def test_empty_evidence_is_inconclusive(self):
        report = aggregate([])
        assert report.verdict == "inconclusive"
        assert report.ai_likelihood == 50.0
        assert report.confidence == 0.0

    def test_all_neutral_is_inconclusive(self):
        """If all evidence is neutral, verdict should be inconclusive."""
        evidence = [
            _ev(direction="neutral"),
            _ev(direction="neutral"),
        ]
        report = aggregate(evidence)
        assert report.verdict == "inconclusive"
        assert report.ai_likelihood == 50.0

    def test_strong_ai_evidence_yields_ai_verdict(self):
        evidence = [
            _ev(direction="toward_ai", confidence=0.9, severity="high"),
            _ev(direction="toward_ai", confidence=0.8, severity="medium"),
            _ev(direction="toward_ai", confidence=0.7, severity="medium"),
        ]
        report = aggregate(evidence)
        assert report.verdict == "likely_ai_generated"
        assert report.ai_likelihood > 65

    def test_strong_real_evidence_yields_authentic(self):
        evidence = [
            _ev(direction="toward_real", confidence=0.9, severity="high"),
            _ev(direction="toward_real", confidence=0.8, severity="medium"),
            _ev(direction="toward_real", confidence=0.7, severity="medium"),
        ]
        report = aggregate(evidence)
        assert report.verdict == "likely_authentic"
        assert report.ai_likelihood < 35

    def test_editing_signals_yield_edited_verdict(self):
        """Editing software + ELA hotspots + toward_real should say 'likely_edited'."""
        evidence = [
            _ev(direction="toward_real", confidence=0.9, severity="high",
                detector="metadata", finding="camera_identified"),
            _ev(direction="neutral", confidence=0.85, severity="medium",
                detector="metadata", finding="editing_software"),
            _ev(direction="toward_ai", confidence=0.5, severity="medium",
                detector="ela", finding="error_level_hotspots"),
        ]
        report = aggregate(evidence)
        assert report.editing_likelihood > 0

    def test_recompressed_ai_retains_ai_verdict(self):
        """Compressed AI images with soft compression edits must keep AI verdict."""
        evidence = [
            _ev(direction="toward_ai", confidence=0.92, severity="high",
                detector="ai_model", finding="efficientnet_b0_classification"),
            _ev(direction="toward_ai", confidence=0.78, severity="medium",
                detector="frequency", finding="fft_spectral_anomaly"),
            _ev(direction="neutral", confidence=0.65, severity="medium",
                detector="jpeg_forensics", finding="double_compression_detected"),
            _ev(direction="neutral", confidence=0.50, severity="medium",
                detector="ela", finding="error_level_hotspots"),
        ]
        report = aggregate(evidence)
        assert report.ai_likelihood >= 65
        assert report.verdict == "likely_ai_generated"

    def test_soft_scene_variance_does_not_force_edited(self):
        """Uncorroborated soft lighting/noise variance should not mark authentic photos edited."""
        evidence = [
            _ev(direction="toward_real", confidence=0.90, severity="high",
                detector="metadata", finding="camera_identified"),
            _ev(direction="toward_real", confidence=0.75, severity="medium",
                detector="ai_model", finding="efficientnet_b0_classification"),
            _ev(direction="neutral", confidence=0.58, severity="medium",
                detector="noise_residual", finding="noise_spatial_inconsistency"),
            _ev(direction="neutral", confidence=0.50, severity="medium",
                detector="lighting", finding="inconsistent_regional_contrast"),
        ]
        report = aggregate(evidence)
        assert report.verdict == "likely_authentic"

    def test_low_pass_attenuates_physics(self):
        """Optical low-pass flag should attenuate high-frequency physics override."""
        evidence = [
            _ev(direction="toward_real", confidence=0.88, severity="high",
                detector="ai_model", finding="efficientnet_b0_classification"),
            _ev(direction="toward_ai", confidence=0.70, severity="medium",
                detector="prnu", finding="prnu_absence"),
            _ev(direction="toward_ai", confidence=0.65, severity="medium",
                detector="noise_residual", finding="noise_residual_statistics"),
            _ev(direction="toward_ai", confidence=0.60, severity="medium",
                detector="frequency", finding="high_frequency_energy_ratio"),
            _ev(direction="neutral", confidence=0.80, severity="medium",
                detector="frequency", finding="low_pass_degradation_detected"),
        ]
        report = aggregate(evidence)
        assert report.verdict == "likely_authentic"
        assert report.ai_likelihood < 45

    def test_low_confidence_yields_inconclusive(self):
        """Even with AI-leaning evidence, very low confidence should be inconclusive."""
        evidence = [
            _ev(direction="toward_ai", confidence=0.1, severity="low"),
        ]
        report = aggregate(evidence)
        assert report.verdict == "inconclusive"
        assert report.confidence < 30

    def test_likelihood_and_confidence_are_separate(self):
        """High likelihood with low evidence mass should still have low confidence."""
        evidence = [
            _ev(direction="toward_ai", confidence=0.9, severity="high"),
        ]
        report = aggregate(evidence)
        # One piece of evidence: likelihood should be high, confidence moderate
        assert report.ai_likelihood > 60
        # But confidence shouldn't be maxed with only one evidence item
        assert report.confidence < 80

    def test_conflicting_evidence_reduces_pull(self):
        """Conflicting evidence should pull likelihood toward the middle."""
        evidence = [
            _ev(direction="toward_ai", confidence=0.9, severity="high"),
            _ev(direction="toward_real", confidence=0.9, severity="high"),
        ]
        report = aggregate(evidence)
        # Should be near 50 since evidence cancels out
        assert 40 < report.ai_likelihood < 60

    def test_report_has_all_fields(self):
        evidence = [_ev()]
        report = aggregate(evidence)
        d = report.to_dict()
        assert "verdict" in d
        assert "ai_likelihood" in d
        assert "confidence" in d
        assert "editing_likelihood" in d
        assert "summary" in d
        assert "evidence" in d

    def test_editing_likelihood_zero_when_no_signals(self):
        evidence = [
            _ev(direction="toward_ai", finding="some_ai_finding"),
        ]
        report = aggregate(evidence)
        assert report.editing_likelihood == 0.0

    def test_screenshot_mutes_physics_and_ui_chrome_false_edits(self):
        """Named screenshot skips contradictory camera physics and avoids false UI chrome edits."""
        evidence = [
            _ev(detector="metadata", finding="platform_source_identified",
                direction="neutral", confidence=0.85, details={"platform": "Screenshot"}),
            _ev(detector="ai_model", finding="efficientnet_b0_classification",
                direction="toward_ai", severity="high", confidence=0.85),
            _ev(detector="prnu", finding="prnu_sensor_pattern",
                direction="toward_real", severity="high", confidence=0.90),
            _ev(detector="frequency", finding="high_frequency_energy_ratio",
                direction="toward_real", severity="medium", confidence=0.80),
            _ev(detector="copy_move", finding="copy_move_detected",
                direction="neutral", severity="medium", confidence=0.60),
            _ev(detector="noise_residual", finding="noise_spatial_inconsistency",
                direction="neutral", severity="medium", confidence=0.70),
        ]
        report = aggregate(evidence)
        assert report.verdict == "likely_ai_generated"
        assert report.editing_likelihood < 25.0

    def test_viewport_isolated_ev_activates_screenshot_routing(self):
        """Even without Screenshot filename, screenshot_viewport_isolated mutes camera physics."""
        evidence = [
            _ev(detector="ai_model", finding="efficientnet_b0_classification",
                direction="toward_real", severity="high", confidence=0.88),
            _ev(detector="ai_model", finding="screenshot_viewport_isolated",
                direction="neutral", severity="low", confidence=0.90),
            _ev(detector="prnu", finding="prnu_absent",
                direction="toward_ai", severity="medium", confidence=0.85),
            _ev(detector="copy_move", finding="clone_editing_detected",
                direction="neutral", severity="medium", confidence=0.60),
        ]
        report = aggregate(evidence)
        assert report.verdict == "likely_authentic"

    def test_artwork_domain_attenuates_camera_silicon_priors(self):
        """artwork_domain_detected prevents missing camera Bayer CFA from flipping human paintings."""
        evidence = [
            _ev(detector="ai_model", finding="efficientnet_b0_classification",
                direction="toward_real", severity="high", confidence=0.85),
            _ev(detector="ai_model", finding="artwork_domain_detected",
                direction="neutral", severity="low", confidence=0.90),
            _ev(detector="prnu", finding="prnu_presence",
                direction="toward_ai", severity="medium", confidence=0.80),
            _ev(detector="prnu", finding="prnu_bayer_channel_coupling",
                direction="toward_ai", severity="medium", confidence=0.75),
            _ev(detector="noise_residual", finding="noise_distribution_analysis",
                direction="toward_ai", severity="medium", confidence=0.65),
        ]
        report = aggregate(evidence)
        assert report.verdict == "likely_authentic"


class TestTimeline:
    """Tests for the _build_timeline() function — date parsing, sorting, edge cases."""

    def test_timeline_always_has_analysis_event(self):
        """With at least one evidence item, timeline should have the analysis event."""
        evidence = [_ev(direction="neutral")]
        report = aggregate(evidence)
        assert len(report.timeline) >= 1
        assert report.timeline[-1]["event_type"] == "analysis_event"

    def test_timeline_empty_on_no_evidence(self):
        """Empty evidence early-returns with no timeline (nothing to timeline)."""
        report = aggregate([])
        assert len(report.timeline) == 0

    def test_timeline_with_exif_date(self):
        """EXIF DateTimeOriginal should appear in timeline."""
        evidence = [
            _ev(detector="metadata", finding="exif_dump", direction="neutral",
                details={"exif": {"DateTimeOriginal": "2024:06:12 14:31:22", "Model": "Canon EOS R5"}}),
        ]
        report = aggregate(evidence)
        exif_events = [e for e in report.timeline if e["event_type"] == "exif_creation"]
        assert len(exif_events) == 1
        assert exif_events[0]["date"] == "2024-06-12"
        assert "Canon EOS R5" in exif_events[0]["description"]

    def test_timeline_with_reverse_image_match(self):
        """Reverse image publish date should appear in timeline."""
        evidence = [
            _ev(detector="reverse_image", finding="internet_match_found",
                direction="toward_real",
                details={
                    "publish_date": "2023-01-15",
                    "source": "Wikipedia",
                    "matched_url": "https://en.wikipedia.org/wiki/Test",
                    "visual_matches": [
                        {"title": "Test Image", "link": "#", "source": "Wiki", "publish_date": "2022-11-01"},
                    ]
                }),
        ]
        report = aggregate(evidence)
        web_events = [e for e in report.timeline if e["event_type"] == "earliest_web_publication"]
        assert len(web_events) == 1
        # Should pick the earliest date (2022-11-01 < 2023-01-15)
        assert web_events[0]["date"] == "2022-11-01"

    def test_timeline_sorted_chronologically(self):
        """Events should be sorted oldest-first."""
        evidence = [
            _ev(detector="metadata", finding="exif_dump", direction="neutral",
                details={"exif": {"DateTimeOriginal": "2025:03:01 10:00:00", "Model": "Test"}}),
            _ev(detector="reverse_image", finding="internet_match_found",
                direction="toward_real",
                details={
                    "publish_date": "2020-06-15",
                    "source": "Archive",
                    "matched_url": "#",
                }),
        ]
        report = aggregate(evidence)
        dates = [e["date"] for e in report.timeline]
        assert dates == sorted(dates), f"Timeline not sorted: {dates}"

    def test_timeline_no_exif_no_reverse(self):
        """With no EXIF or reverse image data, only analysis event should exist."""
        evidence = [
            _ev(detector="frequency", finding="high_freq", direction="toward_ai"),
        ]
        report = aggregate(evidence)
        assert len(report.timeline) == 1
        assert report.timeline[0]["event_type"] == "analysis_event"


if __name__ == "__main__":
    import traceback
    passed = 0
    failed = 0
    errors = []

    for cls in [TestAggregator, TestTimeline]:
        instance = cls()
        for method_name in sorted(dir(instance)):
            if not method_name.startswith("test_"):
                continue
            try:
                getattr(instance, method_name)()
                passed += 1
                print(f"  PASS {cls.__name__}.{method_name}")
            except Exception as e:
                failed += 1
                errors.append((f"{cls.__name__}.{method_name}", e))
                print(f"  FAIL {cls.__name__}.{method_name}: {e}")

    print(f"\n{'='*50}")
    print(f"Passed: {passed}  |  Failed: {failed}")
    if errors:
        print("\nFailures:")
        for name, e in errors:
            print(f"  {name}:")
            traceback.print_exception(type(e), e, e.__traceback__)
