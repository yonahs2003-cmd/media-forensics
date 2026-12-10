"""
Evidence Fusion (project notes section 6, 19, 32).

Key design rules this file enforces:
  1. Detectors never emit verdicts, only Evidence. This module is the
     ONLY place a verdict gets computed.
  2. "AI likelihood" (probability) and "confidence" (how much/how
     reliable the evidence is) are tracked SEPARATELY. High likelihood
     with low confidence is a real, meaningful, and common outcome.
  3. The system can and should say INCONCLUSIVE when evidence is thin
     or conflicting, rather than forcing a binary answer.
  4. Editing likelihood is tracked as a SEPARATE axis from AI likelihood.
     The three-way question is: AI-generated / Edited real photo / Authentic.
"""

from __future__ import annotations
import datetime
from dataclasses import dataclass, field
from typing import Literal

from detectors.base import Evidence

Verdict = Literal[
    "likely_ai_generated",
    "likely_authentic",
    "likely_edited",
    "inconclusive",
]

# Reliability weight per detector. This is a starting point — in a real
# system these should be learned/calibrated from a labeled evaluation
# set (project notes section 23), not hand-picked.
DETECTOR_RELIABILITY = {
    "metadata": 0.65,
    "ai_model": 1.5,       # Primary signal — boosted with TTA for dominant influence
    "frequency": 0.55,
    "ela": 0.45,
    "reverse_image": 0.95,
    "noise_residual": 0.50,
    "jpeg_forensics": 0.50,
    "copy_move": 0.65,
    "prnu": 0.55,       # PRNU signal heuristics (matched camera fingerprint gets boosted via confidence)
    "lighting": 0.40,
    "face": 0.55,
}

_SEVERITY_WEIGHT = {"low": 0.3, "medium": 0.6, "high": 1.0}

# Structural/metadata findings strongly indicative of intentional manipulation
_HARD_TAMPER_FINDINGS = {
    "editing_software",
    "copy_move_detected",
    "clone_editing_detected",
    "face_boundary_discontinuity",
    "splicing_detected",
}

# Compression-history findings reliably tied to re-encoding in an editor
_STRONG_EDIT_FINDINGS = {
    "double_compression_detected",
    "resaved_with_different_quality",
}

# Soft regional variance cues that can occur naturally under complex scene lighting/bokeh
_SOFT_EDITING_FINDINGS = {
    "error_level_hotspots",
    "inconsistent_regional_contrast",
    "noise_spatial_inconsistency",
}

# Findings that specifically indicate editing (as opposed to AI generation)
_EDITING_FINDINGS = _HARD_TAMPER_FINDINGS | _STRONG_EDIT_FINDINGS | _SOFT_EDITING_FINDINGS


@dataclass
class ForensicReport:
    verdict: Verdict
    ai_likelihood: float          # 0-100, probabilistic lean toward AI
    confidence: float             # 0-100, how much/reliable is the evidence
    editing_likelihood: float     # 0-100, probabilistic lean toward editing
    evidence: list[Evidence] = field(default_factory=list)
    summary: str = ""
    timeline: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "verdict": self.verdict,
            "ai_likelihood": round(self.ai_likelihood, 1),
            "confidence": round(self.confidence, 1),
            "editing_likelihood": round(self.editing_likelihood, 1),
            "summary": self.summary,
            "evidence": [e.to_dict() for e in self.evidence],
            "timeline": self.timeline,
        }


def aggregate(all_evidence: list[Evidence]) -> ForensicReport:
    if not all_evidence:
        return ForensicReport(
            verdict="inconclusive",
            ai_likelihood=50.0,
            confidence=0.0,
            editing_likelihood=0.0,
            evidence=[],
            summary="No evidence was produced by any detector.",
        )

    # --- AI likelihood axis ---
    ai_weighted_score = 0.0   # sums toward +1 (AI) / -1 (real)
    ai_weight_total = 0.0
    reliability_seen = []

    # --- Editing likelihood axis ---
    editing_score = 0.0
    editing_weight_total = 0.0

    # Check for detected media profiles
    is_screenshot = any(
        ev.finding == "platform_source_identified" and ev.details.get("platform") == "Screenshot"
        for ev in all_evidence
    ) or any(
        ev.finding == "screenshot_viewport_isolated"
        for ev in all_evidence
    )
    is_platform_compressed = any(
        ev.finding == "platform_source_identified" and ev.details.get("platform") in ["WhatsApp", "Telegram", "Signal", "Facebook/Messenger"]
        for ev in all_evidence
    )
    is_low_pass = any(
        ev.finding == "low_pass_degradation_detected"
        for ev in all_evidence
    )
    is_artwork = any(
        ev.finding == "artwork_domain_detected"
        for ev in all_evidence
    )

    for ev in all_evidence:
        reliability = DETECTOR_RELIABILITY.get(ev.detector, 0.5)

        # Context-aware adjustments for non-camera digital media (Screenshots)
        if is_screenshot and ev.detector in ["frequency", "noise_residual", "prnu"]:
            # Camera physics tests are non-diagnostic on OS framebuffer screenshots
            continue

        if is_screenshot and ev.detector in ["copy_move", "lighting", "ela"]:
            # Repeated UI chrome, sharp headers, and frame margins trigger false editing flags
            reliability *= 0.15

        # Context-aware adjustments for messaging app compressed photos
        if is_platform_compressed and ev.detector in ["prnu", "noise_residual"]:
            # Lossy quantization degrades physical sensor noise
            reliability *= 0.60

        # Context-aware adjustment for blind optical blur / downscale resampling
        if is_low_pass and ev.detector in ["frequency", "noise_residual", "prnu"]:
            # Low-pass cutoff erases camera high-frequency and sensor noise traces
            reliability *= 0.25

        # Context-aware adjustment for non-photographic artwork / paintings
        if is_artwork and ev.detector in ["frequency", "noise_residual", "prnu"]:
            # Brushwork & digital illustrations lack raw silicon Bayer CFA & sensor grain
            reliability *= 0.20

        severity_w = _SEVERITY_WEIGHT.get(ev.severity, 0.5)
        # Defensive clamp: confidence must be in [0, 1]
        ev_conf = max(0.0, min(1.0, ev.confidence))
        w = reliability * severity_w * ev_conf

        # Track editing signals on a separate axis
        if ev.finding in _EDITING_FINDINGS:
            editing_score += w
            editing_weight_total += w

        if ev.direction == "neutral":
            continue  # doesn't move the AI needle, but still shown to the user

        sign = 1.0 if ev.direction == "toward_ai" else -1.0
        ai_weighted_score += sign * w
        ai_weight_total += w
        reliability_seen.append(reliability)

    if ai_weight_total == 0:
        ai_likelihood = 50.0
    else:
        # normalize to [-1, 1], then map to [0, 100]
        normalized = ai_weighted_score / ai_weight_total
        # weighted_score/weight_total on its own only tells us direction
        # strength (-1..1) relative to weight put on each side; scale by
        # how much total weighted evidence we actually have, capped.
        pull = max(-1.0, min(1.0, normalized))
        ai_likelihood = 50.0 + pull * 45.0  # keep away from hard 0/100

    # Editing likelihood: 0-100 based on editing signal mass
    editing_likelihood = min(100.0, (editing_score / 1.2) * 100.0) if editing_weight_total > 0 else 0.0

    # Confidence = function of (a) how much total weighted evidence we
    # gathered and (b) how much the individual pieces agree with each other.
    total_weight = ai_weight_total + editing_weight_total * 0.5
    evidence_mass = min(1.0, total_weight / 2.2)  # saturates once we have "enough"
    if reliability_seen:
        avg_reliability = sum(reliability_seen) / len(reliability_seen)
    else:
        avg_reliability = 0.0

    confidence = 100.0 * evidence_mass * (0.5 + 0.5 * avg_reliability)
    confidence = max(0.0, min(100.0, confidence))

    has_hard_tamper = any(
        e.finding in _HARD_TAMPER_FINDINGS and e.confidence >= 0.45
        for e in all_evidence
    )
    has_strong_compression_edit = any(
        e.finding in _STRONG_EDIT_FINDINGS and e.confidence >= 0.45
        for e in all_evidence
    )
    has_high_ela = any(
        e.finding == "error_level_hotspots"
        and (e.severity == "high" or e.confidence >= 0.70)
        for e in all_evidence
    )

    significant_editing = editing_likelihood >= 25 and (
        has_hard_tamper
        or has_strong_compression_edit
        or has_high_ela
        or editing_likelihood >= 45
    )

    # --- Confidence-gated hierarchical verdict arbitration ---
    if confidence < 22:
        verdict: Verdict = "inconclusive"
    elif ai_likelihood >= 65 and not has_hard_tamper:
        # Dominant synthetic generation cues take precedence over channel/re-encoding noise
        verdict = "likely_ai_generated"
    elif ai_likelihood >= 55 and not significant_editing:
        # Strong AI signal with no significant editing → AI generated
        verdict = "likely_ai_generated"
    elif ai_likelihood <= 45 and not significant_editing:
        # Low AI signal with no significant editing → authentic camera photo
        verdict = "likely_authentic"
    elif significant_editing:
        # Verified editing signals with non-dominant synthetic score → edited
        verdict = "likely_edited"
    elif ai_likelihood > 50:
        # Mild AI lean (50-55) without editing → lean AI
        verdict = "likely_ai_generated"
    else:
        # Mild real lean (45-50) without editing → lean authentic
        verdict = "likely_authentic"

    summary = _build_summary(verdict, ai_likelihood, confidence, editing_likelihood)
    timeline_events = _build_timeline(all_evidence)

    return ForensicReport(
        verdict=verdict,
        ai_likelihood=ai_likelihood,
        confidence=confidence,
        editing_likelihood=editing_likelihood,
        evidence=all_evidence,
        summary=summary,
        timeline=timeline_events,
    )


def _build_summary(verdict: Verdict, ai_likelihood: float, confidence: float,
                    editing_likelihood: float) -> str:
    if verdict == "inconclusive":
        return (
            "The available evidence is too limited or too conflicting to "
            "reach a reliable conclusion. This is a genuine outcome, not a "
            "system failure — treat this image as unverified rather than "
            "assuming either origin."
        )
    if verdict == "likely_ai_generated":
        return (
            f"The available evidence leans toward synthetic/AI-generated origin "
            f"(likelihood {ai_likelihood:.0f}%), with confidence {confidence:.0f}% "
            "based on the evidence gathered. This conclusion is probabilistic, "
            "not a proof."
        )
    if verdict == "likely_edited":
        return (
            "The available evidence is more consistent with a real photograph "
            f"that has undergone editing (editing likelihood {editing_likelihood:.0f}%) "
            "than with either an untouched camera photo or a purely synthetic image."
        )
    return (
        f"The available evidence is more consistent with an untouched camera "
        f"photograph (AI likelihood {ai_likelihood:.0f}%), with confidence "
        f"{confidence:.0f}%."
    )


def _build_timeline(all_evidence: list[Evidence]) -> list[dict]:
    events = []
    
    # 1. Analysis Event (Always Present: Today)
    now_str = datetime.date.today().isoformat()
    events.append({
        "date": now_str,
        "event_type": "analysis_event",
        "description": "Image submitted for digital forensic investigation.",
        "source": "Forensics Engine",
        "link": "#"
    })
    
    # 2. Check for EXIF original capture time
    exif_ev = next((e for e in all_evidence if e.finding == "exif_dump"), None)
    if exif_ev and exif_ev.details and "exif" in exif_ev.details:
        exif_data = exif_ev.details["exif"]
        capture_time = exif_data.get("DateTimeOriginal") or exif_data.get("DateTime")
        if capture_time:
            # Format: '2026:06:12 14:31:22' -> '2026-06-12'
            date_part = capture_time.split()[0].replace(":", "-")
            events.append({
                "date": date_part,
                "event_type": "exif_creation",
                "description": f"Original capture metadata recorded by camera ({exif_data.get('Model', 'Unknown Camera')}).",
                "source": "EXIF Metadata",
                "link": "#"
            })
            
    # 3. Check for earliest visual matches on the web
    rev_ev = next((e for e in all_evidence if e.detector == "reverse_image"), None)
    if rev_ev and rev_ev.details:
        visual_matches = rev_ev.details.get("visual_matches", [])
        earliest_match = None
        earliest_date = None
        
        # Also check direct publisher date if it exists
        pub_date = rev_ev.details.get("publish_date")
        if pub_date:
            earliest_date = pub_date
            earliest_match = {
                "title": rev_ev.details.get("source", "Web publication"),
                "link": rev_ev.details.get("matched_url", "#"),
                "source": rev_ev.details.get("source", "Visual search")
            }
            
        for m in visual_matches:
            m_date = m.get("publish_date")
            if m_date:
                # Compare YYYY-MM-DD strings directly
                if earliest_date is None or m_date < earliest_date:
                    earliest_date = m_date
                    earliest_match = m
                    
        if earliest_date:
            events.append({
                "date": earliest_date,
                "event_type": "earliest_web_publication",
                "description": f"Earliest known visual match discovered on index: '{earliest_match.get('title', 'Web Match')}'",
                "source": earliest_match.get("source", "Google Lens Search"),
                "link": earliest_match.get("link", "#")
            })

    # Sort events chronologically (earliest date first)
    events.sort(key=lambda x: x["date"])
    return events

