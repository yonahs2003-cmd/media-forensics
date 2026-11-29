"""
Base interface every detector must implement.

Design principle (see project notes, section 6 & 21):
  - Detectors NEVER output a verdict (e.g. "AI=TRUE").
  - Detectors ONLY output Evidence objects.
  - A separate Evidence Aggregator turns evidence into a verdict.

This keeps the system extensible: adding a new detector (PRNU, lighting,
face forensics, video, audio...) never requires touching the fusion logic.
"""

from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Any, Literal
from abc import ABC, abstractmethod

Severity = Literal["low", "medium", "high"]


@dataclass
class Evidence:
    """A single, atomic piece of evidence produced by one detector."""

    detector: str            # e.g. "metadata", "frequency", "ela"
    finding: str              # short machine-readable key, e.g. "editing_software"
    description: str          # human-readable explanation
    severity: Severity        # low / medium / high
    confidence: float         # 0.0 - 1.0, how sure the detector is about THIS finding
    direction: Literal["toward_ai", "toward_real", "neutral"] = "neutral"
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class Detector(ABC):
    """Every detector (metadata, frequency, ela, prnu, lighting, face, ...)
    implements this. analyze() must never raise on "normal" bad input —
    it should return an Evidence with low confidence / a note instead,
    so one failing detector doesn't take down the whole report.
    """

    name: str = "base"

    @abstractmethod
    def analyze(self, image_path: str, original_filename: str | None = None) -> list[Evidence]:
        ...
