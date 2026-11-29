from pydantic import BaseModel
from typing import Any, Literal, Optional


class EvidenceOut(BaseModel):
    detector: str
    finding: str
    description: str
    severity: Literal["low", "medium", "high"]
    confidence: float
    direction: Literal["toward_ai", "toward_real", "neutral"]
    details: dict[str, Any] = {}


class TimelineEvent(BaseModel):
    date: str
    event_type: str        # "earliest_web_publication" | "exif_creation" | "analysis_event"
    description: str
    source: str
    link: str = "#"


class AnalyzeResponse(BaseModel):
    case_id: Optional[str] = None
    verdict: str
    ai_likelihood: float
    confidence: float
    editing_likelihood: float = 0.0
    summary: str
    evidence: list[EvidenceOut]
    processing_time: float
    timeline: list[TimelineEvent] = []

