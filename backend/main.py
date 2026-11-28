from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from backend.correlator import SOURCE_FILES, CaseTimeline, load_case


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CASE_ID_PATTERN = re.compile(r"^case_[a-zA-Z0-9_-]+$")

# ``backend/reasoning.py`` belongs to the AI module (Participant 3). This module
# only knows its entry point, so the symbolic reference implementation in
# ``backend/reasoning_deterministic.py`` can stand in until the LLM pipeline is
# connected. Select it with ``DR_HOUSE_REASONER=deterministic``.
REASONER_ENV_VAR = "DR_HOUSE_REASONER"
DEFAULT_REASONER = "deterministic"

app = FastAPI(
    title="Dr. House Clinical Diagnostics",
    description=(
        "Synthetic-data hackathon prototype. Correlates patient records, flags "
        "measurements outside clinical reference ranges and returns the final "
        "diagnosis JSON. Not a medical device or clinical decision-support system."
    ),
    version="0.2.0",
)


class CaseSummary(BaseModel):
    case_id: str
    available_sources: list[str]
    missing_sources: list[str]


class TimelineEventResponse(BaseModel):
    occurred_at: str | None
    source_file: str
    event_type: str
    summary: str
    details: dict[str, Any]
    noise_reason: str | None = None


class MeasurementResponse(BaseModel):
    metric: str
    label: str
    value: float
    unit: str
    status: str
    deviation: float
    relative_deviation: float
    severity: str
    reference_range: dict[str, float]
    source_file: str
    occurred_at: str | None
    is_abnormal: bool
    summary: str


class NoiseResponse(BaseModel):
    source_file: str
    occurred_at: str | None
    summary: str
    reason: str


class TimelineResponse(BaseModel):
    case_id: str
    events: list[TimelineEventResponse]
    measurements: list[MeasurementResponse]
    anomalies: list[MeasurementResponse]
    filtered_noise: list[NoiseResponse]
    available_sources: list[str]
    missing_sources: list[str]
    warnings: list[str]


class FalseLead(BaseModel):
    hypothesis: str
    initial_confidence: str
    refutation_reason: str


class RootCause(BaseModel):
    diagnosis: str
    confidence: str
    hidden_trigger: str


class DiagnosisResponse(BaseModel):
    patient_id: str
    patient_summary: str
    false_leads: list[FalseLead]
    root_cause: RootCause | None
    evidence_chain: list[str]


def _case_path(case_id: str) -> Path:
    if not CASE_ID_PATTERN.fullmatch(case_id):
        raise HTTPException(status_code=404, detail="Case not found.")

    data_root = DATA_DIR.resolve()
    case_dir = (data_root / case_id).resolve()
    if case_dir.parent != data_root or not case_dir.is_dir():
        raise HTTPException(status_code=404, detail="Case not found.")
    return case_dir


def _load(case_id: str) -> CaseTimeline:
    return load_case(_case_path(case_id), case_id)


def _diagnose(timeline: CaseTimeline) -> dict[str, Any]:
    """Hand a correlated case to whichever reasoning layer is configured."""
    if os.environ.get(REASONER_ENV_VAR, DEFAULT_REASONER) == "deterministic":
        from backend.reasoning_deterministic import run_reasoning

        return run_reasoning(timeline)

    # ``backend.reasoning`` expects the correlated payload plus the case id, as
    # documented in its ``run_reasoning`` docstring.
    from backend.reasoning import run_reasoning

    return run_reasoning({**timeline.as_dict(), "_case_id": timeline.case_id})


@app.get("/cases", response_model=list[CaseSummary])
def list_cases() -> list[CaseSummary]:
    if not DATA_DIR.is_dir():
        return []

    cases = []
    for path in sorted(DATA_DIR.iterdir()):
        if path.is_dir() and CASE_ID_PATTERN.fullmatch(path.name):
            present = [name for name in SOURCE_FILES if (path / name).is_file()]
            cases.append(
                CaseSummary(
                    case_id=path.name,
                    available_sources=present,
                    missing_sources=[name for name in SOURCE_FILES if name not in present],
                )
            )
    return cases


@app.get("/cases/{case_id}/timeline", response_model=TimelineResponse)
def get_timeline(case_id: str) -> dict[str, Any]:
    return _load(case_id).as_dict()


@app.post("/diagnose/{case_id}", response_model=DiagnosisResponse)
def diagnose_case(case_id: str) -> dict[str, Any]:
    return _diagnose(_load(case_id))
