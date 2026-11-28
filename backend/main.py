from __future__ import annotations

import os
import re
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from backend.correlator import SOURCE_FILES, CaseTimeline, load_case


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CASE_ID_PATTERN = re.compile(r"^case_[a-zA-Z0-9_-]+$")

# Cases uploaded through ``POST /cases`` live in the OS temp directory, so a
# judge cannot write into the repository or overwrite a curated case.
MAX_UPLOAD_BYTES = 5 * 1024 * 1024

# ``backend/reasoning.py`` belongs to the AI module (Participant 3) and is the
# real pipeline: an LLM when a provider is configured, otherwise its own offline
# engine. ``backend/reasoning_deterministic.py`` is a small symbolic stand-in
# kept for comparison and for environments where the LLM extras are unavailable.
REASONER_ENV_VAR = "DR_HOUSE_REASONER"
DEFAULT_REASONER = "team"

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
    reference_range: dict[str, float | None]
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


@contextmanager
def _uploaded_case(case_id: str, files: list[UploadFile]) -> Iterator[CaseTimeline]:
    """Materialise uploaded files in a throwaway directory and correlate them.

    Only the four known source file names are accepted, so an upload cannot drop
    an arbitrary path onto disk, and the directory is removed afterwards.
    """
    if not CASE_ID_PATTERN.fullmatch(case_id):
        raise HTTPException(status_code=400, detail="Invalid case id.")

    wanted = set(SOURCE_FILES)
    with tempfile.TemporaryDirectory(prefix="dr_house_upload_") as workspace:
        case_dir = Path(workspace) / case_id
        case_dir.mkdir()

        written: set[str] = set()
        for upload in files:
            name = Path(upload.filename or "").name
            if name not in wanted:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Unsupported file {name!r}. Expected one of: "
                        f"{', '.join(SOURCE_FILES)}."
                    ),
                )
            if name in written:
                raise HTTPException(
                    status_code=400, detail=f"Duplicate upload for {name!r}."
                )
            payload = upload.file.read(MAX_UPLOAD_BYTES + 1)
            if len(payload) > MAX_UPLOAD_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"{name!r} exceeds the {MAX_UPLOAD_BYTES} byte limit.",
                )
            (case_dir / name).write_bytes(payload)
            written.add(name)

        if not written:
            raise HTTPException(status_code=400, detail="No files were uploaded.")

        yield load_case(case_dir, case_id)


def _load(case_id: str) -> CaseTimeline:
    return load_case(_case_path(case_id), case_id)


def _diagnose(timeline: CaseTimeline) -> dict[str, Any]:
    """Hand a correlated case to whichever reasoning layer is configured.

    ``DR_HOUSE_REASONER=deterministic`` selects the symbolic stand-in kept in
    ``backend/reasoning_deterministic.py``; anything else (the default) uses the
    team pipeline in ``backend/reasoning.py``.
    """
    if os.environ.get(REASONER_ENV_VAR, DEFAULT_REASONER) == "deterministic":
        from backend.reasoning_deterministic import run_reasoning

        return run_reasoning(timeline)

    # ``backend.reasoning`` regenerates the per-file lists from the flattened
    # timeline and runs the three-agent pipeline over them.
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


@app.post("/cases", response_model=DiagnosisResponse)
def diagnose_uploaded_case(
    files: list[UploadFile] = File(..., description="vitals.csv, lab_results.json, …"),
    case_id: str = "case_uploaded",
) -> dict[str, Any]:
    """Correlate and diagnose a case supplied at request time.

    Lets a judge drop in their own four source files without restarting the
    server or writing into the repository.
    """
    with _uploaded_case(case_id, files) as timeline:
        return _diagnose(timeline)


@app.post("/cases/timeline", response_model=TimelineResponse)
def timeline_uploaded_case(
    files: list[UploadFile] = File(..., description="vitals.csv, lab_results.json, …"),
    case_id: str = "case_uploaded",
) -> dict[str, Any]:
    """Same correlation as ``GET /cases/{case_id}/timeline`` but for an upload."""
    with _uploaded_case(case_id, files) as timeline:
        return timeline.as_dict()
