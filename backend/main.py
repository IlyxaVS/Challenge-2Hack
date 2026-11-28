"""
main.py
-------
FastAPI entry point exposing the two endpoints required by the hackathon:
* GET  /cases – list available case IDs (sub‑folders in ``data/``).
* POST /diagnose/{case_id} – run the correlator + reasoning pipeline and
  return the final JSON response.
"""
from fastapi import FastAPI, HTTPException
from pathlib import Path
from typing import List

from .correlator import parse_case
from .reasoning import run_reasoning

app = FastAPI(title="Dr. House Clinical Diagnostics")

# Root directory of the repository (one level up from this file)
PROJECT_ROOT = Path(__file__).parents[1]
DATA_ROOT = PROJECT_ROOT / "data"

@app.get("/cases", response_model=List[str])
def list_cases() -> List[str]:
    """Return a list of available case identifiers (folder names)."""
    if not DATA_ROOT.is_dir():
        raise HTTPException(status_code=500, detail="Data directory missing.")
    return [p.name for p in DATA_ROOT.iterdir() if p.is_dir()]

@app.post("/diagnose/{case_id}")
def diagnose(case_id: str):
    """Parse the case files, run the reasoning pipeline, and return the result.

    The ``case_id`` corresponds to a folder name under ``data/`` (e.g. ``case_1``).
    """
    case_path = DATA_ROOT / case_id
    if not case_path.is_dir():
        raise HTTPException(status_code=404, detail=f"Case '{case_id}' not found.")

    # 1️⃣ Correlate raw files.
    case_data = parse_case(case_path)
    # Inject the identifier so the placeholder reasoning can produce deterministic output.
    case_data["_case_id"] = case_id

    # 2️⃣ Run the (placeholder) reasoning logic.
    result = run_reasoning(case_data)
    return result
