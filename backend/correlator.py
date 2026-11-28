"""
correlator.py
----------------
Utility module that parses a patient case directory and produces a unified data structure
used by the reasoning layer.

The real implementation would:
* Load vitals CSV into a pandas DataFrame, handling missing values.
* Load lab_results.json, pharmacy_prescriptions.csv and doctor_notes.txt.
* Detect anomalous vitals, align timestamps, and filter noisy entries.

For the hackathon prototype we provide a minimal, deterministic implementation that
simply reads each file and returns their raw contents. This is sufficient for the FastAPI
end‑point and can be extended later.
"""
import json
from pathlib import Path
import csv
from typing import Dict, Any, List

def _read_csv(path: Path) -> List[Dict[str, str]]:
    """Read a CSV file and return a list of rows as dictionaries."""
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return [row for row in reader]

def _read_text(path: Path) -> str:
    """Read a plain‑text file."""
    return path.read_text(encoding="utf-8")

def parse_case(case_dir: Path) -> Dict[str, Any]:
    """Parse all files of a case directory.

    Parameters
    ----------
    case_dir: Path
        Directory like ``data/case_1``.

    Returns
    -------
    dict
        Mapping with keys ``vitals``, ``lab_results``, ``pharmacy``, ``doctor_notes``.
    """
    vitals_path = case_dir / "vitals.csv"
    lab_path = case_dir / "lab_results.json"
    pharm_path = case_dir / "pharmacy_prescriptions.csv"
    notes_path = case_dir / "doctor_notes.txt"

    data: Dict[str, Any] = {}
    if vitals_path.is_file():
        data["vitals"] = _read_csv(vitals_path)
    if lab_path.is_file():
        data["lab_results"] = json.loads(lab_path.read_text(encoding="utf-8"))
    if pharm_path.is_file():
        data["pharmacy"] = _read_csv(pharm_path)
    if notes_path.is_file():
        data["doctor_notes"] = _read_text(notes_path)
    return data