"""
app.py − Dr. House Diagnostics (Frontend & Explainability)
================================================================
A compact Streamlit UI built for **Participant 5** of the Hackathon.

It runs against the bundled ``data/`` folders and ``mock_response.json`` out of
the box, and can call the FastAPI backend instead by ticking **Live API** in the
sidebar (or setting ``DR_HOUSE_USE_API``).

Key features
------------
* **Case selector** − every case folder under ``data/``.
* **Vitals chart** − heart rate, systolic/diastolic BP, temperature and SpO2,
  for whichever of those a case actually records.
* **Raw source files** − view the original ``doctor_notes.txt``, ``lab_results.json``,
  ``pharmacy_prescriptions.csv`` and ``vitals.csv``.
* **Diagnosis result** − compact JSON view + expandable pretty-printed version.
"""
import json
import os
import pathlib
import sys

import streamlit as st

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from vitals import load_vitals, vitals_chart  # noqa: E402

try:
    import requests
except ImportError:  # pragma: no cover - only needed for live API mode
    requests = None

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
API_URL = os.environ.get("DR_HOUSE_API_URL", "http://127.0.0.1:8000")

PROJECT_ROOT = pathlib.Path(__file__).parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
MOCK_RESPONSE = json.loads((PROJECT_ROOT / "mock_response.json").read_text(encoding="utf-8"))

SOURCE_FILES = (
    "doctor_notes.txt",
    "lab_results.json",
    "pharmacy_prescriptions.csv",
    "vitals.csv",
)

st.set_page_config(page_title="Dr. House Diagnostics", layout="centered")
st.title("🩺 Dr. House − Frontend & Explainability")


def _api_json(method: str, path: str) -> tuple[object | None, str | None]:
    if requests is None:
        return None, "The `requests` package is missing; run `pip install -r requirements.txt`."
    try:
        response = requests.request(method, f"{API_URL}{path}", timeout=10)
        response.raise_for_status()
        return response.json(), None
    except Exception as exc:  # noqa: BLE001 - surfaced to the user in the UI
        return None, f"{method} {path} failed: {exc}"


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
if not DATA_ROOT.is_dir():
    st.error("Data directory not found. Make sure the repository is in the correct location.")
    st.stop()

use_api = st.sidebar.checkbox(
    "Live API",
    value=bool(os.environ.get("DR_HOUSE_USE_API")),
    help=f"Backend expected at {API_URL}",
)

cases = sorted(p.name for p in DATA_ROOT.iterdir() if p.is_dir())
if not cases:
    st.error("No case folders found under data/.")
    st.stop()

selected = st.selectbox("Select patient case", options=cases)
case_path = DATA_ROOT / selected

st.subheader("Vitals timeline")
try:
    vitals_frame = load_vitals(case_path)
    chart = vitals_chart(vitals_frame)
    if chart is None:
        st.info("This case records no chartable vitals.")
    else:
        st.altair_chart(chart, width="stretch")
    with st.expander("Vitals table"):
        st.dataframe(vitals_frame, width="stretch")
except Exception as exc:  # noqa: BLE001 - a broken fixture must not kill the page
    st.warning(f"Could not render the vitals chart: {exc}")

st.subheader("Raw source files")
for col, filename in zip(st.columns(len(SOURCE_FILES)), SOURCE_FILES):
    with col:
        if st.button(f"View {filename}"):
            source = case_path / filename
            if source.is_file():
                st.code(
                    source.read_text(encoding="utf-8"),
                    language="json" if filename.endswith(".json") else "text",
                )
            else:
                st.warning(f"{filename} is missing from {selected}.")

st.subheader("Diagnosis result")
if use_api:
    available, error = _api_json("GET", "/cases")
    if error:
        st.error(error)
        st.stop()
    if selected not in {entry.get("case_id") for entry in available or []}:
        st.error(f"The API does not know the case {selected!r}.")
        st.stop()
    result, error = _api_json("POST", f"/diagnose/{selected}")
    if error:
        st.error(error)
        st.stop()
else:
    result = dict(MOCK_RESPONSE, patient_id=selected.upper())
    st.caption(
        "Showing `mock_response.json`. Tick **Live API** in the sidebar for a real diagnosis."
    )

st.json(result)

if st.checkbox("Показать отформатированный JSON", value=False):
    st.code(json.dumps(result, ensure_ascii=False, indent=2), language="json")

st.caption("*Frontend scaffold prepared for Participant 5.*")
