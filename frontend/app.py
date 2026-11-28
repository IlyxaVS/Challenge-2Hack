"""
app.py – Dr. House Diagnostics (Frontend & Explainability)
================================================================
A compact Streamlit UI built for **Participant 5** of the Hackathon.
It works **without** a running FastAPI backend (uses ``mock_response.json``),
but can be switched to live API calls by setting ``USE_API = True``.

Key features
------------
* **Case selector** – choose one of the three patient folders.
* **Vitals chart** – heart‑rate, systolic/diastolic BP and temperature over time.
* **Raw source files** – view the original ``doctor_notes.txt``, ``lab_results.json``,
  ``pharmacy_prescriptions.csv`` and ``vitals.csv``.
* **Diagnosis result** – compact JSON view + expandable pretty‑printed version.
"""
import json
import pathlib
import pandas as pd
import altair as alt
import streamlit as st

# Optional import for API calls – only needed when USE_API=True
try:
    import requests
except ImportError:  # pragma: no cover
    requests = None

# ---------------------------------------------------------------------------
# Configuration – set to ``True`` to call the FastAPI server instead of local files.
# ---------------------------------------------------------------------------
USE_API = False
API_URL = "http://127.0.0.1:8000"

PROJECT_ROOT = pathlib.Path(__file__).parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
MOCK_RESPONSE = json.loads((PROJECT_ROOT / "mock_response.json").read_text(encoding="utf-8"))

st.set_page_config(page_title="Dr. House Diagnostics", layout="centered")
st.title("🩺 Dr. House – Frontend & Explainability ")

# ---------------------------------------------------------------------------
# Helper to load a CSV as a DataFrame and create a simple Altair chart.
# ---------------------------------------------------------------------------
def load_vitals(case_path: pathlib.Path) -> pd.DataFrame:
    csv_path = case_path / "vitals.csv"
    df = pd.read_csv(csv_path, parse_dates=["timestamp"])
    return df

def vitals_chart(df: pd.DataFrame) -> alt.Chart:
    base = alt.Chart(df).encode(x=alt.X("timestamp:T", title="Time"))
    heart = base.mark_line(color="firebrick").encode(y=alt.Y("heart_rate:Q", title="Heart Rate"))
    sys = base.mark_line(color="steelblue").encode(y=alt.Y("bp_systolic:Q", title="Systolic BP"))
    dia = base.mark_line(color="darkorange").encode(y=alt.Y("bp_diastolic:Q", title="Diastolic BP"))
    temp = base.mark_line(color="green").encode(y=alt.Y("temperature:Q", title="Temp (°C)"))
    return (heart + sys + dia + temp).interactive()

# ---------------------------------------------------------------------------
# UI – case selection
# ---------------------------------------------------------------------------
if not DATA_ROOT.is_dir():
    st.error("Data directory not found. Make sure the repository is in the correct location.")
    st.stop()

cases = [p.name for p in DATA_ROOT.iterdir() if p.is_dir()]
selected = st.selectbox("Select patient case", options=cases)
case_path = DATA_ROOT / selected

# ---------------------------------------------------------------------------
# Show vitals chart
# ---------------------------------------------------------------------------
st.subheader("Vitals timeline")
try:
    vitals_df = load_vitals(case_path)
    st.altair_chart(vitals_chart(vitals_df), use_container_width=True)
except Exception as exc:
    st.warning(f"Could not render vitals chart: {exc}")

# ---------------------------------------------------------------------------
# Raw files access
# ---------------------------------------------------------------------------
st.subheader("Raw source files")
cols = st.columns(4)
for idx, filename in enumerate(["doctor_notes.txt", "lab_results.json", "pharmacy_prescriptions.csv", "vitals.csv"]):
    with cols[idx]:
        if st.button(f"View {filename}"):
            content = (case_path / filename).read_text(encoding="utf-8")
            st.code(content, language="json" if filename.endswith('.json') else "text")

# ---------------------------------------------------------------------------
# Diagnosis result – either from local mock JSON or via API
# ---------------------------------------------------------------------------
st.subheader("Diagnosis result")
if USE_API:
    # Call the real backend (requires it to be running)
    try:
        resp = requests.get(f"{API_URL}/cases")
        resp.raise_for_status()
        if selected not in resp.json():
            st.error("Selected case not recognized by the API.")
            st.stop()
        r = requests.post(f"{API_URL}/diagnose/{selected}")
        r.raise_for_status()
        result = r.json()
    except Exception as e:
        st.error(f"API call failed: {e}")
        st.stop()
else:
    # Use the static mock response – replace patient_id for clarity
    result = MOCK_RESPONSE.copy()
    result["patient_id"] = selected.upper()

st.json(result)

# ---------------------------------------------------------------------------
# Человекочитаемый вывод JSON
# ---------------------------------------------------------------------------
if st.checkbox("Показать отформатированный JSON", value=False):
    import json as _json
    formatted = _json.dumps(result, ensure_ascii=False, indent=2)
    st.code(formatted, language="json")

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.caption("*Frontend scaffold prepared for Participant 5.\nSwitch `USE_API` to `True` to integrate with the FastAPI backend once it is ready.*")
