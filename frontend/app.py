"""
app.py – Dr. House Diagnostics (Frontend & Explainability)
==========================================================
Streamlit dashboard for the hackathon demo.

Data sources
------------
* **Live API** (default) – calls the FastAPI backend (``/cases`` and
  ``/diagnose/{case_id}``). Falls back to the built-in mock response when the
  backend is not running.
* **Own files** – upload the four case files and run the reasoning engine
  in-process (deterministic offline engine when no LLM key is configured).

UI blocks (hackathon checklist)
-------------------------------
1. Patient case selection + raw source file viewer.
2. Vitals chart with medication events marked on the timeline.
3. Red block: rejected "obvious" hypotheses with the refutation reason.
4. Green block: final root-cause diagnosis with the cited evidence chain.
"""
import json
import os
import pathlib
import re
import sys

import altair as alt
import pandas as pd
import requests
import streamlit as st

PROJECT_ROOT = pathlib.Path(__file__).parents[1]
sys.path.insert(0, str(PROJECT_ROOT))  # enables in-process engine calls for uploaded cases

# Backend URL: override with the DRHOUSE_API_URL env var when the dashboard is
# deployed separately (Streamlit Cloud, LAN, tunnel) or enter it in the sidebar.
API_URL = os.environ.get("DRHOUSE_API_URL", "http://127.0.0.1:8000").rstrip("/")
DATA_ROOT = PROJECT_ROOT / "data"
MOCK_RESPONSE = json.loads((PROJECT_ROOT / "mock_response.json").read_text(encoding="utf-8"))
CASE_FILES = ["doctor_notes.txt", "lab_results.json", "pharmacy_prescriptions.csv", "vitals.csv"]

st.set_page_config(page_title="Dr. House Diagnostics", page_icon="🩺", layout="wide")
st.title("🩺 Dr. House – Clinical Root-Cause Diagnostics")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_vitals(case_path: pathlib.Path) -> pd.DataFrame:
    return pd.read_csv(case_path / "vitals.csv", parse_dates=["timestamp"])


def load_pharmacy(case_path: pathlib.Path) -> pd.DataFrame:
    return pd.read_csv(case_path / "pharmacy_prescriptions.csv", parse_dates=["timestamp"])


def highlight_citations(text: str) -> str:
    """Render ``[file.csv]``-style citations as inline code in markdown."""
    return re.sub(r"\[([^\]]+\.(?:csv|json|txt))\]", r"`[\1]`", str(text))


def vitals_chart(vitals_df: pd.DataFrame, pharmacy_df: pd.DataFrame = None) -> alt.Chart:
    base = alt.Chart(vitals_df).encode(x=alt.X("timestamp:T", title="Time"))
    layers = [
        base.mark_line(color="firebrick").encode(y=alt.Y("heart_rate:Q", title="Heart rate (bpm)")),
        base.mark_line(color="steelblue").encode(y=alt.Y("bp_systolic:Q", title="Systolic BP")),
        base.mark_line(color="darkorange").encode(y=alt.Y("bp_diastolic:Q", title="Diastolic BP")),
        base.mark_line(color="green").encode(y=alt.Y("temperature:Q", title="Temp (°C)")),
    ]
    if pharmacy_df is not None and not pharmacy_df.empty:
        lo = vitals_df["timestamp"].min() - pd.Timedelta(hours=48)
        hi = vitals_df["timestamp"].max() + pd.Timedelta(hours=48)
        events = pharmacy_df.dropna(subset=["timestamp"])
        events = events[(events["timestamp"] >= lo) & (events["timestamp"] <= hi)]
        if not events.empty:
            layers.append(
                alt.Chart(events)
                .mark_rule(color="purple", strokeDash=[5, 4], size=2)
                .encode(
                    x="timestamp:T",
                    tooltip=[
                        alt.Tooltip("medication:N", title="Medication"),
                        alt.Tooltip("dosage:N", title="Dose"),
                        alt.Tooltip("unit:N", title="Unit"),
                        alt.Tooltip("timestamp:T", title="Purchased"),
                    ],
                )
            )
    return alt.layer(*layers).interactive()


@st.cache_data(ttl=300, show_spinner=False)
def fetch_diagnosis(case_id: str) -> dict:
    response = requests.post(f"{st.session_state.api_url}/diagnose/{case_id}", timeout=180)
    response.raise_for_status()
    return response.json()


def render_result(result: dict) -> None:
    """Draw the explainability blocks: summary, false leads, root cause, evidence."""
    st.info(f"**Patient:** {result.get('patient_summary', '—')}")

    st.markdown("### ❌ Rejected obvious hypotheses (false leads)")
    for lead in result.get("false_leads", []):
        with st.container(border=True):
            left, right = st.columns([4, 1])
            left.markdown(f"**{lead.get('hypothesis', '—')}**")
            right.markdown(f"Initial confidence: **{lead.get('initial_confidence', '?')}**")
            st.markdown(f"**Why rejected:** {lead.get('refutation_reason', '—')}")

    root = result.get("root_cause", {})
    st.markdown("### ✅ Final diagnosis – hidden root cause")
    with st.container(border=True):
        st.success(f"**{root.get('diagnosis', '—')}** — confidence {root.get('confidence', '?')}")
        st.markdown(f"**Hidden trigger:** {root.get('hidden_trigger', '—')}")

    st.markdown("### 🔗 Evidence chain")
    for step in result.get("evidence_chain", []):
        st.markdown(f"- {highlight_citations(step)}")

# ---------------------------------------------------------------------------
# Sidebar – mode selection
# ---------------------------------------------------------------------------
st.sidebar.header("⚙️ Settings")
api_url = st.sidebar.text_input(
    "Backend API URL",
    value=API_URL,
    help="Address of the running FastAPI server. Change it when the backend "
         "is deployed remotely (LAN IP, tunnel, cloud).",
)
st.session_state.api_url = api_url.rstrip("/")

mode = st.sidebar.radio("Data source", ["Built-in cases", "Upload own case"], index=0)

result = None
case_path = None

if mode == "Built-in cases":
    # -----------------------------------------------------------------------
    # Case selection + raw file viewer
    # -----------------------------------------------------------------------
    if not DATA_ROOT.is_dir():
        st.error("Data directory not found. Make sure the repository is in the correct location.")
        st.stop()

    cases = sorted(p.name for p in DATA_ROOT.iterdir() if p.is_dir())
    selected = st.selectbox("Select patient case", options=cases)
    case_path = DATA_ROOT / selected

    st.subheader("Raw source files")
    with st.expander("📂 Open raw case files", expanded=False):
        tab_labels = [f"📄 {name}" for name in CASE_FILES]
        tabs = st.tabs(tab_labels)
        for tab, filename in zip(tabs, CASE_FILES):
            with tab:
                file_path = case_path / filename
                if file_path.is_file():
                    content = file_path.read_text(encoding="utf-8")
                    lang = "json" if filename.endswith(".json") else ("csv" if filename.endswith(".csv") else "text")
                    st.code(content, language=lang, line_numbers=True)
                else:
                    st.warning(f"{filename} not found in this case folder.")

    # -----------------------------------------------------------------------
    # Run diagnosis (live API with graceful fallback to the local engine)
    # -----------------------------------------------------------------------
    if st.button("🔬 Run diagnosis", type="primary"):
        try:
            result = fetch_diagnosis(selected)
            st.toast("Diagnosis received from live API", icon="✅")
        except Exception:
            # Backend not running (or failed) – fall back to the in-process engine
            from backend.reasoning import diagnose_case

            with st.spinner("Backend unreachable – running the engine in-process…"):
                try:
                    result = diagnose_case(selected)
                    st.toast("Diagnosis computed in-process (offline engine)", icon="⚙️")
                except Exception as exc:
                    st.error(f"Diagnosis failed: {exc}")
else:
    # -----------------------------------------------------------------------
    # Upload own case – judges can test the engine on brand-new data
    # -----------------------------------------------------------------------
    st.sidebar.markdown("Upload the four files of a case:")
    uploads = {
        name: st.sidebar.file_uploader(name, type=name.rsplit(".", 1)[-1], key=name)
        for name in CASE_FILES
    }
    missing = [name for name, file in uploads.items() if file is None]

    if missing:
        st.info(f"Upload the remaining files to run the engine: {', '.join(missing)}")
    elif st.button("🔬 Diagnose uploaded case", type="primary"):
        import tempfile

        from backend.reasoning import diagnose_payload

        workdir = pathlib.Path(tempfile.mkdtemp(prefix="drhouse_upload_"))
        for name, file in uploads.items():
            (workdir / name).write_bytes(file.getvalue())
        with st.spinner("Reasoning over the uploaded case…"):
            try:
                result = diagnose_payload(
                    {
                        "patient_id": "UPLOADED",
                        "vitals": uploads["vitals.csv"].getvalue().decode("utf-8"),
                        "labs": uploads["lab_results.json"].getvalue().decode("utf-8"),
                        "prescriptions": uploads["pharmacy_prescriptions.csv"].getvalue().decode("utf-8"),
                        "doctor_notes": uploads["doctor_notes.txt"].getvalue().decode("utf-8"),
                    }
                )
                st.toast("Diagnosis computed for the uploaded case", icon="🩺")
            except Exception as exc:
                st.error(f"Diagnosis of the uploaded case failed: {exc}")

# ---------------------------------------------------------------------------
# Vitals timeline with medication events
# ---------------------------------------------------------------------------
if case_path is not None:
    st.subheader("Vitals timeline")
    try:
        vitals_df = load_vitals(case_path)
        pharmacy_df = load_pharmacy(case_path)
        st.altair_chart(vitals_chart(vitals_df, pharmacy_df), use_container_width=True)
        st.caption("Purple dashed lines mark medication purchases from `pharmacy_prescriptions.csv`.")
    except Exception as exc:
        st.warning(f"Could not render the vitals chart: {exc}")

# ---------------------------------------------------------------------------
# Diagnosis result – explainability blocks
# ---------------------------------------------------------------------------
if result is not None:
    st.divider()
    render_result(result)

    with st.expander("🔍 Raw JSON response", expanded=False):
        st.code(json.dumps(result, ensure_ascii=False, indent=2), language="json")

    payload = json.dumps(result, ensure_ascii=False, indent=2)
    st.download_button(
        label="💾 Download diagnosis as JSON",
        data=payload,
        file_name=f"{(result.get('patient_id') or 'diagnosis').lower()}.json",
        mime="application/json",
    )
else:
    st.info("Select a data source on the left and press **Run diagnosis** to see the result.")

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.divider()
st.caption(
    "Live API: `python -m uvicorn backend.main:app --reload` · "
    "Dashboard: `python -m streamlit run frontend/app.py` · "
    "Without an LLM key the deterministic offline engine is used."
)
