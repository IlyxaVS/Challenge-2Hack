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
sys.path.insert(0, str(pathlib.Path(__file__).parent))
# ``vitals`` resolves both case layouts (``timestamp``/``heart_rate`` and
# ``occurred_at``/``heart_rate_bpm``/``blood_pressure_mmhg``) and splits a
# combined ``118/76`` cell. Reading the CSV directly only works for the curated
# layout, so ``data/case_01`` broke the whole page.
from vitals import (  # noqa: E402
    load_prescriptions,
    load_vitals as load_vitals_frame,
    vitals_chart as build_vitals_chart,
)

# Backend URL: override with the DRHOUSE_API_URL env var when the dashboard is
# deployed separately (Streamlit Cloud, LAN, tunnel) or enter it in the sidebar.
API_URL = os.environ.get("DRHOUSE_API_URL", "http://127.0.0.1:8000").rstrip("/")
DATA_ROOT = PROJECT_ROOT / "data"
CASE_FILES = ["doctor_notes.txt", "lab_results.json", "pharmacy_prescriptions.csv", "vitals.csv"]
CASE_LABELS = {
    "case_01": "case_01 — same atropine patient as case_1 (relative timestamps)",
    "case_1": "case_1 — same atropine patient as case_01 (ISO timestamps)",
}

st.set_page_config(page_title="Dr. House Diagnostics", page_icon="🩺", layout="wide")
st.title("🩺 Dr. House – Clinical Root-Cause Diagnostics")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_vitals(case_path: pathlib.Path) -> pd.DataFrame:
    return load_vitals_frame(case_path)


def load_pharmacy(case_path: pathlib.Path) -> pd.DataFrame:
    return load_prescriptions(case_path)


def highlight_citations(text: str) -> str:
    """Render ``[file.csv]``-style citations as inline code in markdown."""
    return re.sub(r"\[([^\]]+\.(?:csv|json|txt))\]", r"`[\1]`", str(text))


def vitals_chart(vitals_df: pd.DataFrame, pharmacy_df: pd.DataFrame = None) -> alt.Chart:
    return build_vitals_chart(vitals_df, pharmacy_df)


def fetch_model_catalog(api_url: str) -> dict:
    try:
        response = requests.get(f"{api_url}/reasoning/models", timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        from backend.llm_client import LLMConfig, PERUN_CHAT_MODELS

        config = LLMConfig.from_env()
        models = []
        if config.is_configured:
            models = (
                list(PERUN_CHAT_MODELS)
                if "api.telit-hackathon2026.com" in config.base_url
                else [config.model]
            )
            if config.model and config.model not in models:
                models.insert(0, config.model)
        st.sidebar.warning(
            f"Could not load model choices from the backend ({exc}). "
            "Showing models available to this dashboard process."
        )
        return {
            "configured": config.is_configured,
            "default_model": config.model if config.is_configured else None,
            "models": models,
            "offline_available": True,
        }


def fetch_diagnosis(api_url: str, case_id: str, model: str) -> dict:
    response = requests.post(
        f"{api_url}/diagnose/{case_id}",
        params={"model": model},
        timeout=180,
    )
    response.raise_for_status()
    return response.json()


def render_provenance(result: dict, selected_model: str) -> None:
    """Show which reasoner actually produced this result."""
    actual_model = result.get("model", "unknown")
    selected_label = (
        "Offline (rule-based)" if selected_model == "offline" else selected_model
    )
    st.markdown("### Reasoning run")
    st.dataframe(
        pd.DataFrame(
            [
                {"Detail": "Selected model", "Value": selected_label},
                {"Detail": "Model used", "Value": actual_model},
                {"Detail": "Mode", "Value": result.get("mode", "unknown")},
                {"Detail": "Duration", "Value": f"{result.get('duration_ms', 0)} ms"},
            ]
        ),
        width="stretch",
        hide_index=True,
    )
    stages = result.get("stages") or []
    if stages:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Stage": stage.get("stage", "unknown"),
                        "Source": stage.get("source", "unknown"),
                        "Duration (ms)": stage.get("duration_ms", 0),
                    }
                    for stage in stages
                ]
            ),
            width="stretch",
            hide_index=True,
        )
    for warning in result.get("warnings") or []:
        st.warning(warning)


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
    evidence = [
        re.sub(r"^\s*\d+[.)]\s*", "", str(step))
        for step in result.get("evidence_chain", [])
    ]
    st.markdown(
        "\n".join(
            f"{index}. {highlight_citations(step)}"
            for index, step in enumerate(evidence, start=1)
        )
    )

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

model_catalog = fetch_model_catalog(st.session_state.api_url)
available_models = model_catalog.get("models") or []
model_options = ["offline", *available_models]
default_model = model_catalog.get("default_model")
default_index = (
    model_options.index(default_model)
    if default_model in model_options
    else 0
)
selected_model = st.sidebar.selectbox(
    "Reasoning model",
    options=model_options,
    index=default_index,
    format_func=lambda model: (
        "Offline (rule-based)"
        if model == "offline"
        else f"{model} (default)" if model == default_model else model
    ),
    help=(
        "Choose the chat model for this diagnosis. The model actually used, "
        "including any offline fallback, is shown with the result."
    ),
)
if not model_catalog.get("configured"):
    st.sidebar.info("No LLM provider is configured. Only offline reasoning is available.")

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
    selected = st.selectbox(
        "Select patient case",
        options=cases,
        format_func=lambda case_id: CASE_LABELS.get(case_id, case_id),
    )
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
    saved_results = st.session_state.setdefault("diagnosis_results", {})
    result_key = (st.session_state.api_url, selected, selected_model)
    result = saved_results.get(result_key)
    if result is not None:
        st.caption(
            "Showing this case's diagnosis saved for the current browser session. "
            "Run it again to refresh the result."
        )

    button_label = "🔬 Re-run diagnosis" if result is not None else "🔬 Run diagnosis"
    if st.button(button_label, type="primary"):
        try:
            fresh_result = fetch_diagnosis(
                st.session_state.api_url,
                selected,
                selected_model,
            )
            st.toast("Diagnosis received from live API", icon="✅")
        except Exception:
            # Backend not running (or failed) – fall back to the in-process engine
            from backend.reasoning import diagnose_case

            with st.spinner("Backend unreachable – running the engine in-process…"):
                try:
                    fresh_result = diagnose_case(
                        selected,
                        model=selected_model,
                        include_metadata=True,
                    )
                    st.toast("Diagnosis computed in-process", icon="⚙️")
                except Exception as exc:
                    fresh_result = None
                    st.error(f"Diagnosis failed: {exc}")
        if fresh_result is not None:
            fresh_result.setdefault("selected_model", selected_model)
            result = fresh_result
            saved_results[result_key] = result
            st.rerun()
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
                    },
                    model=selected_model,
                    include_metadata=True,
                )
                result["selected_model"] = selected_model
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
        chart = vitals_chart(vitals_df, pharmacy_df)
        if chart is None:
            st.info("This case's `vitals.csv` has no chartable series.")
        else:
            st.altair_chart(chart, width="stretch")
        plotted_markers = (
            not pharmacy_df.empty
            and "timestamp" in pharmacy_df
            and pd.api.types.is_datetime64_any_dtype(pharmacy_df["timestamp"])
        )
        if plotted_markers:
            st.caption("Purple dashed lines mark medication purchases from `pharmacy_prescriptions.csv`.")
        elif not pharmacy_df.empty:
            # The case uses relative labels ("Day 1, 14:00"), so the purchases
            # cannot be placed on a real time axis.
            st.caption("Medication history (relative timestamps)")
            st.dataframe(pharmacy_df, width="stretch", hide_index=True)
    except Exception as exc:
        st.warning(f"Could not render the vitals chart: {exc}")

# ---------------------------------------------------------------------------
# Diagnosis result – explainability blocks
# ---------------------------------------------------------------------------
if result is not None:
    st.divider()
    render_provenance(result, selected_model)
    render_result(result)

    # ---------------------------------------------------------------------
    #  New feature – trace panel showing the internal ``stages`` data
    # ---------------------------------------------------------------------
    if isinstance(result, dict) and result.get("stages"):
        with st.expander("🔎 Stages (step‑by‑step)"):
            for idx, stage in enumerate(result["stages"], start=1):
                st.subheader(f"Stage {idx}")
                # ``st.json`` provides a collapsible view of the raw stage dict
                st.json(stage, expanded=False)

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
