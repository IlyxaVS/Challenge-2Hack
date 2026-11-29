"""Vitals loading and charting for the Streamlit dashboard.

Kept free of Streamlit imports so it can be unit-tested directly. The two case
encodings under ``data/`` name their columns differently, so every series is
resolved through an alias list rather than assuming one layout.
"""
from __future__ import annotations

import datetime
import pathlib

import altair as alt
import pandas as pd

TIME_COLUMNS = ("timestamp", "occurred_at", "time", "datetime", "recorded_at")
ISO_LEADING_DATE = r"^\d{4}-\d{2}-\d{2}"
COMBINED_BP_COLUMNS = ("blood_pressure_mmhg", "blood_pressure", "bp")
SERIES_ALIASES = {
    "heart_rate": ("heart_rate", "heart_rate_bpm", "hr", "pulse"),
    "bp_systolic": ("bp_systolic", "systolic", "systolic_bp"),
    "bp_diastolic": ("bp_diastolic", "diastolic", "diastolic_bp"),
    "temperature": ("temperature", "temperature_c", "temp", "temp_c"),
    "spo2": ("oxygen_saturation_pct", "spo2", "oxygen_saturation", "o2_saturation"),
}
SERIES_STYLE = {
    "heart_rate": ("Heart rate (bpm)", "firebrick"),
    "bp_systolic": ("Systolic BP (mmHg)", "steelblue"),
    "bp_diastolic": ("Diastolic BP (mmHg)", "darkorange"),
    "temperature": ("Temperature (°C)", "green"),
    "spo2": ("SpO₂ (%)", "purple"),
}

_COMBINED_BP_PATTERN = r"^\s*(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)"

PRESCRIPTION_COLUMNS = ("pharmacy_prescriptions.csv", "pharmacy_records.csv")
PRESCRIPTION_MEDICATION = ("medication", "drug", "medicine", "name")
PRESCRIPTION_DOSE = ("dosage", "dose", "strength")
PRESCRIPTION_UNIT = ("unit", "units")


def _first_present(columns: dict[str, str], candidates) -> str | None:
    for candidate in candidates:
        if candidate in columns:
            return columns[candidate]
    return None


def load_vitals(case_path: pathlib.Path) -> pd.DataFrame:
    """Read ``vitals.csv`` and normalise whichever column layout it uses."""
    source = pathlib.Path(case_path) / "vitals.csv"
    if not source.is_file():
        return pd.DataFrame()
    try:
        frame = pd.read_csv(source)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    if frame.empty:
        return frame

    columns = {str(name).strip().lower(): name for name in frame.columns}
    frame = frame.rename(columns={original: canonical for canonical, original in columns.items()})

    time_column = _first_present(columns, TIME_COLUMNS)
    # Relative labels such as ``Day 2, 09:30`` are not dates, so they become an
    # ordinal axis carrying the original text instead of an epoch.
    frame["time"] = pd.RangeIndex(len(frame)).astype(str)
    if time_column is not None:
        values = frame[time_column].dropna().astype(str)
        if values.str.match(ISO_LEADING_DATE).any():
            frame["time"] = pd.to_datetime(frame[time_column], errors="coerce", format="ISO8601")
        else:
            frame["time"] = frame[time_column].astype(str)

    for canonical, aliases in SERIES_ALIASES.items():
        source = _first_present(columns, aliases)
        if source is not None:
            frame[canonical] = pd.to_numeric(frame[source], errors="coerce")

    combined_bp = _first_present(columns, COMBINED_BP_COLUMNS)
    if combined_bp is not None:
        parts = frame[combined_bp].astype(str).str.extract(_COMBINED_BP_PATTERN)
        for name, column in (("bp_systolic", 0), ("bp_diastolic", 1)):
            split = pd.to_numeric(parts[column], errors="coerce")
            # An explicit numeric column wins; the split only fills the gaps.
            frame[name] = (
                split if name not in frame.columns else frame[name].combine_first(split)
            )

    return frame


def load_prescriptions(case_path: pathlib.Path) -> pd.DataFrame:
    """Read the medication history into ``timestamp``/``medication`` columns.

    The curated cases use ``timestamp``/``dosage``/``unit``; ``case_01`` uses
    ``occurred_at``/``strength``/``event``. Both must produce something the
    chart can mark on the timeline.
    """
    case_path = pathlib.Path(case_path)
    source = next(
        (case_path / name for name in PRESCRIPTION_COLUMNS if (case_path / name).is_file()),
        None,
    )
    if source is None:
        return pd.DataFrame()
    try:
        frame = pd.read_csv(source)
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        return pd.DataFrame()
    if frame.empty:
        return frame

    columns = {str(name).strip().lower(): name for name in frame.columns}
    result = pd.DataFrame(index=frame.index)

    def copy(canonical: str, candidates) -> None:
        match = _first_present(columns, candidates)
        result[canonical] = frame[match] if match is not None else ""

    copy("medication", PRESCRIPTION_MEDICATION)
    copy("dosage", PRESCRIPTION_DOSE)
    copy("unit", PRESCRIPTION_UNIT)

    time_column = _first_present(columns, TIME_COLUMNS)
    if time_column is None:
        return pd.DataFrame()
    values = frame[time_column].astype(str)
    if values.str.match(ISO_LEADING_DATE).any():
        result["timestamp"] = pd.to_datetime(frame[time_column], errors="coerce", format="ISO8601")
        result = result.dropna(subset=["timestamp"])
    else:
        # ``case_01`` labels events ``Day 1, 14:00``; keep the label so the
        # medication is still visible even though it cannot be plotted on a
        # time axis.
        result["timestamp"] = values
    return result[result["medication"].astype(str).str.strip() != ""]


def chartable_series(frame: pd.DataFrame) -> list[str]:
    return [
        name
        for name in SERIES_STYLE
        if name in frame.columns and frame[name].notna().any()
    ]


def vitals_chart(frame: pd.DataFrame, prescriptions: pd.DataFrame | None = None) -> alt.Chart | None:
    """A stacked chart with an independent scale for each recorded vital.

    ``prescriptions`` add dashed rules marking when a medication was purchased,
    which is what makes a drug-triggered case readable at a glance.
    """
    present = chartable_series(frame)
    if not present:
        return None

    temporal = pd.api.types.is_datetime64_any_dtype(frame["time"])
    if temporal:
        x_encoding = alt.X(
            "time:T",
            title="Time",
            axis=alt.Axis(labelAngle=0, labelOverlap="greedy"),
        )
    else:
        ordered = list(dict.fromkeys(frame["time"]))
        x_encoding = alt.X(
            "time:N",
            title="Time",
            sort=ordered,
            axis=alt.Axis(labelAngle=0, labelOverlap="greedy"),
        )

    charts = []
    for name in present:
        label, color = SERIES_STYLE[name]
        series_frame = frame.loc[frame[name].notna(), ["time", name]].rename(
            columns={name: "value"}
        )
        tooltip = ["time:T", "value:Q"] if temporal else ["time:N", "value:Q"]
        lines = (
            alt.Chart(series_frame)
            .mark_line(point=True, color=color)
            .encode(
                x=x_encoding,
                y=alt.Y("value:Q", title=None),
                tooltip=tooltip,
            )
            .properties(height=90)
        )
        markers = _prescription_rules(frame, prescriptions) if temporal else None
        series_chart = alt.layer(lines, markers) if markers is not None else lines
        charts.append(series_chart.properties(title=alt.Title(text=label, anchor="start")))

    return alt.vconcat(*charts, spacing=12).resolve_scale(y="independent")


def _prescription_rules(
    frame: pd.DataFrame,
    prescriptions: pd.DataFrame | None,
) -> alt.Chart | None:
    """Dashed rules for medication purchases near the observed window."""
    if prescriptions is None or prescriptions.empty:
        return None
    if not pd.api.types.is_datetime64_any_dtype(prescriptions.get("timestamp")):
        return None

    span = frame["time"].dropna()
    if span.empty:
        return None
    # A purchase recorded weeks early is background medication history, not a
    # trigger for this episode, so it would only clutter the plot.
    window = datetime.timedelta(hours=48)
    low = pd.Timestamp(span.min()) - window
    high = pd.Timestamp(span.max()) + window
    events = prescriptions[
        (prescriptions["timestamp"] >= low) & (prescriptions["timestamp"] <= high)
    ]
    if events.empty:
        return None

    return (
        alt.Chart(events)
        .mark_rule(color="purple", strokeDash=[5, 4], size=2)
        .encode(
            x=alt.X("timestamp:T"),
            tooltip=[
                alt.Tooltip("medication:N", title="Medication"),
                alt.Tooltip("dosage:N", title="Dose"),
                alt.Tooltip("unit:N", title="Unit"),
                alt.Tooltip("timestamp:T", title="Purchased"),
            ],
        )
    )

