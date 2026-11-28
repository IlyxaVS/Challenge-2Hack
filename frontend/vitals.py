"""Vitals loading and charting for the Streamlit dashboard.

Kept free of Streamlit imports so it can be unit-tested directly. The two case
encodings under ``data/`` name their columns differently, so every series is
resolved through an alias list rather than assuming one layout.
"""
from __future__ import annotations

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


def chartable_series(frame: pd.DataFrame) -> list[str]:
    return [
        name
        for name in SERIES_STYLE
        if name in frame.columns and frame[name].notna().any()
    ]


def vitals_chart(frame: pd.DataFrame) -> alt.Chart | None:
    """A single multi-series line chart, or ``None`` if nothing can be plotted."""
    present = chartable_series(frame)
    if not present:
        return None

    melted = frame.melt(
        id_vars=["time"],
        value_vars=present,
        var_name="series",
        value_name="value",
    ).dropna(subset=["value"])

    # ``time`` is either a real datetime or the case's own label (``Day 2, 09:30``).
    if pd.api.types.is_datetime64_any_dtype(frame["time"]):
        x_encoding = alt.X("time:T", title="Time")
        tooltip = ["time:T", "series:N", "value:Q"]
    else:
        ordered = list(dict.fromkeys(frame["time"]))
        x_encoding = alt.X("time:N", title="Time", sort=ordered)
        tooltip = ["time:N", "series:N", "value:Q"]

    return (
        alt.Chart(melted)
        .mark_line(point=True)
        .encode(
            x=x_encoding,
            y=alt.Y("value:Q", title="Value"),
            color=alt.Color(
                "series:N",
                title="Series",
                scale=alt.Scale(
                    domain=[SERIES_STYLE[name][0] for name in present],
                    range=[SERIES_STYLE[name][1] for name in present],
                ),
            ),
            tooltip=tooltip,
        )
        .interactive()
    )
