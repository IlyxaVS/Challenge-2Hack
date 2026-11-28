"""Tests for the dashboard's vitals normalisation (``frontend/vitals.py``).

Both case encodings must chart without the caller knowing which layout is used:
ISO ``timestamp``/``heart_rate``/``bp_systolic``/``bp_diastolic`` and relative
``occurred_at``/``heart_rate_bpm``/``blood_pressure_mmhg``.
"""
import pathlib

import pandas as pd
import pytest

from frontend.vitals import chartable_series, load_vitals, vitals_chart

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"


def test_iso_layout_is_normalised_to_the_canonical_series_names():
    frame = load_vitals(DATA_ROOT / "case_1")

    assert {"heart_rate", "bp_systolic", "bp_diastolic", "temperature"} <= set(frame.columns)
    assert frame["heart_rate"].notna().any()
    assert pd.api.types.is_datetime64_any_dtype(frame["time"])


def test_relative_layout_is_normalised_and_keeps_its_combined_bp():
    frame = load_vitals(DATA_ROOT / "case_01")

    assert set(frame.columns) >= {
        "heart_rate",
        "bp_systolic",
        "bp_diastolic",
        "temperature",
        "spo2",
    }
    # ``118/76`` must be split into the two numeric series the chart expects.
    assert frame["bp_systolic"].iloc[0] == pytest.approx(118)
    assert frame["bp_diastolic"].iloc[0] == pytest.approx(76)
    # Relative labels are not dates, so the row order is used instead.
    assert not pd.api.types.is_datetime64_any_dtype(frame["time"])


def test_a_case_with_no_vitals_at_all_yields_no_chart(tmp_path):
    case_dir = tmp_path / "case_empty"
    case_dir.mkdir()
    (case_dir / "vitals.csv").write_text("", encoding="utf-8")

    frame = load_vitals(case_dir)

    assert chartable_series(frame) == []
    assert vitals_chart(frame) is None


def test_series_a_case_does_not_record_are_omitted_from_the_chart():
    frame = load_vitals(DATA_ROOT / "case_1")

    chart = vitals_chart(frame)

    assert chart is not None
    assert "spo2" not in chartable_series(frame)


def test_an_explicit_numeric_bp_column_wins_over_the_combined_string(tmp_path):
    case_dir = tmp_path / "case_mixed"
    case_dir.mkdir()
    (case_dir / "vitals.csv").write_text(
        "timestamp,bp_systolic,blood_pressure\n2026-01-01T08:00,150,120/80\n",
        encoding="utf-8",
    )

    frame = load_vitals(case_dir)

    assert frame["bp_systolic"].iloc[0] == pytest.approx(150)
    assert frame["bp_diastolic"].iloc[0] == pytest.approx(80)
