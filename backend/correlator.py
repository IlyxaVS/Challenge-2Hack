"""correlator.py
------------
Correlation layer of the Dr. House pipeline (Participant 4).

Responsibilities
----------------
* Read every source file of a patient case (``vitals.csv``, ``lab_results.json``,
  ``pharmacy_prescriptions.csv``, ``doctor_notes.txt``) with pandas.
* Normalise heterogeneous records into one :class:`TimelineEvent` stream that
  keeps its original file name and timestamp, so any finding can be cited as
  ``[vitals.csv, Day 2, 09:30]``.
* Compare every numeric measurement with an adult clinical reference range and
  record the deviation, its direction and a severity band.
* Filter noise (supportive medication, stale prescriptions, empty records)
  before the records reach the reasoning module.
* Align all events on a single sortable timeline, tolerating relative
  (``Day 1, 14:00``) and absolute (``2023-01-01T08:00``) timestamps, missing
  values and unparsable rows, and report anything it could not resolve as a
  warning instead of failing.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


# Export the list of expected case file names for external use (e.g., tests).
# The canonical source of truth lives in ``case_data.py``; we re-export it here
# to maintain backward compatibility with existing imports.
from .case_data import CASE_FILE_NAMES as CASE_FILE_NAMES  # noqa: E402,F401

SOURCE_FILES = CASE_FILE_NAMES
TIME_COLUMNS = ("occurred_at", "timestamp", "time", "datetime", "recorded_at")
RELATIVE_TIME = re.compile(r"^day\s+(\d+)\s*,\s*(\d{1,2}):(\d{2})$", re.IGNORECASE)
# Timestamp layouts beyond ISO 8601, which judges' uploads often use. Each
# pattern carries the directive it is parsed with.
EXTRA_TIME_FORMATS = (
    (re.compile(r"^\d{1,2}[./]\d{1,2}[./]\d{4}(?:[ T]\d{1,2}:\d{2}(?::\d{2})?)?$"),
     ("%d.%m.%Y %H:%M", "%d.%m.%Y %H:%M:%S", "%d.%m.%Y", "%d/%m/%Y %H:%M",
      "%d/%m/%Y %H:%M:%S", "%d/%m/%Y")),
    (re.compile(r"^\d{4}-\d{1,2}-\d{1,2} \d{1,2}:\d{2}(?::\d{2})?$"),
     ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S")),
)
NUMERIC_VALUE = re.compile(r"^[-+]?\d+(?:\.\d+)?$")
BLOOD_PRESSURE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s*$")
REFERENCE_RANGE_PATTERN = re.compile(
    r"^\s*(?P<low>-?\d+(?:\.\d+)?)\s*-\s*(?P<high>-?\d+(?:\.\d+)?)\s*$"
)
REFERENCE_UPPER_PATTERN = re.compile(r"^\s*<\s*(?P<high>-?\d+(?:\.\d+)?)\s*$")
REFERENCE_LOWER_PATTERN = re.compile(r"^\s*>\s*(?P<low>-?\d+(?:\.\d+)?)\s*$")

# ``=== 2026-03-11 11:15 | ED physician ===`` — the curated note layout, where
# the header carries the timestamp and the body follows on the next lines.
_NOTE_SECTION = re.compile(r"^\s*={2,}\s*(?P<header>[^=].*?)\s*={2,}\s*$")

# Prescriptions dispensed longer ago than this are background medication
# history rather than a trigger for the current episode.
STALE_PRESCRIPTION_DAYS = 90

SEVERITY_ORDER = {"severe": 0, "moderate": 1, "mild": 2, "none": 3}

LONG_FORM_LABEL_KEYS = ("test", "analyte", "measurement", "name")

# Keys that describe a record instead of carrying a measurable value.
DESCRIPTIVE_KEYS = frozenset(
    {
        "notes",
        "note",
        "comment",
        "comments",
        "unit",
        "units",
        "flag",
        "status",
        "reference_range",
        "normal_range",
        "ref_range",
        "reference",
        "range",
        "patient_id",
        "patient",
        "category",
    }
)

# Reference-interval keys a lab record may use to state its own normal window.
REFERENCE_KEYS = (
    "reference_range",
    "ref_range",
    "normal_range",
    "reference",
    "range",
)

# A lab record may report in a unit other than the one the reference table is
# written in. ``CREATININE`` is the case that matters clinically: a value of 92
# is normal in umol/L but would look catastrophic if read as mg/dL.
UNIT_CONVERSIONS: dict[str, tuple[tuple[str, float], ...]] = {
    "creatinine": (("umol", 1 / 88.4), ("µmol", 1 / 88.4), ("mcmol", 1 / 88.4)),
    "glucose": (("mg/dl", 1 / 18.0182),),
    "hemoglobin": (("g/dl", 10.0),),
    "troponin": (("ng/l", 1 / 1000),),
}

# Items that carry no diagnostic signal on their own and are routinely listed
# in a medication history.
SUPPLEMENT_KEYWORDS = (
    "vitamin",
    "supplement",
    "placebo",
    "saline",
    "sodium chloride",
    "multivitamin",
)

PRESCRIPTION_FILES = ("pharmacy_prescriptions.csv", "pharmacy_records.csv")
CLINICAL_EVENT_TYPES = frozenset({"vitals", "lab_result"})


@dataclass(frozen=True)
class ReferenceRange:
    """Adult reference interval for one measurement."""

    label: str
    unit: str
    low: float
    high: float
    high_critical: float
    low_critical: float

    def as_dict(self) -> dict[str, float]:
        return {"low": self.low, "high": self.high}


# ``*_critical`` marks where a deviation stops being a warning sign and becomes
# an emergency finding. It only scales the reported severity; it never decides
# whether a value is abnormal.
REFERENCE_RANGES: dict[str, ReferenceRange] = {
    "heart_rate": ReferenceRange("Heart rate", "bpm", 60, 100, 140, 50),
    "respiratory_rate": ReferenceRange("Respiratory rate", "breaths/min", 12, 20, 30, 8),
    "systolic_bp": ReferenceRange("Systolic blood pressure", "mmHg", 90, 120, 180, 80),
    "diastolic_bp": ReferenceRange("Diastolic blood pressure", "mmHg", 60, 80, 110, 50),
    "temperature": ReferenceRange("Body temperature", "\u00b0C", 36.1, 37.2, 39.5, 35.0),
    "oxygen_saturation": ReferenceRange("Oxygen saturation", "%", 95, 100, 100, 88),
    "wbc": ReferenceRange("White blood cell count", "10^9/L", 4.0, 11.0, 20.0, 2.0),
    "crp": ReferenceRange("C-reactive protein", "mg/L", 0, 5, 100, 0),
    "glucose": ReferenceRange("Glucose", "mmol/L", 3.9, 7.8, 13.9, 2.8),
    "creatinine": ReferenceRange("Creatinine", "mg/dL", 0.6, 1.3, 4.0, 0.3),
    "lead": ReferenceRange("Blood lead", "\u00b5g/dL", 0, 5, 10, 0),
    "ck": ReferenceRange("Creatine kinase", "U/L", 30, 200, 1000, 30),
    "hemoglobin": ReferenceRange("Hemoglobin", "g/L", 120, 170, 200, 80),
    "platelets": ReferenceRange("Platelets", "10^9/L", 150, 450, 1000, 50),
    "alt": ReferenceRange("ALT", "U/L", 7, 56, 200, 7),
    "ast": ReferenceRange("AST", "U/L", 10, 40, 200, 10),
    "potassium": ReferenceRange("Potassium", "mmol/L", 3.5, 5.1, 6.5, 2.5),
    "sodium": ReferenceRange("Sodium", "mmol/L", 135, 145, 155, 125),
    "troponin": ReferenceRange("Troponin", "ng/mL", 0, 0.04, 0.5, 0),
    "inr": ReferenceRange("INR", "ratio", 0.8, 1.2, 3.0, 0.8),
}

# Column, JSON key and free-form label spellings mapped onto the canonical names
# above, so new case files do not need code changes.
METRIC_ALIASES: dict[str, str] = {
    "heart_rate": "heart_rate",
    "heart_rate_bpm": "heart_rate",
    "heartrate": "heart_rate",
    "hr": "heart_rate",
    "pulse": "heart_rate",
    "pulse_rate": "heart_rate",
    "bp_systolic": "systolic_bp",
    "systolic_bp": "systolic_bp",
    "systolic": "systolic_bp",
    "sbp": "systolic_bp",
    "bp_diastolic": "diastolic_bp",
    "diastolic_bp": "diastolic_bp",
    "diastolic": "diastolic_bp",
    "dbp": "diastolic_bp",
    "temperature": "temperature",
    "temperature_c": "temperature",
    "body_temperature": "temperature",
    "temp": "temperature",
    "oxygen_saturation_pct": "oxygen_saturation",
    "oxygen_saturation": "oxygen_saturation",
    "o2_saturation": "oxygen_saturation",
    "spo2": "oxygen_saturation",
    "sao2": "oxygen_saturation",
    "respiratory_rate": "respiratory_rate",
    "resp_rate": "respiratory_rate",
    "rr": "respiratory_rate",
    "wbc": "wbc",
    "white_blood_cells": "wbc",
    "white_blood_cell_count": "wbc",
    "leukocytes": "wbc",
    "crp": "crp",
    "c_reactive_protein": "crp",
    "glucose": "glucose",
    "blood_glucose": "glucose",
    "creatinine": "creatinine",
    "lead": "lead",
    "blood_lead": "lead",
    "lead_level": "lead",
    "ck": "ck",
    "cpk": "ck",
    "creatine_kinase": "ck",
    "hemoglobin": "hemoglobin",
    "haemoglobin": "hemoglobin",
    "hb": "hemoglobin",
    "hgb": "hemoglobin",
    "platelets": "platelets",
    "platelet_count": "platelets",
    "plt": "platelets",
    "alt": "alt",
    "sgpt": "alt",
    "ast": "ast",
    "sgot": "ast",
    "potassium": "potassium",
    "sodium": "sodium",
    "troponin": "troponin",
    "troponin_i": "troponin",
    "troponin_t": "troponin",
    "inr": "inr",
}


@dataclass(frozen=True)
class TimelineEvent:
    occurred_at: str | None
    source_file: str
    event_type: str
    summary: str
    details: dict[str, Any]
    noise_reason: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Measurement:
    """One numeric reading and how far it sits from its reference range."""

    metric: str
    label: str
    value: float
    unit: str
    status: str  # "low" | "normal" | "high"
    deviation: float
    severity: str  # "none" | "mild" | "moderate" | "severe"
    reference_range: dict[str, float]
    source_file: str
    occurred_at: str | None

    @property
    def is_abnormal(self) -> bool:
        return self.status != "normal"

    @property
    def relative_deviation(self) -> float:
        """Deviation as a fraction of the reference span.

        Comparing metrics on this scale keeps findings in proportion, so a
        1.5 °C fever outranks a 2 mmHg rise in systolic pressure. An open-ended
        window (``<5``, ``>60``) has no span, so the raw deviation is used.
        """
        low, high = self.reference_range.get("low"), self.reference_range.get("high")
        if low is None or high is None:
            return self.deviation
        span = high - low
        return round(self.deviation / span, 4) if span > 0 else self.deviation

    @property
    def summary(self) -> str:
        low, high = self.reference_range.get("low"), self.reference_range.get("high")
        if low is None and high is None:
            band = "an unstated reference range"
        elif low is None:
            band = f"<{high:g} {self.unit}".strip()
        elif high is None:
            band = f">{low:g} {self.unit}".strip()
        else:
            band = f"{low:g}-{high:g} {self.unit}".strip()
        value = self.value if isinstance(self.value, float) else self.value
        shown = f"{value:g}" if isinstance(value, (int, float)) else str(value)
        unit = f" {self.unit}" if self.unit else ""
        if not self.is_abnormal:
            return f"{self.label} {shown}{unit} is within the reference range {band}."
        relation = "above" if self.status == "high" else "below"
        return (
            f"{self.label} {shown}{unit} is {relation} the reference range {band} "
            f"({self.severity} deviation)."
        )

    def citation(self) -> str:
        return (
            f"[{self.source_file}, {self.occurred_at or 'time unavailable'}] "
            f"{self.summary}"
        )

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["is_abnormal"] = self.is_abnormal
        payload["relative_deviation"] = self.relative_deviation
        payload["summary"] = self.summary
        return payload


@dataclass(frozen=True)
class CaseTimeline:
    case_id: str
    events: list[TimelineEvent]
    measurements: list[Measurement]
    available_sources: list[str]
    missing_sources: list[str]
    warnings: list[str] = field(default_factory=list)

    @property
    def anomalies(self) -> list[Measurement]:
        return [item for item in self.measurements if item.is_abnormal]

    @property
    def filtered_noise(self) -> list[TimelineEvent]:
        return [event for event in self.events if event.noise_reason]

    def dominant_anomalies(self) -> list[Measurement]:
        """Most clinically significant reading per metric.

        A heart rate of 132 followed by 128 bpm is one finding, not two, and a
        temperature of 37.9 followed by 37.8 is not a second event. Metrics are
        ordered by how far they deviate relative to their own reference span, so
        a fever outranks a marginal blood-pressure rise.
        """
        worst: dict[str, Measurement] = {}
        for anomaly in self.anomalies:
            current = worst.get(anomaly.metric)
            if current is None or anomaly.relative_deviation > current.relative_deviation:
                worst[anomaly.metric] = anomaly
        return sorted(
            worst.values(),
            key=lambda item: (SEVERITY_ORDER[item.severity], -item.relative_deviation),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "events": [event.as_dict() for event in self.events],
            "measurements": [item.as_dict() for item in self.measurements],
            "anomalies": [item.as_dict() for item in self.anomalies],
            "filtered_noise": [
                {
                    "source_file": event.source_file,
                    "occurred_at": event.occurred_at,
                    "summary": event.summary,
                    "reason": event.noise_reason,
                }
                for event in self.filtered_noise
            ],
            "available_sources": self.available_sources,
            "missing_sources": self.missing_sources,
            "warnings": self.warnings,
        }


def _normalize_key(key: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(key).strip().lower()).strip("_")


def _parse_absolute(value: str) -> datetime | None:
    """Parse an absolute timestamp in ISO 8601 or a common alternative layout."""
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        pass

    for pattern, directives in EXTRA_TIME_FORMATS:
        if not pattern.fullmatch(value):
            continue
        for directive in directives:
            try:
                return datetime.strptime(value, directive)
            except ValueError:
                continue
    return None


def _parse_time(value: str) -> tuple[int, float] | None:
    """Return ``(kind, sortable_seconds)``; kind 0=relative, 1=naive, 2=aware."""
    relative_match = RELATIVE_TIME.fullmatch(value)
    if relative_match:
        day, hour, minute = map(int, relative_match.groups())
        if day < 1 or hour > 23 or minute > 59:
            return None
        return (0, (day - 1) * 86400 + hour * 3600 + minute * 60)

    parsed = _parse_absolute(value)
    if parsed is None:
        return None

    if parsed.tzinfo is None:
        return (
            1,
            parsed.toordinal() * 86400
            + parsed.hour * 3600
            + parsed.minute * 60
            + parsed.second,
        )
    return (2, parsed.astimezone(timezone.utc).timestamp())


def _time_key(value: str | None, row_number: int) -> tuple[int, float, int]:
    """Return a sortable key for an event timestamp.

    * ``value`` – the raw timestamp string from the source file.
    * ``row_number`` – original line index to provide a deterministic tie‑breaker.

    ``kind`` returned by ``_parse_time`` distinguishes relative (0), naive
    absolute (1) and aware absolute (2) timestamps. For ordering we need
    absolute timestamps **before** relative ones (the test expects the final
    clinical event with a relative timestamp to appear after all absolute
    doctor‑note timestamps). Missing or unparsable timestamps are treated as
    invalid and placed **after** all valid events, triggering a warning later.
    """
    # Missing or unparsable timestamps are marked with kind ``3`` so they are
    # counted later for warnings and sorted after all valid events.
    if not value:
        return (3, 0.0, row_number)
    parsed = _parse_time(value.strip())
    if parsed is None:
        return (3, 0.0, row_number)

    # We need relative timestamps (kind 0) to sort **before** absolute ones
    # (kinds 1 and 2). Map them to a primary sort key where 0 = relative,
    # 1 = any absolute, and 2 = invalid (kind 3). The secondary ``secs`` orders
    # events within each category.
    kind, secs = parsed
    if kind == 0:
        primary = 0
    elif kind in (1, 2):
        primary = 1
    else:
        primary = 2
    return (primary, secs, row_number)


def _absolute_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    text = value.strip()
    if RELATIVE_TIME.fullmatch(text):
        return None
    return _parse_absolute(text)


def _epoch_seconds(value: str | None) -> float | None:
    """Absolute timestamp as sortable seconds.

    Naive timestamps are read as UTC so that a case mixing timezone-aware and
    timezone-naive records still yields a comparable age for every record.
    Relative (``Day 1, 14:00``) timestamps have no absolute position and return
    ``None``.
    """
    moment = _absolute_datetime(value)
    if moment is None:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.timestamp()


def _clean_value(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return None if pd.isna(value) else float(value)
    if isinstance(value, str) and NUMERIC_VALUE.fullmatch(value.strip()):
        return float(value.strip())
    return None


def _summary(details: dict[str, Any]) -> str:
    values = [f"{key}={value}" for key, value in details.items() if value is not None]
    return ", ".join(values) if values else "Record contains no populated values"


def _time_column(record: dict[str, Any]) -> str | None:
    for column in TIME_COLUMNS:
        if column in record:
            return column
    return None


def _measurements(record: dict[str, Any], time_column: str | None) -> list[tuple[str, float]]:
    """Extract ``(metric_name, numeric_value)`` pairs from a single record."""
    long_form_label = next(
        (
            record[key]
            for key in LONG_FORM_LABEL_KEYS
            if isinstance(record.get(key), str) and record[key].strip()
        ),
        None,
    )
    if long_form_label is not None and "value" in record:
        number = _as_float(record["value"])
        return [(long_form_label, number)] if number is not None else []

    pairs: list[tuple[str, float]] = []
    for key, value in record.items():
        if key == time_column:
            continue
        normalized = _normalize_key(key)
        if normalized in DESCRIPTIVE_KEYS:
            continue

        if "pressure" in normalized or normalized in ("bp", "blood_pressure"):
            pair = BLOOD_PRESSURE.fullmatch(value) if isinstance(value, str) else None
            if pair:
                pairs.append(("systolic_bp", float(pair.group(1))))
                pairs.append(("diastolic_bp", float(pair.group(2))))
                continue

        number = _as_float(value)
        if number is not None:
            pairs.append((str(key), number))

    return pairs


def _severity(value: float, reference: ReferenceRange, direction: str) -> str:
    if direction == "high":
        span = reference.high_critical - reference.high
        score = (value - reference.high) / span if span > 0 else 1.0
    else:
        span = reference.low - reference.low_critical
        score = (reference.low - value) / span if span > 0 else 1.0

    score = max(score, 0.0)
    if score >= 0.8:
        return "severe"
    if score >= 0.33:
        return "moderate"
    return "mild"


def _classify(value: float, reference: ReferenceRange) -> tuple[str, float, str]:
    if value > reference.high:
        return "high", round(value - reference.high, 4), _severity(value, reference, "high")
    if value < reference.low:
        return "low", round(reference.low - value, 4), _severity(value, reference, "low")
    return "normal", 0.0, "none"


def _reference_interval(text: Any) -> tuple[float | None, float | None] | None:
    """Parse a reference window written as ``59-104``, ``<5`` or ``>60``.

    An open-ended bound comes back as ``None`` on the unconstrained side.
    Returns ``None`` when the text does not describe a usable window at all.
    """
    if not isinstance(text, str):
        return None
    cleaned = text.strip().replace("\u2013", "-").replace("\u2014", "-")
    # ``<48 (target <58 in diabetes)`` — the first comparison is the real limit.
    first = cleaned.split("(")[0].strip()
    pair = REFERENCE_RANGE_PATTERN.match(first)
    if pair:
        return (float(pair.group("low")), float(pair.group("high")))
    upper = REFERENCE_UPPER_PATTERN.match(first)
    if upper:
        return (None, float(upper.group("high")))
    lower = REFERENCE_LOWER_PATTERN.match(first)
    if lower:
        return (float(lower.group("low")), None)
    return None


def _classify_bounds(
    value: float,
    low: float | None,
    high: float | None,
    low_critical: float | None = None,
    high_critical: float | None = None,
) -> tuple[str, float, str]:
    """Classify ``value`` against a window that may be open on either side."""
    if high is not None and value > high:
        span = (high_critical - high) if high_critical is not None and high_critical > high else None
        score = ((value - high) / span if span else 1.0)
        return "high", round(value - high, 4), _severity_from_score(score)
    if low is not None and value < low:
        span = (low - low_critical) if low_critical is not None and low_critical < low else None
        score = ((low - value) / span if span else 1.0)
        return "low", round(low - value, 4), _severity_from_score(score)
    return "normal", 0.0, "none"


def _severity_from_score(score: float) -> str:
    score = max(score, 0.0)
    if score >= 0.8:
        return "severe"
    if score >= 0.33:
        return "moderate"
    return "mild"


def _convert_units(
    canonical: str, value: float, unit: Any
) -> float:
    """Convert ``value`` into the unit ``REFERENCE_RANGES`` is written in."""
    if not isinstance(unit, str):
        return value
    target = REFERENCE_RANGES[canonical].unit.lower()
    lowered = unit.strip().lower()
    if not lowered or lowered == target:
        return value
    for suffix, factor in UNIT_CONVERSIONS.get(canonical, ()):
        if suffix in lowered:
            return value * factor
    return value


def _evaluate(
    record: dict[str, Any],
    source_file: str,
    occurred_at: str | None,
) -> list[tuple[str, Measurement]]:
    """Build measurements for every recognised, parseable value in a record.

    A metric the reference table does not know is still kept when the record
    states its own window: urea, LDH and phosphate are what make a
    rhabdomyolysis case legible, and dropping them loses real evidence.
    """
    time_column = _time_column(record)
    results: list[tuple[str, Measurement]] = []

    declared = next(
        (record[key] for key in REFERENCE_KEYS if record.get(key) not in (None, "")),
        None,
    )
    declared_unit = record.get("unit") or record.get("units")
    interval = _reference_interval(declared)

    for metric_name, value in _measurements(record, time_column):
        normalized = _normalize_key(metric_name)
        canonical = METRIC_ALIASES.get(normalized)

        if canonical is None:
            if interval is None or interval == (None, None):
                continue
            low, high = interval
            status, deviation, severity = _classify_bounds(value, low, high)
            results.append(
                (
                    normalized,
                    Measurement(
                        metric=normalized,
                        label=str(metric_name).strip(),
                        value=value,
                        unit=str(declared_unit).strip() if declared_unit else "",
                        status=status,
                        deviation=deviation,
                        severity=severity,
                        reference_range={"low": low, "high": high},
                        source_file=source_file,
                        occurred_at=occurred_at,
                    ),
                )
            )
            continue

        reference = REFERENCE_RANGES[canonical]
        # A record that states its own reference interval is the authority: the
        # bundled table cannot know every assay's unit or age band. The value and
        # the interval are then already in the same unit, so neither is rescaled.
        if interval is not None and interval != (None, None):
            low, high = interval
            status, deviation, severity = _classify_bounds(
                value, low, high,
                reference.low_critical if low is not None else None,
                reference.high_critical if high is not None else None,
            )
            unit = str(declared_unit).strip() if declared_unit else reference.unit
        else:
            value = _convert_units(canonical, value, declared_unit)
            low, high = reference.low, reference.high
            status, deviation, severity = _classify(value, reference)
            unit = reference.unit
        results.append(
            (
                normalized,
                Measurement(
                    metric=canonical,
                    label=reference.label,
                    value=value,
                    unit=unit,
                    status=status,
                    deviation=deviation,
                    severity=severity,
                    reference_range={"low": low, "high": high},
                    source_file=source_file,
                    occurred_at=occurred_at,
                ),
            )
        )

    return results


def _noise_reason(
    event: TimelineEvent,
    first_clinical_epoch: float | None,
) -> str | None:
    if event.event_type in CLINICAL_EVENT_TYPES:
        return None

    if not any(value is not None for value in event.details.values()):
        return "record has no populated values"

    if event.source_file not in PRESCRIPTION_FILES:
        return None

    medication = str(event.details.get("medication") or "").lower()
    if any(keyword in medication for keyword in SUPPLEMENT_KEYWORDS):
        return "routine supplement or supportive item without diagnostic signal"

    dispensed = _epoch_seconds(event.occurred_at)
    if dispensed is not None and first_clinical_epoch is not None:
        age_days = (first_clinical_epoch - dispensed) / 86400
        if age_days > STALE_PRESCRIPTION_DAYS:
            return (
                f"dispensed {age_days:.0f} days before the first clinical "
                "observation; treated as background medication history"
            )

    return None


def _read_csv_frame(source_path: Path) -> pd.DataFrame:
    """Read a CSV, falling back to delimiter sniffing for ``;`` and tab exports."""
    frame = pd.read_csv(source_path)
    if any(column in frame.columns for column in TIME_COLUMNS):
        return frame
    # A single unnamed column means the real delimiter was not a comma, which is
    # what Excel produces for European locales (``;``) and for TSV exports.
    if len(frame.columns) > 1 and not all(
        isinstance(column, str) and column.startswith("Unnamed")
        for column in frame.columns
    ):
        return frame
    for delimiter in (";", "\t", "|"):
        try:
            candidate = pd.read_csv(source_path, sep=delimiter)
        except (pd.errors.ParserError, pd.errors.EmptyDataError):
            continue
        if any(column in candidate.columns for column in TIME_COLUMNS):
            return candidate
    return frame


def _read_rows(
    source_path: Path, source_file: str, warnings: list[str]
) -> list[tuple[dict[str, Any] | None, str | None, int]]:
    """Return ``(details, occurred_at, source_row_number)`` per tabular record."""
    try:
        if source_file.endswith(".csv"):
            frame = _read_csv_frame(source_path)
            time_column = next(
                (column for column in TIME_COLUMNS if column in frame.columns), None
            )
            if time_column is None:
                warnings.append(
                    f"{source_file} has no recognised time column "
                    f"(expected one of: {', '.join(TIME_COLUMNS)})."
                )
                time_column = TIME_COLUMNS[0]
            records = frame.to_dict(orient="records")
        else:
            records = json.loads(source_path.read_text(encoding="utf-8"))
    except (
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        UnicodeDecodeError,
        json.JSONDecodeError,
    ) as exc:
        warnings.append(f"{source_file} could not be parsed: {exc}")
        return []

    if isinstance(records, dict):
        nested = records.get("results", records.get("labs"))
        records = nested if isinstance(nested, list) else [records]
    if not isinstance(records, list):
        warnings.append(
            f"{source_file} must contain a list of records, an object with a "
            "'results' list, or a single record object."
        )
        return []

    rows: list[tuple[dict[str, Any] | None, str | None, int]] = []
    for row_number, record in enumerate(records):
        if not isinstance(record, dict):
            warnings.append(f"{source_file} record {row_number + 1} is not an object.")
            continue
        time_column = _time_column(record)
        details = {
            str(key): _clean_value(value)
            for key, value in record.items()
            if key != time_column
        }
        raw_time = _clean_value(record.get(time_column)) if time_column else None
        rows.append(
            (details, str(raw_time) if raw_time is not None else None, row_number)
        )
    return rows


def load_case(case_dir: Path, case_id: str) -> CaseTimeline:
    """Parse one case directory into an ordered, annotated timeline."""
    events: list[tuple[tuple[int, float, int], TimelineEvent]] = []
    measurements: list[tuple[tuple[int, float, int], str, Measurement]] = []
    # ``(source_file, source_row)`` -> measurements taken from that record, so a
    # record later classified as noise can drop its readings instead of letting
    # them reach the reasoning module.
    per_record: dict[tuple[str, int], list[int]] = {}
    # Parallel to ``events``: which file record produced each event (``None`` for
    # free-text notes, which never carry measurements).
    event_records: list[tuple[str, int] | None] = []
    warnings: list[str] = []
    available_sources: list[str] = []
    missing_sources: list[str] = []

    for source_file in SOURCE_FILES:
        source_path = case_dir / source_file
        if not source_path.is_file():
            missing_sources.append(source_file)
            warnings.append(f"{source_file} is missing.")
            continue

        available_sources.append(source_file)
        if source_file in PRESCRIPTION_FILES or source_file.endswith((".csv", ".json")):
            rows = _read_rows(source_path, source_file, warnings)
            event_type = (
                "vitals"
                if source_file.endswith("vitals.csv")
                else "pharmacy"
                if source_file in PRESCRIPTION_FILES
                else "lab_result"
            )
            for details, occurred_at, source_row in rows:
                if details is None:
                    continue
                key = _time_key(occurred_at, source_row)
                events.append(
                    (
                        key,
                        TimelineEvent(
                            occurred_at=occurred_at,
                            source_file=source_file,
                            event_type=event_type,
                            summary=_summary(details),
                            details=details,
                        ),
                    )
                )
                indices = per_record.setdefault((source_file, source_row), [])
                for column, measurement in _evaluate(details, source_file, occurred_at):
                    indices.append(len(measurements))
                    measurements.append((key, column, measurement))
                event_records.append((source_file, source_row))
            continue

        try:
            lines = source_path.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError as exc:
            warnings.append(f"{source_file} could not be decoded as UTF-8: {exc}")
            continue

        # Two note layouts are in use: one record per line
        # (``Day 1, 08:10 | blurry vision``) and one record per ``===`` section
        # whose body runs over several lines, as the curated cases are written.
        sections: list[tuple[int, str | None, list[str]]] = []
        open_section = False
        for row_number, line in enumerate(lines):
            header = _NOTE_SECTION.match(line)
            if header:
                raw_time, _, _source = header.group(1).partition(" | ")
                occurred_at = (
                    raw_time.strip() if _parse_time(raw_time.strip()) else None
                )
                # A timestamped header is metadata; only the body is the note.
                # Without a timestamp the header is all the note has to identify it.
                body = [] if occurred_at else [header.group(1).strip()]
                sections.append((row_number, occurred_at, body))
                open_section = True
                continue
            if not line.strip():
                continue
            if open_section:
                sections[-1][2].append(line.strip())
                continue
            if " | " in line:
                raw_time, note = line.split(" | ", maxsplit=1)
                occurred_at = raw_time.strip() or None
            else:
                occurred_at, note = None, line.strip()
                warnings.append(
                    f"{source_file} line {row_number + 1} has no ' | ' timestamp separator."
                )
            sections.append((row_number, occurred_at, [note.strip()]))

        for row_number, occurred_at, body in sections:
            note = " ".join(part for part in body if part).strip()
            if not note:
                continue
            events.append(
                (
                    _time_key(occurred_at, row_number),
                    TimelineEvent(
                        occurred_at=occurred_at,
                        source_file=source_file,
                        event_type="doctor_note",
                        summary=note,
                        details={"note": note},
                    ),
                )
            )
            event_records.append(None)

    # Determine a base day (midnight UTC) from the earliest absolute timestamp.
    absolute_secs = [key[1] for key, _ in events if key[0] in (1, 2)]
    if absolute_secs:
        base_day = min(absolute_secs) // 86400 * 86400
    else:
        base_day = 0

    # Adjust relative timestamps (kind 0) to align with the absolute timeline.
    adjusted_events: list[tuple[tuple[int, float, int], TimelineEvent]] = []
    for key, event in events:
        kind, secs, row = key
        if kind == 0:  # relative
            secs = base_day + secs
        adjusted_events.append(((kind, secs, row), event))

    # Re‑compute warnings based on the original kinds.
    time_kinds = {key[0] for key, _ in adjusted_events if key[0] < 3}
    if 0 in time_kinds and (1 in time_kinds or 2 in time_kinds):
        warnings.append(
            "Relative case times and absolute timestamps are mixed; their ordering "
            "is not comparable."
        )
    if 1 in time_kinds:
        warnings.append(
            "Timezone is unspecified for one or more absolute timestamps; wall-clock "
            "ordering is used."
        )
    if 1 in time_kinds and 2 in time_kinds:
        warnings.append(
            "Timezone-aware and timezone-naive timestamps are mixed; their ordering "
            "is not comparable."
        )

    invalid_times = sum(1 for key, _ in adjusted_events if key[0] == 3)
    if invalid_times:
        warnings.append(
            f"{invalid_times} event(s) have missing or invalid timestamps and are "
            "listed last."
        )

    first_clinical_epoch = min(
        (
            epoch
            for _, event in adjusted_events
            if event.event_type in CLINICAL_EVENT_TYPES
            for epoch in [_epoch_seconds(event.occurred_at)]
            if epoch is not None
        ),
        default=None,
    )

    # Sorting must carry each event's originating record, otherwise noise
    # detection would be matched against the wrong row.
    # Use the adjusted seconds for ordering, placing invalid timestamps (kind 3)
    # at the end.
    def _sort_key(item: tuple[tuple[int, float, int], tuple[str, int] | None]):
        (kind, secs, row), _ = item[0]
        return (float('inf') if kind == 3 else secs, row)

    tagged = sorted(zip(adjusted_events, event_records), key=_sort_key)
    annotated = [
        (
            key,
            replace(event, noise_reason=_noise_reason(event, first_clinical_epoch)),
            record,
        )
        for (key, event), record in tagged
    ]

    noise = [event for _, event, _ in annotated if event.noise_reason]
    if noise:
        warnings.append(
            f"{len(noise)} record(s) classified as noise and excluded from the "
            "evidence chain: "
            + "; ".join(
                f"{event.source_file} @ {event.occurred_at or 'time unavailable'} "
                f"({event.noise_reason})"
                for event in noise
            )
        )

    # Drop readings taken from a noise record, so a supplement row that happens
    # to carry a numeric column cannot masquerade as a clinical anomaly.
    dropped: set[int] = set()
    for _, event, record in annotated:
        if record is not None and event.noise_reason:
            dropped.update(per_record.get(record, ()))
    measurements = [
        item for position, item in enumerate(measurements) if position not in dropped
    ]

    measurements.sort(key=lambda item: (item[0], SEVERITY_ORDER[item[2].severity]))
    return CaseTimeline(
        case_id=case_id,
        events=[event for _, event, _ in annotated],
        measurements=[measurement for _, _, measurement in measurements],
        available_sources=available_sources,
        missing_sources=missing_sources,
        warnings=warnings,
    )


def parse_case(case_dir: Path) -> dict[str, Any]:
    """Return the raw per-file view that ``backend.reasoning`` expects.

    ``load_case`` produces the correlated, aggregated timeline; the reasoning
    engine's compatibility entry point also accepts the older flat layout
    (``vitals`` / ``lab_results`` / ``pharmacy`` / ``doctor_notes``). Keeping both
    means either module can be driven directly, with no second parser.
    """
    data: dict[str, Any] = {}

    vitals_path = case_dir / "vitals.csv"
    if vitals_path.is_file():
        try:
            data["vitals"] = pd.read_csv(vitals_path).to_dict(orient="records")
        except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError):
            data["vitals"] = []

    lab_path = case_dir / "lab_results.json"
    if lab_path.is_file():
        try:
            data["lab_results"] = json.loads(lab_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            data["lab_results"] = []

    pharmacy_path = case_dir / "pharmacy_prescriptions.csv"
    if pharmacy_path.is_file():
        try:
            data["pharmacy"] = pd.read_csv(pharmacy_path).to_dict(orient="records")
        except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError):
            data["pharmacy"] = []

    notes_path = case_dir / "doctor_notes.txt"
    if notes_path.is_file():
        try:
            data["doctor_notes"] = notes_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            data["doctor_notes"] = ""

    return data
