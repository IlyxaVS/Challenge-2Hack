"""Loading and normalizing a clinical case into the reasoning payload.

The reasoning engine must work with two very different inputs:

1. Raw case files from ``data/case_N/`` (``vitals.csv``, ``lab_results.json``,
   ``pharmacy_prescriptions.csv``, ``doctor_notes.txt``) — used by the CLI and by
   the offline mode while Participant 2's correlator is still in flux.
2. The correlator's correlated JSON, produced by ``backend/correlator.py``.

Both are folded into one :class:`CasePayload`, so the prompt builders and the
heuristic engine never have to care where the numbers came from. Missing files
and ``NaN``/``null`` cells are tolerated on purpose: the plan promises ~70% noise
and gaps in the data.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

__all__ = [
    "CasePayload",
    "VitalSample",
    "LabFinding",
    "Prescription",
    "load_case",
    "locate_case_dir",
    "note_stamp",
    "clean_note_text",
    "note_clauses",
    "clause_for",
    "CASE_FILE_NAMES",
    "DEFAULT_DATA_DIR",
]

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CASE_FILE_NAMES: Tuple[str, ...] = (
    "vitals.csv",
    "lab_results.json",
    "pharmacy_prescriptions.csv",
    "doctor_notes.txt",
)

_MISSING = {"", "na", "n/a", "nan", "null", "none", "-", "--", "?", "unknown", "missing"}
_NUMBER_RE = re.compile(r"-?\d+(?:[.,]\d+)?")


# --------------------------------------------------------------------------- #
# value helpers
# --------------------------------------------------------------------------- #
def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    text = str(value).strip().lower()
    return text in _MISSING


def _clean(value: Any) -> str:
    return "" if _is_missing(value) else str(value).strip()


def to_float(value: Any) -> Optional[float]:
    """Parse a number out of messy clinical text ("132 bpm" -> 132.0)."""
    if _is_missing(value):
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    match = _NUMBER_RE.search(str(value))
    if not match:
        return None
    try:
        return float(match.group(0).replace(",", "."))
    except ValueError:
        return None


def _row_get(row: Mapping[str, Any], *names: str) -> Any:
    """Case/spacing-insensitive column lookup (CSV headers are inconsistent)."""
    normalized = {
        re.sub(r"[^a-z0-9]", "", str(key).lower()): value for key, value in row.items()
    }
    for name in names:
        key = re.sub(r"[^a-z0-9]", "", name.lower())
        if key in normalized and not _is_missing(normalized[key]):
            return normalized[key]
    for name in names:
        key = re.sub(r"[^a-z0-9]", "", name.lower())
        if key in normalized:
            return normalized[key]
    return None


def _read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    rows: List[Dict[str, str]] = []
    header: Optional[List[str]] = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        cells = _split_csv_line(line)
        if header is None:
            header = [cell.strip() for cell in cells]
            continue
        if len(cells) < len(header):
            cells = cells + [""] * (len(header) - len(cells))
        rows.append(dict(zip(header, cells)))
    return rows


def _split_csv_line(line: str) -> List[str]:
    cells: List[str] = []
    current: List[str] = []
    in_quotes = False
    for char in line:
        if char == '"':
            in_quotes = not in_quotes
            continue
        if char == "," and not in_quotes:
            cells.append("".join(current))
            current = []
            continue
        current.append(char)
    cells.append("".join(current))
    return [cell.strip() for cell in cells]


# --------------------------------------------------------------------------- #
# structured records
# --------------------------------------------------------------------------- #
@dataclass
class VitalSample:
    timestamp: str = ""
    pulse: Optional[float] = None
    systolic: Optional[float] = None
    diastolic: Optional[float] = None
    temperature: Optional[float] = None
    spo2: Optional[float] = None
    respiratory_rate: Optional[float] = None
    extra: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {"timestamp": self.timestamp}
        for key in ("pulse", "systolic", "diastolic", "temperature", "spo2",
                    "respiratory_rate"):
            value = getattr(self, key)
            if value is not None:
                data[key] = value
        data.update({k: v for k, v in self.extra.items() if v})
        return data

    def describe(self) -> str:
        bits: List[str] = []
        if self.timestamp:
            bits.append(self.timestamp)
        if self.pulse is not None:
            bits.append(f"HR {self.pulse:g}")
        if self.systolic is not None and self.diastolic is not None:
            bits.append(f"BP {self.systolic:g}/{self.diastolic:g}")
        elif self.systolic is not None:
            bits.append(f"SBP {self.systolic:g}")
        if self.temperature is not None:
            bits.append(f"T {self.temperature:g}C")
        if self.spo2 is not None:
            bits.append(f"SpO2 {self.spo2:g}%")
        if self.respiratory_rate is not None:
            bits.append(f"RR {self.respiratory_rate:g}")
        for key, value in self.extra.items():
            if value:
                bits.append(f"{key} {value}")
        return ", ".join(bits)


@dataclass
class LabFinding:
    name: str
    value: str = ""
    numeric: Optional[float] = None
    unit: str = ""
    reference: str = ""
    flag: str = ""
    category: str = ""
    timestamp: str = ""

    @property
    def is_abnormal(self) -> bool:
        flag = self.flag.strip().lower()
        if flag:
            if flag in {"normal", "neg", "negative", "wnl", "within normal"}:
                return False
            if flag in {"high", "low", "critical", "abnormal", "h", "l", "positive",
                        "pos", "borderline", "elevated", "decreased"}:
                return True
        if self.numeric is not None:
            low, high = _reference_bounds(self.reference)
            if low is not None and self.numeric < low:
                return True
            if high is not None and self.numeric > high:
                return True
        return False

    def describe(self) -> str:
        pieces = [f"{self.name}: {self.value}{(' ' + self.unit) if self.unit else ''}".strip()]
        if self.reference:
            pieces.append(f"(ref {self.reference})")
        if self.flag:
            pieces.append(f"[{self.flag}]")
        return " ".join(pieces)


def _reference_bounds(reference: str) -> Tuple[Optional[float], Optional[float]]:
    """Parse a reference range.

    The numbers must be read unsigned: in ``"7-45"`` the separator hyphen is not a
    minus sign, and treating it as one silently turns every normal result abnormal.
    """
    if not reference:
        return None, None
    numbers = [
        float(match.group(0).replace(",", "."))
        for match in re.finditer(r"\d+(?:[.,]\d+)?", reference)
    ]
    if len(numbers) >= 2:
        return min(numbers[0], numbers[1]), max(numbers[0], numbers[1])
    if len(numbers) == 1 and re.search(r"(<|≤|up to|до|до\s)", reference):
        return None, numbers[0]
    if len(numbers) == 1 and re.search(r"(>|≥)", reference):
        return numbers[0], None
    return None, None


@dataclass
class Prescription:
    timestamp: str = ""
    drug: str = ""
    dose: str = ""
    route: str = ""
    prescriber: str = ""
    source: str = ""
    action: str = ""
    note: str = ""

    def describe(self) -> str:
        bits = [bit for bit in (self.timestamp, self.drug, self.dose, self.route,
                                self.source, self.action, self.note) if bit]
        return " | ".join(bits)

    def summary(self) -> str:
        """Readable prose for citation bodies; ``describe`` stays the CSV row."""
        bits = [bit for bit in (self.drug, self.dose, self.route) if bit]
        text = ", ".join(bits)
        if self.prescriber:
            text += f", prescribed by {self.prescriber}"
        elif self.source:
            text += f", {self.source}"
        if self.action:
            text += f", {self.action}"
        if self.note:
            text += f" ({self.note})"
        return text


# --------------------------------------------------------------------------- #
# the payload
# --------------------------------------------------------------------------- #
@dataclass
class CasePayload:
    """Everything the reasoning engine is allowed to know about a patient."""

    patient_id: str = "UNKNOWN"
    demographics: str = ""
    vitals: List[VitalSample] = field(default_factory=list)
    labs: List[LabFinding] = field(default_factory=list)
    prescriptions: List[Prescription] = field(default_factory=list)
    doctor_notes: str = ""
    complaints: List[str] = field(default_factory=list)
    symptoms: List[str] = field(default_factory=list)
    raw_labs: Dict[str, Any] = field(default_factory=dict)
    source_files: List[str] = field(default_factory=list)
    correlator_notes: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    # -- derived views ---------------------------------------------------- #
    def triage_vitals(self) -> Dict[str, Any]:
        """Baseline vs. extreme vitals — the shape the "intuitive" step needs."""
        pulses = [v for v in (s.pulse for s in self.vitals) if v is not None]
        temps = [v for v in (s.temperature for s in self.vitals) if v is not None]
        sbp = [v for v in (s.systolic for s in self.vitals) if v is not None]

        baseline_pulse = pulses[0] if pulses else None
        peak_pulse = max(pulses) if pulses else None
        baseline_temp = temps[0] if temps else None
        peak_temp = max(temps) if temps else None

        return {
            "baseline_pulse": baseline_pulse,
            "peak_pulse": peak_pulse,
            "pulse_delta": (
                peak_pulse - baseline_pulse
                if baseline_pulse is not None and peak_pulse is not None
                else None
            ),
            "baseline_temp": baseline_temp,
            "peak_temp": peak_temp,
            "min_sbp": min(sbp) if sbp else None,
            "max_sbp": max(sbp) if sbp else None,
            "has_fever": peak_temp is not None and peak_temp >= 38.0,
            "has_tachycardia": peak_pulse is not None and peak_pulse > 100,
            "has_bradycardia": peak_pulse is not None and peak_pulse < 60,
        }

    def abnormal_labs(self) -> List[LabFinding]:
        return [lab for lab in self.labs if lab.is_abnormal]

    def find_lab(self, *keywords: str) -> Optional[LabFinding]:
        for lab in self.labs:
            name = lab.name.lower()
            if any(keyword.lower() in name for keyword in keywords):
                return lab
        return None

    def find_prescriptions(self, *keywords: str) -> List[Prescription]:
        matches: List[Prescription] = []
        for item in self.prescriptions:
            haystack = " ".join(
                (item.drug, item.dose, item.note, item.prescriber, item.route)
            ).lower()
            if any(keyword.lower() in haystack for keyword in keywords):
                matches.append(item)
        return matches

    def vitals_timeline(self, limit: int = 60) -> str:
        """The WHOLE course: every reading if short, else one min-max line per day."""
        if not self.vitals:
            return "(no vitals recorded)"
        samples = self.vitals
        if len(samples) <= limit:
            lines = [f"- {sample.describe()}" for sample in samples]
        else:
            def _rng(values):
                values = [v for v in values if v is not None]
                if not values:
                    return None
                lo, hi = min(values), max(values)
                return f"{lo:g}" if lo == hi else f"{lo:g}-{hi:g}"

            days: Dict[str, list] = {}
            for sample in samples:
                days.setdefault((sample.timestamp or "")[:10], []).append(sample)
            lines = []
            for day, group in days.items():
                bits = []
                for label, attr in (("HR", "pulse"), ("SBP", "systolic"),
                                    ("DBP", "diastolic"), ("T", "temperature")):
                    text = _rng([getattr(s, attr) for s in group])
                    if text:
                        bits.append(f"{label} {text}")
                lines.append(f"- {day} ({len(group)} readings): " + ", ".join(bits))
        peaks = []
        for label, attr in (("HR", "pulse"), ("SBP", "systolic"), ("T", "temperature")):
            valid = [s for s in samples if getattr(s, attr) is not None]
            if valid:
                top = max(valid, key=lambda s: getattr(s, attr))
                peaks.append(f"{label} {getattr(top, attr):g} at {top.timestamp}")
        if peaks:
            lines.append("- PEAKS over the whole record: " + "; ".join(peaks))
        return "\n".join(lines)

    def lab_summary(self, only_abnormal: bool = False, limit: int = 60) -> str:
        source = self.abnormal_labs() if only_abnormal else self.labs
        if not source:
            return "(no lab results recorded)" if not only_abnormal else (
                "(no abnormal lab results)"
            )
        return "\n".join(
            f"- [{lab.timestamp}] {lab.describe()}" if lab.timestamp else f"- {lab.describe()}"
            for lab in source[:limit]
        )

    def prescription_summary(self, limit: int = 30) -> str:
        if not self.prescriptions:
            return "(no prescriptions or pharmacy purchases recorded)"
        return "\n".join(f"- {item.describe()}" for item in self.prescriptions[:limit])

    def notes_summary(self, limit: int = 9000) -> str:
        text = self.doctor_notes.strip()
        if not text:
            return "(no clinical notes recorded)"
        return text[:limit]

    def vitals_csv(self) -> str:
        if not self.vitals:
            return "timestamp,pulse,systolic,diastolic,temperature\n"
        lines = ["timestamp,pulse,systolic,diastolic,temperature"]
        for sample in self.vitals:
            lines.append(
                ",".join(
                    [
                        sample.timestamp,
                        _num(sample.pulse),
                        _num(sample.systolic),
                        _num(sample.diastolic),
                        _num(sample.temperature),
                    ]
                )
            )
        return "\n".join(lines)

    def has_any_data(self) -> bool:
        return bool(
            self.vitals or self.labs or self.prescriptions or self.doctor_notes.strip()
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "patient_id": self.patient_id,
            "demographics": self.demographics,
            "vitals": [sample.to_dict() for sample in self.vitals],
            "labs": [
                {
                    "name": lab.name,
                    "value": lab.value,
                    "unit": lab.unit,
                    "reference": lab.reference,
                    "flag": lab.flag,
                    "abnormal": lab.is_abnormal,
                }
                for lab in self.labs
            ],
            "prescriptions": [
                {
                    "timestamp": item.timestamp,
                    "drug": item.drug,
                    "dose": item.dose,
                    "route": item.route,
                    "prescriber": item.prescriber,
                    "source": item.source,
                    "note": item.note,
                }
                for item in self.prescriptions
            ],
            "doctor_notes": self.doctor_notes,
            "complaints": list(self.complaints),
            "symptoms": list(self.symptoms),
            "source_files": list(self.source_files),
        }


def _num(value: Optional[float]) -> str:
    if value is None:
        return ""
    return f"{value:g}"


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
def locate_case_dir(case: Any, data_dir: Optional[Path] = None) -> Optional[Path]:
    """Resolve ``case`` (id, folder name, or path) to an existing case folder."""
    root = Path(data_dir) if data_dir else DEFAULT_DATA_DIR

    if isinstance(case, (str, Path)):
        as_path = Path(case)
        if as_path.is_dir():
            return as_path
        if not as_path.is_absolute() and (root / as_path).is_dir():
            return root / as_path

    name = str(case).strip()
    if not name:
        return None

    candidates: List[Path] = []
    if root.is_dir():
        candidates.extend(child for child in sorted(root.iterdir()) if child.is_dir())
    candidates.extend([root / name, root / name.lower(), root / name.upper()])

    variants = {
        name,
        name.lower(),
        name.upper(),
        name.replace("_", "").replace("-", "").lower(),
    }
    digits = re.sub(r"\D", "", name)
    if digits:
        variants.update({digits, f"case_{digits}", f"case{digits}", f"case-{digits}"})

    for candidate in candidates:
        key = candidate.name.lower().replace("_", "").replace("-", "")
        for variant in variants:
            normalized = variant.lower().replace("_", "").replace("-", "")
            if candidate.name.lower() == variant.lower() or key == normalized:
                return candidate
    return None


def load_case(
    case: Any,
    *,
    data_dir: Optional[Path] = None,
    payload: Optional[Mapping[str, Any]] = None,
) -> CasePayload:
    """Build a :class:`CasePayload` from a case folder and/or correlator JSON.

    ``case`` may be a case id (``"case_1"``), a path to a case folder, or ``None``
    when only ``payload`` is available. Precedence: explicit ``payload`` values
    win, case files fill whatever the payload does not provide.
    """
    case_dir = locate_case_dir(case, data_dir) if case is not None else None

    if case_dir is not None:
        result = _load_from_files(case_dir)
    else:
        label = str(case) if case is not None else "case"
        result = CasePayload(patient_id=label)

    if payload:
        _merge_payload(result, payload)
    return result


def _load_from_files(case_dir: Path) -> CasePayload:
    patient_id = _derive_patient_id(case_dir)
    payload = CasePayload(patient_id=patient_id)

    vitals_path = case_dir / "vitals.csv"
    for row in _read_csv(vitals_path):
        sample = VitalSample(
            timestamp=_clean(
                _row_get(row, "timestamp", "time", "datetime", "date", "hour", "occurred_at")
            ),
            pulse=to_float(
                _row_get(row, "pulse", "hr", "heart_rate", "heartrate", "heart_rate_bpm")
            ),
            systolic=to_float(
                _row_get(row, "systolic", "sbp", "systolic_bp", "bp_systolic", "bp")
            ),
            diastolic=to_float(_row_get(row, "diastolic", "dbp", "diastolic_bp")),
            temperature=to_float(
                _row_get(row, "temperature", "temp", "body_temperature", "t", "temperature_c")
            ),
            spo2=to_float(
                _row_get(
                    row,
                    "spo2",
                    "oxygen",
                    "sat",
                    "saturation",
                    "oxygen_saturation_pct",
                    "oxygen_saturation",
                )
            ),
            respiratory_rate=to_float(
                _row_get(row, "respiratory_rate", "rr", "resp", "respiratory_rate_bpm")
            ),
        )
        if sample.systolic is None or sample.diastolic is None:
            # A combined ``118/76`` cell is the only BP some cases record.
            text = str(
                _row_get(row, "bp", "blood_pressure", "blood_pressure_mmhg") or ""
            )
            if "/" in text:
                left, _, right = text.partition("/")
                sample.systolic = sample.systolic or to_float(left)
                sample.diastolic = sample.diastolic or to_float(right)
        known = {"timestamp", "pulse", "hr", "heart_rate", "heartrate", "systolic",
                 "sbp", "diastolic", "dbp", "temperature", "temp", "spo2", "bp",
                 "blood_pressure", "respiratory_rate", "rr", "resp", "time",
                 "datetime", "date", "hour", "oxygen", "sat", "saturation",
                 "systolic_bp", "bp_systolic", "diastolic_bp", "body_temperature",
                 "occurred_at", "heart_rate_bpm", "temperature_c",
                 "oxygen_saturation_pct", "oxygen_saturation",
                 "blood_pressure_mmhg", "respiratory_rate_bpm"}
        for key, value in row.items():
            if re.sub(r"[^a-z0-9]", "", key.lower()) not in known and not _is_missing(value):
                sample.extra[key.strip()] = str(value).strip()
        if sample.describe():
            payload.vitals.append(sample)
    if vitals_path.exists():
        payload.source_files.append(vitals_path.name)

    labs_path = case_dir / "lab_results.json"
    if labs_path.exists():
        payload.source_files.append(labs_path.name)
        try:
            raw = json.loads(labs_path.read_text(encoding="utf-8-sig", errors="replace"))
        except (json.JSONDecodeError, OSError):
            raw = {}
        payload.raw_labs = raw if isinstance(raw, dict) else {"results": raw}
        payload.labs = _parse_labs(payload.raw_labs)
        for key in ("demographics", "patient", "patient_info", "summary", "age", "sex"):
            value = payload.raw_labs.get(key)
            if isinstance(value, str) and value.strip():
                payload.demographics = payload.demographics or value.strip()

    pharm_path = case_dir / "pharmacy_prescriptions.csv"
    if pharm_path.exists():
        payload.source_files.append(pharm_path.name)
        for row in _read_csv(pharm_path):
            item = Prescription(
                timestamp=_clean(
                    _row_get(row, "timestamp", "date", "time", "datetime", "day")
                ),
                drug=_clean(
                    _row_get(row, "drug", "medication", "medicine", "drug_name",
                             "prescribed_drug", "name", "item")
                ),
                dose=_clean(_row_get(row, "dose", "dosage", "strength", "amount")),
                route=_clean(_row_get(row, "route", "form", "administration")),
                prescriber=_clean(
                    _row_get(row, "prescriber", "doctor", "prescribed_by", "physician")
                ),
                source=_clean(
                    _row_get(row, "source", "pharmacy", "purchased_at", "vendor", "shop")
                ),
                action=_clean(_row_get(row, "action", "event", "type", "status")),
                note=_clean(_row_get(row, "note", "notes", "comment", "reason",
                                     "indication")),
            )
            if item.drug or item.note:
                payload.prescriptions.append(item)

    notes_path = case_dir / "doctor_notes.txt"
    if notes_path.exists():
        payload.source_files.append(notes_path.name)
        text = notes_path.read_text(encoding="utf-8-sig", errors="replace")
        payload.doctor_notes = text.strip()

    meta_path = case_dir / "case.json"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8-sig", errors="replace"))
        except (json.JSONDecodeError, OSError):
            meta = {}
        if isinstance(meta, dict):
            payload.metadata.update(meta)
            payload.demographics = payload.demographics or _clean(
                meta.get("demographics") or meta.get("patient_summary")
            )

    _extract_complaints(payload)
    return payload


def _derive_patient_id(case_dir: Path) -> str:
    meta_path = case_dir / "case.json"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8-sig", errors="replace"))
            if isinstance(meta, dict):
                for key in ("patient_id", "case_id", "id"):
                    value = _clean(meta.get(key))
                    if value:
                        return value
        except (json.JSONDecodeError, OSError):
            pass
    return case_dir.name.upper() if case_dir.name.lower().startswith("case") else case_dir.name


def _derive_patient_id_from_name(name: str) -> str:
    """Apply the same case-id convention the folder loader uses."""
    return name.upper() if name.lower().startswith("case") else name


_COMPLAINT_MARKERS = (
    "скарг", "complaint", "complains", "presented with", "presents with",
    "reports", "chief complaint", "symptoms", "symptom",
)

#: Lines that describe the doctor's reasoning or the chart, never the patient's
#: own account. Treating them as complaints put "viral upper respiratory
#: infection" into the summary as if the patient had said it.
_NON_COMPLAINT_LABELS = frozenset(
    {
        "impression", "assessment", "diagnosis", "plan", "laboratory", "lab",
        "lab results", "laboratory result", "medication", "medication reconciliation",
        "objective", "neurological exam", "physical exam", "exam", "vitals",
        "administrative", "imaging", "ecg", "ekg", "differential", "враження",
        "діагноз", "план", "об'єктивно", "лабораторія",
    }
)


def _extract_complaints(payload: CasePayload) -> None:
    """Pull free-text complaints/symptoms out of ``doctor_notes``."""
    if not payload.doctor_notes:
        return
    complaints: List[str] = []
    symptoms: List[str] = []
    for raw_line in payload.doctor_notes.splitlines():
        line = raw_line.strip(" -•*\t")
        if not line or line.startswith("#"):
            continue
        lowered = line.lower()
        label = _note_label(line)
        if label in _NON_COMPLAINT_LABELS:
            continue
        if any(marker in lowered for marker in _COMPLAINT_MARKERS):
            complaints.append(line)
        if ":" in line and label in {
            "symptom", "symptoms", "signs", "objective", "subjective", "complaints",
            "скарги", "симптоми", "об'єктивно", "суб'єктивно",
        }:
            tail = line.split(":", 1)[1]
            symptoms.extend(
                part.strip() for part in re.split(r"[;,]", tail) if part.strip()
            )
    payload.complaints = complaints[:8]
    payload.symptoms = symptoms[:12]


#: A leading timestamp before a note label: "Day 2 10:00 — " / "Week 4 Thu - ".
_NOTE_STAMP_RE = re.compile(
    r"^\s*(?:"
    r"(?:(?:day|week|month|year|день|доба|тиждень|місяць)\s*[-+]?\d+"
    r"(?:\s+[A-Za-zА-Яа-яіїєґ]{2,10})?(?:,?\s+\d{1,2}[:.]\d{2})?)"
    r"|(?:\d{4}-\d{2}-\d{2}(?:\s+\d{1,2}[:.]\d{2})?)"
    r"|(?:\d{1,2}[:.]\d{2})"
    r")\s*[—–:-]\s*",
    re.IGNORECASE,
)


def _note_label(line: str) -> str:
    """The ``"Complaint:"``-style label of a note line, lowercased.

    Timestamps are stripped first, otherwise "Day 2 10:00 — Objective: ..." would
    report its label as "day 2 10" and slip past the label filters.
    """
    text = _NOTE_STAMP_RE.sub("", line.strip())
    if ":" not in text:
        return ""
    return text.split(":", 1)[0].strip().lower()


def note_stamp(line: str) -> str:
    """The leading timestamp of a note line, without its separator.

    Handles every stamp style the case files use: ``Day 2 10:00``, ``Week 4 Thu``,
    ``Month -6``, ``2024-03-11 09:15`` and a bare ``09:30``.
    """
    match = _NOTE_STAMP_RE.match(line.strip())
    if not match:
        return ""
    return match.group(0).strip().rstrip("—–:-").strip()


#: Non-clinical note headings whose lines are administrative noise.
NOTE_LABEL_RE = re.compile(
    r"^(?:chief\s+complaints?|complaints?|subjective|objective|symptoms?|"
    r"physical\s+exam|impression|plan|assessment|neurological\s+exam|"
    r"medication\s+reconciliation|laboratory|vital\s+signs|"
    r"скарги|жалобы|об'?єктивно|суб'?єктивно)\s*:\s*",
    re.IGNORECASE,
)

#: A parenthesised time that merely repeats the line's own stamp.
_TRAILING_STAMP_RE = re.compile(
    r"\s*\((?:"
    r"(?:day|week|month|year|день|доба|тиждень|місяць)\s*[-+]?\d+[^)]*"
    r"|\d{4}-\d{2}-\d{2}[^)]*"
    r"|\d{1,2}[:.]\d{2}[^)]*"
    r")\)\s*$",
    re.IGNORECASE,
)


def clean_note_text(text: str) -> str:
    """Tidy a raw note line into a quotable clinical finding.

    Removes the leading stamp (the citation frame already carries it), any
    ``"Subjective:"``-style heading, a redundant trailing time, and the source tag.
    """
    cleaned = re.sub(r"\s*\[[^\]]*\]\s*$", "", text.strip())
    cleaned = _NOTE_STAMP_RE.sub("", cleaned.lstrip("-*• "))
    cleaned = NOTE_LABEL_RE.sub("", cleaned)
    cleaned = re.sub(
        r"^(?:the\s+)?patient\s+(?:reports?|complains?\s+of|mentions)\s+",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = _TRAILING_STAMP_RE.sub("", cleaned)
    return cleaned.strip(" .;—–-")


#: Sentence terminators, but not the dot inside "1.2 mg/dL" or a decimal.
_SENTENCE_END_RE = re.compile(r"(?<=[a-z\)\]])\s*\.\s+(?=[A-ZА-ЯІЇЄҐ])")


def note_clauses(text: str) -> List[str]:
    """Split free-text notes into the shortest quotable clinical statements.

    A note file may be a tidy list of timestamped observations or — as the shared
    team fixtures are — a single free-text paragraph. Quoting the whole paragraph
    for every finding makes the evidence chain cite the same run-on sentence
    several times, so a citation has to name the clause that actually carries the
    finding. Commas are *not* split on: "weakness, muscle pain, and dark urine"
    is one statement, and cutting it mid-list would misquote the record.
    """
    clauses: List[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        for sentence in _SENTENCE_END_RE.split(stripped):
            for part in re.split(r";\s+", sentence):
                cleaned = part.strip(" .;—–-")
                if cleaned:
                    clauses.append(cleaned)
    return clauses


def clause_for(text: str, keyword: str) -> str:
    """The clause of ``text`` containing ``keyword``, else the shortest line.

    Splitting on sentence boundaries keeps a citation honest: it quotes the
    observation that was actually recorded, not the whole note.
    """
    needle = (keyword or "").lower()
    clauses = note_clauses(text)
    if needle:
        for clause in clauses:
            if needle in clause.lower():
                return clause
    return clauses[0] if clauses else text.strip()


def _parse_labs(raw: Any) -> List[LabFinding]:
    """Flatten the many plausible ``lab_results.json`` layouts into findings."""
    findings: List[LabFinding] = []

    def add(name: str, value: Any, unit: str = "", reference: str = "",
            flag: str = "", category: str = "", timestamp: str = "") -> None:
        if _is_missing(value) and not unit and not reference:
            return
        findings.append(
            LabFinding(
                name=name.strip(),
                value=_clean(value),
                numeric=to_float(value),
                unit=_clean(unit),
                reference=_clean(reference),
                flag=_clean(flag),
                category=_clean(category),
                timestamp=_clean(timestamp),
            )
        )

    def walk(node: Any, prefix: str = "", category: str = "") -> None:
        # A list of findings ({"results": [{...}, {...}]}) is a very common shape
        # and must be walked, not skipped: iterating only mappings silently drops
        # every lab in the file.
        if isinstance(node, list):
            for item in node:
                walk(item, prefix, category)
            return
        if isinstance(node, Mapping):
            looks_like_finding = any(
                key in node
                for key in ("value", "result", "val", "flag", "reference",
                            "ref_range", "reference_range", "unit", "units")
            )
            if looks_like_finding and ("value" in node or "result" in node or "val" in node):
                add(
                    name=_clean(node.get("name") or node.get("test") or node.get("analyte") or prefix) or prefix,
                    value=node.get("value", node.get("result", node.get("val"))),
                    unit=_clean(node.get("unit") or node.get("units")),
                    reference=_clean(
                        node.get("reference") or node.get("ref_range")
                        or node.get("reference_range") or node.get("normal")
                        or node.get("range")
                    ),
                    flag=_clean(node.get("flag") or node.get("status") or node.get("interpretation")),
                    category=category or _clean(node.get("category") or node.get("panel")),
                    timestamp=_clean(node.get("timestamp") or node.get("time") or node.get("date")),
                )
                return
            for key, value in node.items():
                key_text = str(key)
                if key_text.lower() in {"results", "tests", "labs", "panels",
                                        "laboratory", "lab_results", "data"}:
                    walk(value, prefix, category)
                elif isinstance(value, (Mapping, list)):
                    walk(value, key_text, category or key_text)
                elif _looks_like_lab_key(key_text):
                    label = f"{prefix} {key_text}".strip() if prefix else key_text
                    add(label, value, category=category)

    def _looks_like_lab_key(key: str) -> bool:
        lowered = key.lower()
        if lowered in {"name", "unit", "units", "reference", "ref", "note", "notes",
                       "comment", "category", "panel", "date", "timestamp", "lab",
                       "source", "flag", "status"}:
            return False
        return True

    walk(raw)

    seen = set()
    unique: List[LabFinding] = []
    for finding in findings:
        key = (finding.name.lower(), finding.value, finding.timestamp)
        if key in seen or not finding.name:
            continue
        seen.add(key)
        unique.append(finding)
    return unique


_PAYLOAD_ALIASES: Dict[str, Tuple[str, ...]] = {
    "patient_id": ("patient_id", "patientId", "case_id", "caseId", "id"),
    "demographics": ("demographics", "patient", "patient_info", "patient_summary"),
    "doctor_notes": ("doctor_notes", "notes", "clinical_notes", "doctorNotes"),
}


def _merge_payload(target: CasePayload, payload: Mapping[str, Any]) -> None:
    """Fold a correlator JSON payload into an existing payload (files win on gaps)."""
    for key, aliases in _PAYLOAD_ALIASES.items():
        for alias in aliases:
            value = payload.get(alias)
            if isinstance(value, str) and value.strip():
                if key == "patient_id" and target.patient_id.upper() not in {"", "UNKNOWN", "CASE"}:
                    break
                if key == "patient_id":
                    # Mirror ``_derive_patient_id`` so a payload-only diagnosis
                    # reports the same id as the folder-backed one.
                    value = _derive_patient_id_from_name(value.strip())
                setattr(target, key, value.strip())
                break

    vitals = payload.get("vitals")
    if isinstance(vitals, list) and not target.vitals:
        target.vitals = [_vital_from_mapping(item) for item in vitals if isinstance(item, Mapping)]

    labs = payload.get("labs") or payload.get("lab_results")
    if labs is not None and not target.labs:
        target.labs = _parse_labs(labs if not isinstance(labs, str) else {"results": labs})

    scripts = payload.get("prescriptions") or payload.get("pharmacy_prescriptions")
    if isinstance(scripts, list) and not target.prescriptions:
        target.prescriptions = [
            _prescription_from_mapping(item) for item in scripts if isinstance(item, Mapping)
        ]

    for key in ("complaints", "symptoms"):
        value = payload.get(key)
        if isinstance(value, list) and not getattr(target, key):
            setattr(target, key, [_clean(item) for item in value if _clean(item)])

    notes = payload.get("correlator_notes") or payload.get("notes_summary") or payload.get("insights")
    if isinstance(notes, list):
        target.correlator_notes = [_clean(item) for item in notes if _clean(item)]
    elif isinstance(notes, str) and notes.strip():
        target.correlator_notes = [notes.strip()]

    if isinstance(payload.get("metadata"), Mapping):
        target.metadata.update(payload["metadata"])


def _vital_from_mapping(item: Mapping[str, Any]) -> VitalSample:
    return VitalSample(
        timestamp=_clean(_row_get(item, "timestamp", "time", "datetime", "hour")),
        pulse=to_float(_row_get(item, "pulse", "hr", "heart_rate")),
        systolic=to_float(_row_get(item, "systolic", "sbp", "bp_systolic")),
        diastolic=to_float(_row_get(item, "diastolic", "dbp")),
        temperature=to_float(_row_get(item, "temperature", "temp")),
        spo2=to_float(_row_get(item, "spo2", "oxygen")),
        respiratory_rate=to_float(_row_get(item, "respiratory_rate", "rr")),
    )


def _prescription_from_mapping(item: Mapping[str, Any]) -> Prescription:
    return Prescription(
        timestamp=_clean(_row_get(item, "timestamp", "date", "time", "day")),
        drug=_clean(_row_get(item, "drug", "medication", "medicine", "name")),
        dose=_clean(_row_get(item, "dose", "dosage", "strength")),
        route=_clean(_row_get(item, "route", "form")),
        prescriber=_clean(_row_get(item, "prescriber", "doctor", "prescribed_by")),
        source=_clean(_row_get(item, "source", "pharmacy")),
        action=_clean(_row_get(item, "action", "event", "type")),
        note=_clean(_row_get(item, "note", "notes", "reason", "indication")),
    )


def parse_time(value: str) -> Optional[datetime]:
    """Lenient timestamp parser used to order the evidence chain."""
    if not value:
        return None
    text = value.strip()
    for fmt in (
        "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M",
        "%d.%m.%Y %H:%M", "%d/%m/%Y %H:%M", "%Y-%m-%d", "%d.%m.%Y", "%d/%m/%Y",
        "%H:%M",
    ):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None
