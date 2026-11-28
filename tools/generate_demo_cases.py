"""Generate the three demo cases described in the team plan (seed data for dev).

Case data is owned by Participant 2; this tool exists so the reasoning engine and
the frontend can be built and tested before that curated dataset lands. It writes
realistic-but-synthetic files with the promised ~30% signal / ~70% noise and gaps,
so the engine cannot accidentally rely on clean inputs.

    python -m tools.generate_demo_cases            # write data/case_1..3
    python -m tools.generate_demo_cases --force    # overwrite existing folders

Output per case: vitals.csv, lab_results.json, pharmacy_prescriptions.csv,
doctor_notes.txt, case.json (metadata only — never the answer).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

__all__ = ["CASES", "generate_case", "main"]

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

NOISE_NOTES = [
    "Patient tolerated the examination well.",
    "Waiting for the scheduled follow-up appointment.",
    "Insurance documents submitted to the registry.",
    "Room reassigned to the east wing.",
    "Nursing shift handover completed without remarks.",
    "Breakfast refused, lunch tolerated.",
    "Called the family contact twice, no answer.",
    "Bed rail check performed.",
]


def _blank(value: Any, rng: random.Random, chance: float = 0.12) -> Any:
    """Randomly drop a value to imitate the missing-data rate in real records."""
    if value is None:
        return ""
    return "" if rng.random() < chance else value


def _vitals_rows(
    rng: random.Random,
    days: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for day in days:
        for slot in day["slots"]:
            rows.append(
                {
                    "timestamp": slot["ts"],
                    "pulse": _blank(slot.get("pulse", day["pulse"]), rng),
                    "systolic": _blank(slot.get("systolic", day["systolic"]), rng),
                    "diastolic": _blank(slot.get("diastolic", day["diastolic"]), rng),
                    "temperature": _blank(slot.get("temperature", day["temp"]), rng),
                    "spo2": _blank(slot.get("spo2", 97), rng),
                    "respiratory_rate": _blank(slot.get("rr", 16), rng),
                }
            )
    return rows


def _write_vitals(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    fieldnames = [
        "timestamp", "pulse", "systolic", "diastolic", "temperature", "spo2",
        "respiratory_rate",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_prescriptions(
    path: Path, rows: Sequence[Dict[str, Any]], rng: random.Random
) -> None:
    fieldnames = [
        "timestamp", "drug", "dose", "route", "prescriber", "source", "action", "note",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, _blank("", rng)) for key in fieldnames})


# --------------------------------------------------------------------------- #
# case A — acute anticholinergic toxicity
# --------------------------------------------------------------------------- #
def _case_atropine() -> Dict[str, Any]:
    return {
        "folder": "case_1",
        "patient_id": "CASE_01",
        "case": {
            "title": "Acute tachycardia with confusion",
            "demographics": "Female, 34 years old, office worker, no chronic conditions",
        },
        "vitals": [
            {
                "day": "Day 1", "pulse": 74, "systolic": 118, "diastolic": 76, "temp": 36.6,
                "slots": [
                    {"ts": "Day 1 08:00"}, {"ts": "Day 1 14:00"}, {"ts": "Day 1 20:00"},
                ],
            },
            {
                "day": "Day 2", "pulse": 118, "systolic": 124, "diastolic": 80, "temp": 37.6,
                "slots": [
                    {"ts": "Day 2 09:30", "pulse": 132, "temperature": 37.9},
                    {"ts": "Day 2 13:00", "pulse": 126},
                    {"ts": "Day 2 21:00", "pulse": 121},
                ],
            },
            {
                "day": "Day 3", "pulse": 104, "systolic": 112, "diastolic": 72, "temp": 37.4,
                "slots": [
                    {"ts": "Day 3 09:00", "pulse": 104},
                    {"ts": "Day 3 11:15", "pulse": 98},
                ],
            },
        ],
        "labs": {
            "collected_at": "Day 2 10:10",
            "blood": {
                "WBC": {"value": 6.2, "unit": "x10^9/L", "reference": "4.0-9.0", "flag": "normal"},
                "CRP": {"value": 3.1, "unit": "mg/L", "reference": "0-5", "flag": "normal"},
                "Neutrophils": {"value": 58, "unit": "%", "reference": "45-70", "flag": "normal"},
                "Hemoglobin": {"value": 132, "unit": "g/L", "reference": "120-160", "flag": "normal"},
                "Platelets": {"value": 248, "unit": "x10^9/L", "reference": "150-400", "flag": "normal"},
                "ESR": {"value": 12, "unit": "mm/h", "reference": "0-20", "flag": "normal"},
                "Creatinine": {"value": 0.82, "unit": "mg/dL", "reference": "0.6-1.1", "flag": "normal"},
                "Urea": {"value": 5.1, "unit": "mmol/L", "reference": "2.5-7.5", "flag": "normal"},
                "Potassium": {"value": 4.1, "unit": "mmol/L", "reference": "3.5-5.1", "flag": "normal"},
                "Sodium": {"value": 139, "unit": "mmol/L", "reference": "135-145", "flag": "normal"},
                "Glucose": {"value": 5.4, "unit": "mmol/L", "reference": "3.9-5.8", "flag": "normal"},
                "TSH": {"value": 1.8, "unit": "mIU/L", "reference": "0.4-4.0", "flag": "normal"},
                "Troponin I": {"value": 0.01, "unit": "ng/mL", "reference": "0-0.04", "flag": "normal"},
                "ALT": {"value": 22, "unit": "U/L", "reference": "7-45", "flag": "normal"},
                "AST": {"value": 24, "unit": "U/L", "reference": "10-40", "flag": "normal"},
                "CK total": {"value": 120, "unit": "U/L", "reference": "30-200", "flag": "normal"},
            },
            "urine": {
                "Protein": {"value": "negative", "reference": "negative"},
                "Leukocytes": {"value": "negative", "reference": "negative"},
                "Nitrites": {"value": "negative", "reference": "negative"},
                "Specific gravity": {"value": 1.018, "reference": "1.005-1.030"},
                "Ketones": {"value": "negative", "reference": "negative"},
            },
        },
        "prescriptions": [
            {
                "timestamp": "Day 1 14:00", "drug": "Atropine 1% eye drops",
                "dose": "1 drop twice daily", "route": "ophthalmic",
                "prescriber": "Ophthalmologist (Dr. Kovalenko)",
                "source": "Pharmacy #12", "action": "purchased",
                "note": "Prescribed for acute uveitis follow-up",
            },
            {
                "timestamp": "Day 1 14:05", "drug": "Vitamin D3 2000 IU",
                "dose": "1 capsule daily", "route": "oral", "prescriber": "self",
                "source": "Pharmacy #12", "action": "purchased", "note": "",
            },
            {
                "timestamp": "Day 2 18:00", "drug": "Paracetamol 500 mg",
                "dose": "1 tablet", "route": "oral", "prescriber": "self",
                "source": "Pharmacy #4", "action": "purchased",
                "note": "For fever and malaise",
            },
            {
                "timestamp": "Day 3 08:30", "drug": "Ibuprofen 400 mg",
                "dose": "1 tablet", "route": "oral", "prescriber": "self",
                "source": "Pharmacy #4", "action": "purchased", "note": "",
            },
            {
                "timestamp": "Day 3 12:00", "drug": "Oral rehydration salts",
                "dose": "1 sachet", "route": "oral", "prescriber": "self",
                "source": "Pharmacy #4", "action": "purchased",
                "note": "Suspected dehydration",
            },
        ],
        "notes": """Day 1 13:00 — Vital signs recorded, no fever.
Day 1 18:40 — Subjective: patient reports blurred vision and a dry mouth since this afternoon.
Day 2 09:30 — Complaint: heart racing, feels agitated, complains of photophobia and blurred vision.
Day 2 09:45 — Objective: heart rate 132 bpm, temperature 37.9 C, blood pressure 124/80.
Day 2 10:00 — Physical exam: dilated pupils, non-reactive to light; skin flushed, dry and hot; no sweating.
Day 2 10:20 — Patient cannot urinate, bladder scan shows 480 ml residual volume.
Day 2 11:00 — Mild confusion, disoriented to place.
Day 2 12:00 — No cough, no sore throat, no rhinorrhoea. Throat clear on inspection.
Day 2 15:00 — Differential: viral myocarditis vs primary arrhythmia.
Day 3 09:00 — Cardiology consult: no ischaemic changes on ECG, normal troponin.
Day 3 11:15 — Physician documented dilated non-reactive pupils and dry, flushed skin, urinary retention, absent bowel sounds.
Day 3 12:00 — Patient mentions she started new eye drops two days ago.
""",
        "noise": [
            "Room reassigned to the east wing.",
            "Nursing shift handover completed.",
        ],
    }


# --------------------------------------------------------------------------- #
# case B — chronic lead poisoning
# --------------------------------------------------------------------------- #
def _case_lead() -> Dict[str, Any]:
    return {
        "folder": "case_2",
        "patient_id": "CASE_02",
        "case": {
            "title": "Chronic fatigue, abdominal colic and hypertension",
            "demographics": "Male, 47 years old, renovation contractor, smoker",
        },
        "vitals": [
            {
                "day": "Week 1", "pulse": 78, "systolic": 148, "diastolic": 92, "temp": 36.5,
                "slots": [{"ts": "Week 1 Mon"}, {"ts": "Week 1 Thu"}],
            },
            {
                "day": "Week 3", "pulse": 82, "systolic": 158, "diastolic": 98, "temp": 36.4,
                "slots": [
                    {"ts": "Week 3 Mon", "systolic": 158, "diastolic": 98},
                    {"ts": "Week 3 Fri", "systolic": 152},
                ],
            },
            {
                "day": "Week 5", "pulse": 86, "systolic": 162, "diastolic": 100, "temp": 36.6,
                "slots": [
                    {"ts": "Week 5 Mon", "pulse": 86, "systolic": 162, "diastolic": 100},
                    {"ts": "Week 5 Wed"},
                ],
            },
        ],
        "labs": {
            "collected_at": "Week 4 Tue",
            "blood": {
                "WBC": {"value": 5.8, "unit": "x10^9/L", "reference": "4.0-9.0", "flag": "normal"},
                "CRP": {"value": 2.4, "unit": "mg/L", "reference": "0-5", "flag": "normal"},
                "Hemoglobin": {"value": 104, "unit": "g/L", "reference": "130-170", "flag": "low"},
                "MCV": {"value": 74, "unit": "fL", "reference": "80-100", "flag": "low"},
                "Ferritin": {"value": 165, "unit": "ng/mL", "reference": "30-300", "flag": "normal"},
                "Platelets": {"value": 232, "unit": "x10^9/L", "reference": "150-400", "flag": "normal"},
                "ESR": {"value": 18, "unit": "mm/h", "reference": "0-20", "flag": "normal"},
                "Creatinine": {"value": 1.05, "unit": "mg/dL", "reference": "0.7-1.2", "flag": "normal"},
                "Potassium": {"value": 4.0, "unit": "mmol/L", "reference": "3.5-5.1", "flag": "normal"},
                "Uric acid": {"value": 468, "unit": "umol/L", "reference": "210-420", "flag": "high"},
                "ALT": {"value": 31, "unit": "U/L", "reference": "7-45", "flag": "normal"},
                "AST": {"value": 29, "unit": "U/L", "reference": "10-40", "flag": "normal"},
                "Blood lead": {"value": 34, "unit": "ug/dL", "reference": "0-10", "flag": "high"},
                "ZPP": {"value": 92, "unit": "umol/mol Hb", "reference": "0-40", "flag": "high"},
                "TSH": {"value": 2.2, "unit": "mIU/L", "reference": "0.4-4.0", "flag": "normal"},
            },
            "urine": {
                "Protein": {"value": "trace", "reference": "negative"},
                "Leukocytes": {"value": "negative", "reference": "negative"},
                "Specific gravity": {"value": 1.021, "reference": "1.005-1.030"},
            },
        },
        "prescriptions": [
            {
                "timestamp": "Week 2 Mon", "drug": "Amlodipine 5 mg",
                "dose": "1 tablet daily", "route": "oral",
                "prescriber": "Family doctor (Dr. Melnyk)",
                "source": "Pharmacy #3", "action": "purchased",
                "note": "Started for newly detected hypertension",
            },
            {
                "timestamp": "Week 2 Mon", "drug": "Ferrous sulfate 200 mg",
                "dose": "1 tablet daily", "route": "oral",
                "prescriber": "Family doctor (Dr. Melnyk)",
                "source": "Pharmacy #3", "action": "purchased",
                "note": "Empirical iron supplementation for anaemia",
            },
            {
                "timestamp": "Week 3 Wed", "drug": "Ibuprofen 400 mg",
                "dose": "as needed", "route": "oral", "prescriber": "self",
                "source": "Pharmacy #7", "action": "purchased",
                "note": "Abdominal cramps",
            },
            {
                "timestamp": "Week 4 Thu", "drug": "Omeprazole 20 mg",
                "dose": "1 capsule daily", "route": "oral",
                "prescriber": "Family doctor (Dr. Melnyk)",
                "source": "Pharmacy #3", "action": "purchased",
                "note": "Epigastric pain",
            },
        ],
        "notes": """Week 1 Mon — Complaint: constant fatigue, headache, poor concentration.
Week 2 Mon — Blood pressure 148/92 on two visits; started amlodipine. Attributed to work stress.
Week 3 Wed — Complaint: cramping abdominal pain, constipation for five days.
Week 3 Fri — Objective: pale conjunctivae, mild gingival discoloration noted on exam.
Week 4 Tue — Laboratory: microcytic anaemia with normal ferritin; lead and ZPP requested.
Week 4 Thu — Patient mentions two months of renovation work in a pre-1970 apartment, stripping old paint without a mask.
Week 5 Mon — Complaint: numbness and tingling in both hands, grip weakness; blood pressure 162/100.
Week 5 Wed — Neurological exam: reduced vibration sense, mild wrist extensor weakness.
""",
        "noise": [
            "Patient asked about sick-leave paperwork.",
            "Pharmacy loyalty card scanned.",
        ],
    }


# --------------------------------------------------------------------------- #
# case C — drug interaction / rhabdomyolysis
# --------------------------------------------------------------------------- #
def _case_rhabdomyolysis() -> Dict[str, Any]:
    return {
        "folder": "case_3",
        "patient_id": "CASE_03",
        "case": {
            "title": "Muscle pain, dark urine and weakness",
            "demographics": "Male, 58 years old, hyperlipidaemia, on long-term statin therapy",
        },
        "vitals": [
            {
                "day": "Day 1", "pulse": 88, "systolic": 132, "diastolic": 84, "temp": 36.8,
                "slots": [{"ts": "Day 1 10:00"}, {"ts": "Day 1 18:00"}],
            },
            {
                "day": "Day 3", "pulse": 102, "systolic": 118, "diastolic": 76, "temp": 37.4,
                "slots": [
                    {"ts": "Day 3 09:00", "pulse": 102, "temperature": 37.4},
                    {"ts": "Day 3 20:00", "pulse": 98},
                ],
            },
            {
                "day": "Day 5", "pulse": 108, "systolic": 106, "diastolic": 68, "temp": 37.2,
                "slots": [
                    {"ts": "Day 5 08:00", "pulse": 108, "systolic": 106, "diastolic": 68},
                    {"ts": "Day 5 16:00"},
                ],
            },
        ],
        "labs": {
            "collected_at": "Day 4 11:20",
            "blood": {
                "WBC": {"value": 7.9, "unit": "x10^9/L", "reference": "4.0-9.0", "flag": "normal"},
                "CRP": {"value": 8.2, "unit": "mg/L", "reference": "0-5", "flag": "borderline"},
                "Hemoglobin": {"value": 141, "unit": "g/L", "reference": "130-170", "flag": "normal"},
                "Platelets": {"value": 268, "unit": "x10^9/L", "reference": "150-400", "flag": "normal"},
                "Creatinine": {"value": 2.4, "unit": "mg/dL", "reference": "0.7-1.2", "flag": "high"},
                "Urea": {"value": 14.2, "unit": "mmol/L", "reference": "2.5-7.5", "flag": "high"},
                "eGFR": {"value": 32, "unit": "mL/min/1.73m2", "reference": "90-120", "flag": "low"},
                "Potassium": {"value": 5.6, "unit": "mmol/L", "reference": "3.5-5.1", "flag": "high"},
                "Sodium": {"value": 136, "unit": "mmol/L", "reference": "135-145", "flag": "normal"},
                "Calcium": {"value": 1.94, "unit": "mmol/L", "reference": "2.15-2.55", "flag": "low"},
                "CK total": {"value": 21400, "unit": "U/L", "reference": "30-200", "flag": "critical"},
                "CK-MB": {"value": 18, "unit": "U/L", "reference": "0-24", "flag": "normal"},
                "Myoglobin": {"value": 1850, "unit": "ng/mL", "reference": "0-70", "flag": "high"},
                "Troponin I": {"value": 0.02, "unit": "ng/mL", "reference": "0-0.04", "flag": "normal"},
                "ALT": {"value": 88, "unit": "U/L", "reference": "7-45", "flag": "high"},
                "AST": {"value": 210, "unit": "U/L", "reference": "10-40", "flag": "high"},
                "LDH": {"value": 460, "unit": "U/L", "reference": "120-250", "flag": "high"},
                "TSH": {"value": 1.9, "unit": "mIU/L", "reference": "0.4-4.0", "flag": "normal"},
            },
            "urine": {
                "Colour": {"value": "dark brown", "reference": "yellow"},
                "Myoglobin": {"value": "positive", "reference": "negative"},
                "Blood": {"value": "positive", "reference": "negative"},
                "Protein": {"value": "++", "reference": "negative"},
                "Leukocytes": {"value": "negative", "reference": "negative"},
                "Nitrites": {"value": "negative", "reference": "negative"},
                "Specific gravity": {"value": 1.026, "reference": "1.005-1.030"},
            },
        },
        "prescriptions": [
            {
                "timestamp": "Month -8", "drug": "Atorvastatin 40 mg",
                "dose": "1 tablet nightly", "route": "oral",
                "prescriber": "Cardiologist (Dr. Shevchenko)",
                "source": "Pharmacy #21", "action": "dispensed",
                "note": "Long-term lipid control, well tolerated",
            },
            {
                "timestamp": "Day -6", "drug": "Clarithromycin 500 mg",
                "dose": "1 tablet twice daily for 7 days", "route": "oral",
                "prescriber": "Family doctor (Dr. Bondar)",
                "source": "Pharmacy #5", "action": "purchased",
                "note": "Prescribed for persistent sinusitis",
            },
            {
                "timestamp": "Day -5", "drug": "Xylometazoline nasal spray",
                "dose": "2 sprays daily", "route": "nasal", "prescriber": "self",
                "source": "Pharmacy #5", "action": "purchased", "note": "",
            },
            {
                "timestamp": "Day 2", "drug": "Ibuprofen 400 mg",
                "dose": "1 tablet three times daily", "route": "oral",
                "prescriber": "self", "source": "Pharmacy #5", "action": "purchased",
                "note": "For muscle pain",
            },
            {
                "timestamp": "Day 3", "drug": "Oral rehydration salts",
                "dose": "2 sachets daily", "route": "oral", "prescriber": "self",
                "source": "Pharmacy #5", "action": "purchased",
                "note": "Reduced urine output, dry mouth",
            },
        ],
        "notes": """Day 1 10:00 — Complaint: fever 37.4 C, headache, nasal congestion, fatigue.
Day 1 11:00 — Impression: viral upper respiratory infection. Symptomatic treatment advised.
Day 3 09:00 — Complaint: severe muscle pain in thighs and calves, generalized weakness, cannot climb stairs.
Day 3 14:00 — Complaint: urine is dark, cola-coloured since yesterday, reduced volume.
Day 4 11:20 — Laboratory: CK markedly elevated, creatinine rising, urine myoglobin positive.
Day 4 13:00 — Objective: lower limbs tender to palpation, reduced power 4/5 proximally, no chest pain.
Day 4 15:00 — No dysuria, no flank pain, no cough. Urine nitrites negative.
Day 5 08:00 — Complaint: weakness worse, urine output 300 ml per day, blood pressure 106/68.
Day 5 10:00 — Medication reconciliation: clarithromycin started 6 days ago while continuing atorvastatin.
""",
        "noise": [
            "Patient requested a copy of the laboratory report.",
            "Pharmacy loyalty card scanned.",
        ],
    }


CASES: Tuple[Dict[str, Any], ...] = (_case_atropine(), _case_lead(), _case_rhabdomyolysis())


def generate_case(spec: Dict[str, Any], data_dir: Path, *, force: bool = False,
                  seed: int = 7) -> Path:
    """Write one case folder and return its path."""
    folder = data_dir / spec["folder"]
    if folder.exists() and not force:
        raise FileExistsError(f"{folder} already exists (use --force to overwrite)")
    folder.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    _write_vitals(folder / "vitals.csv", _vitals_rows(rng, spec["vitals"]))
    (folder / "lab_results.json").write_text(
        json.dumps(spec["labs"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    _write_prescriptions(folder / "pharmacy_prescriptions.csv", spec["prescriptions"], rng)

    notes = spec["notes"]
    noise = list(spec["noise"]) + rng.sample(NOISE_NOTES, 3)
    (folder / "doctor_notes.txt").write_text(
        notes + "\n## Administrative\n" + "\n".join(noise) + "\n", encoding="utf-8"
    )

    (folder / "case.json").write_text(
        json.dumps(
            {"patient_id": spec["patient_id"], **spec["case"]},
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return folder


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tools.generate_demo_cases",
        description="Generate the three synthetic demo cases for local development.",
    )
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    parser.add_argument("--force", action="store_true", help="overwrite existing folders")
    parser.add_argument(
        "--only", choices=[spec["folder"] for spec in CASES],
        help="generate a single case",
    )
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    selected = [spec for spec in CASES if args.only is None or spec["folder"] == args.only]
    for spec in selected:
        path = generate_case(spec, data_dir, force=args.force)
        print(f"generated {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
