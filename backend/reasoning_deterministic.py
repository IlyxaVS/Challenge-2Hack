"""reasoning.py
------------
Clinical reasoning layer of the Dr. House pipeline.

Turns a correlated :class:`~backend.correlator.CaseTimeline` into the JSON
contract shared with the AI module and the frontend. The pipeline mirrors the
three steps agreed in the team plan:

1. **Intuitive step** – the "obvious" hypothesis is proposed from the dominant
   cluster of abnormal vital signs.
2. **Skeptic step** – that hypothesis is actively refuted using values that were
   actually measured (normal white-cell count, normal CRP, normal creatinine) or,
   failing that, by a better-supported exposure found in the medication record.
3. **Detective step** – every medication is scored against the observed
   abnormality signature, the documented symptoms and its temporal proximity to
   symptom onset. The best-supported exposure becomes the root cause.

No field is keyed on a case identifier: everything is derived from values read
out of the case files, so the same code gives different answers for different
data. The layer is symbolic rather than generative, and an LLM can take over at
the :func:`run_reasoning` boundary later without changing the API.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from backend.correlator import (
    REFERENCE_RANGES,
    CaseTimeline,
    Measurement,
    TimelineEvent,
    _parse_time,
)


@dataclass(frozen=True)
class SyndromeHypothesis:
    """An "obvious" reading of a vital-sign cluster plus the labs that refute it."""

    hypothesis: str
    vitals: frozenset[str]
    refuting_labs: tuple[str, ...]


SYNDROMES: tuple[SyndromeHypothesis, ...] = (
    SyndromeHypothesis(
        "Acute viral infection / viral myocarditis",
        frozenset({"heart_rate", "temperature"}),
        ("wbc", "crp"),
    ),
    SyndromeHypothesis(
        "Essential hypertension exacerbation",
        frozenset({"systolic_bp", "diastolic_bp"}),
        ("creatinine", "potassium", "sodium"),
    ),
    SyndromeHypothesis(
        "Bacterial infection",
        frozenset({"temperature"}),
        ("wbc", "crp"),
    ),
    SyndromeHypothesis(
        "Primary cardiac arrhythmia",
        frozenset({"heart_rate"}),
        ("troponin", "potassium"),
    ),
    SyndromeHypothesis(
        "Respiratory decompensation",
        frozenset({"oxygen_saturation"}),
        ("crp", "wbc"),
    ),
    SyndromeHypothesis(
        "Poorly controlled diabetes mellitus",
        frozenset({"glucose"}),
        ("creatinine",),
    ),
)


@dataclass(frozen=True)
class MedicationProfile:
    """Adverse-effect signature of a drug class."""

    medication: str
    drug_class: str
    diagnosis: str
    mechanism: str
    signature: dict[str, str]
    note_keywords: tuple[str, ...]
    interaction_with: tuple[str, ...] = ()
    # "victim" drugs accumulate when an interaction partner blocks their
    # clearance; "perpetrator" drugs cause that blockade.
    interaction_role: str = "none"
    # A treatment given because the diagnosis was already known, rather than a
    # cause of it.
    treatment: bool = False


MEDICATION_PROFILES: tuple[MedicationProfile, ...] = (
    MedicationProfile(
        medication="atropine",
        drug_class="anticholinergic",
        diagnosis="Systemic anticholinergic toxicity",
        mechanism=(
            "Anticholinergic burden blocks muscarinic receptors, which produces "
            "tachycardia, hyperthermia and rising blood pressure."
        ),
        signature={
            "heart_rate": "high",
            "temperature": "high",
            "systolic_bp": "high",
            "diastolic_bp": "high",
        },
        note_keywords=(
            "blurred vision",
            "dry mouth",
            "dry skin",
            "pupil",
            "mydriasis",
            "confusion",
            "flushed",
            "palpitation",
        ),
    ),
    MedicationProfile(
        medication="statin",
        drug_class="HMG-CoA reductase inhibitor",
        diagnosis="Statin-induced rhabdomyolysis",
        mechanism=(
            "Statin myotoxicity releases creatine kinase and myoglobin, giving "
            "muscle pain, weakness and dark urine."
        ),
        signature={"ck": "high", "creatinine": "high", "potassium": "high"},
        note_keywords=(
            "muscle",
            "weakness",
            "dark urine",
            "myalgia",
            "rhabdomyolysis",
            "ck",
            "creatine kinase",
        ),
        interaction_with=("antifungal", "azole", "macrolide", "fibrate", "amoxicillin"),
        interaction_role="victim",
    ),
    MedicationProfile(
        medication="antifungal",
        drug_class="CYP3A4 inhibitor",
        diagnosis="Azole antifungal accumulation with myopathy",
        mechanism=(
            "Azole antifungals inhibit CYP3A4 and sharply raise plasma levels of a "
            "co-prescribed statin, precipitating muscle breakdown."
        ),
        signature={"ck": "high"},
        note_keywords=("muscle", "weakness", "dark urine", "rhabdomyolysis"),
        interaction_with=("statin",),
        interaction_role="perpetrator",
    ),
    MedicationProfile(
        medication="amoxicillin",
        drug_class="beta-lactam antibiotic",
        diagnosis="Beta-lactam adverse drug reaction",
        mechanism=(
            "Beta-lactam exposure causes hypersensitivity reactions or "
            "Clostridioides difficile colitis rather than myotoxicity."
        ),
        signature={"temperature": "high", "wbc": "high"},
        note_keywords=("rash", "diarrhoea", "diarrhea", "allergy", "colitis"),
    ),
    MedicationProfile(
        medication="ibuprofen",
        drug_class="NSAID",
        diagnosis="NSAID-associated acute kidney injury",
        mechanism=(
            "Prostaglandin inhibition reduces renal perfusion, raising creatinine "
            "and potassium."
        ),
        signature={"creatinine": "high", "potassium": "high"},
        note_keywords=("oliguria", "urine output", "renal", "nsaid"),
        interaction_with=("statin", "antifungal"),
        interaction_role="perpetrator",
    ),
    MedicationProfile(
        medication="paracetamol",
        drug_class="analgesic",
        diagnosis="Paracetamol hepatotoxicity",
        mechanism=(
            "Excess paracetamol depletes glutathione and injures hepatocytes, "
            "raising transaminases and INR."
        ),
        signature={"alt": "high", "ast": "high", "inr": "high"},
        note_keywords=("jaundice", "right upper quadrant", "hepat"),
    ),
    MedicationProfile(
        medication="chelation",
        drug_class="chelating agent",
        diagnosis="Heavy-metal (lead) toxicity",
        mechanism=(
            "A chelating agent is only dispensed once heavy-metal exposure has "
            "already been established, so it corroborates a systemic lead burden."
        ),
        signature={"lead": "high", "hemoglobin": "low"},
        note_keywords=(
            "lead",
            "renovation",
            "heavy metal",
            "anaemia",
            "anemia",
            "tremor",
            "headache",
        ),
        treatment=True,
    ),
)

# Records that describe supportive care rather than a candidate trigger.
SUPPORTIVE_KEYWORDS = ("vitamin", "supplement", "placebo", "saline", "sodium chloride")

# A trigger dispensed within a week of onset is maximally plausible; beyond two
# months it is background therapy.
PROXIMITY_FULL_DAYS = 7.0
PROXIMITY_ZERO_DAYS = 60.0

WEIGHT_SIGNATURE = 0.45
WEIGHT_NOTES = 0.25
WEIGHT_PROXIMITY = 0.2
WEIGHT_INTERACTION = 0.1


def _profile_for(medication: str) -> MedicationProfile | None:
    name = medication.lower()
    for profile in MEDICATION_PROFILES:
        if profile.medication in name:
            return profile
    return None


def _medication_event(event: TimelineEvent) -> str:
    return str(event.details.get("medication") or "")


def _proximity(trigger: str | None, onset: str | None) -> float | None:
    """How plausibly ``trigger`` preceded ``onset``.

    Returns ``None`` when the two timestamps use different time bases, because
    ordering them would be meaningless.
    """
    if not trigger or not onset:
        return None
    dispensed = _parse_time(trigger.strip())
    started = _parse_time(onset.strip())
    if dispensed is None or started is None or dispensed[0] != started[0]:
        return None

    days = (started[1] - dispensed[1]) / 86400
    if days < 0:
        return 0.0
    if days <= PROXIMITY_FULL_DAYS:
        return 1.0
    if days >= PROXIMITY_ZERO_DAYS:
        return 0.0
    return 1.0 - (days - PROXIMITY_FULL_DAYS) / (PROXIMITY_ZERO_DAYS - PROXIMITY_FULL_DAYS)


def _note_text(timeline: CaseTimeline) -> str:
    return " ".join(
        event.summary.lower()
        for event in timeline.events
        if event.event_type == "doctor_note" and event.noise_reason is None
    )


def _citation(event: TimelineEvent) -> str:
    return (
        f"[{event.source_file}, {event.occurred_at or 'time unavailable'}]"
    )


def _measured(timeline: CaseTimeline, metric: str) -> Measurement | None:
    """Most extreme reading recorded for ``metric``."""
    readings = [item for item in timeline.measurements if item.metric == metric]
    if not readings:
        return None
    return max(readings, key=lambda item: item.deviation)


def _obvious_hypothesis(
    anomalies: list[Measurement],
) -> tuple[SyndromeHypothesis, list[Measurement]] | None:
    present = {item.metric for item in anomalies}
    best: tuple[int, SyndromeHypothesis, list[Measurement]] | None = None

    for syndrome in SYNDROMES:
        if not syndrome.vitals.issubset(present):
            continue
        matched = [item for item in anomalies if item.metric in syndrome.vitals]
        score = len(syndrome.vitals) * 10 - len(matched)
        if best is None or score > best[0]:
            best = (score, syndrome, matched)

    if best is None:
        return None
    return best[1], best[2]


def _confidence(score: float, matched_metrics: int) -> str:
    """Map a 0-1 match score onto a defensible percentage, never a certainty."""
    percentage = 55 + score * 40 + min(matched_metrics, 3) * 1.5
    return f"{min(round(percentage), 96)}%"


def _lab_refutation(
    syndrome: SyndromeHypothesis,
    timeline: CaseTimeline,
    anomalies: list[Measurement],
) -> str | None:
    present = {item.metric for item in anomalies}
    normal_labs: list[str] = []

    for metric in syndrome.refuting_labs:
        if metric in present:
            continue
        reading = _measured(timeline, metric)
        if reading is None or reading.is_abnormal:
            continue
        normal_labs.append(f"{reading.summary.rstrip('.')} {_citation_of(reading)}")

    if not normal_labs:
        return None
    return (
        "The case data contradicts this reading: "
        + "; ".join(normal_labs)
        + "; no measured value supports it."
    )


def _citation_of(reading: Measurement) -> str:
    return f"[{reading.source_file}, {reading.occurred_at or 'time unavailable'}]"


def _score_candidate(
    profile: MedicationProfile,
    event: TimelineEvent,
    anomalies: list[Measurement],
    notes: str,
    onset: str | None,
    co_prescribed: list[str],
) -> tuple[float, list[str], int]:
    reasons: list[str] = []
    directions = {item.metric: item.status for item in anomalies}
    matched = sum(
        1
        for metric, direction in profile.signature.items()
        if directions.get(metric) == direction
    )
    signature_score = matched / len(profile.signature) if profile.signature else 0.0
    for metric, direction in profile.signature.items():
        if directions.get(metric) == direction:
            reasons.append(
                f"{REFERENCE_RANGES[metric].label.lower()} is {direction}, which "
                f"matches the {profile.drug_class} signature"
            )

    keywords = [keyword for keyword in profile.note_keywords if keyword in notes]
    note_score = min(len(keywords) / 3, 1.0)
    if keywords:
        reasons.append("clinical notes document " + ", ".join(keywords))

    proximity = _proximity(event.occurred_at, onset)
    proximity_score = 0.5 if proximity is None else proximity
    if proximity is not None and proximity >= 0.9 and onset:
        reasons.append(
            f"dispensed {event.occurred_at}, before symptom onset at {onset}"
        )

    partners = sorted(
        {
            name
            for name in co_prescribed
            if name != _medication_event(event).lower()
            and any(keyword in name for keyword in profile.interaction_with)
        }
    )
    interaction_score = 0.0
    if partners:
        interaction_score = 1.0 if profile.interaction_role == "victim" else 0.5
        reasons.append(
            "co-prescribed with "
            + ", ".join(partners)
            + f", a known {profile.drug_class} interaction partner"
        )

    score = (
        WEIGHT_SIGNATURE * signature_score
        + WEIGHT_NOTES * note_score
        + WEIGHT_PROXIMITY * proximity_score
        + WEIGHT_INTERACTION * interaction_score
    )
    return round(score, 4), reasons, matched


def _trigger_description(event: TimelineEvent, reasons: list[str]) -> str:
    medication = _medication_event(event) or "Unnamed medication"
    strength = event.details.get("strength") or event.details.get("dosage")
    amount = f" {strength}" if strength else ""
    unit = event.details.get("unit")
    if amount and unit:
        amount = f"{amount} {unit}"

    parts = [f"{medication}{amount}"]
    if event.occurred_at:
        parts.append(f"dispensed {event.occurred_at}")
    parts.append(f"[{event.source_file}]")

    partner = next((reason for reason in reasons if "interaction partner" in reason), None)
    if partner:
        parts.append(partner)
    return " ".join(parts)


def _walk_events(timeline: CaseTimeline) -> list[TimelineEvent]:
    return [event for event in timeline.events if event.noise_reason is None]


def _relevant_notes(
    timeline: CaseTimeline, profile: MedicationProfile
) -> list[TimelineEvent]:
    matches = []
    for event in _walk_events(timeline):
        if event.event_type != "doctor_note":
            continue
        text = event.summary.lower()
        if any(keyword in text for keyword in profile.note_keywords):
            matches.append(event)
    return matches[:2]


def _evidence_entries(
    trigger: TimelineEvent,
    anomalies: list[Measurement],
    notes: list[TimelineEvent],
) -> list[str]:
    keyed: list[tuple[tuple[int, float], int, str]] = []
    order = 0

    # Use a safe parser: if the timestamp string cannot be parsed, fall back to a
    # high dummy time (day 3) so that such entries are sorted after any real
    # timestamps. ``_parse_time`` returns ``None`` on failure, which previously
    # caused a ``TypeError`` during sorting because the code assumed a tuple.
    safe_time = lambda ts: _parse_time(ts) or (3, 0.0)
    keyed.append((safe_time(trigger.occurred_at.strip()) if trigger.occurred_at else (3, 0.0), order,
                  f"{trigger.summary} {_citation(trigger)}"))
    order += 1

    for anomaly in anomalies[:3]:
        keyed.append(
            (
                safe_time(anomaly.occurred_at.strip()) if anomaly.occurred_at else (3, 0.0),
                order,
                f"{anomaly.summary} {_citation_of(anomaly)}",
            )
        )
        order += 1

    for note in notes:
        keyed.append(
            (
                safe_time(note.occurred_at.strip()) if note.occurred_at else (3, 0.0),
                order,
                f"{note.summary} {_citation(note)}",
            )
        )
        order += 1

    keyed.sort(key=lambda item: (item[0][0], item[0][1], item[1]))
    return [f"{index}. {text}" for index, (_, _, text) in enumerate(keyed, start=1)]


def _patient_summary(
    timeline: CaseTimeline,
    anomalies: list[Measurement],
    root_cause: dict[str, Any] | None,
) -> str:
    scope = (
        f"Reviewed {len(timeline.events)} record(s) from "
        f"{len(timeline.available_sources)} source(s)"
    )
    if not anomalies:
        return f"{scope}; no measurement fell outside its clinical reference range."

    findings = "; ".join(
        f"{item.label} {item.value:g} {item.unit} ({item.status}, {item.severity})"
        for item in anomalies[:4]
    )
    verdict = (
        f" Leading hypothesis: {root_cause['diagnosis']} ({root_cause['confidence']})."
        if root_cause
        else ""
    )
    return f"{scope}. Abnormal measurements: {findings}.{verdict} Synthetic data only."


def run_reasoning(timeline: CaseTimeline) -> dict[str, Any]:
    """Produce the contract response for one correlated case."""
    anomalies = timeline.dominant_anomalies()
    notes = _note_text(timeline)
    medications = [
        event
        for event in _walk_events(timeline)
        if event.event_type == "pharmacy"
        and not any(
            keyword in _medication_event(event).lower()
            for keyword in SUPPORTIVE_KEYWORDS
        )
    ]
    co_prescribed = [_medication_event(event).lower() for event in medications]
    onset = anomalies[0].occurred_at if anomalies else None

    scored: list[tuple[float, MedicationProfile, TimelineEvent, list[str], int]] = []
    for event in medications:
        profile = _profile_for(_medication_event(event))
        if profile is None:
            continue
        score, reasons, matched = _score_candidate(
            profile, event, anomalies, notes, onset, co_prescribed
        )
        scored.append((score, profile, event, reasons, matched))
    scored.sort(key=lambda item: -item[0])

    root_cause: dict[str, Any] | None = None
    evidence_chain: list[str] = []
    best: tuple[float, MedicationProfile, TimelineEvent, list[str], int] | None = None

    if scored and scored[0][0] > 0:
        best = scored[0]
        score, profile, event, reasons, matched = best
        confidence = _confidence(score, matched)
        if profile.treatment:
            root_cause = {
                "diagnosis": profile.diagnosis,
                "confidence": confidence,
                "hidden_trigger": f"{profile.mechanism} {_trigger_description(event, reasons)}",
            }
        else:
            root_cause = {
                "diagnosis": profile.diagnosis,
                "confidence": confidence,
                "hidden_trigger": _trigger_description(event, reasons),
            }
        evidence_chain = _evidence_entries(
            event, anomalies, _relevant_notes(timeline, profile)
        )
    elif anomalies:
        top = anomalies[0]
        root_cause = {
            "diagnosis": f"Isolated {top.label.lower()} abnormality",
            "confidence": "58%",
            "hidden_trigger": (
                "No exposure recorded in pharmacy_prescriptions.csv correlates with "
                "this finding, so it stays unexplained by the available data."
            ),
        }
        evidence_chain = [
            f"{index}. {item.summary} {_citation_of(item)}"
            for index, item in enumerate(anomalies[:3], start=1)
        ]

    false_leads: list[dict[str, str]] = []
    obvious = _obvious_hypothesis(anomalies)
    if obvious is not None:
        syndrome, matched_readings = obvious
        measured_citations = "; ".join(
            f"{item.summary.rstrip('.')} {_citation_of(item)}"
            for item in matched_readings
        )
        alternative = (
            f"The best-supported exposure in the record ({root_cause['diagnosis']}) "
            f"already explains {' and '.join(item.label.lower() for item in matched_readings)} "
            f"better than an isolated {syndrome.hypothesis.split('/')[0].strip().lower()}. "
            f"Readings that made it the obvious call: {measured_citations}."
            if root_cause and best is not None
            else None
        )
        refutation = _lab_refutation(syndrome, timeline, anomalies) or alternative
        if refutation:
            false_leads.append(
                {
                    "hypothesis": syndrome.hypothesis,
                    "initial_confidence": _confidence(0.6, len(matched_readings)),
                    "refutation_reason": refutation,
                }
            )

    if best is not None:
        score, profile, event, reasons, _ = best
        competing = [
            candidate
            for candidate in scored[1:]
            if candidate[0] > 0 and candidate[0] >= score - 0.05
        ]
        for competitor in competing:
            competitor_score, competitor_profile, competitor_event, _, _ = competitor
            if any(
                lead["hypothesis"] == competitor_profile.diagnosis
                for lead in false_leads
            ):
                continue
            competitor_citation = (
                f"[{competitor_event.source_file}, "
                f"{competitor_event.occurred_at or 'time unavailable'}]"
            )
            winner_citation = (
                f"[{event.source_file}, {event.occurred_at or 'time unavailable'}]"
            )
            false_leads.append(
                {
                    "hypothesis": competitor_profile.diagnosis,
                    "initial_confidence": _confidence(competitor_score, 0),
                    "refutation_reason": (
                        f"{_medication_event(competitor_event) or 'This medication'} at "
                        f"{competitor_citation} does not account for as many measured "
                        f"deviations as {_medication_event(event) or profile.diagnosis} "
                        f"at {winner_citation}: "
                        f"{'; '.join(reasons) if reasons else 'no supporting finding'}."
                    ),
                }
            )

    return {
        "patient_id": timeline.case_id.upper(),
        "patient_summary": _patient_summary(timeline, anomalies, root_cause),
        "false_leads": false_leads,
        "root_cause": root_cause,
        "evidence_chain": evidence_chain,
    }
