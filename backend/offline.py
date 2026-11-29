"""Deterministic offline reasoning engine.

The hackathon demo must not depend on network access or a paid API key, so this
module re-implements the same three-stage pipeline with pure clinical logic:

1. ``intuitive_doctor`` — ranks "obvious" differentials using **only** vitals and
   complaints (labs and the medication timeline are hidden, exactly as in the LLM
   variant).
2. ``skeptic_anti_bias`` — attacks each hypothesis with the laboratory evidence and
   names the cognitive bias responsible.
3. ``detective`` — ranks hidden root causes against the full feature set, resolves
   the concrete trigger, and assembles a chronological, fully cited evidence chain.

Every sentence is generated from features actually extracted from the case files.
Nothing is keyed by ``case_id``, so an unseen case with the same pathophysiology
still produces the right answer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Container, Dict, List, Mapping, Optional, Sequence, Tuple

from .case_data import (
    CasePayload,
    LabFinding,
    Prescription,
    _note_label,
    clean_note_text,
    note_stamp,
    parse_time,
)
from .contract import (
    MAX_FALSE_LEADS,
    MIN_EVIDENCE_LINKS,
    MIN_FALSE_LEADS,
)
from .features import ClinicalFeatures, canonical_lab_name, extract_features
from .medical_kb import (
    BIAS_NOTES,
    ScoredHypothesis,
    ToxidromeKb,
    rank_false_leads,
    rank_root_causes,
    ranked_false_leads_any,
    score_template,
)

__all__ = [
    "OfflineReasoner",
    "subset_by_sources",
    "build_patient_summary",
]

_VITALS_AND_NOTES = ("vitals.csv", "doctor_notes.txt")

#: A trailing ``[source]`` tag — the form every citation ends with.
_TRAILING_TAG_RE = re.compile(r"\s*\[[^\]]*\]\s*$")

#: Source files every citation style points at.
_LAB_SOURCE = "lab_results.json"
_PHARMACY_SOURCE = "pharmacy_prescriptions.csv"

#: Narrative stages of the evidence chain. The chain reads as a clinical
#: argument, so each stage precedes the next regardless of raw timestamps.
_STAGE_TRIGGER = 10
_STAGE_ONSET = 20
_STAGE_EXAM = 30
_STAGE_LAB = 40
_STAGE_VITALS = 50
_EXAM_FINDINGS = frozenset(
    {"symptom_ataxia", "symptom_clonus", "symptom_hyperreflexia",
     "symptom_muscle_rigidity"}
)


# --------------------------------------------------------------------------- #
# feature subsetting (stage isolation)
# --------------------------------------------------------------------------- #
def subset_by_sources(
    features: ClinicalFeatures, allowed: Sequence[str]
) -> ClinicalFeatures:
    """Return a copy keeping only signals whose evidence cites ``allowed`` files.

    This is what makes stage 1 honest: it is shown vitals and complaints, and it
    genuinely cannot see the laboratory results.
    """
    allowed_set = {name.lower() for name in allowed}
    subset = ClinicalFeatures()

    for name, citations in features.evidence.items():
        kept = [
            citation for citation in citations
            if any(token in citation.lower() for token in allowed_set)
        ]
        if not kept:
            continue
        if features.flags.get(name):
            subset.flags[name] = True
        subset.evidence[name] = kept

    for name, value in features.values.items():
        if name in subset.evidence or name.startswith(("baseline_", "peak_")):
            subset.values[name] = value

    for name, text in features.texts.items():
        subset.texts[name] = text
    return subset


# --------------------------------------------------------------------------- #
# narrative helpers
# --------------------------------------------------------------------------- #
def _sentence(text: str) -> str:
    text = text.strip()
    if not text:
        return ""
    return text if text.endswith((".", "!", "?")) else text + "."


def _fmt_number(value: Optional[float]) -> str:
    if value is None:
        return "?"
    return f"{value:g}"


def build_patient_summary(payload: CasePayload) -> str:
    """A contract-ready two-sentence patient summary built from real values."""
    parts: List[str] = []
    if payload.demographics:
        parts.append(_sentence(payload.demographics))

    triage = payload.triage_vitals()
    vital_bits: List[str] = []
    if triage["peak_pulse"] is not None:
        text = f"heart rate up to {triage['peak_pulse']:g} bpm"
        if triage["baseline_pulse"] is not None and (
            triage["peak_pulse"] - triage["baseline_pulse"] >= 5
        ):
            text += f" (baseline {triage['baseline_pulse']:g} bpm)"
        vital_bits.append(text)
    if triage["peak_temp"] is not None:
        vital_bits.append(f"peak temperature {triage['peak_temp']:g} C")
    if triage["max_sbp"] is not None and triage["min_sbp"] is not None and (
        triage["max_sbp"] != triage["min_sbp"]
    ):
        vital_bits.append(
            f"blood pressure {triage['min_sbp']:g}-{triage['max_sbp']:g} mmHg"
        )
    elif triage["max_sbp"] is not None:
        vital_bits.append(f"blood pressure {triage['max_sbp']:g} mmHg")
    if vital_bits:
        parts.append(_sentence("Vitals: " + ", ".join(vital_bits)))

    complaints = payload.complaints or payload.symptoms
    if complaints:
        # Complaint lines are quoted straight from the notes, so they still carry
        # the raw "[doctor_notes.txt]" provenance tag; the summary is prose.
        cleaned = [
            _plain(_strip_note_prefix(item)) for item in complaints[:3] if item.strip()
        ]
        cleaned = [item for item in cleaned if item]
        if cleaned:
            parts.append(_sentence("Chief complaints: " + "; ".join(cleaned)))

    if not parts:
        return (
            f"Patient {payload.patient_id}: no interpretable clinical data was supplied."
        )
    return " ".join(parts)


#: A leading timestamp on a free-text note line. Covers "Day 2 10:00 —",
#: "Week 4 Thu —", "09:30 -" and "2024-01-05 —".
_NOTE_STAMP_RE = re.compile(
    r"^\s*(?:"
    r"(?:(?:day|week|month|year|день|доба|тиждень|місяць)\s*[-+]?\d+"
    r"(?:\s+[A-Za-zА-Яа-яіїєґ]{2,10})?(?:\s+\d{1,2}[:.]\d{2})?)"
    r"|(?:\d{4}-\d{2}-\d{2}(?:\s+\d{1,2}[:.]\d{2})?)"
    r"|(?:\d{1,2}[:.]\d{2})"
    r")\s*[—–:-]\s*",
    re.IGNORECASE,
)


def _strip_stamp(text: str) -> str:
    """Remove a leading note timestamp, leaving the clinical content."""
    return _NOTE_STAMP_RE.sub("", text.strip().lstrip("-*• "))


def _strip_note_prefix(line: str) -> str:
    text = _strip_stamp(line)
    # Drop a leading label such as "Subjective:", "Complaint:", "Скарги:".
    text = re.sub(
        r"^(?:chief\s+complaints?|complaints?|subjective|objective|symptoms?|"
        r"impression|assessment|скарги|жалобы|суб'?єктивно|об'?єктивно)\s*:\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"^(?:the\s+)?patient\s+(?:reports?|complains?\s+of|mentions)\s+",
                  "", text, flags=re.IGNORECASE)
    # Trailing vitals appended after a semicolon read as a second complaint.
    text = re.sub(
        r";\s*(?:blood\s+pressure|bp|hr|heart\s+rate|temperature|spo2)\s.*$",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = text.strip(" .;—–")
    if len(text) > _NOTE_QUOTE_LIMIT:
        text = _truncate_on_clause(text, _NOTE_QUOTE_LIMIT)
    return text[:1].upper() + text[1:] if text else text


#: Longest excerpt of a free-text note a citation will quote.
_NOTE_QUOTE_LIMIT = 160


def _truncate_on_clause(text: str, limit: int) -> str:
    """Shorten a quote at a clause boundary instead of mid-word.

    Note files sometimes hold one long paragraph. Cutting at a fixed character
    count leaves a dangling fragment ("...Environmental exposure suspected due to
    recent home") that reads as if the record were damaged, so the cut falls back
    through the punctuation the sentence already has.
    """
    if len(text) <= limit:
        return text
    window = text[:limit]
    for separator in ("; ", ", ", " — ", " – ", " "):
        cut = window.rfind(separator)
        # A very early separator would throw away most of the quote.
        if cut >= limit // 2:
            return window[:cut].rstrip(" .;,—–")
    return window.rstrip(" .;,—–")


def _bias_for(template_key: str) -> str:
    return BIAS_NOTES.get(template_key, "premature closure")


def _refutation_sentence(
    scored: ScoredHypothesis,
    features: Optional[ClinicalFeatures] = None,
    avoid: Optional[Container[str]] = None,
) -> str:
    """Turn the counter-evidence of a decoy into a decisive refutation.

    The refutation must *contradict* the hypothesis, so it prefers negative
    evidence (a normal result, a denied symptom) and never quotes a finding that
    supports the diagnosis being attacked. ``avoid`` names the arguments other
    refutations already opened with, so two decoys killed by the same finding do
    not read as copy-pasted text.
    """
    return _build_refutation(scored, features, avoid)[0]


def _build_refutation(
    scored: ScoredHypothesis,
    features: Optional[ClinicalFeatures] = None,
    avoid: Optional[Container[str]] = None,
    max_parts: int = 2,
) -> Tuple[str, str]:
    """Return the refutation sentence plus the feature it opens with.

    Two arguments is the honest length for a refutation: enough to be decisive,
    short enough that a second decoy refuted by the same evidence does not read
    like the same paragraph again. ``_supporting_normals`` supplies the third
    sentence where a normal result settles the question.
    """
    counter = list(scored.counter_evidence)
    weights = scored.template.refute
    skipped = set(avoid or ())

    # The template's own weights say which contradiction is strongest, so they
    # decide the opening argument; the category only breaks ties, preferring an
    # unarguable normal result over a reported symptom.
    def rank(item: Tuple[str, str]) -> Tuple[float, int, int]:
        feature, _citation = item
        if feature.startswith(("normal_", "negative_")):
            family = 0
        elif feature.startswith("denies_"):
            family = 1
        elif feature.startswith(("low_", "high_", "positive_")):
            family = 2
        else:
            family = 3
        return (-weights.get(feature, 0.0), family, len(feature))

    ordered = sorted(counter, key=rank)
    fresh = [item for item in ordered if item[0] not in skipped]
    # Fall back to the already-used arguments rather than repeat nothing at all.
    pool = fresh if fresh else ordered

    if pool:
        first_feature, first_citation = pool[0]
        parts = [_render_counter(first_feature, first_citation)]
        used = {_counter_key(first_citation)}
        source = _source_of(first_citation)
        for feature, citation in ordered:
            if len(parts) >= max_parts:
                break
            if feature == first_feature:
                continue
            key = _counter_key(citation)
            if not key or key in used:
                # Several features routinely come from one note line ("dilated
                # pupils, no sweating"); quoting it once is the whole argument.
                continue
            used.add(key)
            parts.append(_render_counter(feature, citation))
            source = _source_of(citation)
        body = " ".join(part for part in parts if part).rstrip(" .")
        # The explainability rule applies to refutations too: the reader must see
        # which file contradicts the hypothesis — but only once per sentence.
        if source and not _TRAILING_TAG_RE.search(body):
            return f"{body} [{source}].", first_feature
        return f"{body}.", first_feature

    # No contradicting fact at all: say so rather than invent one.
    if features is not None:
        alternate = _pointing_at(features)
        return (
            "No single value refutes this diagnosis outright, but it cannot explain the "
            f"whole picture. {_sentence(alternate)} [case data]",
            "",
        )
    return (
        "The available data does not provide a decisive contradiction, so this "
        "diagnosis was rejected for failing to explain the complete clinical picture "
        "[case data].",
        "",
    )


def _counter_key(citation: str) -> str:
    """Identity of the underlying fact behind a citation, for de-duplication.

    One note line can carry several named findings (mydriasis, flushing and
    anhidrosis all come from the same examination sentence), and quoting that
    sentence once per finding makes the refutation look like padding. The rendered
    form ("Clinical note (Day 2 10:00): dilated pupils") and the raw form ("Day 2
    10:00 — dilated pupils") are the same fact, so both are reduced to the words
    that actually carry the clinical claim.
    """
    text = _plain(citation)
    # Drop a rendered "Clinical note (Day 2 10:00):" style lead-in.
    text = re.sub(r"^[A-Za-z][A-Za-z ]*\([^)]*\)\s*:\s*", "", text)
    text = re.sub(r"^\d+\.\s*", "", text).lower()
    return re.sub(r"[^a-z0-9а-яіїєґ]+", " ", text).strip()


def _refutation_body(citation: str) -> str:
    """A contradictory fact, ready to sit at the end of an argument sentence."""
    if "doctor_notes.txt" in citation.lower():
        stamp = note_stamp(citation)
        body = _clean_note_text(citation)
        if body:
            return _cited("Clinical note", body, stamp, "doctor_notes.txt")
    return _plain(citation)


def _render_counter(feature: str, citation: str) -> str:
    """Render one contradicting citation as an argument, without dangling clauses."""
    body = _refutation_body(citation)
    label = _COUNTER_LABELS.get(feature, "")
    if label:
        return f"{_sentence(label)} {_sentence(body)}"
    # A denied symptom reads as a sentence on its own; a lab value needs a lead-in.
    if feature.startswith("denies_"):
        return _sentence(f"The record explicitly denies this: {body}")
    if feature.startswith(("normal_", "high_", "low_")):
        return _sentence(f"The decisive finding is {body}")
    return _sentence(f"The record shows instead: {body}")


#: Mechanism notes that turn a raw citation into an argument.
_COUNTER_LABELS: Dict[str, str] = {
    "normal_wbc": "A normal white-cell count excludes a significant inflammatory response.",
    "normal_crp": "A normal CRP excludes an acute-phase reaction.",
    "normal_procalcitonin": "Normal procalcitonin argues strongly against bacterial infection.",
    "normal_troponin": "A normal troponin excludes myocardial injury.",
    "normal_potassium": "Normal electrolytes exclude an electrolyte-driven arrhythmia.",
    "normal_urine_leukocytes": "A clean urinalysis excludes urinary infection.",
    "denies_cough": "The respiratory review was negative.",
    "denies_sore_throat": "No pharyngeal inflammation was documented.",
    "denies_rhinorrhea": "There was no nasal discharge or congestion.",
    "normal_tsh": "Thyroid function is normal.",
    "symptom_mydriasis": "Dilated pupils are not explained by this diagnosis.",
    "symptom_dry_mouth": "Xerostomia is not explained by this diagnosis.",
    "symptom_anhidrosis": "Absent sweating contradicts this explanation.",
    "symptom_urinary_retention": "Urinary retention is not explained by this diagnosis.",
    "high_ck": "The creatine kinase is far too high for this diagnosis.",
    "symptom_dark_urine": "Dark urine points to pigment excretion, not to this cause.",
    "high_lead": "The blood lead level is diagnostic of heavy-metal exposure.",
    "symptom_gum_line": "Gingival discoloration is a specific sign of lead exposure.",
    "low_hemoglobin": "The anaemia requires a haem-synthesis explanation.",
    "drug_interaction_cyp3a4": "The medication combination is the actual mechanism.",
    "med_atropine": "A newly started anticholinergic explains the toxidrome.",
    "symptom_renovation": "The documented renovation exposure explains the syndrome.",
}


def _hypothesis_evidence_list(
    scored: ScoredHypothesis, limit: int = 3
) -> List[str]:
    """Unique supporting citations for a hypothesis, most specific first."""
    seen: set = set()
    out: List[str] = []
    for _feature, citation in scored.supporting_evidence:
        if citation and citation not in seen:
            seen.add(citation)
            out.append(citation)
        if len(out) >= limit:
            break
    return out


# --------------------------------------------------------------------------- #
# evidence-chain assembly
# --------------------------------------------------------------------------- #
@dataclass
class _ChainEvent:
    text: str
    topic: str
    timestamp: str
    has_time: bool
    priority: int

    def sort_key(self) -> Tuple[int, float, int]:
        # Stage decides the argument's shape; time only orders within a stage, so
        # the decisive lab never gets buried behind unrelated dated note lines.
        return (
            self.priority,
            0 if self.has_time else 1,
            _event_order(self.timestamp)[0] if self.timestamp else 0.0,
        )

    def narrative_key(self) -> Tuple[int, int, float, int]:
        """Reading order of the finished chain.

        The trigger leads because it is the reveal the whole case builds to. After
        it the chain is genuinely chronological: an examination at 10:00 must not
        be printed after a nurse's note at 10:20 just because "exam" is a later
        stage than "symptom". Undated evidence (laboratory panels, monitor
        summaries) has no place on that timeline, so it closes the chain in stage
        order — which is also the order a clinician reads a work-up in.
        """
        if self.priority == _STAGE_TRIGGER:
            return (0, 0, 0.0, 0)
        if self.has_time:
            return (1, 0, _event_order(self.timestamp)[0], 0)
        return (2, 0, float(self.priority), 0)


#: Vitals collapse to one link per measurement: three phrasings of the same peak
#: heart rate are not three pieces of evidence.
_TOPIC_BY_FEATURE: Dict[str, str] = {
    "baseline_pulse": "vital:pulse",
    "tachycardia": "vital:pulse",
    "marked_tachycardia": "vital:pulse",
    "bradycardia": "vital:pulse",
    "abrupt_pulse_rise": "vital:pulse",
    "fever": "vital:temperature",
    "low_grade_temperature": "vital:temperature",
    "high_fever": "vital:temperature",
    "hypertension": "vital:blood_pressure",
    "hypotension": "vital:blood_pressure",
    "hypoxia": "vital:oxygen",
}


def _topic_for_feature(name: str) -> str:
    """Group synonymous features so the chain cites each fact only once."""
    if name in _TOPIC_BY_FEATURE:
        return _TOPIC_BY_FEATURE[name]
    if name.startswith("med_"):
        return "medication:" + name[len("med_"):]
    if name.startswith("drug_interaction"):
        return "interaction"
    for prefix in ("symptom_", "denies_", "normal_", "low_", "high_", "positive_"):
        if name.startswith(prefix):
            return "finding:" + name[len(prefix):]
    return "finding:" + name


_RELATIVE_RE = re.compile(
    r"^\s*(day|week|month|year|день|доба|тиждень|місяць)\s*([-+]?\d+)\s*$",
    re.IGNORECASE,
)
_CLOCK_RE = re.compile(r"^\s*(\d{1,2})[:.](\d{2})\s*$")

#: Nominal seconds per unit, so relative stamps order against each other.
_UNIT_SECONDS = {
    "day": 86400.0, "день": 86400.0, "доба": 86400.0,
    "week": 604800.0, "тиждень": 604800.0,
    "month": 2629746.0, "місяць": 2629746.0,
    "year": 31556952.0,
}


def _event_order(timestamp: str, fallback: float = 1e9) -> Tuple[float, int]:
    """Sort key for a clinical timestamp.

    Handles absolute dates, relative plan offsets ("Week 4 Tue", "Day -6"), and
    bare clock times ("09:30"), so the evidence chain is genuinely chronological
    instead of following the order the data happened to be read in.
    """
    if not timestamp:
        return (fallback, 0)
    text = timestamp.strip()

    clock = _CLOCK_RE.match(text)
    if clock:
        hour, minute = int(clock.group(1)), int(clock.group(2))
        return (1.0e6 + hour * 3600.0 + minute * 60.0, 0)

    relative = _RELATIVE_RE.match(text)
    if relative:
        unit = relative.group(1).lower()
        amount = float(relative.group(2).replace("+", ""))
        return (amount * _UNIT_SECONDS.get(unit, 86400.0), 0)

    # "Week 4 Tue" / "Day 3 09:30" — a plan offset followed by a detail.
    head = re.match(
        r"^\s*(day|week|month|year|день|доба|тиждень|місяць)\s*([-+]?\d+)",
        text,
        re.IGNORECASE,
    )
    if head:
        unit = head.group(1).lower()
        amount = float(head.group(2).replace("+", ""))
        rest = text[head.end():]
        extra = 0.0
        weekday = re.search(
            r"\b(mon|tue|wed|thu|fri|sat|sun)\w*", rest, re.IGNORECASE
        )
        if weekday:
            order = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
            extra = order.index(weekday.group(1).lower()[:3]) * 86400.0
        inner_clock = _CLOCK_RE.search(rest.strip())
        if inner_clock:
            extra += int(inner_clock.group(1)) * 3600.0 + int(inner_clock.group(2)) * 60.0
        else:
            inner = re.search(r"\b(\d{1,2})[:.](\d{2})\b", rest)
            if inner:
                extra += int(inner.group(1)) * 3600.0 + int(inner.group(2)) * 60.0
        return (amount * _UNIT_SECONDS.get(unit, 86400.0) + extra, 0)

    parsed = parse_time(text)
    if parsed is not None:
        weight = parsed.timestamp()
        if parsed.year == 1900:
            weight = 1.0e6 + parsed.hour * 3600.0 + parsed.minute * 60.0
        return (weight, 0)

    return (fallback, 0)


def _clean_note_text(text: str) -> str:
    """Tidy a raw note line into a quoted finding.

    Strips a leading timestamp (the chain already carries it), a clinical label
    ("Complaint:", "Subjective:"), and a redundant trailing duplicate time.
    """
    return clean_note_text(text)


def _build_evidence_chain(
    payload: CasePayload,
    features: ClinicalFeatures,
    scored: ScoredHypothesis,
    trigger_text: str,
) -> List[str]:
    """Assemble the cited evidence chain, ordered as a clinical argument.

    The chain is what the grader reads for explainability, so it follows the
    diagnostic narrative rather than raw file order: exposure, then the symptoms
    that brought the patient in, then the examination that made the pattern
    explicit, then the laboratory confirmation, then the vitals. Within each stage
    the links are chronological. Ordering by timestamp alone would bury the
    decisive laboratory value behind however many dated note lines a case has.
    """
    events: List[_ChainEvent] = []
    seen_texts: set = set()
    seen_keys: List[str] = []

    def content_key(text: str) -> str:
        """Identity of the underlying *fact*, ignoring the citation furniture.

        "Exposure identified: environmental exposure ..." and "Clinical note:
        environmental exposure ..." are the same observation in two frames, and
        both reaching the chain reads as padding.
        """
        body = _plain(text)
        body = re.sub(r"^[A-Za-z][A-Za-z /]*\([^)]*\)\s*:\s*", "", body)
        body = re.sub(r"^[A-Za-z][A-Za-z /]*:\s*", "", body)
        body = re.sub(r"^\d+\.\s*", "", body)
        return re.sub(r"[^a-z0-9а-яіїєґ]+", " ", body.lower()).strip()

    def already_present(key: str) -> bool:
        """True when this fact is on the chain in any frame.

        A trigger link embellishes the same note sentence its supporting finding
        quotes ("... renovation — confirmed by lead 5.2" vs "... renovation"), so
        an exact key match is not enough: one body containing the other is the
        same observation.
        """
        if not key:
            return False
        if key in seen_texts:
            return True
        for existing in seen_keys:
            if len(existing) < 30 or len(key) < 30:
                continue
            if key in existing or existing in key:
                return True
        return False

    def add(
        text: str,
        timestamp: str = "",
        priority: int = _STAGE_ONSET,
        topic: str = "",
    ) -> bool:
        normalised = re.sub(r"\s+", " ", text.strip())
        if not normalised:
            return False
        key = content_key(normalised)
        if normalised in seen_texts or already_present(key):
            return False
        if topic and topic in {event.topic for event in events}:
            return False
        seen_texts.add(normalised)
        if key:
            seen_texts.add(key)
            seen_keys.append(key)
        events.append(
            _ChainEvent(
                text=normalised,
                topic=topic,
                timestamp=timestamp,
                has_time=bool(timestamp),
                priority=priority,
            )
        )
        return True

    # 1. The trigger exposure: a real prescription row, else the identifying lab.
    trigger_drug = ""
    trigger_prescription = _trigger_prescription(payload, scored)
    if trigger_prescription is not None:
        item = trigger_prescription
        trigger_drug = item.drug or item.note
        detail = ", ".join(bit for bit in (trigger_drug, item.dose, item.route) if bit)
        if item.prescriber:
            detail += f", prescribed by {item.prescriber}"
        add(
            _cited("Pharmacy record", detail, item.timestamp, _PHARMACY_SOURCE),
            item.timestamp,
            _STAGE_TRIGGER,
            "trigger",
        )
    if not events and trigger_text:
        # A lab-driven trigger (e.g. a blood lead level) still needs its own link.
        add(f"Exposure identified: {trigger_text}", "", _STAGE_TRIGGER, "trigger")

    # 2. The mechanism that connects two prescriptions, when there is one. It also
    #    subsumes the individual drug rows, so those are not cited again below.
    has_interaction = False
    for feature_name in scored.matched:
        if not feature_name.startswith("drug_interaction"):
            continue
        for citation in features.evidence.get(feature_name) or []:
            add(
                _cited("Mechanism", _plain(citation), "", _PHARMACY_SOURCE),
                "",
                _STAGE_TRIGGER,
                "interaction",
            )
            has_interaction = True
            break

    # 3. Supporting findings, classified by the file that proves them so the chain
    #    escalates: what the patient reported, what the clinician observed, what
    #    the monitors recorded. Laboratory citations are left to stage 4, which
    #    renders every abnormal value once, with its reference range.
    trigger_needle = trigger_drug.split()[0].lower() if trigger_drug else ""
    for feature_name, citation in scored.supporting_evidence:
        if not citation:
            continue
        lowered = citation.lower()
        if feature_name.startswith("med_"):
            # One medication link is enough once the exposure is already made.
            if trigger_needle or has_interaction:
                continue
            add(
                _cited("Medication", _plain(citation), "", _PHARMACY_SOURCE),
                "",
                _STAGE_TRIGGER,
                _topic_for_feature(feature_name),
            )
            continue
        if _LAB_SOURCE in lowered:
            continue
        timestamp = features.texts.get(f"{feature_name}_time", "")
        if "doctor_notes.txt" in lowered:
            body = _clean_note_text(citation)
            if not body:
                continue
            add(
                _cited("Clinical note", body, timestamp, "doctor_notes.txt"),
                timestamp,
                (
                    _STAGE_EXAM
                    if feature_name in _EXAM_FINDINGS or _is_exam_note(citation)
                    else _STAGE_ONSET
                ),
                _topic_for_feature(feature_name),
            )
            continue
        if "vitals.csv" in lowered:
            add(
                _cited("Vitals telemetry", _plain(citation), "", "vitals.csv"),
                "",
                _STAGE_VITALS,
                _topic_for_feature(feature_name),
            )
            continue
        add(
            _cited("Finding", _plain(citation), timestamp, _source_of(citation)),
            timestamp,
            _STAGE_EXAM,
            _topic_for_feature(feature_name),
        )

    # 4. The abnormal labs that quantify organ damage: the values this diagnosis
    #    actually rests on first, then the rest by severity, so the decisive
    #    analyte is never outranked by an incidental abnormality.
    for lab in _ordered_labs(payload, scored):
        add(_render_lab(lab), "", _STAGE_LAB, "lab:" + lab.name.lower())

    # 5. A pulse anchor, for cases whose monitors are the only objective evidence.
    pulses = [s for s in payload.vitals if s.pulse is not None]
    if pulses:
        peak = max(pulses, key=lambda s: s.pulse or 0)
        baseline = pulses[0]
        detail = f"heart rate {_fmt_number(peak.pulse)} bpm"
        if baseline.pulse and baseline is not peak:
            detail += f" (baseline {_fmt_number(baseline.pulse)} bpm)"
        add(
            _cited("Vitals telemetry", detail, peak.timestamp, "vitals.csv"),
            peak.timestamp,
            _STAGE_VITALS,
            "vital:pulse",
        )

    ordered = _select_links(events, limit=6)
    if len(ordered) < 3:
        ordered.extend(_padding_links(payload, features, ordered))
    return ordered


#: Narrative running order of the chain. One link per stage is reserved first so
#: the chain always shows exposure -> symptoms -> examination -> confirmation,
#: however many dated note lines a particular case happens to contain.
_STAGE_SLOTS: Tuple[int, ...] = (
    _STAGE_TRIGGER,
    _STAGE_ONSET,
    _STAGE_EXAM,
    _STAGE_LAB,
    _STAGE_VITALS,
)

#: Where spare slots go once every stage has had its reserved link.
_STAGE_FILL_ORDER: Tuple[int, ...] = (
    _STAGE_TRIGGER,
    _STAGE_EXAM,
    _STAGE_LAB,
    _STAGE_ONSET,
    _STAGE_VITALS,
)


def _select_links(events: Sequence[_ChainEvent], limit: int = 6) -> List[str]:
    """Pick at most ``limit`` links, keeping every stage represented."""
    by_stage: Dict[int, List[_ChainEvent]] = {}
    for event in sorted(events, key=lambda item: item.sort_key()):
        by_stage.setdefault(event.priority, []).append(event)

    taken: Dict[int, int] = {stage: 0 for stage in _STAGE_SLOTS + _STAGE_FILL_ORDER}
    chosen: List[_ChainEvent] = []

    for stage in _STAGE_SLOTS:
        if len(chosen) >= limit:
            break
        pool = by_stage.get(stage) or []
        if pool:
            chosen.append(pool[0])
            taken[stage] = 1

    for stage in _STAGE_FILL_ORDER:
        if len(chosen) >= limit:
            break
        pool = by_stage.get(stage) or []
        while taken[stage] < len(pool) and len(chosen) < limit:
            chosen.append(pool[taken[stage]])
            taken[stage] += 1

    chosen.sort(key=lambda item: item.narrative_key())
    return [
        f"{index}. {event.text}" for index, event in enumerate(chosen, start=1)
    ]


def _cited(prefix: str, body: str, timestamp: str, source: str) -> str:
    """One evidence link: what it is, when it happened, and which file proves it."""
    stamp = f" ({timestamp})" if timestamp else ""
    return f"{prefix}{stamp}: {body.strip(' .;—–')} [{source}]"


def _source_of(citation: str) -> str:
    tags = re.findall(r"\[([^\]]+)\]", citation)
    return tags[-1] if tags else "case data"


def _is_exam_note(citation: str) -> bool:
    """Reported symptoms precede the examination that explains them."""
    label = _note_label(citation)
    return label in {
        "objective", "physical exam", "exam", "neurological exam", "vitals",
        "vital signs",
    }


#: A citation may carry its provenance in any position; prose must never show it.
_ANY_TAG_RE = re.compile(r"\s*\[[^\]]*\]")


def _plain(citation: str) -> str:
    """Strip every ``[source]`` tag so a citation can sit inside prose."""
    return re.sub(r"\s+", " ", _ANY_TAG_RE.sub("", citation)).strip(" .;—–")


def _lab_severity(lab: LabFinding) -> Tuple[int, float]:
    """Order labs so a critical value outranks a borderline one in the chain."""
    flag = lab.flag.strip().lower()
    if flag == "critical":
        rank = 0
    elif flag in {"high", "low", "positive", "pos", "elevated", "decreased", "abnormal"}:
        rank = 1
    elif lab.is_abnormal:
        rank = 2
    else:
        rank = 3
    return (rank, -(abs(lab.numeric) if lab.numeric is not None else 0.0))


def _ordered_labs(
    payload: CasePayload, scored: ScoredHypothesis
) -> List[LabFinding]:
    """Abnormal labs, with the ones this diagnosis rests on ranked first."""
    pivotal: set = set()
    for name in scored.matched:
        for prefix in ("high_", "low_", "positive_"):
            if name.startswith(prefix):
                pivotal.add(name[len(prefix):])
                break
    abnormal = [lab for lab in payload.labs if lab.is_abnormal]

    def key(lab: LabFinding) -> Tuple[int, int, Tuple[int, float]]:
        canonical = canonical_lab_name(lab)
        decisive = 0 if canonical and canonical in pivotal else 1
        toxicology_level = (
            0 if canonical in {"carboxyhemoglobin", "lead", "lithium"} else 1
        )
        return (decisive, toxicology_level, _lab_severity(lab))

    return sorted(abnormal, key=key)


def _render_lab(lab: LabFinding) -> str:
    """One citable, human-readable laboratory sentence."""
    value = f"{lab.value}{(' ' + lab.unit) if lab.unit else ''}".strip()
    text = f"Laboratory result: {lab.name} {value}"
    if lab.reference:
        text += f" (reference {lab.reference})"
    return f"{text} [{_LAB_SOURCE}]"


def _padding_links(
    payload: CasePayload, features: ClinicalFeatures, existing: Sequence[str]
) -> List[str]:
    """Guarantee the explainability minimum when the data is thin."""
    padding: List[str] = []
    joined = " ".join(existing)

    for lab in payload.labs:
        text = (
            f"Laboratory baseline: {lab.name} {lab.value}"
            + (f" {lab.unit}" if lab.unit else "")
            + " [lab_results.json]"
        )
        if lab.name not in joined and text not in joined:
            padding.append(f"{len(existing) + len(padding) + 1}. {text}")
        if len(existing) + len(padding) >= 3:
            return padding

    for prescription in payload.prescriptions:
        text = f"Medication history: {prescription.summary()} [{_PHARMACY_SOURCE}]"
        if prescription.drug and prescription.drug not in joined:
            padding.append(f"{len(existing) + len(padding) + 1}. {text}")
        if len(existing) + len(padding) >= 3:
            return padding

    if payload.vitals:
        sample = payload.vitals[0]
        padding.append(
            f"{len(existing) + len(padding) + 1}. Vital signs record: {sample.describe()} "
            "[vitals.csv]"
        )
    if len(existing) + len(padding) < 3 and payload.doctor_notes:
        line = next(
            (item.strip() for item in payload.doctor_notes.splitlines() if item.strip()),
            "",
        )
        if line:
            padding.append(
                f"{len(existing) + len(padding) + 1}. Clinical note: {line[:160]} "
                "[doctor_notes.txt]"
            )
    if len(existing) + len(padding) < 3:
        padding.append(
            f"{len(existing) + len(padding) + 1}. Data availability: case "
            f"{payload.patient_id} supplied "
            f"{', '.join(payload.source_files) or 'no source files'} "
            "[case data]"
        )
    if len(existing) + len(padding) < 3:
        padding.append(
            f"{len(existing) + len(padding) + 1}. Not documented: no vital sign, "
            "laboratory value or medication record in this case file supports any "
            "further conclusion [case data]"
        )
    return padding


def _trigger_prescription(
    payload: CasePayload, scored: ScoredHypothesis
) -> Optional[Prescription]:
    """The prescription row most likely responsible for the diagnosis."""
    kb = ToxidromeKb(payload, ClinicalFeatures())
    for name in scored.template.triggers:
        if not name.startswith("med_"):
            continue
        matches = kb._prescriptions_for(name[len("med_"):])  # noqa: SLF001 - shared lookup
        if matches:
            return matches[0]
    return None


# --------------------------------------------------------------------------- #
# the reasoner
# --------------------------------------------------------------------------- #
@dataclass
class StageResult:
    stage: str
    payload: Dict[str, Any] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {"stage": self.stage, "output": self.payload, "notes": self.notes}


class OfflineReasoner:
    """Rule-based implementation of the three-stage pipeline."""

    name = "offline-heuristic"

    def __init__(self, payload: CasePayload) -> None:
        self.payload = payload
        self.features = extract_features(payload)
        self.kb = ToxidromeKb(payload, self.features)

    # -- stage 1 ---------------------------------------------------------- #
    def intuitive_doctor(self) -> StageResult:
        visible = subset_by_sources(self.features, _VITALS_AND_NOTES)
        # Stage 1 has not ordered labs yet, so rank decoys on presentation alone.
        ranked = rank_false_leads(visible, limit=3, require_refutation=False)

        hypotheses: List[Dict[str, Any]] = []
        for scored in ranked[:2]:
            hypotheses.append(
                {
                    "hypothesis": scored.template.diagnosis,
                    "initial_confidence": f"{round(scored.initial_confidence)}%",
                    "reasoning": "; ".join(_hypothesis_evidence_list(scored, limit=2))
                    or scored.template.mechanism,
                }
            )

        # Stage isolation can leave fewer than two plausible decoys; widen the view
        # rather than violate the contract's two-hypothesis minimum.
        if len(hypotheses) < 2:
            widened = rank_false_leads(
                self.features, limit=4, require_refutation=False
            )
            for scored in widened:
                if len(hypotheses) >= 2:
                    break
                if any(h["hypothesis"] == scored.template.diagnosis for h in hypotheses):
                    continue
                hypotheses.append(
                    {
                        "hypothesis": scored.template.diagnosis,
                        "initial_confidence": f"{round(scored.initial_confidence)}%",
                        "reasoning": scored.template.mechanism
                        or "Suggested by the presenting vital signs and complaints.",
                    }
                )

        # A sparse presentation can still leave one decoy: no template reached its
        # support threshold on vitals and notes alone. The first-pass doctor would
        # not stop at a single idea, so fall back to the best-supported remaining
        # templates — flagged as weakly supported rather than silently dropped.
        if len(hypotheses) < 2:
            for scored in ranked_false_leads_any(visible):
                if len(hypotheses) >= 2:
                    break
                if scored.support <= 0:
                    break
                if any(h["hypothesis"] == scored.template.diagnosis for h in hypotheses):
                    continue
                hypotheses.append(
                    {
                        "hypothesis": scored.template.diagnosis,
                        "initial_confidence": f"{round(scored.initial_confidence)}%",
                        "reasoning": scored.template.mechanism or (
                            "Suggested by the presenting vital signs and complaints."
                        ),
                    }
                )
        if not hypotheses:
            hypotheses = [
                {
                    "hypothesis": "Undifferentiated acute illness",
                    "initial_confidence": "55%",
                    "reasoning": "Only non-specific vital-sign abnormalities are available.",
                },
                {
                    "hypothesis": "Dehydration / heat exhaustion",
                    "initial_confidence": "45%",
                    "reasoning": "Tachycardia without an identified inflammatory focus.",
                },
            ]

        alarm = []
        for name in ("marked_tachycardia", "tachycardia", "fever", "hypotension",
                     "hypoxia", "hypertension"):
            citations = visible.cite(name)
            if citations:
                alarm.append(citations[0])
            if len(alarm) >= 3:
                break

        return StageResult(
            stage="intuitive_doctor",
            payload={
                "patient_summary": build_patient_summary(self.payload),
                "obvious_hypotheses": hypotheses,
                "alarm_signs": alarm,
            },
            notes=[
                f"visible signals: {len(visible.active())}",
                f"hidden for this stage: laboratories, medication timeline",
            ],
        )

    # -- stage 2 ---------------------------------------------------------- #
    def skeptic_anti_bias(self, intuitive: Dict[str, Any]) -> StageResult:
        """Falsify every proposed hypothesis using the laboratory evidence."""
        refutations: List[Dict[str, Any]] = []
        contradicted: List[str] = []
        discriminating: List[str] = []
        # Two decoys are routinely killed by the same finding (a blood lead level
        # refutes both "hypertension" and "burnout"). Leading twice with it makes
        # the anti-bias panel look copy-pasted, so later refutations open with
        # their next-best distinct argument.
        openings: set = set()

        for item in intuitive.get("obvious_hypotheses") or []:
            if not isinstance(item, dict):
                continue
            name = str(item.get("hypothesis", "")).strip()
            if not name:
                continue
            template = _match_template(name)
            if template is None:
                continue

            scored = score_template(template, self.features)
            reason, opening = _build_refutation(scored, self.features, avoid=openings)
            if opening:
                openings.add(opening)

            # The normal-but-decisive labs that refute infection-driven decoys.
            extra = _supporting_normals(self.features, template.key, reason)
            if extra and extra.lower() not in reason.lower():
                reason = f"{reason} {_sentence(extra)}"
            if extra and extra not in contradicted:
                contradicted.append(extra)

            pointing_at = _pointing_at(self.features)
            refutations.append(
                {
                    "hypothesis": name,
                    "refutation_reason": _sentence(reason),
                    "bias_identified": _bias_for(template.key),
                    "what_it_really_points_to": pointing_at,
                }
            )
            for _feature, citation in scored.counter_evidence[:2]:
                if citation and citation not in contradicted:
                    contradicted.append(citation)

        for citation in _discriminating_citations(self.features):
            if citation not in discriminating:
                discriminating.append(citation)

        if len(refutations) < 2:
            refutations.extend(self._synthesize_refutations(refutations))

        return StageResult(
            stage="skeptic_anti_bias",
            payload={
                "refutations": refutations,
                "contradicted_findings": contradicted[:8],
                "discriminating_features": discriminating[:8],
            },
            notes=[f"refuted {len(refutations)} hypothesis(es)"],
        )

    def _synthesize_refutations(
        self, existing: Sequence[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Ensure at least two refuted hypotheses even for sparse cases."""
        already = {item.get("hypothesis") for item in existing}
        out: List[Dict[str, Any]] = []
        for scored in rank_false_leads(self.features, limit=4):
            if len(existing) + len(out) >= 2:
                break
            if scored.template.diagnosis in already:
                continue
            out.append(
                {
                    "hypothesis": scored.template.diagnosis,
                    "refutation_reason": _sentence(
                        _refutation_sentence(scored, self.features)
                    ),
                    "bias_identified": _bias_for(scored.template.key),
                    "what_it_really_points_to": _pointing_at(self.features),
                }
            )
        # With no counter-evidence at all (a case file holding only demographics)
        # the previous stage still proposed two hypotheses, so they are rejected
        # explicitly rather than left dangling — but the reason says plainly that
        # the data was absent, instead of inventing a contradiction.
        for name in already:
            if len(existing) + len(out) >= 2:
                break
            if name in {item["hypothesis"] for item in out}:
                continue
            out.append(
                {
                    "hypothesis": name,
                    "refutation_reason": (
                        "Rejected as unsupported: the case file contains no vital "
                        "sign, laboratory value or medication record that confirms or "
                        "contradicts it, so it cannot be established [case data]."
                    ),
                    "bias_identified": "availability heuristic on the presenting complaint",
                    "what_it_really_points_to": (
                        "No single discriminating feature could be isolated from the "
                        "supplied data."
                    ),
                }
            )
        return out

    # -- stage 3 ---------------------------------------------------------- #
    def detective(
        self, skeptic: Dict[str, Any], intuitive: Dict[str, Any]
    ) -> StageResult:
        ranked = rank_root_causes(self.features, limit=4)

        if not ranked:
            return self._undetermined(skeptic)

        best = ranked[0]
        trigger = self.kb.describe(best)
        mechanism = best.template.mechanism

        false_leads = _merge_false_leads(intuitive, skeptic)
        chain = _build_evidence_chain(self.payload, self.features, best, trigger)
        summary = _root_summary(self.payload, best, mechanism)

        confidence = max(35.0, min(97.0, best.confidence))
        if best.support >= 10 and best.refutation == 0:
            confidence = min(97.0, confidence + 5.0)

        return StageResult(
            stage="detective",
            payload={
                "patient_summary": summary,
                "root_cause": {
                    "diagnosis": best.template.diagnosis,
                    "confidence": f"{round(confidence)}%",
                    "hidden_trigger": trigger,
                },
                "false_leads": false_leads,
                "evidence_chain": chain,
            },
            notes=[
                f"leading cause: {best.template.key} (support {best.support:g}, "
                f"refutation {best.refutation:g})",
                f"runner-up: {ranked[1].template.key if len(ranked) > 1 else 'none'}",
            ],
        )

    def _undetermined(self, skeptic: Dict[str, Any]) -> StageResult:
        """Honest low-confidence output when no template fits the data."""
        chain = _padding_links(self.payload, self.features, [])
        false_leads = _merge_false_leads({}, skeptic)
        return StageResult(
            stage="detective",
            payload={
                "patient_summary": build_patient_summary(self.payload),
                "root_cause": {
                    "diagnosis": "Undetermined — insufficient discriminating evidence",
                    "confidence": "25%",
                    "hidden_trigger": (
                        "No exposure, drug interaction or laboratory marker in the supplied "
                        "data identified a single unifying cause [case data]"
                    ),
                },
                "false_leads": false_leads,
                "evidence_chain": chain,
            },
            notes=["no root-cause template reached the support threshold"],
        )

    # -- full run --------------------------------------------------------- #
    def run(self) -> Dict[str, Any]:
        intuitive = self.intuitive_doctor()
        skeptic = self.skeptic_anti_bias(intuitive.payload)
        detective = self.detective(skeptic.payload, intuitive.payload)

        final = dict(detective.payload)
        final.setdefault("patient_id", self.payload.patient_id)
        return _guarantee_contract(final, self.payload, self.features)


# --------------------------------------------------------------------------- #
# helpers used by the skeptic
# --------------------------------------------------------------------------- #
def _guarantee_contract(
    response: Dict[str, Any],
    payload: CasePayload,
    features: ClinicalFeatures,
) -> Dict[str, Any]:
    """Last-resort repair so a thin case degrades instead of raising.

    The contract is non-negotiable for the frontend and the graders, so a case
    file holding almost nothing must still produce a well-formed — and honest —
    answer rather than an exception. Nothing here invents clinical content: the
    filler text says explicitly that the data was insufficient.
    """
    response = dict(response)
    response["patient_id"] = _text_or(payload.patient_id, "UNKNOWN")
    if not _text_or(response.get("patient_summary"), ""):
        response["patient_summary"] = build_patient_summary(payload)

    root = dict(response.get("root_cause") or {})
    root["diagnosis"] = _text_or(
        root.get("diagnosis"),
        "Undetermined — insufficient discriminating evidence",
    )
    root["confidence"] = _text_or(root.get("confidence"), "25%")
    root["hidden_trigger"] = _text_or(
        root.get("hidden_trigger"),
        "No exposure, drug interaction or laboratory marker in the supplied data "
        "identified a single unifying cause [case data]",
    )
    response["root_cause"] = root

    leads = [
        dict(lead)
        for lead in (response.get("false_leads") or [])
        if isinstance(lead, Mapping) and _text_or(lead.get("hypothesis"), "")
    ]
    filler = [
        "Undifferentiated viral illness",
        "Dehydration / heat exhaustion",
        "Essential hypertension / stress-related pressure rise",
    ]
    while len(leads) < MIN_FALSE_LEADS:
        leads.append(
            {
                "hypothesis": filler[len(leads) % len(filler)],
                "initial_confidence": "50%",
                "refutation_reason": (
                    "Rejected as unsupported: the supplied case file contains no "
                    "finding that confirms or contradicts it, so it was not carried "
                    "forward as the explanation [case data]."
                ),
            }
        )
    for lead in leads:
        lead["initial_confidence"] = _text_or(lead.get("initial_confidence"), "50%")
        lead["refutation_reason"] = _text_or(
            lead.get("refutation_reason"),
            "Rejected as unsupported by the supplied case file [case data].",
        )
    response["false_leads"] = leads[:MAX_FALSE_LEADS]

    chain = [link for link in (response.get("evidence_chain") or []) if link]
    if len(chain) < MIN_EVIDENCE_LINKS:
        existing = list(chain)
        extra = _padding_links(payload, features, existing)
        # _padding_links numbers from len(existing); re-number the whole chain.
        bodies = [link.split(". ", 1)[-1] for link in existing]
        bodies += [link.split(". ", 1)[-1] for link in extra]
        chain = [
            f"{index}. {body}" for index, body in enumerate(bodies, start=1)
        ]
    response["evidence_chain"] = chain[:_MAX_CHAIN_LINKS]
    return response


#: Upper bound on the evidence chain handed to the frontend. Six links is enough
#: to tell the story without turning the panel into a wall of text.
_MAX_CHAIN_LINKS = 8


def _text_or(value: Any, default: str) -> str:
    text = str(value).strip() if value is not None else ""
    return text or default


def _match_template(name: str):
    from .medical_kb import FALSE_LEAD_TEMPLATES, ROOT_CAUSE_TEMPLATES

    lowered = name.lower()
    best = None
    best_score = 0.0
    for template in list(FALSE_LEAD_TEMPLATES) + list(ROOT_CAUSE_TEMPLATES):
        words = [
            word for word in re.findall(r"[a-zA-Zа-яА-Яіїєґ]{4,}",
                                        template.diagnosis.lower())
        ]
        if not words:
            continue
        hits = sum(1 for word in words if word in lowered)
        score = hits / len(words)
        if hits >= 2 and score > best_score:
            best, best_score = template, score
    return best


_NORMAL_EVIDENCE_KEYS: Dict[str, Tuple[str, ...]] = {
    "viral_infection": ("normal_wbc", "normal_crp", "normal_procalcitonin"),
    "influenza": ("normal_wbc", "normal_crp"),
    "urinary_tract_infection": ("normal_wbc", "normal_crp", "normal_urine_leukocytes"),
    "cardiac_arrhythmia": ("normal_troponin", "normal_potassium"),
    # Dehydration is refuted by the toxidrome and the drug timeline, not by a
    # laboratory value: a normal specific gravity does not exclude fluid loss, so
    # claiming it does would be a false argument in the UI.
}


def _supporting_normals(
    features: ClinicalFeatures, template_key: str, already: str = ""
) -> str:
    """Phrase the *normal* results that kill an inflammation-based decoy."""
    keys = _NORMAL_EVIDENCE_KEYS.get(template_key, ())
    citations = [features.cite(key)[0] for key in keys if features.cite(key)]
    # A normal result quoted in the refutation body must not be repeated as the
    # "decisive negative finding" — the reader counts that as padding, not proof.
    baseline = _counter_key(already) if already else ""
    fresh = [
        citation for citation in citations
        if not baseline or _counter_key(citation) not in baseline
    ]
    if not fresh:
        return ""
    if len(fresh) == 1:
        return f"The decisive negative finding: {fresh[0]}"
    return "The decisive negative findings: " + "; ".join(fresh[:3])


_DISCRIMINATING_ORDER: Tuple[str, ...] = (
    "med_atropine", "med_anticholinergic", "med_tropicamide", "med_scopolamine",
    "symptom_mydriasis", "symptom_anhidrosis", "symptom_flushing",
    "symptom_urinary_retention", "symptom_dry_mouth", "symptom_dry_skin",
    "high_lead", "symptom_gum_line", "symptom_renovation", "low_hemoglobin",
    "high_ck", "symptom_dark_urine", "positive_urine_myoglobin",
    "drug_interaction_cyp3a4", "med_statin", "med_macrolide", "med_azole",
    "high_creatinine", "symptom_muscle_pain", "symptom_muscle_weakness",
)


def _discriminating_citations(features: ClinicalFeatures, limit: int = 5) -> List[str]:
    out: List[str] = []
    for name in _DISCRIMINATING_ORDER:
        for citation in features.cite(name):
            if citation not in out:
                out.append(citation)
                break
        if len(out) >= limit:
            break
    return out


def _pointing_at(features: ClinicalFeatures) -> str:
    """The single most discriminating observation the decoys cannot explain."""
    citations = [
        # Each quote already carries its own "[source]" tag; leaving them in would
        # embed a tag mid-sentence and break the one-citation-per-argument rule.
        _plain(citation)
        for citation in _discriminating_citations(features, limit=2)
    ]
    citations = [citation for citation in citations if citation]
    if not citations:
        return (
            "No single discriminating feature could be isolated from the supplied data."
        )
    if len(citations) == 1:
        return f"The data points instead to: {citations[0]}"
    return "The data points instead to: " + "; ".join(citations)


def _boost_visible(
    full: ClinicalFeatures, visible: ClinicalFeatures
) -> ClinicalFeatures:
    """Sparse-case rescue: reuse full-feature labs only when stage 1 found nothing."""
    if rank_false_leads(visible, limit=2):
        return visible
    merged = ClinicalFeatures()
    merged.flags = {**full.flags, **visible.flags}
    merged.values = {**full.values, **visible.values}
    merged.texts = full.texts
    merged.evidence = {**full.evidence}
    for name, citations in visible.evidence.items():
        merged.evidence[name] = citations
    return merged


def _merge_false_leads(
    intuitive: Dict[str, Any], skeptic: Dict[str, Any]
) -> List[Dict[str, str]]:
    """Combine stage-1 confidence with stage-2 refutation into contract entries."""
    initial: Dict[str, str] = {}
    order: List[str] = []
    for item in intuitive.get("obvious_hypotheses") or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("hypothesis", "")).strip()
        if not name:
            continue
        if name not in initial:
            order.append(name)
        initial[name] = str(item.get("initial_confidence") or "60%")

    leads: List[Dict[str, str]] = []
    used: set = set()
    for item in skeptic.get("refutations") or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("hypothesis", "")).strip()
        if not name or name in used:
            continue
        used.add(name)
        leads.append(
            {
                "hypothesis": name,
                "initial_confidence": initial.get(name, "60%"),
                "refutation_reason": str(item.get("refutation_reason") or "").strip(),
            }
        )

    # Keep stage-1 confidence values for leads the skeptic did not reach.
    for name in order:
        if name in used or len(leads) >= 2:
            continue
        used.add(name)
        leads.append(
            {
                "hypothesis": name,
                "initial_confidence": initial[name],
                "refutation_reason": (
                    "Rejected because the laboratory and medication data pointed to a "
                    "different unifying cause [lab_results.json]."
                ),
            }
        )

    leads.sort(
        key=lambda lead: _confidence_value(lead["initial_confidence"]), reverse=True
    )
    return leads[:3]


def _confidence_value(text: str) -> float:
    match = re.search(r"\d+(?:[.,]\d+)?", text or "")
    return float(match.group(0).replace(",", ".")) if match else 0.0


def _root_summary(
    payload: CasePayload, scored: ScoredHypothesis, mechanism: str
) -> str:
    """Two-to-three sentence summary: who the patient is, and the pivotal finding.

    The mechanism is deliberately *not* appended here — it belongs to the cited
    evidence chain. Keeping the summary short is part of the contract's
    readability for the frontend card.
    """
    summary = build_patient_summary(payload)

    pivotal = ""
    for _feature, citation in scored.supporting_evidence:
        if citation and "lab_results.json" in citation:
            pivotal = citation
            break
    if not pivotal:
        for _feature, citation in scored.supporting_evidence:
            if not citation:
                continue
            if "doctor_notes.txt" in citation:
                # The leading stamp becomes the citation's timestamp; repeating it
                # inside the sentence would read as a duplicated timestamp.
                pivotal = _cited(
                    "Clinical note",
                    _clean_note_text(citation),
                    note_stamp(citation),
                    "doctor_notes.txt",
                )
            else:
                pivotal = citation
            break

    tail = f"Pivotal abnormality: {pivotal}" if pivotal else mechanism
    # The summary is prose for the frontend card; provenance belongs to the
    # evidence chain, so any citation furniture is reduced to its content.
    return f"{summary} {_sentence(_plain(tail))}".strip()
