"""Prompt templates for the three-agent diagnostic pipeline.

The pipeline is deliberately *sequential* — the plan requires three separate LLM
calls so that each agent can contradict the previous one:

1. ``INTUITIVE_DOCTOR`` — sees only vitals + complaints, produces the two obvious
   (and typically wrong) hypotheses a hurried clinician would write.
2. ``SKEPTIC`` — sees those hypotheses plus the labs, and must destroy them with
   concrete contradicting facts. This is where the anti-bias score is earned.
3. ``DETECTIVE`` — sees the refutations plus the medication timeline and notes, and
   assembles the real cause with a timestamped evidence chain.

Design notes:

* Every prompt states the exact JSON schema, because repairing model drift is
  more expensive than preventing it.
* Data is injected as *evidence blocks* with file names attached, so the model
  learns the citation habit by imitation.
* The agents are told never to invent values: missing data must be reported as
  missing. That is what keeps the explainability criterion honest.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

from .case_data import CasePayload

__all__ = [
    "INTUITIVE_SYSTEM",
    "SKEPTIC_SYSTEM",
    "DETECTIVE_SYSTEM",
    "build_intuitive_prompt",
    "build_skeptic_prompt",
    "build_detective_prompt",
    "build_repair_prompt",
    "STEP_ORDER",
]

STEP_ORDER: Sequence[str] = ("intuitive_doctor", "skeptic_anti_bias", "detective")

_COMMON_RULES = """
HARD RULES
- Use ONLY the facts supplied below. Never invent a lab value, drug, dose, date or
  symptom that is not written in the data.
- If a value is missing or contradicted, say so explicitly instead of guessing.
- Cite the source file and the event time for every factual claim, e.g.
  "heart rate 132 bpm at Day 2 09:30 [vitals.csv]".
- Write in English. Keep sentences short and clinical.
- Output JSON only: no markdown fences, no commentary before or after.
"""


INTUITIVE_SYSTEM = f"""You are the INTUITIVE DOCTOR in a diagnostic panel.

Your job is the fast, pattern-matching first pass that a busy emergency physician
would make in the first two minutes: look at the vital signs and the patient's
complaints and name the two most obvious working diagnoses.

You will be contradicted later. Do not hedge, do not try to be clever, and do not
look for exotic explanations. Produce the *believable conventional* answers, with
the genuine confidence you would have felt at that moment.

Because this is the fast first pass, you deliberately ignore laboratory results
and the medication history — you have not ordered or read them yet.
{_COMMON_RULES}
OUTPUT SCHEMA (exactly this shape)
{{
  "patient_summary": "one or two sentences: age/sex if known, the key vitals, the main complaints",
  "obvious_hypotheses": [
    {{
      "hypothesis": "name of the obvious diagnosis",
      "initial_confidence": "NN%",
      "reasoning": "the pattern that made this look likely, citing vitals or complaints"
    }}
  ],
  "alarm_signs": ["the findings that made you worry most, each with a citation"]
}}
Return exactly 2 entries in "obvious_hypotheses", ordered from most to least likely.
"initial_confidence" must be a quoted percentage string such as "78%"."""


SKEPTIC_SYSTEM = f"""You are the SKEPTIC / ANTI-BIAS agent on a diagnostic panel.

Another physician has just proposed the obvious diagnoses below. Your only job is
to falsify them. You are the reason this team does not kill patients with a
comfortable, wrong answer.

Method — for each proposed hypothesis:
1. State the single most decisive fact that contradicts it.
2. Show the number and the reference range (or the absence of a symptom) that
   does the contradicting. Quote it with its file and timestamp.
3. Name the cognitive bias that produced the wrong hypothesis (anchoring,
   availability, confirmation, framing, search satisficing, premature closure).
4. State what the data is telling you INSTEAD: the discriminating feature that the
   obvious diagnosis cannot explain. This is the most valuable sentence you write.

A normal lab result is powerful negative evidence: "WBC 6.2 x10^9/L (ref 4.0-9.0)
and CRP 3 mg/L exclude a bacterial or significant viral inflammatory response
[lab_results.json]" refutes both infection and myocarditis. Use that.
{_COMMON_RULES}
OUTPUT SCHEMA (exactly this shape)
{{
  "refutations": [
    {{
      "hypothesis": "the hypothesis you are attacking, verbatim",
      "refutation_reason": "the decisive contradicting fact, with values, reference ranges and a citation",
      "bias_identified": "the cognitive bias behind the wrong hypothesis",
      "what_it_really_points_to": "the finding the obvious diagnosis cannot explain"
    }}
  ],
  "contradicted_findings": ["each lab or vital that refused to fit, with citation"],
  "discriminating_features": ["the features that point toward the true cause, with citation"]
}}
You must attack every hypothesis you were given, even if you privately think one is
reasonable — explain precisely why it still fails to explain the whole picture."""


DETECTIVE_SYSTEM = f"""You are DETECTIVE HOUSE — the final reasoning agent.

You receive: the patient's vitals, the laboratory results, the refuted obvious
hypotheses, the complete medication/pharmacy timeline, and the raw clinical notes.

Find the ONE hidden link that explains everything at once: the exposure, drug,
interaction or environment that produced this exact combination of findings, and
that the previous two agents missed.

Method:
1. Build the timeline. Order every event by time. The trigger almost always comes
   BEFORE the symptoms.
2. Look for the unifying mechanism: which single cause explains the tachycardia AND
   the normal inflammatory markers AND the odd physical finding?
3. Specifically check the medication timeline against the laboratory damage pattern.
   Enzyme inhibitors plus a substrate drug, a new prescription in the last days, a
   pharmacy purchase that was never mentioned by the patient, an eye drop that is
   absorbed systemically — these are the classic hidden links.
4. Check for a household or occupational exposure in the notes when the labs show
   organ damage that no infection explains.
5. Reject anything that cannot account for the *whole* picture.
{_COMMON_RULES}
OUTPUT SCHEMA (exactly this shape)
{{
  "patient_summary": "two sentences summarising the patient and the pivotal abnormality",
  "root_cause": {{
    "diagnosis": "the true diagnosis, specific (include the substance/mechanism)",
    "confidence": "NN%",
    "hidden_trigger": "the concrete exposure/drug/interaction, with its date and source file"
  }},
  "false_leads": [
    {{
      "hypothesis": "the obvious diagnosis that was rejected",
      "initial_confidence": "NN%",
      "refutation_reason": "why it was rejected, with the contradicting value and citation"
    }}
  ],
  "evidence_chain": [
    "1. earliest relevant event, with date, time and [source_file]",
    "2. the next event that builds the causal chain, with date, time and [source_file]",
    "3. the finding that completes the picture, with date, time and [source_file]"
  ]
}}
"false_leads" must contain the hypotheses you were given (keep their original
"initial_confidence" values). "evidence_chain" must be chronological, at least three
entries, and every entry must name a source file in square brackets."""


# --------------------------------------------------------------------------- #
# prompt builders
# --------------------------------------------------------------------------- #
def _header(payload: CasePayload) -> str:
    lines: List[str] = [f"PATIENT ID: {payload.patient_id}"]
    if payload.demographics:
        lines.append(f"DEMOGRAPHICS: {payload.demographics}")
    available = ", ".join(payload.source_files) if payload.source_files else "none"
    lines.append(f"AVAILABLE SOURCE FILES: {available}")
    return "\n".join(lines)


def _complaints_block(payload: CasePayload) -> str:
    if payload.complaints:
        return "CHIEF COMPLAINTS (from doctor_notes.txt):\n" + "\n".join(
            f"- {item}" for item in payload.complaints[:6]
        )
    if payload.symptoms:
        return "REPORTED SYMPTOMS (from doctor_notes.txt):\n" + "\n".join(
            f"- {item}" for item in payload.symptoms[:10]
        )
    return "CHIEF COMPLAINTS: (not documented in the supplied data)"


def _triage_block(payload: CasePayload) -> str:
    triage = payload.triage_vitals()
    bits: List[str] = []
    if triage["baseline_pulse"] is not None:
        bits.append(f"baseline HR {triage['baseline_pulse']:g} bpm")
    if triage["peak_pulse"] is not None:
        bits.append(f"peak HR {triage['peak_pulse']:g} bpm")
    if triage["peak_temp"] is not None:
        bits.append(f"peak temperature {triage['peak_temp']:g} C")
    if triage["min_sbp"] is not None and triage["max_sbp"] is not None:
        bits.append(f"BP range {triage['min_sbp']:g}-{triage['max_sbp']:g} mmHg")
    if not bits:
        return "VITALS SUMMARY: (no interpretable vital signs)"
    return "VITALS SUMMARY: " + "; ".join(bits) + " [vitals.csv]"


def build_intuitive_prompt(payload: CasePayload) -> str:
    """Step 1 input: vitals + complaints only (no labs, no medication history)."""
    return "\n\n".join(
        [
            _header(payload),
            _complaints_block(payload),
            _triage_block(payload),
            "VITAL SIGNS TIMELINE [vitals.csv]:\n" + payload.vitals_timeline(),
            "CLINICAL NOTES [doctor_notes.txt]:\n" + payload.notes_summary(),
            (
                "Do not request or consider laboratory results or the medication "
                "history; they are not available at this stage.\n"
                "Name the two most obvious working diagnoses with realistic initial "
                "confidence and produce the JSON object."
            ),
        ]
    )


def build_skeptic_prompt(payload: CasePayload, intuitive_output: Dict[str, Any]) -> str:
    """Step 2 input: step-1 hypotheses + labs (the falsification step)."""
    hypotheses = _hypothesis_lines(intuitive_output.get("obvious_hypotheses"), "hypothesis")

    return "\n\n".join(
        [
            _header(payload),
            _complaints_block(payload),
            _triage_block(payload),
            "HYPOTHESES PROPOSED BY THE INTUITIVE DOCTOR (attack every one):\n"
            + hypotheses,
            "LABORATORY RESULTS [lab_results.json]:\n" + payload.lab_summary(),
            "ABNORMAL LABORATORY RESULTS ONLY:\n" + payload.lab_summary(only_abnormal=True),
            (
                "Falsify each hypothesis using the laboratory data and the documented "
                "symptoms. Quote the decisive number, its reference range and the source "
                "file. Then state what the data points to instead, and produce the JSON "
                "object."
            ),
        ]
    )


def build_detective_prompt(
    payload: CasePayload,
    skeptic_output: Dict[str, Any],
    intuitive_output: Dict[str, Any] | None = None,
) -> str:
    """Step 3 input: refutations + full medication timeline + clinical notes."""
    refutations = skeptic_output.get("refutations") or []
    refutation_lines: List[str] = []
    for index, item in enumerate(refutations, start=1):
        if not isinstance(item, dict):
            continue
        refutation_lines.append(
            f"{index}. REFUTED: {item.get('hypothesis', '?')}\n"
            f"   reason: {item.get('refutation_reason', '')}\n"
            f"   bias: {item.get('bias_identified', '')}\n"
            f"   really points to: {item.get('what_it_really_points_to', '')}"
        )
    if not refutation_lines:
        refutation_lines.append("(the skeptic returned no usable refutations)")

    discriminating = skeptic_output.get("discriminating_features") or []
    contradicted = skeptic_output.get("contradicted_findings") or []

    sections = [
        _header(payload),
        _complaints_block(payload),
        _triage_block(payload),
        "VITAL SIGNS TIMELINE [vitals.csv]:\n" + payload.vitals_timeline(),
        "REJECTED HYPOTHESES AND WHY (from the Skeptic agent):\n"
        + "\n".join(refutation_lines),
    ]
    if contradicted:
        sections.append(
            "CONTRADICTED FINDINGS:\n" + "\n".join(f"- {item}" for item in contradicted[:12])
        )
    if discriminating:
        sections.append(
            "DISCRIMINATING FEATURES:\n"
            + "\n".join(f"- {item}" for item in discriminating[:12])
        )

    sections.extend(
        [
            "LABORATORY RESULTS [lab_results.json]:\n" + payload.lab_summary(),
            "MEDICATION AND PHARMACY TIMELINE [pharmacy_prescriptions.csv]:\n"
            + payload.prescription_summary(),
            "CLINICAL NOTES [doctor_notes.txt]:\n" + payload.notes_summary(),
        ]
    )

    if intuitive_output:
        sections.append(
            "ORIGINAL FALSE LEADS TO PRESERVE (keep their initial_confidence):\n"
            + _hypothesis_lines(intuitive_output.get("obvious_hypotheses"), "hypothesis")
        )
    elif refutations:
        sections.append(
            "ORIGINAL FALSE LEADS TO PRESERVE:\n"
            + _hypothesis_lines(refutations, "hypothesis")
        )

    sections.append(
        "Correlate the timeline, find the single hidden trigger that explains the whole "
        "picture, and produce the JSON object. Before naming any contributing factor, "
        "check that its timestamp PRECEDES the onset of symptoms; a drug or exposure "
        "that appears only after the symptoms began must be rejected, not blamed."
    )
    return "\n\n".join(sections)


def _hypothesis_lines(items: Any, label: str) -> str:
    if not isinstance(items, list) or not items:
        return "(none supplied)"
    lines: List[str] = []
    for index, item in enumerate(items, start=1):
        if isinstance(item, dict):
            name = item.get(label) or item.get("hypothesis") or "?"
            confidence = item.get("initial_confidence", "")
            reason = item.get("reasoning") or item.get("refutation_reason") or ""
            suffix = f" (initial confidence {confidence})" if confidence else ""
            lines.append(f"{index}. {name}{suffix}" + (f" — {reason}" if reason else ""))
        else:
            lines.append(f"{index}. {item}")
    return "\n".join(lines)


def build_repair_prompt(raw_output: str, issues: Sequence[str]) -> str:
    """Ask the model to fix its own malformed JSON without changing the medicine."""
    return (
        "Your previous answer could not be accepted because it violated the required "
        "JSON contract.\n\n"
        "PROBLEMS FOUND:\n"
        + "\n".join(f"- {issue}" for issue in issues)
        + "\n\nYOUR PREVIOUS ANSWER:\n"
        + raw_output[:6000]
        + "\n\nReturn ONLY a corrected JSON object with the required keys. Keep the same "
        "clinical content; fix the structure, the percentage strings and any missing "
        "citations. No markdown, no commentary."
    )
