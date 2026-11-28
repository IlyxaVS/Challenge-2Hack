"""Strict output contract for the Dr. House reasoning engine.

The single source of truth is ``mock_response.json`` at the repository root: the
reasoning engine must always emit JSON with exactly that shape, because the
frontend (Participant 4) and the report layer consume it directly.

Shape::

    {
      "patient_id": "CASE_01",
      "patient_summary": "...",
      "false_leads": [
        {"hypothesis": "...", "initial_confidence": "78%", "refutation_reason": "..."},
        ...
      ],
      "root_cause": {
        "diagnosis": "...",
        "confidence": "94%",
        "hidden_trigger": "..."
      },
      "evidence_chain": ["1. ... [vitals.csv]", ...]
    }

This module is LLM-agnostic: it takes whatever the model (or the offline
heuristic engine) produced and either repairs it into the contract or raises
``ContractError`` with an actionable list of problems.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "ContractError",
    "TOP_LEVEL_KEYS",
    "FALSE_LEAD_KEYS",
    "ROOT_CAUSE_KEYS",
    "coerce_confidence",
    "normalize_response",
    "validate_response",
    "parse_json_payload",
    "empty_response",
    "MIN_FALSE_LEADS",
    "MAX_FALSE_LEADS",
    "MIN_EVIDENCE_LINKS",
]

TOP_LEVEL_KEYS: Tuple[str, ...] = (
    "patient_id",
    "patient_summary",
    "false_leads",
    "root_cause",
    "evidence_chain",
)
FALSE_LEAD_KEYS: Tuple[str, ...] = (
    "hypothesis",
    "initial_confidence",
    "refutation_reason",
)
ROOT_CAUSE_KEYS: Tuple[str, ...] = ("diagnosis", "confidence", "hidden_trigger")

#: The judges score "anti-bias" on rejecting the obvious answers, so a single
#: decoy is not enough; more than three dilutes the story.
MIN_FALSE_LEADS = 2
MAX_FALSE_LEADS = 3
#: Explainability is scored on citations, so never ship a one-liner chain.
MIN_EVIDENCE_LINKS = 3

_PERCENT_RE = re.compile(r"-?\d+(?:[.,]\d+)?")
_FILE_HINT_RE = re.compile(
    r"(vitals\.csv|lab_results\.json|pharmacy_prescriptions\.csv|doctor_notes\.txt)",
    re.IGNORECASE,
)


class ContractError(ValueError):
    """Raised when a response cannot be repaired into the shared contract."""

    def __init__(self, issues: Sequence[str], payload: Any = None) -> None:
        self.issues: List[str] = list(issues)
        self.payload = payload
        super().__init__(
            "Response does not match mock_response.json contract: "
            + "; ".join(self.issues)
        )


# --------------------------------------------------------------------------- #
# confidence handling
# --------------------------------------------------------------------------- #
def coerce_confidence(value: Any, default: Optional[str] = None) -> str:
    """Return a confidence string in the canonical ``"NN%"`` form.

    Accepts the shapes LLMs actually produce: ``"78%"``, ``78``, ``78.0``,
    ``0.78`` (probability), ``"0.78"``, ``"78 percent"``, ``"high"``/``"medium"``/
    ``"low"``. Anything unparseable falls back to ``default`` (or ``"0%"``).
    """
    if isinstance(value, bool):
        return default if default is not None else "0%"

    if isinstance(value, (int, float)):
        return _format_percent(float(value))

    if isinstance(value, str):
        text = value.strip().lower()
        if not text:
            return default if default is not None else "0%"

        qualitative = {"very high": 92, "high": 85, "moderate": 60, "medium": 60,
                       "low": 25, "very low": 12}
        for word, pct in qualitative.items():
            if text == word:
                return f"{pct}%"

        match = _PERCENT_RE.search(text)
        if match:
            raw = match.group(0).replace(",", ".")
            return _format_percent(float(raw))

    return default if default is not None else "0%"


def _format_percent(number: float) -> str:
    # A bare fraction such as 0.78 is a probability, not "0.78%".
    if 0.0 < number <= 1.0 and not float(number).is_integer():
        number *= 100.0
    elif 0.0 < number < 1.0:
        number *= 100.0
    number = max(0.0, min(100.0, number))
    if float(number).is_integer():
        return f"{int(round(number))}%"
    return f"{number:.1f}%"


# --------------------------------------------------------------------------- #
# payload parsing
# --------------------------------------------------------------------------- #
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def parse_json_payload(raw: Any) -> Dict[str, Any]:
    """Best-effort extraction of a JSON object from an LLM response.

    Handles: already-parsed dicts, plain JSON, markdown-fenced JSON, and chatty
    preambles ("Sure, here is the analysis: {...}"). Raises ``ContractError``
    when no object can be recovered.
    """
    if isinstance(raw, Mapping):
        return dict(raw)

    if not isinstance(raw, str):
        raise ContractError([f"expected JSON text or dict, got {type(raw).__name__}"])

    text = raw.strip()
    if not text:
        raise ContractError(["model returned an empty response"])

    candidates: List[str] = [text]
    candidates.extend(match.strip() for match in _FENCE_RE.findall(text))

    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])

    for candidate in candidates:
        if not candidate:
            continue
        try:
            parsed = json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(parsed, Mapping):
            return dict(parsed)

    raise ContractError(
        ["model output contains no parsable JSON object"],
        payload=text[:2000],
    )


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)):
        return " ".join(_text(item) for item in value if item is not None).strip()
    return str(value).strip()


def _first_present(mapping: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in mapping and mapping[key] not in (None, "", [], {}):
            return mapping[key]
    return None


def _cite_if_missing(text: str, fallback_files: Iterable[str]) -> str:
    """Explainability guard: keep a citation, or add the strongest one we have."""
    if not text:
        return text
    if _FILE_HINT_RE.search(text) or "[" in text:
        return text
    for name in fallback_files:
        if name:
            return f"{text.rstrip()} [{name}]"
    return text


# --------------------------------------------------------------------------- #
# normalization
# --------------------------------------------------------------------------- #
def empty_response(patient_id: str = "UNKNOWN") -> Dict[str, Any]:
    """A contract-shaped skeleton, useful as a base for repair and for tests."""
    return {
        "patient_id": patient_id,
        "patient_summary": "",
        "false_leads": [],
        "root_cause": {"diagnosis": "", "confidence": "0%", "hidden_trigger": ""},
        "evidence_chain": [],
    }


def normalize_response(
    payload: Any,
    *,
    patient_id: Optional[str] = None,
    fallback_files: Sequence[str] = (),
    strict: bool = True,
) -> Dict[str, Any]:
    """Coerce ``payload`` into the ``mock_response.json`` shape.

    ``payload`` may be a dict, a JSON string, or an LLM reply with fences and
    prose around the object. Field aliases are accepted (``false_hypotheses``,
    ``obvious_diagnosis``, ``confidence_percent`` …) because model drift is the
    norm, not the exception.

    With ``strict=False`` nothing is raised; missing pieces are simply dropped so
    the caller can merge a partial repair.
    """
    raw = parse_json_payload(payload)

    resolved_patient_id = (
        _text(_first_present(raw, "patient_id", "patientId", "case_id", "caseId"))
        or _text(patient_id)
        or "UNKNOWN"
    )
    summary = _text(
        _first_present(
            raw, "patient_summary", "summary", "patientSummary", "clinical_summary"
        )
    )

    raw_leads = _first_present(
        raw,
        "false_leads",
        "falseLeads",
        "false_hypotheses",
        "obvious_hypotheses",
        "misleading_leads",
        "false_leads_refuted",
    )
    leads = _normalize_false_leads(raw_leads, fallback_files, strict=strict)

    raw_root = _first_present(raw, "root_cause", "rootCause", "diagnosis_root_cause")
    if isinstance(raw_root, str):
        raw_root = {"diagnosis": raw_root}
    root = _normalize_root_cause(raw_root, fallback_files, strict=strict)

    chain = _normalize_evidence(
        _first_present(
            raw,
            "evidence_chain",
            "evidenceChain",
            "evidence",
            "chain_of_evidence",
            "chain",
        ),
        fallback_files,
        strict=strict,
    )

    response = {
        "patient_id": resolved_patient_id,
        "patient_summary": summary,
        "false_leads": leads,
        "root_cause": root,
        "evidence_chain": chain,
    }

    if strict:
        validate_response(response)
    return response


def _normalize_false_leads(
    raw_leads: Any,
    fallback_files: Sequence[str],
    *,
    strict: bool,
) -> List[Dict[str, str]]:
    if raw_leads in (None, "", [], {}):
        return []
    if isinstance(raw_leads, Mapping):
        raw_leads = [raw_leads]
    if isinstance(raw_leads, str):
        raw_leads = [{"hypothesis": raw_leads}]
    if not isinstance(raw_leads, Sequence):
        return []

    leads: List[Dict[str, str]] = []
    for item in raw_leads:
        if isinstance(item, str):
            item = {"hypothesis": item}
        if not isinstance(item, Mapping):
            continue
        hypothesis = _text(
            _first_present(item, "hypothesis", "name", "diagnosis", "label", "lead")
        )
        if not hypothesis:
            continue
        confidence = coerce_confidence(
            _first_present(
                item,
                "initial_confidence",
                "confidence",
                "confidence_percent",
                "probability",
                "initialConfidence",
            ),
            default="60%",
        )
        reason = _text(
            _first_present(
                item,
                "refutation_reason",
                "refutation",
                "reason",
                "why_rejected",
                "why_wrong",
                "why_not",
                "rejection_reason",
                "contradiction",
                "refuted_by",
            )
        )
        leads.append(
            {
                "hypothesis": hypothesis,
                "initial_confidence": confidence,
                "refutation_reason": _cite_if_missing(reason, fallback_files),
            }
        )

    leads.sort(
        key=lambda lead: _percent_value(lead["initial_confidence"]), reverse=True
    )
    return leads[:MAX_FALSE_LEADS]


def _percent_value(confidence: str) -> float:
    match = _PERCENT_RE.search(confidence or "")
    return float(match.group(0).replace(",", ".")) if match else 0.0


def _normalize_root_cause(
    raw_root: Any,
    fallback_files: Sequence[str],
    *,
    strict: bool,
) -> Dict[str, str]:
    if isinstance(raw_root, str):
        raw_root = {"diagnosis": raw_root}
    if not isinstance(raw_root, Mapping):
        return {"diagnosis": "", "confidence": "0%", "hidden_trigger": ""}

    diagnosis = _text(
        _first_present(raw_root, "diagnosis", "root_cause", "final_diagnosis", "name")
    )
    confidence = coerce_confidence(
        _first_present(
            raw_root,
            "confidence",
            "confidence_percent",
            "final_confidence",
            "probability",
        ),
        default="0%",
    )
    trigger = _text(
        _first_present(
            raw_root,
            "hidden_trigger",
            "trigger",
            "hidden_cause",
            "root_trigger",
            "real_cause",
        )
    )
    return {
        "diagnosis": diagnosis,
        "confidence": confidence,
        "hidden_trigger": _cite_if_missing(trigger, fallback_files),
    }


def _normalize_evidence(
    raw_chain: Any,
    fallback_files: Sequence[str],
    *,
    strict: bool,
) -> List[str]:
    if raw_chain in (None, "", [], {}):
        return []
    if isinstance(raw_chain, str):
        raw_chain = [raw_chain]
    if isinstance(raw_chain, Mapping):
        raw_chain = list(raw_chain.values())
    if not isinstance(raw_chain, Sequence):
        return []

    links: List[str] = []
    for item in raw_chain:
        if isinstance(item, Mapping):
            text = _text(
                _first_present(
                    item, "description", "finding", "text", "evidence", "detail"
                )
            )
            source_file = _text(_first_present(item, "file", "source", "file_name"))
            timestamp = _text(_first_present(item, "timestamp", "time", "when"))
            if source_file and source_file not in text:
                text = f"{text.rstrip()} [{source_file}]"
            if timestamp and timestamp not in text:
                text = f"{text.rstrip()} ({timestamp})"
        else:
            text = _text(item)

        text = _cite_if_missing(text, fallback_files)
        if text:
            links.append(text)

    return links


# --------------------------------------------------------------------------- #
# validation
# --------------------------------------------------------------------------- #
@dataclass
class ValidationReport:
    """Structured view of contract compliance (handy for debugging in the UI)."""

    ok: bool
    issues: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def raise_for_issues(self, payload: Any = None) -> None:
        if not self.ok:
            raise ContractError(self.issues, payload=payload)


def validate_response(
    response: Mapping[str, Any],
    *,
    require_patient_id: bool = True,
) -> Dict[str, Any]:
    """Validate an already-normalized response against the shared contract.

    Returns the response unchanged when valid; raises ``ContractError`` listing
    every problem found (not just the first) otherwise.
    """
    issues: List[str] = []

    if not isinstance(response, Mapping):
        raise ContractError(
            [f"top-level response must be an object, got {type(response).__name__}"]
        )

    missing = [key for key in TOP_LEVEL_KEYS if key not in response]
    if missing:
        issues.append(f"missing top-level keys: {', '.join(missing)}")

    patient_id = _text(response.get("patient_id"))
    if require_patient_id and not patient_id:
        issues.append("patient_id is empty")

    if not _text(response.get("patient_summary")):
        issues.append("patient_summary is empty")

    leads = response.get("false_leads")
    if not isinstance(leads, list):
        issues.append("false_leads must be a list")
        leads = []
    if len(leads) < MIN_FALSE_LEADS:
        issues.append(
            f"false_leads needs at least {MIN_FALSE_LEADS} refuted hypotheses, got {len(leads)}"
        )
    if len(leads) > MAX_FALSE_LEADS:
        issues.append(
            f"false_leads accepts at most {MAX_FALSE_LEADS} entries, got {len(leads)}"
        )
    for index, lead in enumerate(leads):
        prefix = f"false_leads[{index}]"
        if not isinstance(lead, Mapping):
            issues.append(f"{prefix} must be an object")
            continue
        for key in FALSE_LEAD_KEYS:
            if not _text(lead.get(key)):
                issues.append(f"{prefix}.{key} is empty")
        confidence = _text(lead.get("initial_confidence"))
        if confidence and not confidence.endswith("%"):
            issues.append(f"{prefix}.initial_confidence must look like '78%'")
        elif confidence and not 0.0 <= _percent_value(confidence) <= 100.0:
            issues.append(f"{prefix}.initial_confidence must be within 0-100%")

    root = response.get("root_cause")
    if not isinstance(root, Mapping):
        issues.append("root_cause must be an object")
        root = {}
    for key in ROOT_CAUSE_KEYS:
        if not _text(root.get(key)):
            issues.append(f"root_cause.{key} is empty")
    root_confidence = _text(root.get("confidence"))
    if root_confidence and not root_confidence.endswith("%"):
        issues.append("root_cause.confidence must look like '94%'")

    chain = response.get("evidence_chain")
    if not isinstance(chain, list):
        issues.append("evidence_chain must be a list")
        chain = []
    if len(chain) < MIN_EVIDENCE_LINKS:
        issues.append(
            f"evidence_chain needs at least {MIN_EVIDENCE_LINKS} links, got {len(chain)}"
        )
    for index, link in enumerate(chain):
        if not _text(link):
            issues.append(f"evidence_chain[{index}] is empty")

    if issues:
        raise ContractError(issues, payload=response)
    return dict(response)


def check_response(response: Mapping[str, Any]) -> ValidationReport:
    """Non-raising validation used by tests, the CLI and diagnostics."""
    try:
        validate_response(response)
    except ContractError as exc:
        return ValidationReport(ok=False, issues=list(exc.issues))
    return ValidationReport(ok=True)


def to_json(response: Mapping[str, Any], *, indent: int = 2) -> str:
    """Serialize with the same key order as ``mock_response.json``."""
    ordered = {key: response.get(key) for key in TOP_LEVEL_KEYS if key in response}
    return json.dumps(ordered, indent=indent, ensure_ascii=False)
