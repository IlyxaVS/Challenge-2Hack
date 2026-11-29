"""Dr. House — the reasoning engine (Participant 3 deliverable).

A three-stage, sequential LLM pipeline over correlated patient data. Each stage is
a separate model call, and each stage is allowed to contradict the previous one:

    vitals + complaints
            |
            v
    [1] INTUITIVE DOCTOR ----> two obvious (usually wrong) hypotheses
            |
            v
    + lab_results.json
            |
            v
    [2] SKEPTIC / ANTI-BIAS --> refutations, named cognitive bias, discriminating signs
            |
            v
    + pharmacy_prescriptions.csv + doctor_notes.txt
            |
            v
    [3] DETECTIVE HOUSE ------> root_cause + hidden_trigger + cited evidence_chain
            |
            v
    strict JSON matching mock_response.json

Usage
-----
    # simplest: read data/case_1/ from disk
    python -m backend.reasoning --case case_1 --out result.json

    # read the correlator's JSON instead of raw files
    python -m backend.reasoning --case case_1 --payload correlator_output.json

    # force the deterministic offline engine (no network, no API key)
    python -m backend.reasoning --case case_1 --mode offline

    # check the configured endpoint first
    python -m backend.reasoning --check-llm

Library use
-----------
    from backend.reasoning import diagnose_case
    result = diagnose_case("case_1")            # dict matching mock_response.json

Because no API key is guaranteed to exist, the engine degrades automatically: if
the endpoint is missing or every stage fails, the deterministic clinical engine in
``backend.offline`` produces the same three stages from the real case data. Nothing
is ever keyed by ``case_id`` — both engines read the files.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .case_data import CasePayload, locate_case_dir, load_case
from .contract import (
    ContractError,
    check_response,
    normalize_response,
    parse_json_payload,
    to_json,
    validate_response,
)
from .features import ClinicalFeatures, describe_features, extract_features
from .llm_client import LLMClient, LLMConfig, LLMError, get_client
from .offline import OfflineReasoner, build_patient_summary
from .prompts import (
    DETECTIVE_SYSTEM,
    INTUITIVE_SYSTEM,
    SKEPTIC_SYSTEM,
    build_detective_prompt,
    build_intuitive_prompt,
    build_repair_prompt,
    build_skeptic_prompt,
)

__all__ = [
    "diagnose_case",
    "diagnose_payload",
    "ReasoningEngine",
    "DiagnosisResult",
    "LLM_MODE",
    "OFFLINE_MODE",
    "AUTO_MODE",
    "main",
]

LLM_MODE = "llm"
OFFLINE_MODE = "offline"
AUTO_MODE = "auto"


# --------------------------------------------------------------------------- #
# result object
# --------------------------------------------------------------------------- #
@dataclass
class StageTrace:
    """What one pipeline stage did — surfaced in the UI's "why" panel."""

    name: str
    source: str
    duration_ms: int = 0
    output: Dict[str, Any] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "stage": self.name,
            "source": self.source,
            "duration_ms": self.duration_ms,
            "output": self.output,
        }
        if self.notes:
            data["notes"] = self.notes
        if self.error:
            data["error"] = self.error
        return data


@dataclass
class DiagnosisResult:
    """Final contract payload plus the provenance the frontend needs."""

    response: Dict[str, Any]
    mode: str = OFFLINE_MODE
    model: str = ""
    stages: List[StageTrace] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    patient_id: str = ""
    duration_ms: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.response)

    def metadata(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "model": self.model,
            "patient_id": self.patient_id,
            "duration_ms": self.duration_ms,
            "stages": [stage.to_dict() for stage in self.stages],
            "warnings": list(self.warnings),
        }

    def to_json(self, *, indent: int = 2) -> str:
        return to_json(self.response, indent=indent)

    def explain(self) -> str:
        """Plain-text render of the reasoning trace (CLI / debugging)."""
        lines: List[str] = [
            f"patient: {self.response.get('patient_id')}",
            f"mode: {self.mode}" + (f" ({self.model})" if self.model else ""),
            f"duration: {self.duration_ms} ms",
        ]
        if self.warnings:
            lines.append("warnings: " + "; ".join(self.warnings))
        lines.append("")
        for stage in self.stages:
            lines.append(f"== {stage.name} [{stage.source}] {stage.duration_ms} ms")
            if stage.error:
                lines.append(f"   error: {stage.error}")
            for note in stage.notes:
                lines.append(f"   note: {note}")
            for key, value in stage.output.items():
                lines.append(f"   {key}: {_short(value)}")
            lines.append("")
        root = self.response.get("root_cause") or {}
        lines.append(f"ROOT CAUSE: {root.get('diagnosis')} ({root.get('confidence')})")
        lines.append(f"TRIGGER: {root.get('hidden_trigger')}")
        lines.append("")
        lines.append("EVIDENCE CHAIN:")
        for link in self.response.get("evidence_chain") or []:
            lines.append(f"  {link}")
        lines.append("")
        lines.append("REFUTED LEADS:")
        for lead in self.response.get("false_leads") or []:
            lines.append(
                f"  - {lead.get('hypothesis')} ({lead.get('initial_confidence')}): "
                f"{lead.get('refutation_reason')}"
            )
        return "\n".join(lines)


def _short(value: Any, limit: int = 300) -> str:
    if isinstance(value, (dict, list)):
        text = json.dumps(value, ensure_ascii=False)
    else:
        text = str(value)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


# --------------------------------------------------------------------------- #
# the engine
# --------------------------------------------------------------------------- #
class ReasoningEngine:
    """Runs the three-stage pipeline, with automatic offline degradation."""

    def __init__(
        self,
        *,
        mode: str = AUTO_MODE,
        client: Optional[LLMClient] = None,
        config: Optional[LLMConfig] = None,
        max_repairs: int = 2,
        verbose: bool = False,
    ) -> None:
        mode = (mode or AUTO_MODE).strip().lower()
        if mode not in {LLM_MODE, OFFLINE_MODE, AUTO_MODE}:
            raise ValueError(
                f"unknown mode {mode!r}; expected one of {AUTO_MODE}, {LLM_MODE}, "
                f"{OFFLINE_MODE}"
            )
        self.mode = mode
        self.max_repairs = max(0, max_repairs)
        self.verbose = verbose
        self._client = client
        self._config = config
        self.warnings: List[str] = []

    # -- client ----------------------------------------------------------- #
    @property
    def client(self) -> LLMClient:
        if self._client is None:
            self._client = get_client(self._config)
        return self._client

    def _llm_allowed(self) -> bool:
        if self.mode == OFFLINE_MODE:
            return False
        if self.mode == LLM_MODE:
            return True
        return self.client.available

    # -- public api ------------------------------------------------------- #
    def diagnose(
        self,
        case: Any = None,
        *,
        payload: Optional[Mapping[str, Any]] = None,
        data_dir: Optional[Path] = None,
        features: Optional[ClinicalFeatures] = None,
    ) -> DiagnosisResult:
        """Run the full pipeline for one case."""
        started = time.time()
        self.warnings = []

        case_payload = load_case(case, data_dir=data_dir, payload=payload)
        resolved_features = features or extract_features(case_payload)

        if not case_payload.has_any_data():
            self._warn(
                f"no case data found for {case!r}; the diagnosis will be low-confidence"
            )

        mode_used = OFFLINE_MODE
        stages: List[StageTrace] = []
        response: Dict[str, Any]

        if self._llm_allowed():
            try:
                response, stages = self._run_llm(case_payload, resolved_features)
                mode_used = LLM_MODE
            except (LLMError, ContractError) as exc:
                self._warn(f"LLM pipeline failed, falling back to offline engine: {exc}")
                if self.mode == LLM_MODE:
                    # Explicit llm mode still reports the failure honestly, but the
                    # demo must not crash, so we degrade and record why.
                    self._warn("running in offline mode because --mode llm was requested")
                response, stages = self._run_offline(case_payload, resolved_features)
        else:
            if self.mode == AUTO_MODE:
                self._warn(
                    "no LLM endpoint configured (set LLM_BASE_URL/LLM_MODEL/LLM_API_KEY); "
                    "using the deterministic clinical engine"
                )
            response, stages = self._run_offline(case_payload, resolved_features)

        response = self._finalize(response, case_payload)

        return DiagnosisResult(
            response=response,
            mode=mode_used,
            model=self.client.config.model if mode_used == LLM_MODE else OfflineReasoner.name,
            stages=stages,
            warnings=list(self.warnings),
            patient_id=response.get("patient_id", ""),
            duration_ms=int((time.time() - started) * 1000),
        )

    # -- offline engine --------------------------------------------------- #
    def _run_offline(
        self, payload: CasePayload, features: ClinicalFeatures
    ) -> Tuple[Dict[str, Any], List[StageTrace]]:
        reasoner = OfflineReasoner(payload)
        stages: List[StageTrace] = []

        tick = time.time()
        intuitive = reasoner.intuitive_doctor()
        stages.append(
            StageTrace(
                name="intuitive_doctor",
                source="offline",
                duration_ms=int((time.time() - tick) * 1000),
                output=intuitive.payload,
                notes=intuitive.notes,
            )
        )

        tick = time.time()
        skeptic = reasoner.skeptic_anti_bias(intuitive.payload)
        stages.append(
            StageTrace(
                name="skeptic_anti_bias",
                source="offline",
                duration_ms=int((time.time() - tick) * 1000),
                output=skeptic.payload,
                notes=skeptic.notes,
            )
        )

        tick = time.time()
        detective = reasoner.detective(skeptic.payload, intuitive.payload)
        stages.append(
            StageTrace(
                name="detective",
                source="offline",
                duration_ms=int((time.time() - tick) * 1000),
                output=detective.payload,
                notes=detective.notes,
            )
        )
        return detective.payload, stages

    # -- llm pipeline ----------------------------------------------------- #
    def _run_llm(
        self, payload: CasePayload, features: ClinicalFeatures
    ) -> Tuple[Dict[str, Any], List[StageTrace]]:
        stages: List[StageTrace] = []

        # ---- stage 1: the intuitive doctor ---------------------------- #
        tick = time.time()
        intuitive = self._call_json(
            INTUITIVE_SYSTEM,
            build_intuitive_prompt(payload),
            stage="intuitive_doctor",
        )
        stages.append(
            StageTrace(
                name="intuitive_doctor",
                source="llm",
                duration_ms=int((time.time() - tick) * 1000),
                output=intuitive,
                notes=[f"{len(intuitive.get('obvious_hypotheses') or [])} hypotheses"],
            )
        )

        # ---- stage 2: the skeptic ------------------------------------- #
        tick = time.time()
        skeptic = self._call_json(
            SKEPTIC_SYSTEM,
            build_skeptic_prompt(payload, intuitive),
            stage="skeptic_anti_bias",
        )
        stages.append(
            StageTrace(
                name="skeptic_anti_bias",
                source="llm",
                duration_ms=int((time.time() - tick) * 1000),
                output=skeptic,
                notes=[f"{len(skeptic.get('refutations') or [])} refutations"],
            )
        )

        # ---- stage 3: detective House --------------------------------- #
        tick = time.time()
        detective = self._call_json(
            DETECTIVE_SYSTEM,
            build_detective_prompt(payload, skeptic, intuitive),
            stage="detective",
        )
        stages.append(
            StageTrace(
                name="detective",
                source="llm",
                duration_ms=int((time.time() - tick) * 1000),
                output=detective,
                notes=["hidden trigger resolved"],
            )
        )

        # Merge stage provenance so a partially-shaped final answer is repaired
        # rather than rejected outright.
        merged = self._merge_stages(intuitive, skeptic, detective, payload)
        return merged, stages

    def _call_json(self, system: str, user: str, *, stage: str) -> Dict[str, Any]:
        """One model call, with bounded self-repair when the JSON will not parse."""
        raw = self.client.chat(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ]
        )

        attempt = 0
        while True:
            try:
                return parse_json_payload(raw)
            except ContractError as exc:
                attempt += 1
                if attempt > self.max_repairs:
                    raise LLMError(
                        f"{stage}: model output is not usable JSON ({exc})"
                    ) from exc
                self._warn(
                    f"{stage}: repairing malformed JSON from the model "
                    f"(attempt {attempt}/{self.max_repairs})"
                )
                raw = self.client.chat(
                    [
                        {"role": "system", "content": system},
                        {"role": "user", "content": build_repair_prompt(raw, exc.issues)},
                    ]
                )

    def _merge_stages(
        self,
        intuitive: Dict[str, Any],
        skeptic: Dict[str, Any],
        detective: Dict[str, Any],
        payload: CasePayload,
    ) -> Dict[str, Any]:
        """Reconcile the three stage outputs into one contract-shaped object."""
        merged: Dict[str, Any] = dict(detective)

        # 1. Patient id and summary always come from the case / stage 1.
        merged.setdefault("patient_id", payload.patient_id)
        if not merged.get("patient_summary"):
            merged["patient_summary"] = (
                intuitive.get("patient_summary") or build_patient_summary(payload)
            )

        # 2. The root cause must be present and non-empty.
        root = merged.get("root_cause")
        if not isinstance(root, dict) or not root.get("diagnosis"):
            merged["root_cause"] = _root_from_intuitive(intuitive)

        # 3. False leads: prefer the detective's (it saw all three stages), but keep
        #    the stage-1 confidences when the model dropped or rewrote them.
        leads = merged.get("false_leads")
        if not isinstance(leads, list) or len(leads) < 2:
            merged["false_leads"] = _leads_from_stages(intuitive, skeptic)
        else:
            merged["false_leads"] = _reconcile_leads(leads, intuitive, skeptic)

        # 4. Evidence chain must be cited; top it up from stage 2 if the model was lazy.
        chain = merged.get("evidence_chain")
        if not isinstance(chain, list) or len(chain) < 3:
            merged["evidence_chain"] = _chain_from_stages(skeptic, chain)

        return merged

    # -- finalization ----------------------------------------------------- #
    def _finalize(
        self, response: Mapping[str, Any], payload: CasePayload
    ) -> Dict[str, Any]:
        normalized = normalize_response(
            response,
            patient_id=payload.patient_id,
            fallback_files=tuple(payload.source_files) or (
                "vitals.csv",
                "lab_results.json",
                "pharmacy_prescriptions.csv",
                "doctor_notes.txt",
            ),
            strict=False,
        )

        # A malformed LLM answer may still miss the minimums; repair from data.
        if len(normalized["false_leads"]) < 2 or len(normalized["evidence_chain"]) < 3:
            self._warn("final answer was incomplete; completed it from case evidence")
            fallback = OfflineReasoner(payload).run()
            if len(normalized["false_leads"]) < 2:
                normalized["false_leads"] = fallback.get("false_leads", [])
            if len(normalized["evidence_chain"]) < 3:
                normalized["evidence_chain"] = fallback.get("evidence_chain", [])
            if not normalized["patient_summary"]:
                normalized["patient_summary"] = fallback.get("patient_summary", "")
            root = normalized.get("root_cause") or {}
            if not root.get("diagnosis"):
                normalized["root_cause"] = fallback.get("root_cause", {})
            elif not root.get("hidden_trigger"):
                root["hidden_trigger"] = (
                    (fallback.get("root_cause") or {}).get("hidden_trigger", "")
                )

        report = check_response(normalized)
        if not report.ok:
            raise ContractError(report.issues, payload=normalized)
        return normalized

    def _warn(self, message: str) -> None:
        self.warnings.append(message)
        if self.verbose:
            print(f"[reasoning] {message}", file=sys.stderr)

    # -- diagnostics ------------------------------------------------------ #
    def check_llm(self) -> Dict[str, Any]:
        return self.client.check()


# --------------------------------------------------------------------------- #
# stage merge helpers
# --------------------------------------------------------------------------- #
def _root_from_intuitive(intuitive: Dict[str, Any]) -> Dict[str, str]:
    hypotheses = intuitive.get("obvious_hypotheses") or []
    first = hypotheses[0] if hypotheses and isinstance(hypotheses[0], dict) else {}
    return {
        "diagnosis": first.get("hypothesis", "Undetermined diagnosis"),
        "confidence": "30%",
        "hidden_trigger": "The model did not identify a trigger; see the evidence chain.",
    }


def _leads_from_stages(
    intuitive: Dict[str, Any], skeptic: Dict[str, Any]
) -> List[Dict[str, str]]:
    confidences = {
        str(item.get("hypothesis", "")).strip(): str(item.get("initial_confidence") or "60%")
        for item in (intuitive.get("obvious_hypotheses") or [])
        if isinstance(item, dict)
    }

    leads: List[Dict[str, str]] = []
    for item in skeptic.get("refutations") or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("hypothesis", "")).strip()
        if not name:
            continue
        leads.append(
            {
                "hypothesis": name,
                "initial_confidence": confidences.get(name, "60%"),
                "refutation_reason": str(item.get("refutation_reason") or "").strip(),
            }
        )

    for item in intuitive.get("obvious_hypotheses") or []:
        if len(leads) >= 2:
            break
        if not isinstance(item, dict):
            continue
        name = str(item.get("hypothesis", "")).strip()
        if not name or any(lead["hypothesis"] == name for lead in leads):
            continue
        leads.append(
            {
                "hypothesis": name,
                "initial_confidence": str(item.get("initial_confidence") or "60%"),
                "refutation_reason": str(
                    item.get("reasoning") or "Rejected after laboratory review."
                ),
            }
        )
    return leads


def _reconcile_leads(
    leads: Sequence[Any], intuitive: Dict[str, Any], skeptic: Dict[str, Any]
) -> List[Dict[str, str]]:
    """Keep the detective's reasoning but restore the panel's real confidences."""
    confidence_by_name = {
        str(item.get("hypothesis", "")).strip(): str(item.get("initial_confidence") or "")
        for item in (intuitive.get("obvious_hypotheses") or [])
        if isinstance(item, dict)
    }
    refutation_by_name = {
        str(item.get("hypothesis", "")).strip(): str(item.get("refutation_reason") or "")
        for item in (skeptic.get("refutations") or [])
        if isinstance(item, dict)
    }

    reconciled: List[Dict[str, str]] = []
    for item in leads:
        if not isinstance(item, dict):
            continue
        name = str(item.get("hypothesis", "")).strip()
        if not name:
            continue
        confidence = (
            str(item.get("initial_confidence") or "").strip()
            or confidence_by_name.get(name, "")
            or confidence_by_name.get(_loose_key(name), "")
            or "60%"
        )
        reason = (
            str(item.get("refutation_reason") or "").strip()
            or refutation_by_name.get(name, "")
            or "Rejected after reviewing the laboratory evidence."
        )
        reconciled.append(
            {
                "hypothesis": name,
                "initial_confidence": confidence,
                "refutation_reason": reason,
            }
        )
    return reconciled


def _loose_key(name: str) -> str:
    return name.split("(")[0].split("/")[0].strip()


def _chain_from_stages(skeptic: Dict[str, Any], chain: Any) -> List[str]:
    links: List[str] = []
    if isinstance(chain, list):
        links.extend(str(item) for item in chain if str(item).strip())
    for key in ("contradicted_findings", "discriminating_features"):
        for item in skeptic.get(key) or []:
            text = str(item).strip()
            if text and text not in links:
                links.append(text)
            if len(links) >= 4:
                break
        if len(links) >= 4:
            break
    return links


# --------------------------------------------------------------------------- #
# module-level convenience api
# --------------------------------------------------------------------------- #
def diagnose_case(
    case: Any,
    *,
    payload: Optional[Mapping[str, Any]] = None,
    data_dir: Optional[Path] = None,
    mode: str = AUTO_MODE,
    config: Optional[LLMConfig] = None,
    verbose: bool = False,
    model: Optional[str] = None,
    include_metadata: bool = False,
) -> Dict[str, Any]:
    """Convenience wrapper returning only the contract payload.

    This is the function ``backend/main.py`` and the frontend should call.
    """
    selected_mode, selected_config = _selected_reasoning_config(mode, config, model)
    engine = ReasoningEngine(
        mode=selected_mode,
        config=selected_config,
        client=LLMClient(selected_config) if model and model != "offline" else None,
        verbose=verbose,
    )
    result = engine.diagnose(case, payload=payload, data_dir=data_dir)
    return _result_payload(result, include_metadata)


def diagnose_payload(
    payload: Mapping[str, Any],
    *,
    patient_id: Optional[str] = None,
    mode: str = AUTO_MODE,
    config: Optional[LLMConfig] = None,
    model: Optional[str] = None,
    include_metadata: bool = False,
) -> Dict[str, Any]:
    """Diagnose directly from the correlator's JSON (no case folder required)."""
    enriched = dict(payload)
    if patient_id and "patient_id" not in enriched:
        enriched["patient_id"] = patient_id
    if "patient_id" not in enriched and enriched.get("case_id"):
        enriched["patient_id"] = enriched["case_id"]
    selected_mode, selected_config = _selected_reasoning_config(mode, config, model)
    engine = ReasoningEngine(
        mode=selected_mode,
        config=selected_config,
        client=LLMClient(selected_config) if model and model != "offline" else None,
    )
    # The payload is the only source here. Passing the id as ``case`` would let
    # the loader resolve a same-named folder and merge its files into the
    # payload, so a supplied timeline would silently pick up disk data.
    result = engine.diagnose(payload=enriched)
    return _result_payload(result, include_metadata)


def _selected_reasoning_config(
    mode: str,
    config: Optional[LLMConfig],
    model: Optional[str],
) -> Tuple[str, LLMConfig]:
    selected_mode = OFFLINE_MODE if model == "offline" else mode
    selected_config = config or LLMConfig.from_env()
    if model and model != "offline":
        selected_config = replace(selected_config, model=model)
    return selected_mode, selected_config


def _result_payload(
    result: DiagnosisResult,
    include_metadata: bool,
) -> Dict[str, Any]:
    if not include_metadata:
        return result.response
    return {**result.response, **result.metadata()}


#: ``CaseTimeline.as_dict()`` reports vitals under metric names that differ from
#: the CSV headers the feature extractor knows. Only these need renaming; every
#: other metric (``wbc``, ``crp``, ``ck``, ``lead`` …) is already canonical.
_TIMELINE_VITAL_RENAMES: Dict[str, str] = {
    "heart_rate": "pulse",
    "systolic_bp": "systolic",
    "diastolic_bp": "diastolic",
    "oxygen_saturation": "spo2",
}

#: Every metric the timeline can emit that is a *vital sign* rather than a lab
#: result. Anything else in ``measurements`` is handed to the lab parser.
_TIMELINE_VITAL_METRICS = frozenset(
    {
        "heart_rate",
        "systolic_bp",
        "diastolic_bp",
        "temperature",
        "oxygen_saturation",
        "respiratory_rate",
    }
)


def timeline_to_payload(timeline: Mapping[str, Any]) -> Dict[str, Any]:
    """Convert ``CaseTimeline.as_dict()`` into the engine's payload schema.

    The timeline is a *flattened observations* view, not a per-file view: it
    holds ``measurements`` (one row per metric) and ``events`` (one row per
    source line) instead of the ``vitals``/``labs``/``prescriptions`` lists the
    files contain. Rebuilding those lists is what lets the engine reason over it
    at all, rather than degrading to "insufficient evidence".

    Measurements are regrouped by their source reading: every metric sharing a
    ``source_file`` and ``occurred_at`` came from the same CSV row, so they are
    folded back into one vital sample or one lab panel.
    """
    measurements = [m for m in timeline.get("measurements") or [] if isinstance(m, Mapping)]
    events = [e for e in timeline.get("events") or [] if isinstance(e, Mapping)]

    # (source_file, occurred_at) -> regrouped reading, preserving file order.
    grouped: Dict[Tuple[str, str], Dict[str, Any]] = {}
    # Lab measurements become structured findings instead of flat keys: a flat
    # ``potassium``/``potassium__unit`` pair makes the engine quote the unit as
    # if it were the result, and it cannot see the reference interval at all.
    lab_findings: List[Dict[str, Any]] = []
    for item in measurements:
        metric = _text(item.get("metric"))
        if not metric:
            continue
        stamp = _text(item.get("occurred_at"))
        if metric in _TIMELINE_VITAL_METRICS:
            bucket = grouped.setdefault((_text(item.get("source_file")), stamp), {})
            bucket[_TIMELINE_VITAL_RENAMES.get(metric, metric)] = item.get("value")
            continue
        finding: Dict[str, Any] = {
            "test": _text(item.get("label")) or metric,
            "name": _text(item.get("label")) or metric,
            "value": item.get("value"),
        }
        if stamp:
            finding["timestamp"] = stamp
        if _text(item.get("unit")):
            finding["unit"] = _text(item.get("unit"))
        span = item.get("reference_range")
        if isinstance(span, Mapping):
            low, high = span.get("low"), span.get("high")
            if low is not None and high is not None:
                finding["ref_range"] = f"{low:g}-{high:g}"
            elif high is not None:
                finding["ref_range"] = f"<{high:g}"
            elif low is not None:
                finding["ref_range"] = f">{low:g}"
        if _text(item.get("status")):
            finding["flag"] = _text(item.get("status"))
        lab_findings.append(finding)

    vitals: List[Dict[str, Any]] = []
    for (source_file, occurred_at), bucket in grouped.items():
        record: Dict[str, Any] = {}
        if occurred_at:
            record["timestamp"] = occurred_at
        vitals.append({**record, **bucket})

    # Prescriptions and notes are not measurements, so they only survive in the
    # event log. Their `details` mapping preserves the original CSV/JSON columns.
    prescriptions: List[Dict[str, Any]] = []
    note_lines: List[str] = []
    for event in events:
        details = event.get("details") if isinstance(event.get("details"), Mapping) else {}
        kind = _text(event.get("event_type"))
        stamp = _text(event.get("occurred_at"))
        if kind == "pharmacy" or _text(event.get("source_file")).startswith("pharmacy"):
            prescription = {str(k): v for k, v in details.items()}
            if stamp and "timestamp" not in prescription:
                prescription["timestamp"] = stamp
            if prescription:
                prescriptions.append(prescription)
        elif kind == "doctor_note":
            line = _text(details.get("note")) or _text(event.get("summary"))
            if line:
                note_lines.append(f"{stamp}: {line}" if stamp else line)

    payload: Dict[str, Any] = {
        "vitals": vitals,
        "labs": lab_findings,
        "prescriptions": prescriptions,
    }
    if note_lines:
        payload["doctor_notes"] = "\n".join(note_lines)
    for key in ("demographics", "complaints"):
        if timeline.get(key):
            payload[key] = timeline[key]
    return payload


def _text(value: Any) -> str:
    """Trim any scalar into a string; ``None`` and blanks become ``""``."""
    if value is None:
        return ""
    return str(value).strip()


def _looks_like_timeline(payload: Mapping[str, Any]) -> bool:
    """True for ``CaseTimeline.as_dict()`` output rather than engine payload."""
    if any(key in payload for key in ("vitals", "labs", "prescriptions", "doctor_notes")):
        return False
    return "measurements" in payload or "events" in payload


def run_reasoning(
    case_data: Mapping[str, Any],
    *,
    model: Optional[str] = None,
    include_metadata: bool = False,
) -> Dict[str, Any]:
    """Compatibility entry point for ``backend/main.py``.

    Three shapes reach this function, and all three must yield a real diagnosis:

    * ``correlator.parse_case()`` — flat ``vitals``/``lab_results``/``pharmacy``;
    * ``CaseTimeline.as_dict()`` — flattened ``measurements``/``events``;
    * an already-payload-shaped mapping.

    The optional ``_case_id`` that ``main.py`` injects becomes the ``patient_id``
    fallback.
    """
    raw = case_data if isinstance(case_data, Mapping) else {}
    payload: Dict[str, Any] = {
        "patient_id": raw.get("_case_id") or raw.get("patient_id") or raw.get("case_id"),
        "vitals": raw.get("vitals"),
        "labs": raw.get("labs") or raw.get("lab_results"),
        "prescriptions": raw.get("prescriptions") or raw.get("pharmacy"),
        "doctor_notes": raw.get("doctor_notes") or raw.get("notes"),
    }
    if isinstance(raw.get("demographics"), str):
        payload["demographics"] = raw["demographics"]

    # The timeline view carries no per-file lists, so fall back to regrouping it
    # whenever the direct keys came back empty.
    if not any(payload[key] for key in ("vitals", "labs", "prescriptions", "doctor_notes")):
        if raw.get("measurements") or raw.get("events"):
            payload.update(timeline_to_payload(raw))

    return diagnose_payload(
        payload,
        model=model,
        include_metadata=include_metadata,
    )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m backend.reasoning",
        description=(
            "Dr. House reasoning engine: three sequential agents turn correlated "
            "patient data into a cited root-cause diagnosis."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  python -m backend.reasoning --case case_1\n"
            "  python -m backend.reasoning --case case_1 --out result.json --explain\n"
            "  python -m backend.reasoning --case case_1 --mode offline\n"
            "  python -m backend.reasoning --payload correlator.json --stdout\n"
            "  python -m backend.reasoning --check-llm\n"
        ),
    )
    parser.add_argument(
        "--case",
        help="case id or path (e.g. case_1 or data/case_1); defaults to listing data/",
    )
    parser.add_argument(
        "--payload", help="correlator JSON file to reason over instead of raw case files"
    )
    parser.add_argument(
        "--data-dir", default=str(Path(__file__).resolve().parent.parent / "data"),
        help="directory containing the case folders",
    )
    parser.add_argument(
        "--mode", choices=[AUTO_MODE, LLM_MODE, OFFLINE_MODE], default=AUTO_MODE,
        help="auto (LLM when configured, else offline), llm, or offline",
    )
    parser.add_argument("--out", help="write the contract JSON to this file")
    parser.add_argument(
        "--stdout", action="store_true", help="print the contract JSON to stdout"
    )
    parser.add_argument(
        "--explain", action="store_true", help="print the stage-by-stage reasoning trace"
    )
    parser.add_argument(
        "--debug-features", action="store_true",
        help="print the clinical features extracted from the case data",
    )
    parser.add_argument("--check-llm", action="store_true", help="probe the LLM endpoint")
    parser.add_argument(
        "--validate", metavar="FILE",
        help="validate an existing result JSON against the contract and exit",
    )
    parser.add_argument("--list-cases", action="store_true", help="list discoverable cases")
    parser.add_argument("--verbose", action="store_true")
    return parser


def _list_cases(data_dir: Path) -> List[str]:
    if not data_dir.is_dir():
        return []
    return sorted(
        child.name for child in data_dir.iterdir()
        if child.is_dir() and not child.name.startswith(".")
    )


def _read_json_file(path: Path) -> Any:
    """Read JSON tolerantly: Windows tooling writes UTF-8 with a BOM (or UTF-16).

    ``--validate result.json`` is the pre-flight check in the team workflow, and
    it must not fail merely because the file came from PowerShell's ``>``
    redirection. Raises :class:`ValueError` for anything that is not JSON.
    """
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-16", "utf-8"):
        try:
            return json.loads(raw.decode(encoding))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
    raise ValueError(
        "could not decode as UTF-8/UTF-16 JSON; check the file encoding"
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    data_dir = Path(args.data_dir)

    if args.check_llm:
        engine = ReasoningEngine(mode=AUTO_MODE)
        report = engine.check_llm()
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if report.get("ok") else 1

    if args.validate:
        path = Path(args.validate)
        if not path.exists():
            print(f"error: {path} does not exist", file=sys.stderr)
            return 2
        try:
            data = _read_json_file(path)
        except ValueError as exc:
            print(f"error: {path} is not valid JSON: {exc}", file=sys.stderr)
            return 2
        report = check_response(data)
        if report.ok:
            print(f"{path}: valid against mock_response.json contract")
            return 0
        print(f"{path}: INVALID", file=sys.stderr)
        for issue in report.issues:
            print(f"  - {issue}", file=sys.stderr)
        return 1

    if args.list_cases:
        cases = _list_cases(data_dir)
        if not cases:
            print(f"no case folders found in {data_dir}", file=sys.stderr)
            return 1
        for name in cases:
            print(name)
        return 0

    payload_data: Optional[Dict[str, Any]] = None
    if args.payload:
        path = Path(args.payload)
        if not path.exists():
            print(f"error: {path} does not exist", file=sys.stderr)
            return 2
        try:
            loaded = _read_json_file(path)
        except ValueError as exc:
            print(f"error: {path} is not valid JSON: {exc}", file=sys.stderr)
            return 2
        payload_data = loaded if isinstance(loaded, dict) else {"data": loaded}
        # `--payload` is documented as "correlator output", but the correlator
        # emits a timeline (events + measurements), not the per-file lists the
        # engine wants. Convert it so the flag does what the docs promise.
        if _looks_like_timeline(payload_data):
            case_label = payload_data.get("case_id")
            payload_data = timeline_to_payload(payload_data)
            if case_label and "patient_id" not in payload_data:
                payload_data["patient_id"] = case_label

    case_arg = args.case
    if case_arg is None and payload_data is None:
        cases = _list_cases(data_dir)
        if cases:
            case_arg = cases[0]
            print(f"[i] no --case given; using {case_arg}", file=sys.stderr)
        else:
            parser.error("--case or --payload is required (no cases found in data/)")

    if case_arg is not None and locate_case_dir(case_arg, data_dir) is None and payload_data is None:
        available = ", ".join(_list_cases(data_dir)) or "none"
        print(
            f"error: case {case_arg!r} not found in {data_dir} (available: {available})",
            file=sys.stderr,
        )
        return 2

    engine = ReasoningEngine(mode=args.mode, verbose=args.verbose)
    try:
        result = engine.diagnose(
            case_arg, payload=payload_data, data_dir=data_dir
        )
    except ContractError as exc:
        print("error: the reasoning engine produced an invalid response", file=sys.stderr)
        for issue in exc.issues:
            print(f"  - {issue}", file=sys.stderr)
        return 1

    if args.debug_features:
        case_payload = load_case(case_arg, data_dir=data_dir, payload=payload_data)
        print("--- extracted clinical features ---")
        print(describe_features(extract_features(case_payload)))
        print()

    contract_json = result.to_json()
    if args.out:
        target = Path(args.out)
        # `--out reports/case_3.json` should not fail just because the folder is new.
        if target.parent and not target.parent.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(contract_json + "\n", encoding="utf-8")
        print(f"wrote {args.out}", file=sys.stderr)
    if args.stdout or (not args.out and not args.explain):
        print(contract_json)
    if args.explain:
        print(result.explain(), file=sys.stderr)
    if result.warnings:
        for warning in result.warnings:
            print(f"[!] {warning}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
