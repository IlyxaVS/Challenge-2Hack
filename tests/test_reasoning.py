"""Tests for the Dr. House reasoning engine (Participant 3 deliverable).

Run with:

    python -m pytest tests/test_reasoning.py -q

The tests are grouped by the property they protect:

* the JSON contract in ``mock_response.json`` (shape, percent formatting, repair);
* honest stage isolation (stage 1 must not be able to see the laboratories);
* data-driven behaviour — no answer may be keyed to a ``case_id``;
* the clinical feature extractor's known traps (panel-dependent lab names,
  qualitative dipstick results, clause-scoped negation);
* the offline renderer's prose rules (one citation per fact, no leaked source
  tags, no duplicated timestamps).
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from backend.case_data import (
    CasePayload,
    LabFinding,
    clean_note_text,
    load_case,
    note_stamp,
)
from backend.contract import (
    ContractError,
    check_response,
    coerce_confidence,
    normalize_response,
    parse_json_payload,
    validate_response,
)
from backend.features import canonical_lab_name, extract_features
from backend.llm_client import (
    LLMClient,
    LLMConfig,
    _rejects_json_mode,
    load_dotenv,
)
from backend.medical_kb import (
    FALSE_LEAD_TEMPLATES,
    ROOT_CAUSE_TEMPLATES,
    score_template,
)
from backend.offline import (
    OfflineReasoner,
    _build_refutation,
    _counter_key,
    _plain,
    _select_links,
    _ChainEvent,
    subset_by_sources,
)
from backend.reasoning import _read_json_file, diagnose_case, main, run_reasoning

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
MOCK = REPO_ROOT / "mock_response.json"

CASE_IDS = ("case_1", "case_2", "case_3", "case_4", "case_5", "case_6")

#: The one word each demo case must end up at. Deliberately *not* a lookup the
#: engine can reach: these strings only exist in this test file.
EXPECTED_ROOT_CAUSE = {
    "case_1": "anticholinergic",
    "case_2": "lead",
    "case_3": "rhabdomyolysis",
    "case_4": "carbon monoxide",
    "case_5": "lithium toxicity",
    "case_6": "serotonin syndrome",
}


def _case_dir(name: str) -> Path:
    path = DATA_DIR / name
    if not path.is_dir():
        pytest.skip(f"{path} is missing — run `python -m tools.generate_demo_cases`")
    return path


# --------------------------------------------------------------------------- #
# contract
# --------------------------------------------------------------------------- #
def test_mock_response_is_valid_against_its_own_contract() -> None:
    payload = json.loads(MOCK.read_text(encoding="utf-8"))
    # validate_response returns the response when it conforms, and raises otherwise.
    assert validate_response(payload)
    assert check_response(payload).ok


def test_empty_response_is_rejected() -> None:
    with pytest.raises(ContractError):
        validate_response({})


def test_confidence_is_normalized_to_a_percent_string() -> None:
    assert coerce_confidence(78) == "78%"
    assert coerce_confidence(0.78) == "78%"
    assert coerce_confidence("78") == "78%"
    assert coerce_confidence("78 %") == "78%"
    assert coerce_confidence("high") == "85%"
    # An unparseable word cannot invent a number; the caller's default applies.
    assert coerce_confidence("ninety", default="60%") == "60%"


def test_parse_json_payload_survives_a_fenced_code_block() -> None:
    raw = '```json\n{"patient_id": "X"}\n```'
    assert parse_json_payload(raw) == {"patient_id": "X"}


def test_normalize_repairs_llm_field_drift() -> None:
    drifted = {
        "patientId": "CASE_99",
        "summary": "Someone is unwell.",
        "false_leads": [
            {"diagnosis": "Flu", "confidence": 70, "why_wrong": "No fever."},
            {"name": "Dehydration", "confidence": "0.4", "refutation": "No fluid loss."},
        ],
        "root_cause": {"name": "Sepsis", "confidence": 0.91, "trigger": "A wound."},
        "chain": [
            {"finding": "A wound was noted.", "file": "doctor_notes.txt"},
            {"finding": "Fever spiked.", "file": "vitals.csv"},
            {"finding": "White cells rose.", "file": "lab_results.json"},
        ],
    }
    fixed = normalize_response(drifted, fallback_files=())
    report = check_response(fixed)
    assert report.ok, report.issues
    assert fixed["patient_id"] == "CASE_99"
    assert fixed["root_cause"]["confidence"] == "91%"
    # "Flu"/70 outranks "Dehydration"/0.4, and the key names are canonical now.
    assert [lead["hypothesis"] for lead in fixed["false_leads"]] == [
        "Flu",
        "Dehydration",
    ]
    assert fixed["false_leads"][1]["initial_confidence"] == "40%"
    assert len(fixed["evidence_chain"]) == 3


# --------------------------------------------------------------------------- #
# stage isolation
# --------------------------------------------------------------------------- #
def test_stage_one_cannot_see_the_laboratories() -> None:
    for name in CASE_IDS:
        payload = load_case(_case_dir(name))
        features = extract_features(payload)
        visible = subset_by_sources(features, ("vitals.csv", "doctor_notes.txt"))
        leaked = [
            key for key, citations in visible.evidence.items()
            if any("lab_results.json" in citation for citation in citations)
        ]
        assert not leaked, f"{name} leaked laboratory evidence into stage 1: {leaked}"


def test_stage_one_still_finds_two_obvious_hypotheses() -> None:
    for name in CASE_IDS:
        payload = load_case(_case_dir(name))
        result = OfflineReasoner(payload).intuitive_doctor()
        hypotheses = result.payload["obvious_hypotheses"]
        assert len(hypotheses) >= 2, f"{name} produced {len(hypotheses)} hypotheses"
        for item in hypotheses:
            assert item["hypothesis"]
            assert item["initial_confidence"].endswith("%")


# --------------------------------------------------------------------------- #
# end-to-end, data driven
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", CASE_IDS)
def test_offline_engine_finds_the_clinical_root_cause(name: str) -> None:
    response = diagnose_case(_case_dir(name), mode="offline")
    report = check_response(response)
    assert report.ok, report.issues
    diagnosis = response["root_cause"]["diagnosis"].lower()
    assert EXPECTED_ROOT_CAUSE[name] in diagnosis, diagnosis


def test_new_toxicology_cases_use_their_discriminating_evidence() -> None:
    expectations = {
        "case_4": (
            ("high_carboxyhemoglobin", "symptom_carbon_monoxide_exposure"),
            ("carboxyhemoglobin", "boiler exhaust"),
        ),
        "case_5": (
            ("high_lithium", "drug_interaction_lithium_nsaid", "symptom_ataxia"),
            ("lithium 2.4", "ibuprofen", "unsteady gait"),
        ),
        "case_6": (
            ("drug_interaction_serotonergic", "symptom_clonus", "symptom_hyperreflexia"),
            ("sertraline", "linezolid", "clonus"),
        ),
    }

    for name, (required_features, required_evidence) in expectations.items():
        payload = load_case(_case_dir(name))
        features = extract_features(payload)
        assert all(features.has(feature) for feature in required_features)

        response = diagnose_case(_case_dir(name), mode="offline")
        chain = " ".join(response["evidence_chain"]).lower()
        assert all(evidence in chain for evidence in required_evidence), chain


@pytest.mark.parametrize("name", CASE_IDS)
def test_response_is_fully_cited(name: str) -> None:
    response = diagnose_case(_case_dir(name), mode="offline")

    assert "[" in response["root_cause"]["hidden_trigger"]
    assert len(response["evidence_chain"]) >= 3
    for link in response["evidence_chain"]:
        assert "[" in link and "]" in link, link


@pytest.mark.parametrize("name", CASE_IDS)
def test_false_leads_are_argued_not_asserted(name: str) -> None:
    response = diagnose_case(_case_dir(name), mode="offline")
    leads = response["false_leads"]
    assert 2 <= len(leads) <= 3

    reasons = [lead["refutation_reason"] for lead in leads]
    for reason in reasons:
        # A refutation has to quote evidence, not just name a diagnosis.
        assert len(reason) > 40, reason
        assert "[" in reason, reason
    # Two decoys killed by the same sentence look copy-pasted to a judge.
    assert len(set(reasons)) == len(reasons), reasons


@pytest.mark.parametrize("name", CASE_IDS)
def test_no_duplicated_evidence_links(name: str) -> None:
    response = diagnose_case(_case_dir(name), mode="offline")
    bodies = [link.split(". ", 1)[-1] for link in response["evidence_chain"]]
    assert len(set(bodies)) == len(bodies), response["evidence_chain"]


@pytest.mark.parametrize("name", CASE_IDS)
def test_prose_never_leaks_a_source_tag(name: str) -> None:
    response = diagnose_case(_case_dir(name), mode="offline")
    # The summary is a frontend card: provenance lives in the evidence chain.
    assert "[" not in response["patient_summary"], response["patient_summary"]
    for lead in response["false_leads"]:
        body = lead["refutation_reason"]
        # One closing citation is expected (plus the "decisive negative finding"
        # sentence); an *embedded* tag in mid-sentence is the bug.
        assert body.count("[") <= 2, body
        assert body.rstrip().endswith("]."), body


@pytest.mark.parametrize("name", CASE_IDS)
def test_patient_summary_has_no_duplicated_timestamp(name: str) -> None:
    response = diagnose_case(_case_dir(name), mode="offline")
    summary = response["patient_summary"]
    stamp = note_stamp(summary)
    if stamp:
        assert summary.count(stamp) == 1, summary


def test_an_unseen_case_is_reasoned_not_recognised(tmp_path: Path) -> None:
    """A renamed copy must survive on its data alone — nothing is keyed by id."""
    source = _case_dir("case_1")
    clone = tmp_path / "case_x"
    shutil.copytree(source, clone)

    meta_path = clone / "case.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["patient_id"] = "CASE_X"
    meta["title"] = "Unrelated presentation"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    response = diagnose_case(clone, mode="offline")
    assert response["patient_id"] == "CASE_X"
    assert "anticholinergic" in response["root_cause"]["diagnosis"].lower()


def test_cardinal_opioid_signs_drive_the_opioid_differential(tmp_path: Path) -> None:
    """Miosis and sedation are opioid-defining and must reach the KB on their own."""
    case = tmp_path / "case_opioid"
    case.mkdir()
    (case / "vitals.csv").write_text(
        "timestamp,heart_rate,bp_systolic,bp_diastolic,temperature,spo2\n"
        "2024-06-01T08:00,52,98,60,35.9,88\n"
        "2024-06-01T09:00,48,92,58,35.8,84\n",
        encoding="utf-8",
    )
    (case / "lab_results.json").write_text(
        json.dumps({"timestamp": "2024-06-01T08:30", "wbc": 7.1, "crp": 1.0}),
        encoding="utf-8",
    )
    (case / "pharmacy_prescriptions.csv").write_text(
        "timestamp,medication,dosage,unit,notes\n"
        "2024-05-28T10:00,Oxycodone,10,mg,Pain\n",
        encoding="utf-8",
    )
    (case / "doctor_notes.txt").write_text(
        "Patient found drowsy with pinpoint pupils. No fever. Slow breathing noted.",
        encoding="utf-8",
    )

    features = extract_features(load_case(case))
    assert "symptom_miosis" in features.flags
    assert "symptom_sedation" in features.flags

    response = diagnose_case(case, mode="offline")
    assert check_response(response).ok
    assert "opioid" in response["root_cause"]["diagnosis"].lower()
    cited = " ".join(response["evidence_chain"])
    assert "pinpoint pupils" in cited


def test_comma_separated_day_stamp_is_stripped_from_a_citation() -> None:
    """``Day 1, 09:00`` is a real stamp style; leaving it in duplicates the time."""
    assert note_stamp("Day 1, 09:00: Patient found drowsy.") == "Day 1, 09:00"
    assert clean_note_text("Day 1, 09:00: Patient found drowsy.") == "Patient found drowsy"


def test_a_correlator_timeline_is_reasoned_not_degraded() -> None:
    """``CaseTimeline.as_dict()`` is a flattened view and must still diagnose.

    The timeline carries ``measurements``/``events`` instead of per-file lists,
    so without regrouping it the engine can only answer "insufficient evidence".
    """
    timeline = {
        "case_id": "case_01",
        "measurements": [
            {"metric": "heart_rate", "value": 52, "occurred_at": "Day 1, 08:00",
             "source_file": "vitals.csv"},
            {"metric": "systolic_bp", "value": 98, "occurred_at": "Day 1, 08:00",
             "source_file": "vitals.csv"},
            {"metric": "oxygen_saturation", "value": 88, "occurred_at": "Day 1, 08:00",
             "source_file": "vitals.csv"},
            {"metric": "wbc", "value": 7.1, "occurred_at": "Day 1, 08:30",
             "source_file": "lab_results.json"},
            {"metric": "crp", "value": 1.0, "occurred_at": "Day 1, 08:30",
             "source_file": "lab_results.json"},
        ],
        "events": [
            {"occurred_at": "Day 1, 07:00", "source_file": "pharmacy_prescriptions.csv",
             "event_type": "pharmacy", "summary": "Oxycodone 10 mg",
             "details": {"medication": "Oxycodone", "dosage": "10", "unit": "mg"}},
            {"occurred_at": "Day 1, 09:00", "source_file": "doctor_notes.txt",
             "event_type": "doctor_note", "summary": "drowsy with pinpoint pupils",
             "details": {"note": "Patient found drowsy with pinpoint pupils. No fever."}},
        ],
        "available_sources": [],
        "missing_sources": [],
        "warnings": [],
        "_case_id": "case_01",
    }

    response = run_reasoning(timeline)
    assert check_response(response).ok
    assert response["patient_id"] == "CASE_01"
    assert "insufficient" not in response["root_cause"]["diagnosis"].lower()
    assert "opioid" in response["root_cause"]["diagnosis"].lower()
    # The regrouped note must not repeat its own timestamp inside the citation.
    note_links = [e for e in response["evidence_chain"] if "doctor_notes" in e]
    assert note_links, response["evidence_chain"]
    assert note_links[0].count("Day 1, 09:00") == 1, note_links[0]


def test_a_bare_provider_key_infers_endpoint_and_model() -> None:
    """The obvious attempt — only OPENAI_API_KEY — must actually configure."""
    config = LLMConfig.from_env({"OPENAI_API_KEY": "sk-test"})
    assert config.is_configured
    assert config.base_url == "https://api.openai.com/v1"
    assert config.model == "gpt-4o-mini"


def test_a_groq_key_never_pairs_with_an_openai_model() -> None:
    config = LLMConfig.from_env({"GROQ_API_KEY": "gsk-test"})
    assert config.is_configured
    assert "groq.com" in config.base_url
    assert config.model.startswith("llama")


def test_a_generic_llm_api_key_still_requires_an_explicit_url() -> None:
    """LLM_API_KEY is provider-agnostic, so there is nothing safe to infer."""
    config = LLMConfig.from_env({"LLM_API_KEY": "x"})
    assert not config.is_configured


def test_dotenv_fills_gaps_but_never_overrides_the_shell(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\nGROQ_API_KEY=\"gsk-from-file\"\nexport LLM_MODEL=llama-3.3-70b-versatile\n"
        "UNRELATED=nope\n",
        encoding="utf-8",
    )

    saved = {k: os.environ.pop(k, None) for k in ("GROQ_API_KEY", "LLM_MODEL", "UNRELATED")}
    try:
        applied = load_dotenv(env_file)
        assert applied["GROQ_API_KEY"] == "gsk-from-file"
        assert os.environ["LLM_MODEL"] == "llama-3.3-70b-versatile"
        assert "UNRELATED" not in os.environ  # not one of our variables

        os.environ["GROQ_API_KEY"] = "gsk-from-shell"
        reloaded = load_dotenv(env_file)
        assert "GROQ_API_KEY" not in reloaded
        assert os.environ["GROQ_API_KEY"] == "gsk-from-shell"
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def test_a_perun_key_infers_the_hackathon_endpoint() -> None:
    config = LLMConfig.from_env({"PERUN_API_KEY": "sk-test"})
    assert config.is_configured
    assert "telit-hackathon2026" in config.base_url
    assert config.model  # a served model, whatever the catalog default is


def test_llm_health_check_separates_connection_from_prompt_compliance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = LLMClient(
        LLMConfig(
            base_url="https://example.test/v1",
            api_key="sk-test",
            model="test-model",
        )
    )
    monkeypatch.setattr(
        client,
        "complete",
        lambda *args, **kwargs: 'The user says "You are a health',
    )

    report = client.check()

    assert report["ok"] is True
    assert report["reply"] == 'The user says "You are a health'
    assert report["reply_matches_expected"] is False
    assert "endpoint responded" in report["warning"]


def test_dotenv_tolerates_indent_and_inline_comments(tmp_path: Path) -> None:
    """Copy-pasted lines keep a leading space and a trailing '# comment'."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        " LLM_TIMEOUT=60          # seconds per request\n"
        "LLM_MAX_TOKENS=2000   # tokens\n"
        "LLM_HEADERS=\"Key: Value\"   # quoted, may contain anything\n",
        encoding="utf-8",
    )
    saved = {k: os.environ.pop(k, None) for k in ("LLM_TIMEOUT", "LLM_MAX_TOKENS", "LLM_HEADERS")}
    try:
        applied = load_dotenv(env_file)
        assert applied["LLM_TIMEOUT"] == "60"
        assert applied["LLM_MAX_TOKENS"] == "2000"
        assert applied["LLM_HEADERS"] == "Key: Value"
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def test_json_mode_is_dropped_when_a_provider_rejects_it() -> None:
    """Perun does not advertise response_format; the run must not die on it."""
    assert _rejects_json_mode(
        'HTTP 400: {"error":{"message":"Unsupported parameter: response_format"}}'
    )
    assert not _rejects_json_mode("HTTP 401: invalid api key")


def test_reasoning_json_calls_respect_provider_json_mode_setting() -> None:
    from backend.reasoning import ReasoningEngine

    class RecordingClient:
        def __init__(self) -> None:
            self.json_modes = []
            self.responses = iter(("not JSON", '{"repaired": true}'))

        def chat(self, messages, *, json_mode=None):
            self.json_modes.append(json_mode)
            return next(self.responses)

    client = RecordingClient()
    engine = ReasoningEngine(mode="llm", client=client, max_repairs=1)

    result = engine._call_json("system", "user", stage="skeptic_anti_bias")

    assert result == {"repaired": True}
    assert client.json_modes == [None, None]


def test_reasoning_json_retries_malformed_output_twice_by_default() -> None:
    from backend.reasoning import ReasoningEngine

    class RecordingClient:
        def __init__(self) -> None:
            self.responses = iter(("not JSON", "still not JSON", '{"repaired": true}'))

        def chat(self, messages, *, json_mode=None):
            return next(self.responses)

    client = RecordingClient()
    engine = ReasoningEngine(mode="llm", client=client)

    result = engine._call_json("system", "user", stage="detective")

    assert result == {"repaired": True}
    assert engine.warnings == [
        "detective: repairing malformed JSON from the model (attempt 1/2)",
        "detective: repairing malformed JSON from the model (attempt 2/2)",
    ]


def test_reasoning_content_is_read_when_content_is_empty() -> None:
    """Reasoning models can spend the budget thinking and leave content empty."""
    raw = {
        "choices": [
            {"message": {"content": "", "reasoning_content": '{"ok": true}'}}
        ]
    }
    assert LLMClient._extract_text(raw) == '{"ok": true}'


def test_a_case_missing_its_trigger_prescription_still_reasons(tmp_path: Path) -> None:
    """With the pharmacy timeline removed the answer must fall back to the data."""
    clone = tmp_path / "case_no_rx"
    shutil.copytree(_case_dir("case_1"), clone)
    (clone / "pharmacy_prescriptions.csv").write_text(
        "timestamp,drug,dose,route,prescriber,source,action,note\n", encoding="utf-8"
    )

    response = diagnose_case(clone, mode="offline")
    report = check_response(response)
    assert report.ok, report.issues
    assert response["root_cause"]["diagnosis"]
    assert "[" in response["root_cause"]["hidden_trigger"]


# --------------------------------------------------------------------------- #
# feature extraction traps
# --------------------------------------------------------------------------- #
def test_panel_decides_what_a_lab_name_means() -> None:
    """``Leukocytes`` on a urinalysis is esterase, not a white-cell count."""
    urine = canonical_lab_name(
        LabFinding(name="Leukocytes", value="negative", category="urine")
    )
    blood = canonical_lab_name(
        LabFinding(name="Leukocytes", value="7.9", category="blood")
    )
    assert urine != blood
    assert urine != "wbc"


def test_nitrites_are_not_leukocytes() -> None:
    nitrite = canonical_lab_name(
        LabFinding(name="Nitrites", value="negative", category="urine")
    )
    assert nitrite != "wbc"
    assert nitrite != canonical_lab_name(
        LabFinding(name="Leukocytes", value="negative", category="urine")
    )


def test_positive_and_normal_are_mutually_exclusive() -> None:
    payload = load_case(_case_dir("case_3"))
    features = extract_features(payload)
    for name in list(features.flags):
        if not features.flags.get(name):
            continue
        if name.startswith("positive_"):
            assert not features.flags.get("normal_" + name[len("positive_"):]), name
        if name.startswith("normal_"):
            assert not features.flags.get("positive_" + name[len("normal_"):]), name


def test_clause_scoped_negation_does_not_deny_a_symptom_in_another_clause() -> None:
    # Built inline rather than read from a fixture: the trap belongs to the
    # extractor, and the shared team cases do not happen to contain the wording.
    payload = CasePayload(
        patient_id="TRAP",
        doctor_notes="Day 2 10:00 — Physical exam: dilated pupils, flushed dry skin; "
        "no sweating, no tearing.",
    )
    features = extract_features(payload)
    # "no sweating" is a *positive* finding of anhidrosis, and it must never be
    # filed as the patient denying sweating-related complaints.
    assert features.has("symptom_anhidrosis")
    assert not features.has("denies_anhidrosis")
    # The negation is scoped to its own clause: the pupillary finding survives.
    assert features.has("symptom_mydriasis")


def test_reference_range_with_unsigned_bounds_does_not_flag_normal_labs() -> None:
    payload = load_case(_case_dir("case_1"))
    features = extract_features(payload)
    # ALT 22 U/L against "7-45" is normal; a signed parse would call it abnormal.
    assert not features.has("high_alt")


def test_repeated_analyte_reports_the_worst_reading_not_the_first() -> None:
    """A falling haemoglobin must not be reported as normal."""
    payload = CasePayload(
        patient_id="TREND",
        labs=[
            LabFinding(name="Hemoglobin", value="148", numeric=148.0, unit="g/L",
                       reference="135-175", flag="normal"),
            LabFinding(name="Hemoglobin", value="120", numeric=120.0, unit="g/L",
                       reference="135-175", flag="low"),
            LabFinding(name="Hemoglobin", value="106", numeric=106.0, unit="g/L",
                       reference="135-175", flag="low"),
        ],
    )
    features = extract_features(payload)
    assert features.has("low_hemoglobin")
    assert not features.has("normal_hemoglobin")
    # Exactly one verdict per analyte; a stray second flag would let a decoy
    # cite the same lab as both normal and abnormal.
    verdicts = [n for n in features.flags if n.endswith("_hemoglobin")]
    assert verdicts == ["low_hemoglobin"], verdicts


def test_a_later_normal_draw_does_not_downgrade_an_abnormal_one() -> None:
    payload = CasePayload(
        patient_id="REBOUND",
        labs=[
            LabFinding(name="Creatinine", value="180", numeric=180.0, unit="umol/L",
                       reference="60-110", flag="high"),
            LabFinding(name="Creatinine", value="90", numeric=90.0, unit="umol/L",
                       reference="60-110", flag="normal"),
        ],
    )
    features = extract_features(payload)
    assert features.has("high_creatinine")
    assert not features.has("normal_creatinine")


def test_hba1c_is_not_a_haemoglobin_count() -> None:
    """``HbA1c`` contains the "hb" alias but measures glycation, not anaemia."""
    assert canonical_lab_name(
        LabFinding(name="HbA1c", value="53", unit="mmol/mol")
    ) != "hemoglobin"
    assert canonical_lab_name(
        LabFinding(name="Glycated haemoglobin", value="7.1", unit="%")
    ) != "hemoglobin"
    assert canonical_lab_name(
        LabFinding(name="Hemoglobin", value="106", unit="g/L")
    ) == "hemoglobin"


def test_note_cleaning_removes_the_stamp_it_extracts() -> None:
    raw = "Day 2 10:00 — Physical exam: dilated pupils. (Day 2 10:00) [doctor_notes.txt]"
    assert note_stamp(raw) == "Day 2 10:00"
    # Both the leading stamp and the "Physical exam:" label go: the caller
    # re-supplies them as citation furniture of its own.
    cleaned = clean_note_text(raw)
    assert cleaned == "dilated pupils"
    assert "Day 2 10:00" not in cleaned


# --------------------------------------------------------------------------- #
# rendering rules
# --------------------------------------------------------------------------- #
def test_plain_strips_a_source_tag_wherever_it_appears() -> None:
    assert _plain("Heart rate 132 bpm [vitals.csv]") == "Heart rate 132 bpm"
    assert _plain("Heart rate 132 bpm at Day 2 [vitals.csv]") == (
        "Heart rate 132 bpm at Day 2"
    )
    assert _plain("A [vitals.csv] b") == "A b"


def test_counter_key_ignores_citation_furniture() -> None:
    a = "Clinical note (Day 2 10:00): dilated pupils [doctor_notes.txt]"
    b = "Dilated pupils [doctor_notes.txt]"
    assert _counter_key(a) == _counter_key(b)


def test_skeptic_opens_distinct_refutations_with_distinct_arguments() -> None:
    payload = load_case(_case_dir("case_2"))
    features = extract_features(payload)
    template = next(t for t in FALSE_LEAD_TEMPLATES if t.key == "overwork_burnout")
    first, opening = _build_refutation(score_template(template, features), features)
    second, _ = _build_refutation(
        score_template(template, features), features, avoid={opening}
    )
    assert first != second


def test_evidence_chain_reserves_a_slot_for_every_stage() -> None:
    events = [
        _ChainEvent("trigger", "trigger", "", False, 10),
        _ChainEvent("onset", "onset", "Day 1", True, 20),
        _ChainEvent("exam", "exam", "Day 2", True, 30),
        _ChainEvent("lab", "lab", "", False, 40),
        _ChainEvent("vitals", "vitals", "", False, 50),
        _ChainEvent("onset-2", "onset2", "Day 3", True, 20),
        _ChainEvent("onset-3", "onset3", "Day 4", True, 20),
    ]
    links = _select_links(events, limit=5)
    assert len(links) == 5
    joined = " ".join(links)
    for marker in ("trigger", "onset", "exam", "lab", "vitals"):
        assert marker in joined, marker


def test_evidence_chain_reads_chronologically_after_the_trigger() -> None:
    """A later stage must not jump the queue ahead of an earlier timestamp."""
    events = [
        _ChainEvent("trigger", "trigger", "", False, 10),
        # "exam" is a later narrative stage, but 10:00 precedes 10:20.
        _ChainEvent("exam@10:00", "exam", "Day 2 10:00", True, 30),
        _ChainEvent("note@10:20", "onset", "Day 2 10:20", True, 20),
        _ChainEvent("lab", "lab", "", False, 40),
    ]
    links = _select_links(events, limit=4)
    assert links[0].endswith("trigger")
    placements = [next(i for i, link in enumerate(links) if marker in link)
                  for marker in ("exam@10:00", "note@10:20")]
    assert placements == sorted(placements), links


def test_a_case_with_no_clinical_data_degrades_instead_of_raising(
    tmp_path: Path,
) -> None:
    """A near-empty folder must still answer, honestly and within the contract."""
    sparse = tmp_path / "sparse"
    sparse.mkdir()
    (sparse / "case.json").write_text(
        json.dumps({"patient_id": "CASE_SPARSE", "demographics": "Adult"}),
        encoding="utf-8",
    )

    response = diagnose_case(sparse, mode="offline")
    report = check_response(response)
    assert report.ok, report.issues
    assert response["patient_id"] == "CASE_SPARSE"
    assert "undetermined" in response["root_cause"]["diagnosis"].lower()
    # Degrading gracefully must not mean inventing a diagnosis.
    assert len(response["false_leads"]) >= 2
    for lead in response["false_leads"]:
        assert "[" in lead["refutation_reason"]
    for link in response["evidence_chain"]:
        assert "[" in link, link


def test_corrupt_laboratory_json_does_not_crash_the_pipeline(
    tmp_path: Path,
) -> None:
    broken = tmp_path / "broken_labs"
    broken.mkdir()
    (broken / "case.json").write_text('{"patient_id":"CASE_BROKEN"}', encoding="utf-8")
    (broken / "lab_results.json").write_text("{not json at all", encoding="utf-8")
    (broken / "vitals.csv").write_text(
        "timestamp,pulse\nDay 1 08:00,70\n", encoding="utf-8"
    )

    response = diagnose_case(broken, mode="offline")
    report = check_response(response)
    assert report.ok, report.issues


def test_validate_accepts_a_bom_prefixed_file(tmp_path: Path) -> None:
    """PowerShell `>` writes a BOM; the pre-flight check must still pass."""
    target = tmp_path / "result.json"
    payload = json.loads(MOCK.read_text(encoding="utf-8"))
    target.write_text(json.dumps(payload), encoding="utf-8-sig")

    assert _read_json_file(target)["patient_id"] == payload["patient_id"]
    assert main(["--validate", str(target)]) == 0


def test_validate_rejects_a_corrupt_file_with_exit_code_2(tmp_path: Path) -> None:
    target = tmp_path / "corrupt.json"
    target.write_text("{not json at all", encoding="utf-8")
    assert main(["--validate", str(target)]) == 2


def test_cli_writes_into_a_directory_that_does_not_exist_yet(
    tmp_path: Path,
) -> None:
    """`--out reports/case_1.json` must create `reports/` for the team workflow."""
    target = tmp_path / "reports" / "nested" / "case_1.json"
    assert main(["--case", str(_case_dir("case_1")), "--mode", "offline",
                 "--out", str(target)]) == 0
    assert target.exists()
    report = check_response(json.loads(target.read_text(encoding="utf-8")))
    assert report.ok, report.issues


def test_root_cause_and_false_lead_templates_never_collide() -> None:
    """A decoy that is also the answer would make the demo contradict itself."""
    roots = {template.key for template in ROOT_CAUSE_TEMPLATES}
    decoys = {template.key for template in FALSE_LEAD_TEMPLATES}
    assert not (roots & decoys)


def test_the_flat_loader_reads_the_alternate_vitals_layout():
    """``data/case_01`` names its columns differently from the curated cases.

    The CLI loads raw files through ``case_data.load_case`` while the API feeds
    the correlator's timeline back through ``reasoning.timeline_to_payload``.
    Both must extract the same measurements, otherwise the two entry points
    diagnose the same patient at different confidences.
    """
    from backend.case_data import load_case as load_raw
    from backend.correlator import load_case as load_timeline
    from backend.reasoning import timeline_to_payload

    raw = load_raw("case_01")
    first = raw.vitals[0]
    assert first.pulse == 72
    assert first.systolic == 118
    assert first.diastolic == 76
    assert first.temperature == 36.7
    assert first.spo2 == 99

    timeline = load_timeline(DATA_DIR / "case_01", "case_01")
    flattened = timeline_to_payload(timeline.as_dict())["vitals"][0]
    for field in ("pulse", "systolic", "diastolic", "temperature", "spo2"):
        assert first.__dict__[field] == flattened[field]

@pytest.mark.xfail(
    strict=True,
    reason="known gap: timeline_to_payload drops lab units and reference ranges, "
    "so the API path cannot score case_3 the way the file-backed CLI path does",
)
def test_the_cli_and_the_api_agree_on_the_same_case():
    """Guard the one remaining divergence between the two entry points.

    The CLI reads raw files through ``case_data.load_case``; the API consumes
    ``correlator.load_case`` flattened by ``timeline_to_payload``. Diagnoses
    agree for every case, but the flattened labs carry ``name__unit`` records
    instead of reference ranges, which costs case_3 five confidence points.
    Unifying the two loaders means changing ``timeline_to_payload`` (or
    ``case_data._parse_labs``); until then this test records the gap.
    """
    from backend.correlator import load_case as load_timeline
    from backend.reasoning import ReasoningEngine, timeline_to_payload

    for case_id in ("case_1", "case_2", "case_3"):
        raw = ReasoningEngine(mode="offline").diagnose(case_id).to_dict()
        timeline = load_timeline(DATA_DIR / case_id, case_id)
        via_api = ReasoningEngine(mode="offline").diagnose(
            payload=timeline_to_payload(timeline.as_dict())
        ).to_dict()
        assert raw["root_cause"]["diagnosis"] == via_api["root_cause"]["diagnosis"]
        assert raw["root_cause"]["confidence"] == via_api["root_cause"]["confidence"]


def test_a_correlator_timeline_file_is_accepted_by_the_payload_flag(tmp_path):
    """``--payload`` is documented as taking correlator output.

    That output is a timeline (``events``/``measurements``), not the per-file
    lists the engine consumes, so the CLI must convert it before reasoning.
    """
    from backend.correlator import load_case as load_timeline
    from backend.reasoning import _looks_like_timeline, timeline_to_payload

    timeline = load_timeline(DATA_DIR / "case_2", "case_2").as_dict()
    assert _looks_like_timeline(timeline)

    flattened = timeline_to_payload(timeline)
    assert not _looks_like_timeline(flattened)
    assert flattened["vitals"] and flattened["labs"] and flattened["doctor_notes"]

    path = tmp_path / "correlated.json"
    path.write_text(json.dumps(timeline), encoding="utf-8")
    code = main(["--payload", str(path), "--mode", "offline", "--stdout"])
    assert code == 0
