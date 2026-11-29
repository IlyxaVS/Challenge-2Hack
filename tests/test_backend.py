import asyncio
import json

import httpx

from backend import main
from backend.correlator import load_case


def request(method: str, path: str) -> httpx.Response:
    async def send_request() -> httpx.Response:
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            return await client.request(method, path)

    return asyncio.run(send_request())


def _write_case(case_dir, vitals: str, labs: str | None = None, notes: str | None = None):
    case_dir.mkdir(parents=True, exist_ok=True)
    (case_dir / "vitals.csv").write_text(vitals, encoding="utf-8")
    if labs is not None:
        (case_dir / "lab_results.json").write_text(labs, encoding="utf-8")
    if notes is not None:
        (case_dir / "doctor_notes.txt").write_text(notes, encoding="utf-8")
    return case_dir


def test_list_cases_reports_available_and_missing_sources():
    response = request("GET", "/cases")

    assert response.status_code == 200
    cases = {case["case_id"]: case for case in response.json()}
    assert {
        "case_01", "case_1", "case_2", "case_3", "case_4", "case_5", "case_6"
    } <= set(cases)
    assert cases["case_01"]["missing_sources"] == []
    assert cases["case_01"]["available_sources"] == [
        "vitals.csv",
        "lab_results.json",
        "pharmacy_prescriptions.csv",
        "doctor_notes.txt",
    ]


def test_timeline_orders_events_and_preserves_source_provenance():
    response = request("GET", "/cases/case_01/timeline")

    assert response.status_code == 200
    events = response.json()["events"]
    assert events[0]["occurred_at"] == "Day 1, 08:00"
    assert events[-1]["occurred_at"] == "Day 3, 11:15"
    assert any(
        event["source_file"] == "pharmacy_prescriptions.csv"
        and event["occurred_at"] == "Day 1, 14:00"
        for event in events
    )


def test_abnormal_value_is_flagged_with_direction_and_severity(tmp_path):
    case_dir = _write_case(
        tmp_path / "case_abnormal",
        "occurred_at,heart_rate_bpm,temperature_c\n"
        '"Day 1, 08:00",152,39.8\n',
    )

    timeline = load_case(case_dir, "case_abnormal")
    readings = {reading.metric: reading for reading in timeline.measurements}

    assert readings["heart_rate"].status == "high"
    assert readings["heart_rate"].severity == "severe"
    assert readings["heart_rate"].is_abnormal
    assert readings["temperature"].status == "high"
    assert readings["temperature"].is_abnormal
    assert len(timeline.anomalies) == 2


def test_low_deviation_is_flagged_with_low_direction(tmp_path):
    case_dir = _write_case(
        tmp_path / "case_low",
        "occurred_at,oxygen_saturation_pct,heart_rate_bpm\n"
        '"Day 1, 08:00",82,54\n',
    )

    timeline = load_case(case_dir, "case_low")
    readings = {reading.metric: reading for reading in timeline.measurements}

    assert readings["oxygen_saturation"].status == "low"
    assert readings["heart_rate"].status == "low"
    assert all("below the reference range" in item.summary for item in timeline.anomalies)


def test_values_inside_the_reference_range_are_not_flagged(tmp_path):
    case_dir = _write_case(
        tmp_path / "case_normal",
        "occurred_at,heart_rate_bpm,temperature_c\n"
        '"Day 1, 08:00",72,36.6\n',
    )

    timeline = load_case(case_dir, "case_normal")

    assert timeline.anomalies == []
    assert {reading.status for reading in timeline.measurements} == {"normal"}


def test_missing_and_blank_values_are_tolerated(tmp_path):
    case_dir = _write_case(
        tmp_path / "case_sparse_values",
        "occurred_at,heart_rate_bpm,temperature_c\n"
        '"Day 1, 08:00",,\n'
        '"Day 1, 09:00",81,\n',
    )

    timeline = load_case(case_dir, "case_sparse_values")

    # Only the populated heart-rate reading becomes a measurement.
    assert [reading.metric for reading in timeline.measurements] == ["heart_rate"]
    assert timeline.measurements[0].value == 81


def test_diagnose_uses_file_evidence_and_cites_source_and_time():
    response = request("POST", "/diagnose/case_01")

    assert response.status_code == 200
    result = response.json()
    assert result["patient_id"] == "CASE_01"
    assert result["root_cause"] is not None
    assert result["false_leads"]
    assert all(
        lead["refutation_reason"] for lead in result["false_leads"]
    )
    assert any(
        "pharmacy_prescriptions.csv" in item and "Day 1, 14:00" in item
        for item in result["evidence_chain"]
    )
    assert any(
        "vitals.csv" in item and "Day 2, 09:30" in item
        for item in result["evidence_chain"]
    )


def test_diagnose_differs_between_cases():
    atropine = request("POST", "/diagnose/case_1").json()
    lead = request("POST", "/diagnose/case_2").json()
    statin = request("POST", "/diagnose/case_3").json()
    carbon_monoxide = request("POST", "/diagnose/case_4").json()
    lithium = request("POST", "/diagnose/case_5").json()
    serotonin = request("POST", "/diagnose/case_6").json()

    diagnoses = {
        atropine["root_cause"]["diagnosis"],
        lead["root_cause"]["diagnosis"],
        statin["root_cause"]["diagnosis"],
        carbon_monoxide["root_cause"]["diagnosis"],
        lithium["root_cause"]["diagnosis"],
        serotonin["root_cause"]["diagnosis"],
    }
    assert len(diagnoses) == 6
    assert "anticholinergic" in atropine["root_cause"]["diagnosis"].lower()
    assert "lead" in lead["root_cause"]["diagnosis"].lower()
    assert "statin" in statin["root_cause"]["diagnosis"].lower()
    assert "carbon monoxide" in carbon_monoxide["root_cause"]["diagnosis"].lower()
    assert "lithium" in lithium["root_cause"]["diagnosis"].lower()
    assert "serotonin" in serotonin["root_cause"]["diagnosis"].lower()


def test_supplement_noise_is_filtered_from_the_evidence_chain():
    timeline = request("GET", "/cases/case_1/timeline").json()

    noise = timeline["filtered_noise"]
    assert any("vitamin" in item["summary"].lower() for item in noise)
    assert not any(
        "vitamin" in item.lower() for item in
        request("POST", "/diagnose/case_1").json()["evidence_chain"]
    )


def test_unknown_or_path_like_case_id_returns_404():
    assert request("POST", "/diagnose/not-a-case").status_code == 404
    assert request("GET", "/cases/case_..%5Coutside/timeline").status_code == 404


def test_missing_case_sources_are_reported(monkeypatch, tmp_path):
    _write_case(
        tmp_path / "case_sparse",
        'occurred_at,heart_rate_bpm\n"Day 1, 08:00",72\n',
    )
    monkeypatch.setattr(main, "DATA_DIR", tmp_path)

    response = request("GET", "/cases/case_sparse/timeline")

    assert response.status_code == 200
    result = response.json()
    assert "lab_results.json" in result["missing_sources"]
    assert any("lab_results.json is missing" in warning for warning in result["warnings"])


def test_missing_and_invalid_timestamps_are_preserved_and_reported(tmp_path):
    case_dir = _write_case(
        tmp_path / "case_times",
        "occurred_at,heart_rate_bpm\n"
        '"Day 2, 08:00",80\n'
        '"Day 1, 08:00",70\n'
        "not-a-time,90\n"
        ",100\n",
    )

    timeline = main.load_case(case_dir, "case_times")

    assert [event.occurred_at for event in timeline.events] == [
        "Day 1, 08:00",
        "Day 2, 08:00",
        "not-a-time",
        None,
    ]
    assert any("2 event(s)" in warning for warning in timeline.warnings)


def test_both_case_schemas_are_supported(tmp_path):
    relative = load_case(main.DATA_DIR / "case_01", "case_01")
    absolute = load_case(main.DATA_DIR / "case_1", "case_1")

    assert relative.anomalies and absolute.anomalies
    assert relative.events[0].occurred_at.startswith("Day ")
    assert absolute.events[0].occurred_at[:2] == "20"


def test_diagnose_matches_the_shared_json_contract():
    contract_path = main.DATA_DIR.parent / "mock_response.json"
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    produced = request("POST", "/diagnose/case_01").json()

    assert set(contract) <= set(produced)
    assert set(produced["root_cause"]) == set(contract["root_cause"])
    assert set(produced["false_leads"][0]) == set(contract["false_leads"][0])
    assert isinstance(produced["evidence_chain"][0], str)
    assert produced["mode"] in {"llm", "offline"}
    assert produced["model"]
    assert produced["selected_model"]
    assert produced["duration_ms"] >= 0
    assert isinstance(produced["stages"], list)
    assert isinstance(produced["warnings"], list)


def test_model_catalog_lists_only_perun_chat_models(monkeypatch):
    from backend.llm_client import LLMConfig, PERUN_CHAT_MODELS

    config = LLMConfig(
        base_url="https://api.telit-hackathon2026.com/v1",
        api_key="sk-test",
        model="gpt-oss-120b",
    )
    monkeypatch.setattr(
        main.LLMConfig,
        "from_env",
        lambda cls=None, environ=None: config,
    )
    monkeypatch.setenv(main.REASONER_ENV_VAR, "team")

    response = request("GET", "/reasoning/models")

    assert response.status_code == 200
    assert response.json() == {
        "configured": True,
        "default_model": "gpt-oss-120b",
        "models": list(PERUN_CHAT_MODELS),
        "offline_available": True,
    }


def test_model_selection_rejects_embedding_models(monkeypatch):
    from backend.llm_client import LLMConfig

    config = LLMConfig(
        base_url="https://api.telit-hackathon2026.com/v1",
        api_key="sk-test",
        model="gpt-oss-120b",
    )
    monkeypatch.setattr(
        main.LLMConfig,
        "from_env",
        lambda cls=None, environ=None: config,
    )
    monkeypatch.setenv(main.REASONER_ENV_VAR, "team")

    response = request("POST", "/diagnose/case_1?model=bge-m3")

    assert response.status_code == 400
    assert "deepseek-v4.1-flash" in response.json()["detail"]


def test_selected_model_is_passed_to_reasoning_without_changing_provider_config(
    monkeypatch,
):
    from backend.llm_client import LLMConfig
    import backend.reasoning as reasoning

    config = LLMConfig(
        base_url="https://api.telit-hackathon2026.com/v1",
        api_key="sk-test",
        model="gpt-oss-120b",
    )
    monkeypatch.setattr(
        main.LLMConfig,
        "from_env",
        lambda cls=None, environ=None: config,
    )
    monkeypatch.setenv(main.REASONER_ENV_VAR, "team")
    received = {}

    def fake_run_reasoning(payload, *, model=None, include_metadata=False):
        received["model"] = model
        received["include_metadata"] = include_metadata
        return {
            "patient_id": "CASE_1",
            "patient_summary": "stub",
            "false_leads": [],
            "root_cause": None,
            "evidence_chain": [],
            "mode": "llm",
            "model": model,
            "duration_ms": 1,
            "stages": [],
            "warnings": [],
        }

    monkeypatch.setattr(reasoning, "run_reasoning", fake_run_reasoning)

    response = request("POST", "/diagnose/case_1?model=glm-5.3-flash")

    assert response.status_code == 200
    assert received == {"model": "glm-5.3-flash", "include_metadata": True}
    assert response.json()["selected_model"] == "glm-5.3-flash"
    assert config.model == "gpt-oss-120b"


def test_offline_model_selection_is_reported_in_response(monkeypatch):
    monkeypatch.setenv(main.REASONER_ENV_VAR, "team")

    response = request("POST", "/diagnose/case_1?model=offline")

    assert response.status_code == 200
    result = response.json()
    assert result["mode"] == "offline"
    assert result["selected_model"] == "offline"
    assert all(stage["source"] == "offline" for stage in result["stages"])


def test_reasoner_seam_receives_the_correlated_payload(monkeypatch):
    received = {}

    def fake_run_reasoning(payload, *, model=None, include_metadata=False):
        received.update(payload)
        result = {
            "patient_id": "STUB",
            "patient_summary": "stub",
            "false_leads": [],
            "root_cause": None,
            "evidence_chain": [],
        }
        if include_metadata:
            result.update(
                {
                    "mode": "offline",
                    "model": "offline-heuristic",
                    "selected_model": "offline",
                    "duration_ms": 0,
                    "stages": [],
                    "warnings": [],
                }
            )
        return result

    monkeypatch.setattr("backend.reasoning.run_reasoning", fake_run_reasoning)
    monkeypatch.setenv(main.REASONER_ENV_VAR, "llm")

    result = request("POST", "/diagnose/case_01")

    assert result.status_code == 200
    assert result.json()["patient_id"] == "STUB"
    assert received["_case_id"] == "case_01"
    assert received["anomalies"]
    assert received["events"][0]["source_file"]


def test_the_default_reasoner_is_the_team_pipeline(monkeypatch):
    """Unset must reach ``backend.reasoning``, not the symbolic stand-in."""
    monkeypatch.delenv(main.REASONER_ENV_VAR, raising=False)
    assert main.DEFAULT_REASONER != "deterministic"

    from backend.reasoning_deterministic import run_reasoning as fallback

    timeline = load_case(main.DATA_DIR / "case_1", "case_1")
    assert main._diagnose(timeline) != fallback(timeline)


def test_stale_prescription_is_filtered_for_both_timezone_styles(tmp_path):
    """A >90 day old dispense is background history regardless of tz handling."""
    for label, suffix in (("naive", ""), ("aware", "+00:00")):
        case_dir = tmp_path / f"case_{label}"
        case_dir.mkdir()
        (case_dir / "vitals.csv").write_text(
            f"timestamp,heart_rate\n2023-06-01T08:00:00{suffix},132\n", encoding="utf-8"
        )
        (case_dir / "pharmacy_prescriptions.csv").write_text(
            "timestamp,medication,dosage\n"
            f"2022-04-01T08:00:00{suffix},Warfarin,5\n",
            encoding="utf-8",
        )

        timeline = load_case(case_dir, f"case_{label}")

        assert [event.noise_reason for event in timeline.filtered_noise] == [
            "dispensed 426 days before the first clinical observation; "
            "treated as background medication history"
        ], label


def test_measurements_of_a_noise_record_never_reach_the_anomalies(tmp_path):
    """A filtered supplement row must not smuggle a value into the AI payload."""
    case_dir = _write_case(
        tmp_path / "case_noise",
        "timestamp,heart_rate\n2023-06-01T08:00:00,88\n",
    )
    (case_dir / "pharmacy_prescriptions.csv").write_text(
        "timestamp,medication,heart_rate\n2023-06-01T09:00:00,Vitamin B12,190\n",
        encoding="utf-8",
    )

    timeline = load_case(case_dir, "case_noise")

    assert timeline.filtered_noise
    # The legitimate vitals reading survives; the supplement's 190 bpm does not.
    assert [measurement.source_file for measurement in timeline.measurements] == [
        "vitals.csv"
    ]
    assert [measurement.value for measurement in timeline.anomalies] == []


def test_every_conclusion_cites_a_source_file_and_time():
    """The legacy deterministic mode cites its three supported curated cases."""
    for case_id in ("case_01", "case_1", "case_2", "case_3"):
        timeline = load_case(main.DATA_DIR / case_id, case_id)
        from backend.reasoning_deterministic import run_reasoning

        diagnosis = run_reasoning(timeline)

        for entry in diagnosis["evidence_chain"]:
            assert "[" in entry and "]" in entry, (case_id, entry)
        for lead in diagnosis["false_leads"]:
            assert "[" in lead["refutation_reason"], (case_id, lead)
        assert "[" in diagnosis["root_cause"]["hidden_trigger"], case_id


def test_no_known_case_produces_the_same_diagnosis_as_another():
    """Guards against a hardcoded answer: every case must read its own files."""
    from backend.reasoning_deterministic import run_reasoning

    diagnoses = {
        case_id: run_reasoning(load_case(main.DATA_DIR / case_id, case_id))[
            "root_cause"
        ]["diagnosis"]
        for case_id in (
            "case_01", "case_1", "case_2", "case_3", "case_4", "case_5", "case_6"
        )
    }

    # case_01 and case_1 are two encodings of the same patient.
    assert len(set(diagnoses.values())) >= 6, diagnoses
    distinct_patients = {
        diagnoses[case_id]
        for case_id in ("case_01", "case_2", "case_3", "case_4", "case_5", "case_6")
    }
    assert len(distinct_patients) == 6, distinct_patients


def test_common_locale_date_formats_are_ordered_not_dropped(tmp_path):
    """A judge-uploaded case may use European dates instead of ISO 8601."""
    case_dir = _write_case(
        tmp_path / "case_eu",
        "time,pulse,temp\n01.02.2023 08:00,88,36.6\n01.02.2023 20:00,141,39.4\n",
    )

    timeline = load_case(case_dir, "case_eu")

    assert [event.occurred_at for event in timeline.events] == [
        "01.02.2023 08:00",
        "01.02.2023 20:00",
    ]
    assert not any("invalid timestamps" in warning for warning in timeline.warnings)
    assert sorted(item.value for item in timeline.dominant_anomalies()) == [39.4, 141.0]


def test_semicolon_and_tab_exports_are_read_like_comma_csv(tmp_path):
    """European Excel exports use ';' and TSV uses tabs; both must parse."""
    for label, delimiter in (("semi", ";"), ("tab", "\t")):
        case_dir = _write_case(
            tmp_path / f"case_{label}",
            f"timestamp{delimiter}heart_rate\n2023-01-01T08:00{delimiter}132\n",
        )

        timeline = load_case(case_dir, f"case_{label}")

        assert [item.value for item in timeline.anomalies] == [132.0], label


def _case_uploads(case_id: str):
    case_dir = main.DATA_DIR / case_id
    return [
        ("files", (name, (case_dir / name).read_bytes(), "application/octet-stream"))
        for name in (
            "vitals.csv",
            "lab_results.json",
            "pharmacy_prescriptions.csv",
            "doctor_notes.txt",
        )
    ]


def _post_files(path: str, files, params=None) -> httpx.Response:
    async def send_request() -> httpx.Response:
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            return await client.post(path, files=files, params=params)

    return asyncio.run(send_request())


def test_uploaded_case_is_diagnosed_from_its_own_files():
    """A judge can post their own sources instead of relying on data/ folders."""
    response = _post_files(
        "/cases", _case_uploads("case_3"), params={"case_id": "case_judge"}
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["patient_id"] == "CASE_JUDGE"
    assert payload["root_cause"] is not None
    assert "rhabdomyolysis" in payload["root_cause"]["diagnosis"].lower()
    assert all("[" in entry for entry in payload["evidence_chain"])


def test_uploaded_timeline_matches_the_on_disk_correlation():
    response = _post_files(
        "/cases/timeline", _case_uploads("case_3"), params={"case_id": "case_judge"}
    )

    on_disk = request("GET", "/cases/case_3/timeline").json()

    assert response.status_code == 200
    body = response.json()
    assert len(body["events"]) == len(on_disk["events"])
    assert len(body["anomalies"]) == len(on_disk["anomalies"])
    assert len(body["filtered_noise"]) == len(on_disk["filtered_noise"])


def test_upload_rejects_files_that_are_not_case_sources():
    response = _post_files(
        "/cases",
        [("files", ("evil.txt", b"x", "text/plain"))],
        params={"case_id": "case_x"},
    )

    assert response.status_code == 400
    assert "evil.txt" in response.json()["detail"]


def test_upload_rejects_a_case_id_that_could_escape_the_workspace():
    response = _post_files(
        "/cases", _case_uploads("case_3"), params={"case_id": "../../etc"}
    )

    assert response.status_code == 400


def test_upload_keeps_only_the_basename_of_a_supplied_filename():
    """A traversal path collapses to a plain name, so it cannot escape the temp dir."""
    response = _post_files(
        "/cases",
        [("files", ("../../vitals.csv", b"timestamp,heart_rate\n2023-01-01T08:00,132\n", "text/csv"))],
        params={"case_id": "case_y"},
    )

    assert response.status_code == 200
    assert any("132" in entry for entry in response.json()["evidence_chain"])


def test_upload_rejects_the_same_source_file_twice():
    payload = (main.DATA_DIR / "case_3" / "vitals.csv").read_bytes()
    response = _post_files(
        "/cases",
        [
            ("files", ("vitals.csv", payload, "text/csv")),
            ("files", ("vitals.csv", payload, "text/csv")),
        ],
        params={"case_id": "case_dup"},
    )

    assert response.status_code == 400
    assert "Duplicate" in response.json()["detail"]


def test_sectioned_doctor_notes_keep_their_header_timestamp(tmp_path):
    """The curated notes use ``=== <time> | <source> ===`` headers over multi-line
    bodies. Each section must become one note that keeps the header timestamp, and
    no body line may be reported as missing a timestamp separator."""
    notes = (
        "=== 2026-03-10 09:42 | GP telephone consultation (Dr. Svoboda) ===\n"
        "Two weeks of headaches.\n"
        "Works long hours.\n"
        "\n"
        "=== 2026-03-12 11:15 | ED physician ===\n"
        "Metallic taste, tremor.\n"
    )
    case_dir = _write_case(
        tmp_path / "case_sections",
        "timestamp,heart_rate\n2026-03-10T09:40,74\n",
        notes=notes,
    )

    timeline = load_case(case_dir, "case_sections")
    note_events = [event for event in timeline.events if event.event_type == "doctor_note"]

    assert [event.occurred_at for event in note_events] == [
        "2026-03-10 09:42",
        "2026-03-12 11:15",
    ]
    assert "Two weeks of headaches. Works long hours." in note_events[0].summary
    assert not any("timestamp separator" in warning for warning in timeline.warnings)


def test_sectioned_doctor_notes_without_a_timestamp_keep_the_header_as_a_label(tmp_path):
    case_dir = _write_case(
        tmp_path / "case_unlabelled",
        "timestamp,heart_rate\n2026-03-10T09:40,74\n",
        notes="=== Nursing handover ===\nPatient settled overnight.\n",
    )

    timeline = load_case(case_dir, "case_unlabelled")
    note_events = [event for event in timeline.events if event.event_type == "doctor_note"]

    assert len(note_events) == 1
    assert note_events[0].occurred_at is None
    assert "Nursing handover" in note_events[0].summary
    assert not any("timestamp separator" in warning for warning in timeline.warnings)



def test_a_lab_that_declares_its_own_reference_window_is_trusted(tmp_path):
    """``ref_range`` in the file wins over the bundled table.

    ``data/case_3`` reports creatinine in umol/L (normal 59-104). Reading it
    against the mg/dL window (0.6-1.3) flagged a perfectly normal 92 as a severe
    high, which sent the reasoner hunting for kidney failure that was not there.
    """
    case_dir = _write_case(
        tmp_path / "case_units",
        "timestamp,heart_rate\n2026-03-10T09:40,74\n",
        labs=json.dumps(
            {
                "results": [
                    {
                        "timestamp": "2026-03-10T09:40",
                        "test": "Creatinine",
                        "value": 92,
                        "unit": "umol/L",
                        "ref_range": "59-104",
                    },
                    {
                        "timestamp": "2026-03-10T09:40",
                        "test": "CK",
                        "value": 21400,
                        "unit": "U/L",
                        "ref_range": "39-308",
                    },
                ]
            }
        ),
    )

    timeline = load_case(case_dir, "case_units")
    readings = {m.metric: m for m in timeline.measurements}

    assert readings["creatinine"].status == "normal"
    assert readings["creatinine"].reference_range == {"low": 59.0, "high": 104.0}
    assert readings["ck"].status == "high"
    assert readings["ck"].severity == "severe"


def test_an_open_ended_reference_window_is_understood():
    """``<5`` and ``>60`` are common lab notations and must parse.

    The unconstrained side stays ``None`` so the check is one-sided: ``>60``
    must never flag a value of 76 as too low.
    """
    from backend.correlator import _reference_interval

    assert _reference_interval("<5") == (None, 5.0)
    assert _reference_interval(">60") == (60.0, None)
    assert _reference_interval("59-104") == (59.0, 104.0)
    assert _reference_interval("<48 (target <58 in diabetes)") == (None, 48.0)
    assert _reference_interval("negative") is None
