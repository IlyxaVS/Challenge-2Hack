# 🩺 Dr. House — Clinical Root-Cause Diagnostics Engine

**Hackathon 2026 | Challenge #2: Dr. House**

## 🎯 Overview
In complex clinical cases, surface-level symptoms often point to an obvious—yet wrong—diagnosis. **Dr. House** is a multi-agent diagnostic prototype that correlates seemingly unrelated patient data (vitals, lab results, pharmacy prescriptions, and clinical notes) to reject cognitive biases and uncover the true hidden root cause.

## 🧠 How It Works (4 Core Pillars)
1. **Multi-Source Data Correlation:** Aligns and merges heterogeneous patient timelines (`vitals.csv`, `lab_results.json`, `pharmacy_prescriptions.csv`, `doctor_notes.txt`).
2. **Anti-Bias Hypothesis Engine:** Uses a multi-step reasoning pipeline where a *Skeptic Agent* actively searches for contradictions in the initial "obvious" diagnosis before synthesizing alternative hypotheses.
3. **Signal vs. Noise Filtering:** Reference-range anomaly detection flags only genuine deviations, while supportive medication, stale prescriptions and incomplete records are filtered out before reasoning.
4. **Explainable Evidence Trail:** Outputs a transparent step-by-step chain of evidence linking specific timestamps and records to the final verdict.

## 🏗️ Architecture & Tech Stack
* **Data & Correlation Engine:** Python, Pandas
* **AI Reasoning Core:** Multi-agent LLM pipeline (Primary Diagnostician → Devil's Advocate / Skeptic → Cross-Domain Synthesizer)
* **Backend API:** FastAPI
* **Frontend Dashboard:** Streamlit / React

## Run the backend

All included cases are synthetic.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn backend.main:app --reload
```

Open `http://127.0.0.1:8000/docs` for the interactive API documentation.

* `GET /cases` lists the available cases with their available and missing source files.
* `GET /cases/{case_id}/timeline` returns the correlated timeline: every record with its `source_file` and `occurred_at`, every recognised measurement with its reference range, `status` (`low`/`normal`/`high`), `deviation`, `relative_deviation` and `severity`, plus `filtered_noise` and `warnings`.
* `POST /diagnose/{case_id}` returns the JSON contract from `mock_response.json`: `patient_id`, `patient_summary`, `false_leads`, `root_cause` and `evidence_chain`. Every evidence entry cites its source file and timestamp.
* `POST /cases` and `POST /cases/timeline` analyse a case uploaded at request time, so a judge can test the system on their own files without touching `data/`.

### Diagnosing a case you supply

Send the source files as multipart form data under the `files` field. Only the four known names are accepted, each at most 5 MB, and the files are correlated in a throwaway directory that is deleted afterwards, so nothing is written into the repository.

```bash
curl -X POST "http://127.0.0.1:8000/cases?case_id=case_judge" \
  -F "files=@vitals.csv" \
  -F "files=@lab_results.json" \
  -F "files=@pharmacy_prescriptions.csv" \
  -F "files=@doctor_notes.txt"
```

Missing files are reported in `missing_sources` and as warnings rather than as an error, so a partial upload still produces a correlation. Unknown file names, duplicate names and an invalid `case_id` are rejected with `400`. Use `/cases/timeline` for the same payload with the correlation output instead of the diagnosis.

## Modules and ownership

| File | Owner | Responsibility |
| --- | --- | --- |
| `backend/correlator.py` | Participant 4 | pandas parsing of the four source files, reference-range anomaly detection, noise filtering, single sortable timeline |
| `backend/main.py` | Participant 4 | FastAPI server, case discovery, path-traversal-safe case loading |
| `backend/reasoning.py` | Participant 3 | Three-step LLM reasoning pipeline (currently the agreed stub) |
| `backend/reasoning_deterministic.py` | Participant 4 | Symbolic reference implementation of the same contract, used as the default stand-in so the API is testable end to end |
| `frontend/app.py` | Participant 5 | Streamlit dashboard |
| `data/` | Participant 2 | Synthetic cases and injected noise |

`main.py` selects the reasoning layer with the `DR_HOUSE_REASONER` environment variable:

```powershell
$env:DR_HOUSE_REASONER = "deterministic"   # default; uses reasoning_deterministic.py
$env:DR_HOUSE_REASONER = "llm"             # delegates to backend/reasoning.py
```

`backend/reasoning.py` is called as `run_reasoning({**timeline.as_dict(), "_case_id": case_id})`, so the AI module receives the correlated payload it documents, and the API contract does not change when the LLM pipeline lands.

## Case file schemas

The correlator reads two layouts without code changes, so every case in `data/` works:

* **Relative time** (`data/case_01`): `vitals.csv` with `occurred_at` holding `"Day 1, 08:00"` and blood pressure written as `118/76`; `lab_results.json` as a list of `{occurred_at, test, value, unit}`.
* **Absolute time** (`data/case_1`…`case_3`): `vitals.csv` with ISO `timestamp` and separate `bp_systolic`/`bp_diastolic`; `lab_results.json` as one flat object.

`occurred_at`, `timestamp`, `time`, `datetime` and `recorded_at` are all accepted as the time column, and about 60 spelling variants (`hr`, `bp_systolic`, `spo2`, `cpk`, …) are mapped onto canonical metrics.

Judge-uploaded cases rarely match the sample layout exactly, so the loader also accepts ISO 8601, `2023-01-02 09:00`, `01.02.2023 08:00` and `01/02/2023 08:00` timestamps, UTF-8 files with a BOM, and `;`- or tab-delimited CSV exports. Anything it still cannot interpret becomes a warning instead of an exception.

## Signal vs. noise

Records are excluded from the evidence chain, with the reason reported in `filtered_noise` and `warnings`:

* supportive items — vitamins, supplements, saline, placebo;
* prescriptions dispensed more than 90 days before the first clinical observation (background medication history), for both timezone-aware and timezone-naive timestamps;
* records with no populated values.

Measurements taken from an excluded record are dropped as well, so a supplement row that happens to carry a numeric column cannot masquerade as a clinical anomaly.

Ordering problems are reported as warnings rather than raised as errors: missing or invalid timestamps (such records are listed last), mixed relative and absolute times, and mixed timezone-aware and naive timestamps.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

This prototype is for a synthetic hackathon demo only. It is not a medical device or clinical decision-support system.
