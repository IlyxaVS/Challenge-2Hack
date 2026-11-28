# 🩺 Dr. House — Clinical Root-Cause Diagnostics Engine

**Hackathon 2026 | Challenge #2: Dr. House**

## 🎯 Overview
In complex clinical cases, surface-level symptoms often point to an obvious—yet wrong—diagnosis. **Dr. House** is a multi-agent diagnostic prototype that correlates seemingly unrelated patient data (vitals, lab results, pharmacy prescriptions, and clinical notes) to reject cognitive biases and uncover the true hidden root cause.

## 🧠 How It Works (4 Core Pillars)
1. **Multi-Source Data Correlation:** Aligns and merges heterogeneous patient timelines (`vitals.csv`, `lab_results.json`, `pharmacy_records.csv`, `doctor_notes.txt`).
2. **Anti-Bias Hypothesis Engine:** Uses a multi-step reasoning pipeline where a *Skeptic Agent* actively searches for contradictions in the initial "obvious" diagnosis before synthesizing alternative hypotheses.
3. **Signal vs. Noise Filtering:** Statistical anomaly detection filters out clinical red herrings and incomplete records before LLM reasoning.
4. **Explainable Evidence Trail:** Outputs a transparent step-by-step chain of evidence linking specific timestamps and records to the final verdict.

## 🏗️ Architecture & Tech Stack
* **Data & Correlation Engine:** Python, Pandas
* **AI Reasoning Core:** Multi-agent LLM pipeline (Primary Diagnostician → Devil's Advocate / Skeptic → Cross-Domain Synthesizer)
* **Backend API:** FastAPI
* **Frontend Dashboard:** Streamlit / React

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/IlyxaVS/Challenge-2Hack.git
cd Challenge-2Hack
```

### 2. Create a virtual environment and install dependencies
```bash
python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

The reasoning engine itself is stdlib-only, so `--mode offline` runs even
without the optional extras. `pandas`, `fastapi` and `streamlit` are what the
correlator, the API and the dashboard need.

### 3. Check that it works
```bash
pytest -q                                          # 101 tests (1 xfail)
python -m backend.reasoning --list-cases            # case_01, case_1, case_2, case_3
python -m backend.reasoning --case case_1 --mode offline --stdout
```

`data/case_1..3` are the curated cases with answer keys under `eval/truth/`.
`data/case_01` is the same patient encoded with relative timestamps and
combined blood-pressure strings, kept to prove the parser is not tied to one
layout. Do **not** regenerate them with `tools/generate_demo_cases.py --force`,
that overwrites the curated data.

## 🧬 AI Reasoning Engine (`backend/reasoning.py`)

The reasoning core is a **3-step sequential pipeline**. Each step is a separate
model call with its own system prompt, and each step is only allowed to see part
of the chart — that isolation is what makes the anti-bias claim real rather than
decorative.

| # | Agent | Sees | Must produce |
|---|-------|------|--------------|
| 1 | **Intuitive Doctor** | `vitals.csv`, `doctor_notes.txt` | The two *obvious, wrong* diagnoses a rushed clinician would stop at. |
| 2 | **Skeptic / Anti-Bias** | step 1 + `lab_results.json` | A refutation of **each** hypothesis, quoting the fact that contradicts it. |
| 3 | **Detective House** | steps 1–2 + `pharmacy_prescriptions.csv` | The hidden trigger, the root cause, and a cited evidence chain. |

Output is strict JSON matching [`mock_response.json`](./mock_response.json).

### Run it

```bash
# Diagnose one case and print the JSON to stdout
python -m backend.reasoning --case data/case_1

# Write it to a file
python -m backend.reasoning --case data/case_3 --out out/case_3.json

# Show the reasoning of all three stages, not just the verdict
python -m backend.reasoning --case data/case_2 --explain

# Inspect the clinically extracted features (debugging the extractor)
python -m backend.reasoning --case data/case_2 --debug-features

# Correlator output instead of a case folder
python -m backend.reasoning --payload backend/correlated.json

# Check a response against the shared contract (CI / pre-commit)
python -m backend.reasoning --validate mock_response.json

# What is available locally?
python -m backend.reasoning --list-cases
```

Exit code is `0` on success and non-zero when the contract cannot be satisfied.

### LLM configuration

The client speaks the **OpenAI-compatible** chat-completions protocol, so it is
provider-agnostic — point it at any base URL:

| Variable | Default | Notes |
|----------|---------|-------|
| `LLM_API_KEY` | *(unset)* | Any provider key. Unset ⇒ offline mode. |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | Groq, Mistral, Gemini's OpenAI shim, vLLM, Ollama… |
| `LLM_MODEL` | `gpt-4o-mini` | Must be a model the endpoint serves. |
| `LLM_TEMPERATURE` | `0.2` | Low: the contract does not tolerate creative JSON. |
| `LLM_TIMEOUT` / `LLM_RETRIES` | `90` / `2` | Per-step transport budget. |

```bash
# Groq
export LLM_BASE_URL=https://api.groq.com/openai/v1
export LLM_API_KEY=gsk_...
export LLM_MODEL=llama-3.3-70b-versatile

# Local Ollama — no key needed, offline mode still wins if it is not running
export LLM_BASE_URL=http://localhost:11434/v1
export LLM_MODEL=llama3.1

python -m backend.reasoning --check-llm     # verify connectivity first
```

### The offline fallback is not a hardcoded answer key

`--mode auto` (the default) uses the LLM when a key is configured and **falls
back to a deterministic clinical engine** when it is not. That fallback is a
real reasoner, not a lookup table:

1. `features.py` normalises the raw files into a `ClinicalFeatures` set —
   panel-aware lab canonicalisation (`"Leukocytes"` means WBC on blood and
   dipstick esterase on urine), clause-scoped negation, reference-range parsing,
   medication and note extraction, each finding carrying **the file and timestamp
   that proves it**.
2. `medical_kb.py` holds differential *templates* — a mechanism plus weighted
   supportive and contradicting features — and scores them against those
   features.
3. `offline.py` runs the **same three stages** over the same partial views
   (`subset_by_sources` hides the labs from stage 1), ranked by the scores.

Nothing is keyed to a `case_id`. Rename a case folder, rewrite its
`patient_id`, and the engine still reaches the same diagnosis from the data —
`tests/test_reasoning.py::test_an_unseen_case_is_reasoned_not_recognised`
enforces exactly that.

### Tests

```bash
python -m pytest tests/test_reasoning.py -q
```

Covering the JSON contract and its repair of LLM field drift, stage isolation,
end-to-end diagnosis of all three cases, the citation rules, the extractor's
known traps, and the non-hardcoding guarantee.

## 🔗 Correlation Layer & API (`backend/correlator.py`, `backend/main.py`)

The correlator turns the four raw source files of a patient into one sortable
timeline that the reasoning engine can cite, and the API exposes it.

### What the correlator produces

* **One ordered timeline.** Every record keeps its `source_file` and
  `occurred_at`, so any finding can be cited as `[vitals.csv, Day 2, 09:30]`.
* **Reference-range deviations.** Each numeric measurement is compared with an
  adult reference interval and reported with its `status` (`low`/`normal`/`high`),
  `deviation`, `relative_deviation` (deviation as a fraction of the reference
  span, so a fever outranks a marginal blood-pressure rise) and `severity`.
  When the source record states its own interval (`ref_range`, `reference`,
  `range`, including `<5` and `>60` forms), that interval wins: assays differ in
  unit, so reading 92 µmol/L of creatinine against a 0.6–1.3 mg/dL window would
  flag a normal result as a severe high. A lab the bundled table does not know
  is still kept when the record gives it a window, which is what makes urea,
  LDH, phosphate and calcium visible in `case_3`.
* **Noise filtering.** Supportive items (vitamins, supplements, saline), records
  with no populated values and prescriptions dispensed more than 90 days before
  the first clinical observation are excluded from the evidence chain. Readings
  taken from an excluded record are dropped with it, so a supplement row that
  happens to carry a numeric column cannot masquerade as an anomaly.
* **Graceful degradation.** Missing files, blank or unparsable values, mixed
  relative/absolute timestamps and invalid dates are reported as `warnings`
  instead of raised as errors.

Both data shapes in `data/` are supported without configuration: the absolute
ISO layout (`case_1`…`case_3`) and the relative one (`case_01`, with
`"Day 1, 08:00"` timestamps and `118/76` blood pressure). Beyond ISO 8601 the
loader also accepts `2023-01-02 09:00`, `01.02.2023 08:00` and
`01/02/2023 08:00`, UTF-8 files with a BOM, and `;`- or tab-delimited CSV
exports — judge uploads rarely match the sample layout exactly.

About 60 spelling variants (`hr`, `bp_systolic`, `spo2`, `cpk`, …) are mapped
onto canonical metrics, and `occurred_at`, `timestamp`, `time`, `datetime` and
`recorded_at` are all accepted as the time column.

### Endpoints

```bash
uvicorn backend.main:app --reload
```

Open `http://127.0.0.1:8000/docs` for the interactive API documentation.

| Method | Path | Returns |
| --- | --- | --- |
| `GET` | `/cases` | Every case with its available and missing source files |
| `GET` | `/cases/{case_id}/timeline` | The correlated timeline: events, measurements, anomalies, filtered noise, warnings |
| `POST` | `/diagnose/{case_id}` | The `mock_response.json` contract |
| `POST` | `/cases` | The same contract, for sources uploaded at request time |
| `POST` | `/cases/timeline` | The correlation of uploaded sources |

`case_id` is validated against `^case_[a-zA-Z0-9_-]+$` and resolved inside
`data/`, so a crafted id cannot escape the directory.

### Diagnosing a case you supply

Send the source files as multipart form data under the `files` field. Only the
four known names are accepted, each at most 5 MB, and the files are correlated
in a throwaway directory that is removed afterwards, so nothing is written into
the repository.

```bash
curl -X POST "http://127.0.0.1:8000/cases?case_id=case_judge" \
  -F "files=@vitals.csv" \
  -F "files=@lab_results.json" \
  -F "files=@pharmacy_prescriptions.csv" \
  -F "files=@doctor_notes.txt"
```

A partial upload still produces a correlation: whatever is absent is listed in
`missing_sources`. Unknown names, duplicate names and an invalid `case_id` are
rejected with `400`.

### Correlation tests

```bash
python -m pytest tests/test_backend.py -q
```

Covering timeline ordering and provenance, deviation direction and severity,
noise filtering (including the two ways a noise record could leak a reading),
locale date formats, `;`/tab exports, upload validation, traversal safety, both
data shapes and the shared JSON contract.

### Which reasoning layer answers

`POST /diagnose/*` calls `backend.reasoning.run_reasoning` — the three-agent
pipeline described above — with the correlated timeline. The pipeline regroups
the timeline back into per-file lists, so the API and the CLI reach the same
diagnosis for every case in `data/`.

Confidence can still differ slightly, because the two entry points feed the
engine different lab detail: the CLI reads raw files and keeps every reference
range, while `timeline_to_payload` flattens them into `name__unit` records.
Only `case_3` is affected today (95% through the API, 90% through the CLI).
`test_the_cli_and_the_api_agree_on_the_same_case` marks this `xfail` so the gap
stays visible instead of silently disappearing.

`DR_HOUSE_REASONER=deterministic` swaps in `backend/reasoning_deterministic.py`,
a small symbolic scorer kept for comparison and for environments where the LLM
extras are unavailable. It is not the default.

```bash
python -m pytest -q          # 101 tests (1 xfail): correlation + reasoning + dashboard
```

## 🖥️ Dashboard (`frontend/app.py`)

Streamlit UI over the same `data/` folders. It calls the API first and falls
back to the in-process engine, so it works with or without `uvicorn` running.
It also accepts an uploaded case (all four files) and grades it live.

```bash
streamlit run frontend/app.py
# The backend URL is a sidebar field; override the default with DRHOUSE_API_URL:
#   $env:DRHOUSE_API_URL = "http://127.0.0.1:8000"
```

What the page shows:

* **Raw source files** — every file of the selected case in tabs.
* **Vitals timeline** — one multi-series chart (heart rate, systolic, diastolic,
  temperature, SpO₂ where recorded) with purple dashed rules marking medication
  purchases from `pharmacy_prescriptions.csv`.
* **Red block** — the "obvious" hypotheses that were refuted, with the reason.
* **Green block** — the final root cause with its cited evidence chain.
* **JSON download** — the full response for the jury.

The chart logic lives in `frontend/vitals.py` (Streamlit-free, unit-tested). It
resolves columns through aliases, so it plots both data shapes
(`timestamp`/`heart_rate`/`bp_systolic`/`bp_diastolic` and
`occurred_at`/`heart_rate_bpm`/`blood_pressure_mmhg`), including splitting a
combined `118/76` blood-pressure string. Series a case does not record are
simply omitted from the chart.

`data/case_01` labels its events `Day 1, 14:00` rather than with ISO times, so
its medication history cannot be placed on a real time axis; the page lists it
as a table instead of hiding it.

### Dashboard tests

```bash
python -m pytest tests/test_frontend.py -q
```

