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
* **Data & Correlation Engine:** Python, Pandas, SciPy
* **AI Reasoning Core:** Multi-agent LLM pipeline (Primary Diagnostician → Devil's Advocate / Skeptic → Cross-Domain Synthesizer)
* **Backend API:** FastAPI
* **Frontend Dashboard:** Streamlit / React

## 🚀 Quick Start

### 1. Clone the repository
```bash
### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Generate the demo cases (until the curated dataset lands)
```bash
python -m tools.generate_demo_cases            # writes data/case_1..3
python -m tools.generate_demo_cases --force    # overwrite
```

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
