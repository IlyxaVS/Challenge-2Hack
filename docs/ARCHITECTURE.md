# Architecture

## Request flow

1. The dashboard reads built-in source files from `data/`, displays them, and
   can render a normalized vitals chart. The user selects a chat model for
   each diagnosis.
2. The FastAPI backend loads case sources through `backend.correlator`, which
   parses records, aligns events, identifies measurements and anomalies, and
   reports missing sources and filtered noise.
3. `backend.reasoning` runs the diagnostic stages: initial hypotheses,
   skeptical review, and synthesis of a root cause with supporting evidence.
   The selected model is passed per request; the server's environment is not
   mutated, so concurrent requests can use different models.
4. The response is validated against the shared contract in
   `backend/contract.py` and returned with provenance: selected/actual model,
   mode, duration, stage sources, and fallback warnings.

## Reasoning modes

The default reasoning path uses the team pipeline in `backend/reasoning.py`.
When no supported LLM endpoint is configured, it can use the offline reasoning
engine, which reads the case data rather than selecting a hard-coded answer by
case ID. `backend/reasoning_deterministic.py` is an optional symbolic
comparison mode, selected with `DR_HOUSE_REASONER=deterministic`.

The LLM integration makes three sequential calls to a configured
OpenAI-compatible model: initial hypotheses, skeptical/anti-bias review, then
root-cause synthesis. The project does not train its own foundation model.
Without provider configuration, the default is a deterministic, rule-based
offline engine, not generative AI. This fallback keeps the demo usable without
network access or a key, but it should not be presented as an LLM-generated
diagnosis.

To try model-backed reasoning, configure a supported provider in a local
`.env` file using the variables in `.env.example`; never commit API keys. The
engine automatically prefers the configured LLM and falls back to its offline
engine if no endpoint is configured or a model call fails.

With PERUN configured, the dashboard lists its three chat models and the
configured default; other providers expose the configured model. Selection is
request-scoped and does not require multiple `LLM_MODEL` entries in `.env`.
Embedding-only models are not supported by the chat pipeline.

## Data sources

Each case directory may contain:

- `vitals.csv`
- `lab_results.json`
- `pharmacy_prescriptions.csv`
- `doctor_notes.txt`
- `case.json` (case metadata)

The correlator reports which of the four clinical source files are present or
missing. Case data may use ISO timestamps or relative labels; the frontend
normalizes supported vital-sign layouts for charting.

See [Case data and scenarios](CASE_DATA.md) for scenario summaries and schema
details. The `eval/truth/` files are evaluation material and must not be passed
to the diagnostic engine as input.

## Repository map

```text
backend/      API, correlation, contract, reasoning, and offline support
frontend/     Streamlit dashboard and chart normalization
data/         Synthetic challenge cases
eval/         Evaluation prompts and expected answers
tests/        Backend, reasoning, and dashboard tests
tools/        Demo-data utilities
docs/         User and developer documentation
```

## Safety and scope

This is a hackathon prototype using synthetic cases. It is not validated for
clinical use, does not replace a clinician, and must not be used to diagnose or
treat a real person.
