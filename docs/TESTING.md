# Testing and feedback

Use the automated checks first, then try the dashboard and API yourself. The
cases are synthetic and the results are demonstrations, not medical advice.

## Automated tests

From the repository root, with the project environment active:

```powershell
python -m pytest -q
```

To run one area:

```powershell
python -m pytest tests/test_backend.py -q
python -m pytest tests/test_reasoning.py -q
python -m pytest tests/test_frontend.py -q
```

The test suite clears provider settings for each test, so it does not read the
repository `.env` or make live LLM requests. Test actual provider connectivity
separately with the LLM check and diagnosis steps below.

The latest recorded local run completed with **128 passed and 1 expected
xfail**. The expected failure is
`test_the_cli_and_the_api_agree_on_the_same_case`: case 3 currently produces a
slightly different confidence through the API and CLI because they provide
different laboratory detail to the reasoning engine. It is marked xfail so
this known difference remains visible.

## Hands-on dashboard check

1. Follow the [Quickstart](QUICKSTART.md) and open the Streamlit page.
2. Select a reasoning model in the sidebar, then select each built-in case
   (`case_1` through `case_6`) and run a diagnosis.
3. Confirm that the **Reasoning run** table shows the chosen model and the model
   actually used. Check the stage table for `llm` sources, or `offline` if the
   run fell back; read any displayed warnings.
4. Change the model and rerun a case. Results are cached separately by model,
   backend URL, and case.
5. Check that the page shows rejected hypotheses, a root cause, an evidence
   chain, and a downloadable JSON response.
6. Inspect the raw files and vitals timeline. The relative-time example
   `case_01` shows medication history as a table because its timestamps are
   labels such as `Day 1, 14:00`, not absolute dates.
7. Try **Upload own case** with the four source files from one case directory.

The dashboard also accepts `case_01`, an alternate relative-timestamp encoding
of the atropine case.

## Repeated diagnoses and cache

The dashboard keeps completed diagnoses in the current browser session, keyed
by backend URL, case, and selected model. Switching away from a case or model
and back shows the matching saved result. Click **Re-run diagnosis** to request
a fresh result. Saved results are cleared when the browser session ends or the
app restarts.

With unchanged input, the offline engine is deterministic, so running the same
case again should produce the same diagnosis. `case_01` and `case_1` are two
encodings of the same atropine patient; `case_2` through `case_6` are different
patients and should produce different root causes.

The local dashboard hides Streamlit's developer toolbar actions, including
**Deploy** and **Clear cache**. No cache-clearing action is needed to switch
cases; use **Re-run diagnosis** when you want a fresh response.

## Docker smoke test

With Docker Desktop and Docker Compose installed, create `.env` from
`.env.example` if necessary, then run:

```powershell
docker compose up --build
```

Check that <http://localhost:8000/docs> loads, the backend becomes healthy, and
the dashboard opens at <http://localhost:8501>. Select a chat model, diagnose
one case, and verify that the result reports the selected model and the actual
stage sources. Stop the containers with `Ctrl+C` and `docker compose down`.

## Test the challenge's AI reasoning

The project does not train its own model. To test actual model-backed
reasoning, configure a provider in `.env` as described in the
[Quickstart](QUICKSTART.md), then verify the connection from the repository
root:

```powershell
.\.venv\Scripts\python.exe -m backend.reasoning --check-llm
```

`"ok": true` means the endpoint responded successfully.
`"reply_matches_expected"` reports whether it followed the probe's one-word
`OK` instruction. If that field is false, it is a prompt-compliance warning,
not an authentication or connectivity failure; use the diagnosis trace below
to confirm actual model use.

Next, run a case explicitly in LLM mode and print the stage trace:

```powershell
.\.venv\Scripts\python.exe -m backend.reasoning --case case_2 --mode llm --explain
```

In the trace, verify that the mode names the configured model and that the
`intuitive_doctor`, `skeptic_anti_bias`, and `detective` stages show `llm` as
their source. If the trace says `offline` or reports a fallback warning, the
answer came from the local rule-based engine, not the model. The dashboard/API
uses the same automatic selection: it uses the configured model or falls back
to offline reasoning if no provider is available.

Then test all six cases through the dashboard:

- **Case 1:** find atropine eye drops as the trigger; reject infection and
  primary arrhythmia using evidence.
- **Case 2:** connect renovation dust to lead poisoning; reject iron deficiency
  using the laboratory evidence.
- **Case 3:** connect simvastatin and clarithromycin to rhabdomyolysis; reject
  infection/UTI using the medication timeline and laboratory evidence.
- **Case 4:** connect the faulty boiler flue and raised carboxyhemoglobin to
  carbon monoxide poisoning; note that standard SpO2 can remain normal.
- **Case 5:** connect the raised lithium level, reduced renal function, volume
  depletion, and ibuprofen exposure to lithium toxicity.
- **Case 6:** connect linezolid added to sertraline with clonus, hyperreflexia,
  fever, and agitation to serotonin syndrome.

For each result, check that the false leads are actually contradicted by case
data, and that evidence-chain entries cite source files and times. As a
data-driven check, upload the same four synthetic files as a new case and
confirm that the analysis follows their contents rather than the built-in case
ID. Compare answers against `eval/truth/` only after the run; never pass truth
files to the model as input.

## Hands-on API check

With the backend running, use a second PowerShell terminal:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/cases
Invoke-RestMethod http://127.0.0.1:8000/cases/case_1/timeline
Invoke-RestMethod -Method Post http://127.0.0.1:8000/diagnose/case_1
```

Repeat the diagnosis request with `case_2` through `case_6`. In each response,
check for `patient_id`, `patient_summary`, `false_leads`, `root_cause`, and
`evidence_chain`.

## Send useful feedback

Please include:

- Case ID:
- Dashboard or API:
- What you expected:
- What happened instead:
- Steps to reproduce:
- Error message or screenshot (if any):

Do not include real patient information. Uploaded examples should be synthetic.
