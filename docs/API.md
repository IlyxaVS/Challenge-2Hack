# API reference

Start the backend from the repository root:

```powershell
python -m uvicorn backend.main:app --reload
```

Interactive OpenAPI documentation is available at
<http://127.0.0.1:8000/docs>.

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/cases` | List case IDs and available/missing source files. |
| `GET` | `/reasoning/models` | List configured chat model choices and the default (never returns credentials). |
| `GET` | `/cases/{case_id}/timeline` | Return correlated events, measurements, anomalies, filtered noise, and warnings. |
| `POST` | `/diagnose/{case_id}?model={model}` | Diagnose a case already in `data/` with the selected model or `offline`. |
| `POST` | `/cases?model={model}` | Diagnose uploaded case files with the selected model or `offline`. |
| `POST` | `/cases/timeline` | Correlate uploaded case files without running diagnosis. |

## Diagnose a built-in case

```powershell
Invoke-RestMethod -Method Post http://127.0.0.1:8000/diagnose/case_1
```

The response follows the contract in `mock_response.json`:

- `patient_id`
- `patient_summary`
- `false_leads`
- `root_cause`
- `evidence_chain`

The response also includes `selected_model`, `mode`, `model`, `duration_ms`,
`stages`, and `warnings`. These fields show which model was requested, which
model actually ran, and whether any stage fell back to offline reasoning. The
root cause may be `null` when the available evidence is insufficient.

Choose from the models returned by `GET /reasoning/models`; use `offline` to
force the local rule-based reasoner. PERUN currently offers the chat models
`deepseek-v4.1-flash`, `glm-5.3-flash`, and `gpt-oss-120b`. Embedding models are
not accepted by this endpoint.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/reasoning/models
Invoke-RestMethod -Method Post "http://127.0.0.1:8000/diagnose/case_2?model=gpt-oss-120b"
```

## Upload a case

Send one or more files as multipart form data under `files`. Accepted file
names are `vitals.csv`, `lab_results.json`,
`pharmacy_prescriptions.csv`, and `doctor_notes.txt`. Each file is limited to
5 MB. Uploads are processed in a temporary directory and are not written into
the repository.

Example with `curl`:

```bash
curl -X POST "http://127.0.0.1:8000/cases?case_id=case_judge" \
  -F "files=@vitals.csv" \
  -F "files=@lab_results.json" \
  -F "files=@pharmacy_prescriptions.csv" \
  -F "files=@doctor_notes.txt"
```

Partial uploads are allowed; missing source files are reported by the timeline
endpoint. Unsupported filenames, duplicate filenames, invalid case IDs, and
files exceeding the size limit are rejected.
