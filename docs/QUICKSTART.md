# Quickstart

These instructions use Windows PowerShell. Run commands from the repository
root.

## One-command launch

The repository includes `run_all.ps1`, which creates the local `.venv` if
needed, installs the requirements, starts the API, waits for it to respond,
and then starts the dashboard. When the dashboard exits, the script stops the
API.

```powershell
.\run_all.ps1
```

Keep the `.ps1` extension: it is PowerShell's executable script extension.
Renaming the file to `.ps` would make the documented command unreliable.

The script uses [`uv`](https://docs.astral.sh/uv/). If `uv` is not installed,
the script offers no prompt: it installs `uv` for the current Windows user
from Astral's official installer. If script execution is blocked, allow it
only for the current terminal:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\run_all.ps1
```

The script keeps dependencies in the repository's `.venv` directory, which is
local-generated state and is intentionally excluded from Git. A fresh clone
does not contain `.venv`; the script creates it on first run.

The local dashboard uses Streamlit's viewer toolbar mode, so its developer
actions such as **Deploy** and **Clear cache** are hidden. Restart the
dashboard after changing Streamlit configuration.

To use the manual setup instead, continue below.

## 1. Create a Python environment

Python 3.9 or newer is required.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks environment activation, either allow scripts for the
current terminal with `Set-ExecutionPolicy -Scope Process Bypass`, or call
`.venv\Scripts\python.exe` directly in the commands below. The activation
command is run after creating `.venv`; it does not refer to a file that should
be checked into Git.

## 2. Start the backend

Open a PowerShell terminal in the repository root:

```powershell
python -m uvicorn backend.main:app --reload
```

The API is available at <http://127.0.0.1:8000>. Interactive API docs are at
<http://127.0.0.1:8000/docs>.

## 3. Start the dashboard

Open a second PowerShell terminal in the repository root, activate the same
environment, then run:

```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run frontend/app.py
```

Open the URL printed by Streamlit, normally <http://localhost:8501>. The
dashboard uses the local API by default. To use a different backend, set
`DRHOUSE_API_URL` before starting Streamlit:

```powershell
$env:DRHOUSE_API_URL = "http://127.0.0.1:8000"
```

No LLM API key is required for the built-in cases: the reasoning pipeline
automatically uses its offline engine when no supported model endpoint is
configured.

## Optional: enable model-backed reasoning

The project does not train its own AI model. It can call an OpenAI-compatible
provider in three stages (initial hypotheses, anti-bias review, and final
synthesis). To enable it with the hackathon's PERUN provider:

```powershell
if (!(Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
```

The copied `.env` is a private settings file in the repository root; it is
created on your computer and is not included in Git. In Notepad, find this
commented example:

```text
# PERUN_API_KEY=sk-...
```

Remove the leading `# ` and replace `sk-...` with your own key from the
participant portal:

```text
PERUN_API_KEY=your_real_key_here
```

Do not include quotes or spaces around `=`, and do not share or commit this
key. Save `.env`, then check the connection from the repository root:

```powershell
.\.venv\Scripts\python.exe -m backend.reasoning --check-llm
```

`"ok": true` means the endpoint responded successfully. The
`"reply_matches_expected"` field says whether the model followed the probe's
one-word `OK` instruction. If that field is false, it is a prompt-compliance
warning, not an authentication or connectivity failure; verify actual model
use with the diagnosis trace below.

To confirm that a diagnosis used the model, run:

```powershell
.\.venv\Scripts\python.exe -m backend.reasoning --case case_2 --mode llm --explain
```

The explanation should identify the configured model and show `llm` as the
source for the three reasoning stages. If `.venv` does not exist yet, run
`.\run_all.ps1` once to create it and install dependencies, stop the app with
`Ctrl+C`, then configure `.env` and run the check above. After changing `.env`,
restart `run_all.ps1` so the backend picks up the new setting.

### Choose the model in the dashboard

The sidebar's **Reasoning model** selector lists the configured default and,
for PERUN, its supported chat models. For another provider, it lists the
configured model. Choose a model before running a case; the selection applies
only to that diagnosis and does not rewrite `.env`. The dashboard also offers
**Offline (rule-based)**. The result table shows the selected model, the model
actually used, execution mode, duration, and the source and duration of each
reasoning stage. If an LLM call fails, the table shows the offline fallback
and the warning.

You do not need multiple `LLM_MODEL` lines in `.env`. Keep at most one as the
default; the dashboard selection is sent separately with each diagnosis. The
PERUN chat choices are `deepseek-v4.1-flash`, `glm-5.3-flash`, and
`gpt-oss-120b`. Embedding models such as `bge-m3` and `qwen3-embedding-4b` are
not valid choices for this chat-completions reasoning pipeline.

Without a configured provider, or if its calls fail, the app uses the
deterministic offline reasoning engine. An offline result may be repeatable,
but it is not generated by an LLM.

## Optional: run with Docker Compose

Docker Compose reads `.env` at runtime for the backend. Create it from the
example if it does not already exist:

```powershell
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

Add a provider key in `.env` if you want model-backed reasoning, then build and
start both containers:

```powershell
docker compose up --build
```

Open <http://localhost:8501> for the dashboard and
<http://localhost:8000/docs> for the API. Compose waits for the backend health
check before starting the dashboard. The Docker build context excludes `.env`,
so the key is passed only to the backend container at runtime. Stop the
containers with `Ctrl+C`, then run:

```powershell
docker compose down
```

Docker CLI and Compose were unavailable in the development environment, so
the Compose build must be verified on a machine with Docker Desktop installed.

## Stop the application

Press `Ctrl+C` in each terminal.
