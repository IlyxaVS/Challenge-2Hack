# CHANGELOG

All notable changes to this project will be documented in this file.

## Unreleased
### Added
- Per-diagnosis selection of supported PERUN chat models and an offline option.
- Visible model, execution mode, duration, stage source, and fallback provenance.
- Docker Compose health checks and runtime-only backend environment configuration.
- Respect provider JSON-mode settings during model and repair calls.
- Retry malformed model JSON up to two times before falling back to offline reasoning.

### Changed
- Excluded local `.env` credentials and evaluation/test data from Docker build context.
- Kept the PowerShell launcher named `run_all.ps1`, the supported script extension.
- Kept vital timeline labels horizontal while allowing overlapping labels to be hidden.

## 0.1.0-demo - 2026-11-28
### Added
- Full offline reasoning engine with 101 passing tests.
- FastAPI backend exposing `/cases` and `/diagnose/{case_id}`.
- Streamlit UI (mock mode) with case selection, vitals chart and diagnosis display.
- Comprehensive `.gitignore` covering VS Code, temporary folders, caches, and project‑specific files.
- Updated README with clear “Running the prototype” instructions.
- Dockerfile and docker‑compose configuration for one‑click deployment (optional).
- CI workflow (GitHub Actions) for automated testing and linting.
- Release metadata: `VERSION` file and initial changelog entry.

### Fixed
- Various minor bugs uncovered during testing (e.g., timestamp handling, citation formatting).

### Deprecated
- None.
