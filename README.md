# Dr. House — Clinical Root-Cause Diagnostics

**Hackathon 2026 · Challenge #2**

Dr. House is a synthetic-data prototype that correlates vital signs, laboratory
results, pharmacy prescriptions, and clinical notes. It demonstrates
anti-bias hypothesis testing and returns an explainable diagnostic result.
It is not a medical device and must not be used for real patient care.

## Get started

Follow the [Quickstart](docs/QUICKSTART.md) to install dependencies and run the
FastAPI backend and Streamlit dashboard on Windows.

The dashboard lets you choose a supported chat model for each diagnosis and
shows which model and reasoning stages actually produced the result. PERUN chat
models can be selected in the UI; the configured `.env` model is the default.

Docker Compose is also supported. Copy `.env.example` to `.env`, add a provider
key if desired, then run `docker compose up --build`. See the
[Quickstart](docs/QUICKSTART.md) for details.

## Documentation

- [Quickstart](docs/QUICKSTART.md) — install and launch the prototype.
- [Testing guide](docs/TESTING.md) — automated checks, hands-on checks, and a
  template for reporting issues or feedback.
- [Architecture](docs/ARCHITECTURE.md) — data flow, reasoning modes, and
  project structure.
- [API reference](docs/API.md) — endpoints and example requests.
- [Case data and scenarios](docs/CASE_DATA.md) — source-file layouts and the
  six challenge scenarios.

## Current verification

Run the automated and hands-on checks in the [Testing guide](docs/TESTING.md)
before presenting or submitting a build. It distinguishes verified local
checks from optional checks that require Docker or a configured LLM provider.

## License

See [LICENSE](LICENSE).
