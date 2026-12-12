# QuickServe Backend

FastAPI service for the QuickServe voice-first restaurant ordering platform:
speech recognition → LLM-driven order management → text-to-speech, with
MongoDB-backed sessions, menu and payment handoff.

> **Status:** v2 rewrite in progress. See [MIGRATION_MAP.md](MIGRATION_MAP.md)
> for what has been ported from the legacy monolith.

## Layout

```
src/quickserve/
  main.py          app factory + lifespan (wiring only)
  core/            settings, logging, errors, security
  api/             HTTP routers (thin: validate → call service → respond)
  ws/              WebSocket endpoints and the typed event protocol
  schemas/         Pydantic request / response / event models
  services/        business logic (conversation, llm, asr, tts, menu, payment, session)
  repositories/    all MongoDB access
  audio/           VAD and buffering helpers
tests/  scripts/  docs/  requirements/
```

Dependency direction: `api`/`ws` → `services` → `repositories`. Services never import from `api`.

## Run locally

```bash
python -m venv .venv
.venv\Scripts\activate              # Windows  (source .venv/bin/activate elsewhere)
pip install -r requirements/dev.txt
copy .env.example .env              # then fill in values
set PYTHONPATH=src
uvicorn quickserve.main:app --reload --port 8001
```

Docs: http://localhost:8001/docs

The legacy backend uses port 8000, so both can run side by side while the
migration is verified (`scripts/smoke_test.py`).

## Test

```bash
pytest
python scripts/smoke_test.py http://localhost:8001
```

## Configuration

All settings come from environment variables; see [.env.example](.env.example).
Secrets have no defaults. Local Whisper needs `requirements/ml.txt`; hosted
deployments use `requirements/base.txt` only.
