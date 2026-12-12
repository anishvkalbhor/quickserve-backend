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
  container.py     builds every service once; startup/shutdown order
  core/            settings, logging, database connection
  api/             HTTP routers (thin: validate → call service → respond), deps.py
  ws/              WebSocket endpoints and the typed event protocol   (Phase 3)
  schemas/         Pydantic request / response models
  services/
    conversation/  process_turn: the one orchestrator for chat, voice and streaming
    llm/           prompts · pure parsing · OpenRouter HTTP client · order service
    menu/          cached menu + pure availability rules
    session/       persistent sessions with a hot cache
    payment/       mock / Razorpay / Stripe behind one service
  repositories/    all MongoDB access (menu, sessions)
  audio/           VAD and buffering helpers                          (Phase 3)
tests/  scripts/  docs/  requirements/
```

Dependency direction: `api`/`ws` → `services` → `repositories` → `core.database`.
Services receive their dependencies through constructors and never import from `api`.
Tests swap the repositories and the LLM for in-memory fakes (`tests/fakes.py`), so the
whole suite runs without MongoDB or network access.

## How a turn flows

```
POST /api/chat ─┐
voice (Phase 3) ┼─▶ ConversationService.process_turn
WebSocket ──────┘     1. session + history   (SessionManager → Mongo)
                      2. menu                (MenuService, in-memory)
                      3. LLM turn            (OrderLLMService → OpenRouter)
                         returns reply + COMPLETE cart + confirm flag
                      4. persist messages, sync cart
                      5. on confirm → PaymentService → payment_required
```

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
pytest                                              # 60 unit/API tests, no Mongo or network
python scripts/smoke_test.py http://localhost:8001  # against a running server
python scripts/smoke_test.py http://localhost:8001 --chat   # + one real LLM turn (uses quota)
```

Migration-time parity check against the frozen legacy code (read-only, needs local MongoDB):

```bash
python -B scripts/parity_check.py --legacy d:\Projects\QuickServe\backend
```

## Configuration

All settings come from environment variables; see [.env.example](.env.example).
Secrets have no defaults. Local Whisper needs `requirements/ml.txt`; hosted
deployments use `requirements/base.txt` only.
