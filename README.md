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
  ws/              /ws/audio-stream: protocol (message builders) + per-connection handler
  schemas/         Pydantic request / response models
  services/
    conversation/  process_turn: the one orchestrator for chat, voice and streaming
    llm/           prompts · pure parsing · OpenRouter client (model fallback) · order service
    asr/           ASRService interface · local fine-tuned Whisper · factory (ASR_BACKEND)
    tts/           Edge TTS (streaming + files, retry) · text/voice helpers
    menu/          cached menu + pure availability rules
    session/       persistent sessions with a hot cache
    payment/       mock / Razorpay / Stripe behind one service
  repositories/    all MongoDB access (menu, sessions)
  audio/           VAD, utterance segmentation, format conversion
tests/  scripts/  docs/  requirements/
```

Protocol reference for the voice WebSocket: [docs/websocket-protocol.md](docs/websocket-protocol.md).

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
pytest                                              # ~200 unit/API/WebSocket tests; no Mongo, GPU or network
python scripts/smoke_test.py http://localhost:8001  # against a running server
python scripts/smoke_test.py http://localhost:8001 --chat   # + one real LLM turn (uses quota)
python scripts/live_voice_check.py --rest           # speak an order over the real WebSocket + REST
python scripts/transcribe_file.py sample.wav        # run the configured ASR on a file
python scripts/list_openrouter_models.py            # find a working free LLM model
python scripts/fake_openrouter.py                   # offline LLM stand-in (no key, no quota) for E2E runs
python scripts/make_voice_fixture.py out.wav ...    # speech WAV for a browser's fake microphone
```

The full-browser journey (speak → cart → pay) is driven from the frontend repo's `e2e/voice-flow.mjs`;
see its README.

### Voice (local Whisper)

Needs a GPU, `requirements/ml.txt` and a merged model. Point `WHISPER_MODEL_DIR` at an existing
one, or create it once with `python scripts/merge_whisper_lora.py`. Without a GPU set
`ASR_BACKEND=none`: chat still works and voice endpoints answer 503.

How recognition is kept accurate (all configurable, see `.env.example`):

| Step | What it fixes |
|------|---------------|
| 0.5 s pre-roll on the live stream | first syllable no longer cut off ("Mountain Dew" heard as "contained you") |
| gentler silence trim (40 dB) | soft word starts are kept |
| menu names given to Whisper as a hint | brand names recognised ("Mirinda", "Zinger Box") |
| Silero speech detector before Whisper | coughs, clicks and hum are ignored instead of turned into words |

Whisper's own no-speech probability is not used: the LoRA fine-tune always reports 0 for it
(checked against base large-v2, which reports 0.85–0.94 on noise).

Measuring accuracy on real recordings:

```bash
# 1. capture: set ASR_DEBUG_DIR=asr_samples in .env, restart, speak a few orders
# 2. label: put the words actually said in each JSON's "expected" ("" for noise)
# 3. compare the old and new settings on those clips:
python -B scripts/asr_compare.py asr_samples --menu-url http://localhost:8001/api/menu
```

On 23 synthetic clips (menu items with clipped/soft starts and background noise, plus 4 noise
clips): word accuracy 63% → 100%, noise clips left empty 0/4 → 3/4 (the miss is reversed
speech, which sounds like speech).

Migration-time parity check against the frozen legacy code (read-only, needs local MongoDB):

```bash
python -B scripts/parity_check.py --legacy d:\Projects\QuickServe\backend
```

## Configuration

All settings come from environment variables; see [.env.example](.env.example).
Secrets have no defaults. Local Whisper needs `requirements/ml.txt`; hosted
deployments use `requirements/base.txt` only.
