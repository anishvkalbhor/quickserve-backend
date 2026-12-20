# QuickServe Backend

FastAPI service for the QuickServe voice-first restaurant ordering platform:
speech recognition → order understanding (built-in engine, optional LLM) →
text-to-speech, with MongoDB-backed sessions, menu and payment handoff.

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
                   engines.py: rules / hybrid / llm order engines (NLU_MODE)
    nlu/           built-in engine: intent classifier · menu matcher · cart · dialogue rules
                   data/: training sentences (Rasa format) + held-out test set
    llm/           prompts · pure parsing · OpenRouter client (model fallback) · order service
    asr/           ASRService interface · local fine-tuned Whisper · hosted Whisper API · factory (ASR_BACKEND)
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
WebSocket ──────┘     1. session, history, cart, dialogue state (SessionManager → Mongo)
                      2. menu                (MenuService, in-memory)
                      3. order engine        (NLU_MODE: rules | hybrid | llm)
                         returns reply + COMPLETE cart + confirm flag
                      4. persist messages, sync cart and dialogue state
                      5. on confirm → PaymentService → payment_required
```

## Order understanding (`NLU_MODE`)

Free LLMs come and go (and rate-limit), so ordering does not depend on one.
The built-in engine (`services/nlu/`) runs in-process on the CPU:

| Part | What it does |
|------|--------------|
| intent classifier | TF-IDF + logistic regression, trained at startup (~4 s) on ~2,500 sentences from the old Rasa project plus Hinglish/Marathi extras. No model file. |
| menu matcher | finds menu items by name, alias, part of a name ("fries", "lava cake") or near-miss spelling ("zingar"), with quantities ("two", "ek", "x2") and modifiers ("no mayo") |
| dialogue rules | add / remove / change / swap items, ask "which one?" when a name fits several items, read the cart back, confirm |
| safety | "place order" and "clear order" only act straight away when the classifier is sure (`NLU_CONFIRM_THRESHOLD`) or the customer is answering "Shall I place the order?"; quantities above 10 are checked |

`hybrid` (default) sends only what the built-in engine does not understand
("something spicy", "a coke") to the LLM, with the current cart, and falls back
to the built-in reply if the LLM fails. `rules` never calls the LLM. `llm` is
the original behaviour. `/api/health` shows `order_engine`, `rules_engine` and
`llm_fallback`.

Measured with `python -B scripts/nlu_eval.py --menu-url http://localhost:8001/api/menu`
on the held-out `unseen.yml` (443 deliberately unusual phrasings, never trained on):
intent accuracy 74%, first action 79%, menu items found 114/114; 2 of 443 sentences
would place/clear an order without asking first. Everyday phrasings score far higher
(see `tests/test_nlu.py`).

Limits: replies are in English (Hindi/Marathi sentences in romanised form are
understood; Devanagari only for yes/no/confirm); open questions and items that are
not on the menu need the LLM (hybrid) or get a "sorry, not on the menu" reply.
To teach it new phrasings, add sentences to `services/nlu/data/extra.yml` and rerun
the evaluation.

## Run locally

```bash
conda create -n quickserve-v2 python=3.11 && conda activate quickserve-v2
pip install -r requirements/dev.txt          # + requirements/ml.txt for local Whisper
copy .env.example .env                       # then fill in values
python -B scripts/menu_seed.py import --url mongodb://localhost:27017   # first run only
set PYTHONPATH=src
uvicorn quickserve.main:app --reload --port 8001
```

Docs: http://localhost:8001/docs

Or in Docker (the same image that runs online; hosted speech, no GPU):

```bash
docker build -t quickserve-api .
docker run --rm -p 8001:7860 -e MONGODB_URL=mongodb://host.docker.internal:27017 -e ASR_API_KEY=... quickserve-api
```

`seed/menu.json` is the menu (41 items, 5 promotions). `scripts/menu_seed.py export`
rewrites it from a database; `import` upserts it into one (safe to rerun).

## Deployment

Free hosting: API on a Hugging Face Docker Space, frontend on Vercel, database on
MongoDB Atlas M0, speech through the Groq Whisper API. Step by step:
[docs/deployment.md](docs/deployment.md).

| | Locally | Online |
|---|---|---|
| Speech (`ASR_BACKEND`) | `local_whisper`: the fine-tuned model on your GPU | `hosted`: Whisper large-v3 via Groq |
| Order engine (`NLU_MODE`) | `hybrid` | `hybrid` (or `rules` without an LLM key) |
| Database | local MongoDB | Atlas M0 |

GitHub Actions: `ci.yml` runs the tests and builds the image on every push/PR;
`deploy-hf.yml` pushes `main` to the Space after CI passes (once `HF_SPACE`/`HF_TOKEN` are set).

The legacy backend uses port 8000, so both can run side by side while the
migration is verified (`scripts/smoke_test.py`).

## Test

```bash
pytest                                              # ~300 unit/API/WebSocket tests; no Mongo, GPU or network
python scripts/smoke_test.py http://localhost:8001  # against a running server
python scripts/smoke_test.py http://localhost:8001 --chat   # + one real LLM turn (uses quota)
python scripts/live_voice_check.py --rest           # speak an order over the real WebSocket + REST
python scripts/transcribe_file.py sample.wav        # run the configured ASR on a file
python -B scripts/nlu_eval.py --menu-url http://localhost:8001/api/menu  # measure the built-in engine
python scripts/list_openrouter_models.py            # find a working free LLM model
python scripts/fake_openrouter.py                   # offline LLM stand-in (no key, no quota) for E2E runs
python scripts/make_voice_fixture.py out.wav ...    # speech WAV for a browser's fake microphone
```

The full-browser journey (speak → cart → pay) is driven from the frontend repo's `e2e/voice-flow.mjs`;
see its README.

### Voice (local Whisper)

Needs a GPU, `requirements/ml.txt` and a merged model. Point `WHISPER_MODEL_DIR` at an existing
one, or create it once with `python scripts/merge_whisper_lora.py`. Without a GPU use
`ASR_BACKEND=hosted` with a free Groq key in `ASR_API_KEY` (no fine-tune, but large-v3,
menu names still given as a hint), or `ASR_BACKEND=none`: chat still works and voice
endpoints answer 503.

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
