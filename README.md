<p align="center">
  <img src="docs/images/banner.png" alt="QuickServe: AI that listens, service that delivers" width="100%">
</p>

# QuickServe Backend

**The API behind QuickServe, a voice-first restaurant ordering assistant.** A customer speaks
their order in English, Hindi, Marathi or a mix ("do zinger burger aur ek pepsi"). QuickServe
transcribes it, works out the items, keeps a live cart, answers out loud, and hands over to
payment when the customer says "confirm order".

[![CI](https://github.com/anishvkalbhor/quickserve-backend/actions/workflows/ci.yml/badge.svg)](https://github.com/anishvkalbhor/quickserve-backend/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104-009688)
![MongoDB](https://img.shields.io/badge/MongoDB-Atlas-47A248)

| | |
|---|---|
| **Live app** | <https://quickserve-mu.vercel.app> |
| **Live API** | <https://quickserve-api-19k4.onrender.com> ([health](https://quickserve-api-19k4.onrender.com/api/health) · [docs](https://quickserve-api-19k4.onrender.com/docs)) |
| **Frontend repo** | [quickserve-frontend](https://github.com/anishvkalbhor/quickserve-frontend) (Next.js) |

> The live API runs on a free instance that sleeps after 15 minutes without traffic.
> The first request after that takes about a minute while it wakes up.

<p align="center">
  <img src="docs/images/order-screen.png" alt="The ordering screen: voice control and chat, menu, and the live cart" width="90%">
</p>

---

## Contents

- [What it does](#what-it-does)
- [How it works](#how-it-works)
- [Tech stack and services](#tech-stack-and-services)
- [Run it locally](#run-it-locally)
- [Configuration](#configuration)
- [API](#api)
- [Project layout](#project-layout)
- [Testing and tools](#testing-and-tools)
- [Deployment](#deployment)
- [Limitations and roadmap](#limitations-and-roadmap)

## What it does

- **Live voice ordering.** The browser streams microphone audio over a WebSocket. The server
  detects when the customer stops talking, transcribes the sentence, updates the cart and
  streams a spoken reply back. It typically shows the transcript ~2.5 s after the customer
  stops speaking.
- **Understands real ordering talk**, not just item names:
  - "two zinger burgers and a large fries"
  - "make it three", "one more pepsi", "remove the fries", "replace the pepsi with a mountain dew"
  - "2 coke, sorry, 3 coke" (corrections)
  - Hinglish/Marathi numbers and words ("ek", "do", "aur", "bhi")
  - near-miss spellings from speech recognition ("zingar burger")
- **Asks when unsure.** For example: "Which one would you like: Chicken Zinger Burger or Double
  Chicken Zinger?" Before placing or clearing an order it confirms unless it is sure, and it
  double-checks quantities above 10.
- **Persistent sessions.** The cart, conversation and any open question are stored in
  MongoDB, so a page reload or reconnect continues the same order.
- **Spoken replies** with Microsoft Edge neural voices, streamed while they are generated.
- **Checkout.** On "confirm order" it creates a payment (mock UPI by default; Razorpay and
  Stripe are supported) and completes the order once paid.

## How it works

```
Browser (Next.js, Vercel)
   │  REST: menu · chat · payment                 WebSocket: 16 kHz PCM microphone audio
   ▼                                               ▼
FastAPI backend (this repo, Docker on Render)
   │
   ├─ 1. End of sentence   energy-based voice activity detection: 0.8 s of silence ends a
   │                       sentence; 0.5 s of audio before speech is kept so no syllable is cut
   ├─ 2. Speech → text     ASR_BACKEND=hosted        → Groq Whisper large-v3 API (online)
   │                       ASR_BACKEND=local_whisper → fine-tuned Whisper on your GPU (local)
   │                       menu item names are passed as a hint ("Mirinda", "Zinger")
   ├─ 3. Understand        built-in order engine (below); optional LLM fallback
   ├─ 4. Save              session: cart, history, dialogue state → MongoDB
   ├─ 5. Speak             Edge TTS → MP3 chunks back over the WebSocket
   └─ 6. Pay               on confirm: PaymentService (mock / Razorpay / Stripe)
```

Typed text (`POST /api/chat`) and uploaded audio (`POST /api/process-voice-order`) go through
the same `ConversationService.process_turn`, so all three entry points behave the same.

### The order engine: no LLM needed

Free LLM APIs are slow, rate-limited and get retired often, so ordering does not depend on one.
The engine in [`services/nlu/`](src/quickserve/services/nlu/) runs in-process on the CPU and
answers in milliseconds:

| Part | How |
|---|---|
| **Intent classifier** | TF-IDF (word 1–2-grams + character 2–5-grams) + logistic regression over 24 intents (add, remove, change quantity, view cart, confirm, ask price, ...). Trained at every startup (~4 s) on 2,518 sentences. No model file to download. |
| **Training data** | The sentences from the original QuickServe Rasa project (`nlu.yml`, Rasa YAML format), plus ~150 Hinglish/Marathi/Devanagari examples (`extra.yml`). Rasa itself is not used, only its data. |
| **Menu matcher** | Finds items by name, alias, part of a name ("fries", "lava cake") or fuzzy spelling, with quantities ("two", "ek", "x2"), sizes and modifiers ("no mayo", "extra cheese"). |
| **Dialogue rules** | Turn intent + items into cart changes: add / remove / set / swap, "which one?" questions, corrections, cart read-back, confirmation. Pending questions are stored in the session. |
| **Safety** | "Place order" / "clear order" act straight away only above a confidence threshold (`NLU_CONFIRM_THRESHOLD`) or when answering "Shall I place the order?". |

`NLU_MODE` chooses how the engine and an LLM share the work:

| Mode | Behaviour |
|---|---|
| `rules` | Built-in engine only. No API key, no quota. |
| `hybrid` (default) | Built-in engine first; only sentences it does not understand ("something spicy?") go to an OpenRouter LLM with the current cart. If the LLM fails, the built-in reply is used. Without `OPENROUTER_API_KEY` it behaves like `rules`. |
| `llm` | Every turn through the LLM (the original QuickServe behaviour). |

Measured on 443 deliberately unusual held-out sentences (`unseen.yml`, never trained on):
74% intent accuracy, 79% correct first action, every menu item found (114/114). Only 2 of the
443 would have placed or cleared an order without asking first. Everyday phrasing scores much
higher (see `tests/test_nlu.py`). Reproduce with `python -B scripts/nlu_eval.py`.

### Speech recognition: hosted online, fine-tuned locally

| | `hosted` (live deployment) | `local_whisper` (your machine) |
|---|---|---|
| Model | Whisper large-v3 via Groq's OpenAI-compatible API | Whisper large-v2 + LoRA fine-tune ([`tannmayy14/whisper-finetuned-final`](https://huggingface.co/tannmayy14/whisper-finetuned-final)), merged once |
| Needs | free Groq API key | NVIDIA GPU (~10 GB VRAM, or 8-bit), `requirements/ml.txt` |
| Noise filtering | segments Whisper rates as likely silence are dropped | Silero speech detector drops coughs, clicks and hum before Whisper |
| Languages | English (with menu hint), Hindi, Marathi | same |

## Tech stack and services

| Area | Used |
|---|---|
| API | Python 3.11 · FastAPI · Uvicorn · Pydantic v2 / pydantic-settings |
| Database | MongoDB (Motor async driver): menu, promotions, sessions, orders |
| Order understanding | scikit-learn · PyYAML (built-in engine) · OpenRouter (optional LLM) |
| Speech → text | Groq Whisper API (hosted) · Hugging Face Transformers + PEFT + Silero VAD (local) |
| Text → speech | edge-tts (Microsoft Edge neural voices, free, no key) |
| Payments | mock UPI QR · Razorpay · Stripe |
| Hosting (free) | Render (Docker web service) · MongoDB Atlas M0 · Vercel (frontend) |
| CI | GitHub Actions: tests, engine accuracy report, Docker build |

## Run it locally

### Prerequisites

| Need | For |
|---|---|
| **Python 3.11** (conda or venv) | everything |
| **MongoDB** locally (`mongod`, or `docker run -d -p 27017:27017 mongo:7`) or a free Atlas cluster | menu, sessions |
| **ffmpeg** on `PATH` | converting uploaded audio, and the voice test scripts |
| A **speech option**: a free [Groq API key](https://console.groq.com/keys) (easiest) **or** an NVIDIA GPU for the fine-tuned model **or** none (text chat only) | voice |
| Optional: [OpenRouter API key](https://openrouter.ai/keys) | LLM fallback in `hybrid` mode |

### 1. Install

```bash
git clone https://github.com/anishvkalbhor/quickserve-backend.git
cd quickserve-backend

conda create -n quickserve python=3.11 -y && conda activate quickserve
# or: python -m venv .venv && .venv\Scripts\activate   (macOS/Linux: source .venv/bin/activate)

pip install -r requirements/dev.txt      # API + tests, no GPU stack
```

### 2. Configure

```bash
cp .env.example .env                     # Windows: copy .env.example .env
```

Pick a speech option in `.env`:

```ini
# A. Hosted (no GPU): free Groq key
ASR_BACKEND=hosted
ASR_API_KEY=gsk_...

# B. Fine-tuned model on your GPU (see "Fine-tuned Whisper" below)
ASR_BACKEND=local_whisper

# C. No voice: text chat still works, voice endpoints answer 503
ASR_BACKEND=none
```

Without an OpenRouter key, set `NLU_MODE=rules` (or leave `hybrid`: it falls back to rules).

### 3. Load the menu

```bash
python -B scripts/menu_seed.py import --url mongodb://localhost:27017
# → imported 41 menu items, 5 promotions into database 'quickserve'
```

It upserts [`seed/menu.json`](seed/menu.json) and is safe to rerun.

### 4. Start

```bash
# Windows (cmd)          set PYTHONPATH=src
# Windows (PowerShell)   $env:PYTHONPATH="src"
# macOS / Linux          export PYTHONPATH=src
uvicorn quickserve.main:app --reload --port 8001
```

- API docs (Swagger): <http://localhost:8001/docs>
- Health: <http://localhost:8001/api/health>: shows which services are up (MongoDB, speech, TTS, order engine, LLM)
- Try a text order:
  ```bash
  curl -X POST http://localhost:8001/api/chat -F "message=two zinger burgers and a pepsi"
  ```
- Try a spoken order over the real WebSocket (needs internet and ffmpeg):
  ```bash
  python -B scripts/live_voice_check.py --text "two mountain dew and one chicken zinger burger please"
  ```
- For the full UI, run the [frontend](https://github.com/anishvkalbhor/quickserve-frontend) with
  `NEXT_PUBLIC_API_BASE_URL=http://localhost:8001` and open <http://localhost:3000/order>.

### Or run it in Docker

The same image the live deployment uses (hosted speech, no GPU):

```bash
docker build -t quickserve-api .
docker run --rm -p 8001:8000 --env-file .env \
  -e ASR_BACKEND=hosted -e MONGODB_URL=mongodb://host.docker.internal:27017 quickserve-api
```

### Fine-tuned Whisper (GPU, optional)

```bash
pip install -r requirements/ml.txt                 # torch, transformers, peft, silero-vad, ...
python scripts/merge_whisper_lora.py               # once: downloads large-v2 (~6 GB) + adapter, merges
#   → models/whisper_merged   (set WHISPER_MODEL_DIR to use another folder)
```

Then set `ASR_BACKEND=local_whisper`. On GPUs with less than ~10 GB VRAM also set
`WHISPER_USE_8BIT=true` (needs bitsandbytes). Accuracy measures in place:

| Step | Fixes |
|---|---|
| 0.5 s pre-roll on the live stream | first syllable no longer cut off ("Mountain Dew" heard as "contained you") |
| gentler silence trimming (40 dB) | soft word starts are kept |
| menu names given to Whisper as a hint | brand names recognised ("Mirinda", "Zinger Box") |
| Silero speech detector before Whisper | coughs, clicks and hum are ignored instead of turned into words |

On 23 test clips: word accuracy 63% → 100%; noise clips left empty 0/4 → 3/4. To measure
on your own recordings: set `ASR_DEBUG_DIR=asr_samples`, speak a few orders, write the real
words into each JSON's `"expected"`, then run
`python -B scripts/asr_compare.py asr_samples --menu-url http://localhost:8001/api/menu`.

## Configuration

Everything is set through environment variables (or `.env`). The full annotated list is in
[`.env.example`](.env.example). The important ones:

| Variable | Default | Purpose |
|---|---|---|
| `MONGODB_URL` / `MONGODB_DB_NAME` | `mongodb://localhost:27017` / `quickserve` | database |
| `CORS_ORIGINS` | `http://localhost:3000,...` | comma-separated frontend origins allowed to call the API |
| `ASR_BACKEND` | `local_whisper` (Docker image: `hosted`) | `hosted` · `local_whisper` · `none` |
| `ASR_API_KEY` | none | Groq (or other OpenAI-compatible) key for `hosted` |
| `ASR_API_MODEL` | `whisper-large-v3` | or `whisper-large-v3-turbo` |
| `WHISPER_MODEL_DIR` | `models/whisper_merged` | merged fine-tuned model for `local_whisper` |
| `NLU_MODE` | `hybrid` | `rules` · `hybrid` · `llm` |
| `NLU_CONFIRM_THRESHOLD` | `0.7` | below this, place/clear order is asked back first |
| `OPENROUTER_API_KEY` | none | enables the LLM (fallback in `hybrid`, everything in `llm`) |
| `LLM_MODEL` / `LLM_FALLBACK_MODELS` | free OpenRouter models | free models are retired often: `python scripts/list_openrouter_models.py` finds working ones |
| `TTS_RATE` | `+10%` | reply speaking speed (the voice follows the chosen language) |
| `PAYMENT_GATEWAY_MODE` | `mock` | `live` + `RAZORPAY_*` or `STRIPE_SECRET_KEY` for real payments |
| `ASR_DEBUG_DIR` | empty | saves every utterance for tuning. **Contains customers' voices: keep empty in production.** |

Secrets have no defaults and are never logged. `/api/health` reports whether a key is
present or rejected, never its value.

## API

All HTTP routes are under `/api`. Interactive docs: `/docs`.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/health` | status of MongoDB, speech, TTS, order engine, LLM |
| `GET` | `/api/menu` | menu grouped by category, promotions, menu version |
| `POST` | `/api/chat` | one text turn (form fields `message`, optional `session_id`) → reply + cart |
| `POST` | `/api/process-voice-order` | upload an audio file → transcript + reply + cart + spoken reply |
| `POST` | `/api/text-to-speech` · `GET /api/get-audio/{file}` | synthesize speech / fetch the MP3 |
| `GET` | `/api/whisper-status` | speech recognition details |
| `GET` · `DELETE` | `/api/session/{id}` | read / end an order session |
| `POST` | `/api/payment/create/{session_id}` | create a payment for the session's cart |
| `GET` | `/api/payment/session/{session_id}` | payment status |
| `POST` | `/api/payment/mock-confirm/{session_id}` | mock mode: mark as paid and complete the order |
| `WS` | `/ws/audio-stream` | live voice: PCM in; transcript, cart, reply and audio out |

The WebSocket message flow, echo prevention and close codes are documented in
[docs/websocket-protocol.md](docs/websocket-protocol.md).

## Project layout

```
src/quickserve/
  main.py          app factory + lifespan (wiring only)
  container.py     builds every service once; startup / shutdown order
  core/            settings, logging, database connection
  api/             HTTP routers (thin: validate → call service → respond)
  ws/              /ws/audio-stream: protocol messages + per-connection handler
  schemas/         Pydantic request / response models
  services/
    conversation/  process_turn: the one orchestrator for chat, voice and streaming;
                   engines.py: rules / hybrid / llm order engines
    nlu/           built-in engine: classifier · menu matcher · cart · dialogue rules
                   data/: training sentences (Rasa format) + held-out test set
    llm/           prompts · response parsing · OpenRouter client with model fallback
    asr/           ASR interface · hosted Whisper API · local fine-tuned Whisper · factory
    tts/           Edge TTS (streaming + files, retry)
    menu/          cached menu + availability rules
    session/       persistent sessions with an in-memory hot cache
    payment/       mock / Razorpay / Stripe behind one interface
  repositories/    all MongoDB access
  audio/           voice activity detection, utterance segmentation, format conversion, Silero gate
seed/              menu.json (41 items, 5 promotions)
scripts/           seeding, evaluation, voice checks, model merge (see below)
tests/             ~300 tests; no MongoDB, GPU or network needed
docs/              deployment guide, WebSocket protocol
requirements/      base.txt (API) · dev.txt (+ tests) · ml.txt (+ local Whisper)
```

Dependencies point one way: `api`/`ws` → `services` → `repositories` → `core.database`.
Services get their dependencies through constructors, so tests swap MongoDB and the LLM for
in-memory fakes (`tests/fakes.py`).

## Testing and tools

```bash
pytest                                                   # 294 tests; no MongoDB, GPU or network
python -B scripts/nlu_eval.py --menu-url http://localhost:8001/api/menu   # order-engine accuracy
python scripts/smoke_test.py http://localhost:8001       # checks a running server
python -B scripts/live_voice_check.py --rest             # speaks an order over the WebSocket + REST
python scripts/transcribe_file.py sample.wav             # run the configured speech recognition on a file
python -B scripts/asr_compare.py asr_samples             # A/B speech settings on labelled recordings
python scripts/list_openrouter_models.py                 # find free LLM models that work today
python scripts/fake_openrouter.py                        # offline LLM stand-in for end-to-end runs
python scripts/make_voice_fixture.py out.wav ...         # spoken WAV for the frontend's browser test
python -B scripts/menu_seed.py export|import             # menu ⇄ seed/menu.json
```

To teach the engine new phrasings, add sentences to
[`services/nlu/data/extra.yml`](src/quickserve/services/nlu/data/extra.yml) and rerun
`nlu_eval.py`.

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs on every push and pull
request: the test suite, the engine accuracy report and a Docker build.

## Deployment

The live system runs entirely on free tiers:

| Piece | Service |
|---|---|
| API (this repo) | Render free web service, built from the `Dockerfile`, auto-deploys `main` |
| Database | MongoDB Atlas M0 |
| Speech | Groq Whisper API (`ASR_BACKEND=hosted`, the image's default) |
| Text → speech | Edge TTS |
| Frontend | Vercel Hobby |

Step-by-step setup (Atlas, Groq, Render, Vercel, CORS, troubleshooting):
**[docs/deployment.md](docs/deployment.md)**.

The image uses ~150 MB of RAM, so it fits Render's 512 MB free instance. It needs no GPU.

## Limitations and roadmap

- Replies are in English. Romanised Hindi/Marathi is understood; Devanagari only for yes/no/confirm.
- Open questions ("what's good here?", "something spicy") need the LLM fallback.
- Online speech uses plain Whisper large-v3; the fine-tuned model needs a GPU host.
- Live payments have no confirmation webhook yet; mock mode is the default.
- Planned: admin/menu management with authentication, payment webhooks, replies in Hindi/Marathi.

History: this is the v2 rewrite of the original QuickServe monolith (FastAPI + Rasa + LLM).
[MIGRATION_MAP.md](MIGRATION_MAP.md) records what moved where.
