# Migration map: legacy `QuickServe/backend` → `quickserve-backend`

Legacy project: `d:\Projects\QuickServe` (frozen, tag `pre-restructure`).
Status: ✅ migrated · 🟡 planned · ❌ dropped (with reason)

## Phase 1: skeleton ✅

| Legacy | New | Notes |
|---|---|---|
| `backend/app/config.py` | `src/quickserve/core/config.py` | Secrets no longer have default values. |
| `backend/main_demo.py` (app, CORS, `/`) | `src/quickserve/main.py` | CORS restricted to `CORS_ORIGINS` instead of `*`. |
| `backend/requirements.txt` (150 pins) | `requirements/{base,ml,dev}.txt` | Dropped Windows-only, Sphinx, training and unused libs. |

## Phase 2: core data and conversation ✅

| Legacy | New | Notes |
|---|---|---|
| `db/mongodb.py` | `core/database.py` | Indexes created once (legacy did it twice). `MONGODB_DB_NAME` is now honoured (legacy hardcoded `quickserve`; same default). |
| menu queries inside `services/menu_service.py` | `repositories/menu_repository.py` | |
| availability / schedule / canonical-id rules in `menu_service.py` | `services/menu/availability.py` | Pure functions, unit-tested. |
| `services/menu_service.py` (cache) | `services/menu/service.py` | Parity-checked against legacy on real data. |
| session queries inside `services/mongodb_session_manager.py` | `repositories/session_repository.py` | |
| `services/mongodb_session_manager.py` | `services/session/manager.py` | In-process hot cache kept (see limitation in module docstring). |
| `services/openRouterConversationService.py` | `services/llm/{prompts,parsing,client,order_llm}.py` | Split into prompt / pure parsing / HTTP / orchestration. Prompt is **byte-identical** to legacy. |
| `services/conversation_service.py` (`process_turn`) | `services/conversation/service.py` | Two bug fixes, see below. |
| `services/payment_service.py` | `services/payment/service.py` | Pulled forward from Phase 4 because order confirmation needs it. Its HTTP routes are still Phase 4. |
| module-level singletons | `container.py` | Constructor injection; lifecycle in one place. |
| `GET /api/menu` | `api/v1/menu.py` | |
| `POST /api/chat` | `api/v1/chat.py` | |
| `GET/DELETE /api/session/{id}` | `api/v1/session.py` | |
| `GET /api/health` | `api/v1/health.py` | Reports real Mongo/LLM state; `status: degraded` when Mongo is down. |

### Intentional behaviour changes (bug fixes found while porting)

1. **LLM outage no longer corrupts the cart.** Legacy fed session-format items
   (`name`, `price`) back in as an LLM cart (`item_name`, `unit_price`), so when the LLM
   failed every cart item became blank-name / zero-price and was written to the DB. The
   existing order is now kept untouched.
2. **Cart no longer reappears after confirmation.** Legacy scheduled a background cart sync
   *before* archiving the order; the sync could run *after* and re-write the archived cart,
   so a later payment confirmation could archive the same order twice. The sync is now
   awaited before archiving.
3. **Settings:** LLM tuning uses new `LLM_*` names. The legacy `.env` contains
   `OPENROUTER_MODEL` / `OPENROUTER_MAX_TOKENS` that legacy code **ignored**; honouring them
   would have switched the model and truncated JSON replies (`max_tokens=100`).

### Dropped in Phase 2 (not used by the live path)

| Legacy | Reason |
|---|---|
| `menu_service`: `resolve_item_from_nlu_value`, `get_item_by_id`, alias/name lookup maps, `detect_items_from_text`, `search_items_by_query`, `get_ai_upsell_suggestions` | NLU-era code; only the debug endpoint `/api/test-menu-detection` used it. (`canonical_id` assignment, which the prompt needs, is kept.) |
| `session manager`: `update_order`, `add_message` | Delta-based order flow; replaced by `set_order_from_llm` / `add_messages_batch`. |
| `llm service`: `generate_response`, `_fallback_response`, `KICKOFF_MESSAGE` | Only used by `/api/test-openrouter`. |
| `/api/test-openrouter`, `/api/test-menu-detection`, `/api/test-audio` | Debug endpoints, not used by the frontend, unsafe to expose publicly. |
| `POST /api/sessions/cleanup` | Unauthenticated maintenance endpoint, not used by the frontend. Background cleanup still runs; may return under admin auth in Phase 4. |

## Phase 3: audio ✅

| Legacy | New | Notes |
|---|---|---|
| `whisper_service.py` | `services/asr/{base,language,local_whisper,factory}.py` | Behind an `ASRService` interface (`ASR_BACKEND=local_whisper\|none`). Heavy imports are lazy. Verified on the RTX 3050: transcripts identical to legacy (EN / HI / Indian-EN). |
| `whisper_service.merge_and_save_model` | `scripts/merge_whisper_lora.py` | Now a deliberate one-time script, not an automatic startup step. **Not run in tests** (multi-GB download). |
| `services/audio_stream_service.py` | `audio/{vad,stream,convert}.py` | Decisions identical to legacy over 25 randomised sessions x 60 chunks. Clock injectable for tests. |
| `services/tts_service.py` (`SimpleTTSService`) | `services/tts/{text,edge}.py` | pyttsx3 and the dead `SimpleConversationAI` dropped. |
| `api/routes/streaming.py` | `ws/{protocol,audio_stream}.py` + `docs/websocket-protocol.md` | One `StreamConnection` object per client; the wire format is unchanged. |
| `POST /api/process-voice-order`, `POST /api/text-to-speech`, `GET /api/get-audio/{f}`, `GET /api/whisper-status` | `api/v1/voice.py` | Same paths and response shapes. |
| `/api/test-audio` | dropped | Debug endpoint. |

### Bug fixes and hardening found during Phase 3

1. **Whisper re-merged on every startup (legacy).** Its "model exists?" check looked for
   `model.safetensors` or a 2-shard layout; the real merged model has 4 shards, so it was
   treated as missing and the multi-GB merge re-ran at each start. Detection now accepts any layout.
2. **Path traversal in `/api/get-audio/{filename}`.** The legacy handler joined the URL value
   onto the temp dir (`..\..` works on Windows) and served anything. Only generated names are
   served now, from a dedicated directory.
3. **Generated MP3s were never deleted.** They now expire after `TTS_AUDIO_TTL_SECONDS`.
4. **TTS failure deadlocked the microphone (legacy).** After `tts_start` with no audio, the
   client never sent `client_tts_done`, so the server held the mic forever. The server now sends
   `tts_end` + `listening`.
5. **Blocking inference.** The legacy REST voice endpoint ran Whisper on the event loop,
   freezing every other request. Inference runs on one worker thread (also serialises GPU use).
6. **A 503 became a 500** (raised inside the legacy `try`); upload size is now capped (413);
   upload filenames are sanitised; temp-file names can no longer collide.
7. **Stale session ids.** A client-supplied unknown `session_id` created a new session on every
   turn, losing context; the connection now follows the session the turn actually used.
8. **No error event when ASR is down.** The frontend already handles `error`, so the server now sends it.
9. **Edge TTS rate limiting (HTTP 429).** Bursts made the service skip through every fallback
   voice instantly and return no audio; it now retries with backoff.
10. **edge-tts 7.2.7 returns HTTP 403** from Microsoft (the legacy conda env has it, so legacy TTS is
    probably silent right now). 7.4.2 was verified working and is pinned.
11. **The legacy default LLM model no longer exists.** `openai/gpt-oss-120b:free` (hard-coded),
    `openai/gpt-oss-20b:free` and `arcee-ai/trinity-large-preview:free` are all gone from OpenRouter.
    The client now takes `LLM_MODEL` + `LLM_FALLBACK_MODELS` (the legacy `.env` listed fallbacks
    that no code ever read), rotates on 404 / 5xx / 429 / timeout, logs OpenRouter's error body, and
    `scripts/list_openrouter_models.py` shows what exists. Defaults were verified live.
12. **Reasoning models returned empty replies** (`finish_reason=length`: the token budget went on
    hidden thinking). `LLM_REASONING_EFFORT=low` fixes it; `LLM_MAX_TOKENS` is now 1024.
13. **Truncated JSON was read aloud.** When the model's JSON was cut off the legacy fallback used
    the raw text as the reply. The reply text is now salvaged from the JSON, or a generic
    apology is used; JSON is never spoken, and the existing cart is kept.

## Phase 3b: payment routes (pulled forward for the frontend) ✅

| Legacy | New | Notes |
|---|---|---|
| `api/routes/payment.py` | `api/v1/payment.py` | `GET /api/payment/session/{id}`, `POST /api/payment/create/{id}`, `POST /api/payment/mock-confirm/{id}`. |

**Security fix:** the legacy `mock-confirm` had no mode check, so with `PAYMENT_GATEWAY_MODE=live` anyone could
mark an order paid without paying. It now answers 403 unless the gateway is in mock mode.

New dev tools used to verify the frontend end to end: `scripts/fake_openrouter.py` (deterministic
OpenRouter stand-in, no key or quota) and `scripts/make_voice_fixture.py` (speech WAV for a browser's fake microphone).

## Phase 4: admin 🟡

| Legacy | New |
|---|---|
| `api/routes/admin.py` | `api/v1/admin.py` (+ auth) |
| live-payment confirmation (webhook) | `api/v1/payment.py` (not implemented in legacy either) |

## Dropped (not used by the active `main_demo.py` path)

| Legacy | Reason |
|---|---|
| `backend/main.py` | Abandoned 1,349-line monolith; `main_demo.py` is the real entrypoint. |
| `backend/services/sessionManager.py` | In-memory legacy session manager, replaced by the Mongo one. |
| `backend/services/rasa_nlu_service.py`, `ml_service.py`, `rasa/` | Rasa itself (server, DIET model, stories) is not used. Its training data lives on: `rasa/data/nlu.yml` and `unseen.yml` were copied to `services/nlu/data/` and train the new in-process engine (`services/nlu/`, `NLU_MODE`). The rest is archived into `quickserve-ml`. |
| `backend/services/mistral_conversation_service.py` | Not imported by the active path. (Verify before final removal.) |
| `backend/services/vosk_*`, `deepgram_stream_service.py` | Not wired into the active path. (Verify.) |
| `backend/api/routes/{voice,orders,websocket,health,menu,conversation}.py`, `app/__init__.py` factory | Not mounted by `main_demo.py`. (Verify per phase.) |
| `backend/training/`, `data_old/` | Training artefacts. Archived into `quickserve-ml`. |
