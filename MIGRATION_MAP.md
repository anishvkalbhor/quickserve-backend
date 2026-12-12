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

## Phase 3: audio 🟡

| Legacy | New |
|---|---|
| `whisper_service.py` | `services/asr/local_whisper.py` (behind an ASR interface) |
| `services/audio_stream_service.py` | `audio/vad.py`, `audio/buffering.py` |
| `services/tts_service.py` (`SimpleTTSService` only) | `services/tts/edge.py` |
| `api/routes/streaming.py` | `ws/audio_stream.py` |
| `POST /api/process-voice-order`, `POST /api/text-to-speech`, `GET /api/get-audio/{f}` | `api/v1/voice.py` |

## Phase 4: payment routes and admin 🟡

| Legacy | New |
|---|---|
| `api/routes/payment.py` | `api/v1/payment.py` |
| `api/routes/admin.py` | `api/v1/admin.py` (+ auth) |

## Dropped (not used by the active `main_demo.py` path)

| Legacy | Reason |
|---|---|
| `backend/main.py` | Abandoned 1,349-line monolith; `main_demo.py` is the real entrypoint. |
| `backend/services/sessionManager.py` | In-memory legacy session manager, replaced by the Mongo one. |
| `backend/services/rasa_nlu_service.py`, `ml_service.py`, `rasa/` | Rasa is not in the LLM-first runtime path. Archived into `quickserve-ml`. |
| `backend/services/mistral_conversation_service.py` | Not imported by the active path. (Verify before final removal.) |
| `backend/services/vosk_*`, `deepgram_stream_service.py` | Not wired into the active path. (Verify.) |
| `backend/api/routes/{voice,orders,websocket,health,menu,conversation}.py`, `app/__init__.py` factory | Not mounted by `main_demo.py`. (Verify per phase.) |
| `backend/training/`, `data_old/` | Training artefacts. Archived into `quickserve-ml`. |
