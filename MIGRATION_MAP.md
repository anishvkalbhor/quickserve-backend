# Migration map: legacy `QuickServe/backend` → `quickserve-backend`

Legacy project: `d:\Projects\QuickServe` (frozen, tag `pre-restructure`).
Status: ✅ migrated · 🟡 planned · ❌ dropped (with reason)

## Phase 1 — skeleton

| Legacy | New | Status | Notes |
|---|---|---|---|
| `backend/app/config.py` | `src/quickserve/core/config.py` | ✅ | Secrets no longer have default values. Env var names unchanged. |
| `backend/main_demo.py` (app + lifespan + CORS + `/` + `/api/health`) | `src/quickserve/main.py`, `api/v1/health.py` | ✅ (partial) | CORS restricted to `CORS_ORIGINS` instead of `*`. Lifespan hooks added per phase. |
| `backend/requirements.txt` (150 pins) | `requirements/{base,ml,dev}.txt` | ✅ | Dropped Windows-only (`pywin32`, `comtypes`, `pyreadline3`), Sphinx, training and unused libs. |

## Phase 2 — core data and conversation

| Legacy | New | Status |
|---|---|---|
| `backend/db/mongodb.py` | `repositories/` + `core/database.py` | 🟡 |
| `backend/services/menu_service.py`, `menu_utils.py` | `services/menu/` | 🟡 |
| `backend/services/mongodb_session_manager.py` | `services/session/` | 🟡 |
| `backend/services/openRouterConversationService.py` | `services/llm/` | 🟡 |
| `backend/services/conversation_service.py` | `services/conversation/` | 🟡 |
| `/api/menu`, `/api/chat`, `/api/session/*` in `main_demo.py` | `api/v1/menu.py`, `chat.py`, `session.py` | 🟡 |

## Phase 3 — audio

| Legacy | New | Status |
|---|---|---|
| `backend/whisper_service.py` | `services/asr/local_whisper.py` (behind an ASR interface) | 🟡 |
| `backend/services/audio_stream_service.py` | `audio/vad.py`, `audio/buffering.py` | 🟡 |
| `backend/services/tts_service.py` (`SimpleTTSService` only) | `services/tts/edge.py` | 🟡 |
| `backend/api/routes/streaming.py` | `ws/audio_stream.py` | 🟡 |

## Phase 4 — payment and admin

| Legacy | New | Status |
|---|---|---|
| `backend/services/payment_service.py`, `api/routes/payment.py` | `services/payment/`, `api/v1/payment.py` | 🟡 |
| `backend/api/routes/admin.py` | `api/v1/admin.py` (+ auth) | 🟡 |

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
