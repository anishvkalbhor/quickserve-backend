# Deployment (free tier)

Live setup: frontend `https://quickserve-mu.vercel.app`, API `https://quickserve-api-19k4.onrender.com`.

```
browser ──https──▶ Vercel (Next.js frontend, static + client JS)
   │
   └──https / wss──▶ Render web service (Docker, this repo) ──▶ MongoDB Atlas M0
                          │                                  ──▶ Groq Whisper API (speech → text)
                          │                                  ──▶ Edge TTS (text → speech, no key)
                          └─ built-in order engine           ──▶ OpenRouter (optional LLM fallback)
```

| Piece | Service | Free-tier limits |
|---|---|---|
| API | Render web service, Docker runtime, **Free** instance | 512 MB RAM (the app uses ~150 MB), small shared CPU; **sleeps after 15 min without traffic**, the next request waits ~1 min while it wakes |
| Database | MongoDB Atlas M0 | 512 MB storage |
| Speech | Groq `whisper-large-v3` | rate-limited; see your limits at console.groq.com |
| Order engine | built-in, in-process (`NLU_MODE=hybrid`) | none; the LLM is only a fallback |
| Frontend | Vercel Hobby | free for personal projects |

The fine-tuned Whisper model needs a GPU, so it stays local (`ASR_BACKEND=local_whisper`).
Online, the API uses hosted large-v3 (`ASR_BACKEND=hosted`, the Docker image's default).

Do the steps in order: each produces a value the next one needs.

## 1. Database: MongoDB Atlas

1. <https://cloud.mongodb.com> → **Create** a cluster → **M0 (Free)**.
2. **Security → Database Access** → add a database user. Use **Autogenerate Secure Password**:
   letters and digits only, so nothing needs URL-encoding. (This is not your Atlas login.)
3. **Security → Network Access** → add `0.0.0.0/0`. Render's free instances have no fixed
   outbound IP, so the password is the protection.
4. Connection string (**Connect → Drivers**), with the real password and no `< >`:
   `mongodb+srv://<user>:<password>@<cluster-host>/`
5. Load the menu (from this repo, on any machine). This also proves the string works:

   ```bash
   python -B scripts/menu_seed.py import --url "mongodb+srv://..."
   # → imported 41 menu items, 5 promotions into database 'quickserve'
   ```

   It upserts `seed/menu.json` (safe to rerun, never deletes). Sessions and orders are
   created by the app.

## 2. Speech: Groq API key

<https://console.groq.com> → **API Keys** → create a key (`gsk_...`). It goes into Render
in step 3 as `ASR_API_KEY`. URL and model defaults already point at Groq.

## 3. API: Render

1. <https://render.com> → sign up with GitHub.
2. **New + → Web Service → Git Provider** → allow Render's GitHub app to see
   `quickserve-backend` (private repos are fine) → select it.
3. Settings:

   | Field | Value |
   |---|---|
   | Name | `quickserve-api` (Render may add a suffix, e.g. `quickserve-api-19k4`) |
   | Region | Singapore (closest to India) |
   | Branch | `main` |
   | Language | **Docker** (detected from the `Dockerfile`) |
   | Root Directory | empty |
   | Instance Type | **Free** |
   | Health Check Path (Advanced) | `/api/health` |
   | Auto-Deploy (Advanced) | *After CI checks pass* if offered, else *On Commit* |

4. **Environment** variables:

   | Key | Value |
   |---|---|
   | `MONGODB_URL` | Atlas string from step 1 |
   | `ASR_API_KEY` | Groq key from step 2 |
   | `CORS_ORIGINS` | the Vercel URL from step 4, **exactly**: `https://quickserve-mu.vercel.app` (comma-separate several; a trailing `/` is tolerated) |
   | `OPENROUTER_API_KEY` | optional: LLM fallback for sentences the built-in engine does not understand |
   | `NLU_MODE` | optional: `rules` never calls an LLM (default `hybrid`) |

   Already set by the Dockerfile: `ENVIRONMENT=production`, `ASR_BACKEND=hosted`,
   `NLU_MODE=hybrid`, `LLM_WARMUP_ENABLED=false`. Render injects `PORT`.
   Leave `ASR_DEBUG_DIR` unset (it would store customers' voices). Payment stays in mock
   mode unless `PAYMENT_GATEWAY_MODE=live` and the provider keys are set.
5. **Create Web Service**. First build ~3 min. Check `https://<service>.onrender.com/api/health`:

   ```
   mongodb: connected   whisper: available   tts: available
   order_engine: hybrid rules_engine: available   llm_fallback: off|on
   ```

Every push to `main` redeploys. Changing an environment variable restarts the service.

## 4. Frontend: Vercel

1. <https://vercel.com> → sign up with GitHub (Hobby) → **Add New → Project** → import
   `quickserve-frontend`. Framework preset **Next.js**, defaults for everything else.
2. **Environment Variables** (Production and Preview):

   | Key | Value |
   |---|---|
   | `NEXT_PUBLIC_API_BASE_URL` | `https://quickserve-api-19k4.onrender.com` |

   The WebSocket URL is derived (`https` → `wss`). `NEXT_PUBLIC_*` values are baked in at
   build time: after changing one, **Deployments → ⋯ → Redeploy**. Never put secrets here.
3. **Deploy**, then put the production URL into Render's `CORS_ORIGINS` (step 3.4).

## 5. Check end to end

```bash
python scripts/smoke_test.py https://quickserve-api-19k4.onrender.com
python -B scripts/live_voice_check.py --url wss://quickserve-api-19k4.onrender.com/ws/audio-stream \
    --text "two mountain dew and one chicken zinger burger please"
```

The second one speaks an order over the real WebSocket (Groq → engine → Edge TTS) and
prints every event. Then open the site, allow the microphone and order by voice.

## CI

`.github/workflows/ci.yml` runs on every push/PR: the test suite, an order-engine accuracy
report, and a Docker build. Render deploys by itself through its GitHub integration; with
*After CI checks pass* it waits for this workflow.

## Running the production image locally

```bash
docker build -t quickserve-api .
docker run --rm -p 8001:8000 --env-file .env -e ASR_BACKEND=hosted \
    -e MONGODB_URL=mongodb://host.docker.internal:27017 quickserve-api
```

## Troubleshooting

| Symptom | Cause |
|---|---|
| Deploy log: `bad auth : authentication failed` | wrong user/password in `MONGODB_URL` (placeholder `< >` left in, Atlas login used instead of the database user, unencoded `@ : / #`). Test the string with `menu_seed.py import` first |
| Deploy log: timeout connecting to Atlas | Network Access lacks `0.0.0.0/0` |
| Browser: CORS error, menu does not load | `CORS_ORIGINS` does not contain the exact site origin (`https://`, no path) |
| First request after a while takes ~1 min | the free instance was asleep |
| Voice connects but nothing is recognised | `ASR_API_KEY` missing/rejected (`/api/health` → whisper unavailable) or Groq rate limit (429 in Render logs) |
| Empty menu | step 1.5 not run against Atlas |
| Site calls `localhost:8001` | `NEXT_PUBLIC_API_BASE_URL` was not set when Vercel built; set it and redeploy |
