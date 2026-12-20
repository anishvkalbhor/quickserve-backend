# Deployment (free tier)

```
browser ──https──▶ Vercel (Next.js frontend)
   │
   └──https / wss──▶ Hugging Face Space (Docker, this repo) ──▶ MongoDB Atlas M0
                          │                                  ──▶ Groq Whisper API (speech)
                          │                                  ──▶ OpenRouter (optional LLM fallback)
                          └── Edge TTS (no key)
```

| Piece | Service | Cost / limits |
|---|---|---|
| API | Hugging Face Space, Docker SDK, CPU basic (2 vCPU, 16 GB) | free; sleeps after ~48 h without traffic, first request then takes ~1 min |
| Database | MongoDB Atlas M0 | free; 512 MB |
| Speech | Groq `whisper-large-v3` | free tier, rate-limited (check your limits at console.groq.com) |
| Order engine | built-in (`NLU_MODE=hybrid`) | in-process, no quota; the LLM is only a fallback |
| Frontend | Vercel Hobby | free |

The fine-tuned Whisper model needs a GPU, so it stays local (`ASR_BACKEND=local_whisper`);
online the API uses hosted large-v3 (`ASR_BACKEND=hosted`, the Docker image's default).

Do the steps in order: each one produces a value the next one needs.

## 1. Database: MongoDB Atlas

1. Create a free account at <https://cloud.mongodb.com> → **Create** a cluster → **M0 (Free)**.
2. **Database Access** → add a user with a generated password (role: *Read and write to any database*).
3. **Network Access** → add `0.0.0.0/0`. Hugging Face Spaces have no fixed outbound IP.
   The password is the protection; keep it long and random.
4. **Connect → Drivers** → copy the connection string:
   `mongodb+srv://<user>:<password>@<cluster>.mongodb.net/?retryWrites=true&w=majority`
5. Load the menu (from this repo, any machine):

   ```bash
   python -B scripts/menu_seed.py import --url "mongodb+srv://..."
   ```

   It upserts 41 menu items and 5 promotions into the `quickserve` database. Rerun it
   whenever `seed/menu.json` changes; it never deletes anything. Sessions and orders
   are created by the app.

## 2. Speech: Groq API key

1. Sign up at <https://console.groq.com> → **API Keys** → create a key.
2. Keep it for step 3 (`ASR_API_KEY`). Nothing else to set: the URL and model defaults
   point at Groq.

Language hints: English utterances get the menu names as a prompt; Hindi and Marathi
are sent with their language code only.

## 3. API: Hugging Face Space

1. Create an account at <https://huggingface.co> → **New Space** →
   SDK **Docker** (blank template), hardware **CPU basic**, visibility of your choice.
   Name it e.g. `quickserve-api`; its URL becomes `https://<user>-quickserve-api.hf.space`.
   (A private Space is not reachable from the browser without a token: make it public.)
2. Space → **Settings → Variables and secrets**:

   | Name | Kind | Value |
   |---|---|---|
   | `MONGODB_URL` | secret | Atlas string from step 1 |
   | `ASR_API_KEY` | secret | Groq key from step 2 |
   | `OPENROUTER_API_KEY` | secret | optional: LLM fallback for sentences the built-in engine does not understand |
   | `CORS_ORIGINS` | variable | your Vercel URL from step 5, e.g. `https://quickserve.vercel.app` (comma-separate several; fill in after step 5) |
   | `NLU_MODE` | variable | optional: `rules` to never call an LLM (default `hybrid`) |

   Already set by the Dockerfile: `ENVIRONMENT=production`, `ASR_BACKEND=hosted`,
   `NLU_MODE=hybrid`, `LLM_WARMUP_ENABLED=false`, port 7860.
   Leave `ASR_DEBUG_DIR` unset: it would store customers' voices.
   Payment stays in mock mode unless you set `PAYMENT_GATEWAY_MODE=live` and the provider keys.
3. Hugging Face → **Settings → Access Tokens** → create a token with **Write** access.

## 4. Automatic deploys: GitHub Actions

In the `quickserve-backend` GitHub repository → **Settings → Secrets and variables → Actions**:

| Name | Kind | Value |
|---|---|---|
| `HF_TOKEN` | secret | the write token from step 3 |
| `HF_SPACE` | variable | `<hf-user>/quickserve-api` |

Then **Actions → Deploy to Hugging Face Space → Run workflow** (or push to `main`; it
runs after CI passes). The workflow copies `Dockerfile`, `requirements/`, `src/`, `seed/`,
`scripts/menu_seed.py` and `deploy/huggingface/README.md` (the Space card) into the Space;
the Space builds the image (~5 min) and starts it.

Check: `https://<user>-quickserve-api.hf.space/api/health` should show
`mongodb: connected`, `whisper: available` (hosted), `tts: available`,
`rules_engine: available`. The Space's **Logs** tab shows startup problems
(a missing or rejected `ASR_API_KEY` is logged by name, never by value).

Manual alternative without Actions: clone the Space repo, copy the same files in, push.

## 5. Frontend: Vercel

1. <https://vercel.com> → **Add New → Project** → import `quickserve-frontend` (framework: Next.js, defaults).
2. **Environment Variables** (Production and Preview):

   | Name | Value |
   |---|---|
   | `NEXT_PUBLIC_API_BASE_URL` | `https://<user>-quickserve-api.hf.space` |

   `NEXT_PUBLIC_WS_BASE_URL` is derived from it (`https` → `wss`); set it only if the
   WebSocket lives elsewhere. `NEXT_PUBLIC_*` values are baked in at build time, so
   **redeploy** after changing them.
3. Deploy, copy the production URL, and put it in the Space's `CORS_ORIGINS` (step 3).
   The Space restarts when a variable changes.

## 6. Smoke test

```bash
python scripts/smoke_test.py https://<user>-quickserve-api.hf.space
```

Then open the Vercel URL, allow the microphone and speak an order.

## Running the same image locally

```bash
docker build -t quickserve-api .
docker run --rm -p 8001:7860 --env-file .env -e ASR_BACKEND=hosted quickserve-api
```

`MONGODB_URL=mongodb://host.docker.internal:27017` reaches MongoDB on the host from inside the container.

## Troubleshooting

| Symptom | Cause |
|---|---|
| Browser: CORS error | `CORS_ORIGINS` does not contain the exact Vercel origin (scheme, no trailing slash) |
| Voice connects then nothing is heard | `ASR_API_KEY` missing/rejected (`/api/health` → whisper unavailable), or Groq rate limit (429 in Space logs) |
| First request very slow | the Space was asleep; it wakes on the first request |
| `mongodb: disconnected` | Atlas network access lacks `0.0.0.0/0`, or the password in the URL contains unescaped `@ : /` |
| Empty menu | step 1.5 (`menu_seed.py import`) not run against Atlas |
| Mixed-content / WebSocket blocked | `NEXT_PUBLIC_API_BASE_URL` is `http://`; it must be `https://` |
