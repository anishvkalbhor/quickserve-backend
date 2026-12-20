---
title: QuickServe API
emoji: 🍗
colorFrom: red
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
short_description: Voice-first restaurant ordering API (FastAPI)
---

# QuickServe API

Backend of QuickServe, a voice-first restaurant ordering assistant.
This Space is deployed automatically from the `quickserve-backend` GitHub
repository (`.github/workflows/deploy-hf.yml`); do not edit files here.

- Health: `/api/health`
- API docs: `/docs`
- Voice stream: `wss://<this-space>.hf.space/ws/audio-stream`

Configuration (Space → Settings → Variables and secrets): see `docs/deployment.md`
in the source repository.
