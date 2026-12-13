"""Aggregates all HTTP routers under the ``/api`` prefix.

The legacy backend exposed everything under ``/api/...`` without a version
segment and the frontend depends on those paths, so ``/api`` is kept as is.
The WebSocket route (``/ws/audio-stream``) is registered in ``main.py``.
"""

from fastapi import APIRouter

from quickserve.api.v1 import chat, health, menu, payment, session, voice

api_router = APIRouter(prefix="/api")
api_router.include_router(health.router)
api_router.include_router(menu.router)
api_router.include_router(chat.router)
api_router.include_router(session.router)
api_router.include_router(voice.router)
api_router.include_router(payment.router)
