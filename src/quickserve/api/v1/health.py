"""Health and service-metadata endpoints.

Response shape mirrors the legacy ``/api/health`` so the existing frontend
and the smoke test can treat old and new backends interchangeably.
Dependent services (Mongo, Whisper, TTS, LLM) report ``not_loaded`` until
their migration phase lands.
"""

from fastapi import APIRouter, Depends

from quickserve.core.config import Settings, get_settings

router = APIRouter(tags=["health"])


@router.get("/health")
async def health_check(settings: Settings = Depends(get_settings)) -> dict:
    return {
        "status": "healthy",
        "message": "All systems operational",
        "services": {
            "mongodb": "not_loaded",
            "whisper": "not_loaded",
            "tts": "not_loaded",
            "openrouter_ai": "not_loaded",
        },
        "version": settings.app_version,
    }
