"""Health endpoint.

Response shape mirrors the legacy ``/api/health`` so the frontend and the
smoke test treat old and new backends interchangeably. ASR/TTS report
``not_loaded`` until their migration phase lands. Unlike the legacy
endpoint, ``status`` is ``degraded`` (still HTTP 200) when MongoDB is down.
"""

from fastapi import APIRouter, Depends

from quickserve.api.deps import get_services
from quickserve.container import Services

router = APIRouter(tags=["health"])


@router.get("/health")
async def health_check(services: Services = Depends(get_services)) -> dict:
    mongo_ok = await services.database.ping()
    llm_ok = services.llm.is_initialized
    return {
        "status": "healthy" if mongo_ok else "degraded",
        "message": "All systems operational" if mongo_ok else "Database unreachable",
        "services": {
            "mongodb": "connected" if mongo_ok else "disconnected",
            "whisper": "not_loaded",
            "tts": "not_loaded",
            "openrouter_ai": "available" if llm_ok else "unavailable",
            "model": services.llm.model_name if llm_ok else "N/A",
        },
        "version": services.settings.app_version,
    }
