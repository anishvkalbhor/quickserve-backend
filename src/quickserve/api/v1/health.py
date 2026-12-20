"""Health endpoint.

Response shape mirrors the legacy ``/api/health`` so the frontend and the
smoke test treat old and new backends interchangeably. Unlike the legacy
endpoint, ``status`` is ``degraded`` (still HTTP 200) when MongoDB is down,
and ``tts`` is ``demo`` when running without real audio.
"""

from fastapi import APIRouter, Depends

from quickserve.api.deps import get_services
from quickserve.container import Services

router = APIRouter(tags=["health"])


def _tts_status(services: Services) -> str:
    if not services.tts.initialized:
        return "unavailable"
    return "available" if services.tts.tts_type == "edge" else "demo"


@router.get("/health")
async def health_check(services: Services = Depends(get_services)) -> dict:
    mongo_ok = await services.database.ping()
    llm_ok = services.llm.is_initialized
    rules = services.rules
    return {
        "status": "healthy" if mongo_ok else "degraded",
        "message": "All systems operational" if mongo_ok else "Database unreachable",
        "services": {
            "mongodb": "connected" if mongo_ok else "disconnected",
            "whisper": "available" if services.asr_available else "unavailable",
            "tts": _tts_status(services),
            "openrouter_ai": "available" if llm_ok else "unavailable",
            "model": services.llm.model_name if llm_ok else "N/A",
            "gpu": services.asr.gpu_status if services.asr else "not_detected",
            # how orders are understood: NLU_MODE and whether the built-in engine is ready
            "order_engine": services.settings.nlu_mode,
            "rules_engine": ("available" if rules.is_ready else "unavailable") if rules else "off",
            "llm_fallback": "on" if services.llm_in_use else "off",
        },
        "version": services.settings.app_version,
    }
