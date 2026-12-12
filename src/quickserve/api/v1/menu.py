"""Menu endpoint."""

import logging

from fastapi import APIRouter, Depends, HTTPException

from quickserve.api.deps import get_services
from quickserve.container import Services
from quickserve.schemas.responses import MenuResponse

logger = logging.getLogger(__name__)
router = APIRouter(tags=["menu"])


@router.get("/menu", response_model=MenuResponse)
async def get_menu(services: Services = Depends(get_services)):
    """Menu grouped by category, active promotions and the cache version."""
    try:
        return MenuResponse(
            menu=await services.menu.get_full_menu(),
            offers=await services.menu.get_active_promotions(),
            version=services.menu.get_cache_version(),
        )
    except Exception as exc:
        logger.error("Menu fetch error: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))
