"""Menu service: in-memory cache over the menu and promotions collections."""

import asyncio
import logging
from datetime import datetime
from typing import Any, Dict, List, Optional

from quickserve.repositories.menu_repository import MenuRepository
from quickserve.services.menu.availability import (
    assign_canonical_ids,
    is_item_available,
    is_promotion_active,
)

logger = logging.getLogger(__name__)


class MenuService:
    """Loads the available menu once, serves it from memory, and reloads on
    ``invalidate_cache`` (called by admin updates)."""

    def __init__(self, repository: MenuRepository) -> None:
        self._repo = repository
        self._cache: Dict[str, Any] = {}
        self._version: int = 0
        self._lock = asyncio.Lock()

    async def load_menu_to_cache(self, force_reload: bool = False) -> None:
        if self._cache and not force_reload:
            logger.info("Menu already cached, skipping reload")
            return

        async with self._lock:
            logger.info("Loading menu into memory cache")
            now = datetime.now()

            menu_data: Dict[str, List[Dict[str, Any]]] = {}
            available_count = 0
            for item in await self._repo.list_items():
                if not is_item_available(item, now):
                    continue
                item["_id"] = str(item["_id"])  # ObjectId -> str for JSON
                menu_data.setdefault(item.get("category", "other"), []).append(item)
                available_count += 1

            promotions = await self._load_active_promotions(now)
            flat_items = [item for items in menu_data.values() for item in items]
            assign_canonical_ids(flat_items)

            self._version += 1
            self._cache = {
                "menu": menu_data,
                "promotions": promotions,
                "flat_items": flat_items,
                "version": self._version,
                "cached_at": datetime.now(),
            }
            logger.info(
                "Menu cached: %d items, %d categories, version %d",
                available_count,
                len(menu_data),
                self._version,
            )

            await self._repo.save_cache_snapshot(menu_data, promotions, self._version)

    async def _load_active_promotions(self, now: datetime) -> List[Dict[str, Any]]:
        try:
            active: List[Dict[str, Any]] = []
            for promo in await self._repo.list_candidate_promotions(now):
                if not is_promotion_active(promo, now):
                    continue
                promo["_id"] = str(promo["_id"])
                active.append(promo)
            logger.info("Loaded %d active promotions", len(active))
            return active
        except Exception as exc:
            logger.error("Error loading promotions: %s", exc)
            return []

    async def get_full_menu(self) -> Dict[str, List[Dict[str, Any]]]:
        if not self._cache:
            await self.load_menu_to_cache()
        return self._cache.get("menu", {})

    async def get_menu_items_flat(self) -> List[Dict[str, Any]]:
        if not self._cache:
            await self.load_menu_to_cache()
        return self._cache.get("flat_items", [])

    async def get_active_promotions(self, promo_type: Optional[str] = None) -> List[Dict[str, Any]]:
        if not self._cache:
            await self.load_menu_to_cache()
        promotions = self._cache.get("promotions", [])
        if promo_type:
            return [p for p in promotions if p.get("type") == promo_type]
        return promotions

    async def invalidate_cache(self) -> None:
        logger.info("Menu cache invalidated, reloading")
        await self.load_menu_to_cache(force_reload=True)

    def get_cache_version(self) -> int:
        return self._version
