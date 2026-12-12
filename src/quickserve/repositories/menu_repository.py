"""All MongoDB access for menu items, promotions and the menu cache document."""

from datetime import datetime
from typing import Any, Dict, List

from quickserve.core.database import Database


class MenuRepository:
    def __init__(self, database: Database) -> None:
        self._database = database

    async def list_items(self) -> List[Dict[str, Any]]:
        return await self._database.db.menu_items.find({}).to_list(length=None)

    async def list_candidate_promotions(self, now: datetime) -> List[Dict[str, Any]]:
        """Active promotions whose coarse validity window contains *now*,
        highest priority first. Day/hour rules are applied by the service."""
        cursor = self._database.db.promotions.find(
            {
                "active": True,
                "$or": [
                    {"schedule.enabled": False},
                    {
                        "schedule.enabled": True,
                        "schedule.valid_from": {"$lte": now},
                        "schedule.valid_until": {"$gte": now},
                    },
                ],
            }
        ).sort("priority", -1)
        return await cursor.to_list(length=None)

    async def save_cache_snapshot(
        self,
        menu_data: Dict[str, Any],
        promotions: List[Dict[str, Any]],
        version: int,
    ) -> None:
        await self._database.db.menu_cache.update_one(
            {"_id": "active_menu"},
            {
                "$set": {
                    "menu_data": menu_data,
                    "promotions": promotions,
                    "last_updated": datetime.now(),
                    "version": version,
                }
            },
            upsert=True,
        )
