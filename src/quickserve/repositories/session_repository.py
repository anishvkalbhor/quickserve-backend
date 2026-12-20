"""All MongoDB access for the ``sessions`` collection."""

from datetime import datetime
from typing import Any, Dict, List, Optional

from quickserve.core.database import Database


class SessionRepository:
    def __init__(self, database: Database) -> None:
        self._database = database

    @property
    def _col(self):
        return self._database.db.sessions

    async def insert(self, document: Dict[str, Any]) -> None:
        await self._col.insert_one(document)

    async def find_active(self, session_id: str) -> Optional[Dict[str, Any]]:
        return await self._col.find_one({"session_id": session_id, "is_active": True})

    async def push_messages(
        self, session_id: str, messages: List[Dict[str, Any]], now: datetime
    ) -> bool:
        result = await self._col.update_one(
            {"session_id": session_id},
            {
                "$push": {"conversation_history": {"$each": messages}},
                "$set": {"last_activity": now},
            },
        )
        return result.modified_count > 0

    async def set_order(
        self,
        session_id: str,
        items: List[Dict[str, Any]],
        total: float,
        version: int,
        now: datetime,
    ) -> bool:
        result = await self._col.update_one(
            {"session_id": session_id},
            {
                "$set": {
                    "current_order.items": items,
                    "current_order.total": total,
                    "current_order.order_version": version,
                    "current_order.last_modified": now,
                    "last_activity": now,
                }
            },
        )
        return result.modified_count > 0

    async def archive_order(
        self,
        session_id: str,
        completed_order: Dict[str, Any],
        fresh_order: Dict[str, Any],
    ) -> bool:
        """Append *completed_order* to history and reset the current order."""
        result = await self._col.update_one(
            {"session_id": session_id},
            {
                "$push": {"order_history": completed_order},
                "$set": {"current_order": fresh_order},
                "$inc": {"user_preferences.order_count": 1},
            },
        )
        return result.modified_count > 0

    async def set_payment(
        self, session_id: str, payment: Dict[str, Any], now: datetime
    ) -> bool:
        result = await self._col.update_one(
            {"session_id": session_id},
            {"$set": {"payment": payment, "last_activity": now}},
        )
        return result.modified_count > 0

    async def set_dialogue_state(self, session_id: str, state: Dict[str, Any]) -> bool:
        result = await self._col.update_one(
            {"session_id": session_id}, {"$set": {"dialogue_state": state}}
        )
        return result.modified_count > 0

    async def touch(self, session_id: str, now: datetime, expires_at: datetime) -> None:
        await self._col.update_one(
            {"session_id": session_id},
            {"$set": {"last_activity": now, "expires_at": expires_at}},
        )

    async def deactivate(self, session_id: str) -> bool:
        result = await self._col.update_one(
            {"session_id": session_id},
            {"$set": {"is_active": False, "completed": True}},
        )
        return result.modified_count > 0

    async def deactivate_expired(self, now: datetime) -> int:
        result = await self._col.update_many(
            {"expires_at": {"$lt": now}, "is_active": True},
            {"$set": {"is_active": False, "completed": True}},
        )
        return result.modified_count
