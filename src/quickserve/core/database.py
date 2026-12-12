"""MongoDB connection management and index definitions."""

import logging
from datetime import datetime
from typing import Optional

from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase
from pymongo import ASCENDING, DESCENDING, TEXT

logger = logging.getLogger(__name__)


class Database:
    """Owns the Motor client. Repositories read ``database.db`` lazily."""

    def __init__(self, url: str, name: str) -> None:
        self._url = url
        self._name = name
        self._client: Optional[AsyncIOMotorClient] = None
        self._db: Optional[AsyncIOMotorDatabase] = None

    @property
    def db(self) -> AsyncIOMotorDatabase:
        if self._db is None:
            raise RuntimeError("Database is not connected")
        return self._db

    async def connect(self) -> None:
        # Pooled connection for low latency (same settings as the legacy app).
        self._client = AsyncIOMotorClient(
            self._url,
            maxPoolSize=50,
            minPoolSize=10,
            maxIdleTimeMS=30000,
            serverSelectionTimeoutMS=5000,
        )
        self._db = self._client[self._name]
        await self._client.admin.command("ping")
        logger.info("Connected to MongoDB (database=%s)", self._name)

    async def ping(self) -> bool:
        if self._client is None:
            return False
        try:
            await self._client.admin.command("ping")
            return True
        except Exception:
            return False

    async def create_indexes(self) -> None:
        db = self.db

        # Menu items
        await db.menu_items.create_index([("id", ASCENDING)], unique=True)
        await db.menu_items.create_index([("category", ASCENDING), ("available", ASCENDING)])
        await db.menu_items.create_index([("popular", ASCENDING), ("available", ASCENDING)])
        await db.menu_items.create_index([("is_temporary", ASCENDING), ("valid_until", ASCENDING)])
        await db.menu_items.create_index(
            [("name", TEXT), ("search_keywords", TEXT)], name="text_search_index"
        )

        # Promotions
        await db.promotions.create_index([("type", ASCENDING), ("active", ASCENDING)])
        await db.promotions.create_index(
            [("schedule.valid_from", ASCENDING), ("schedule.valid_until", ASCENDING)]
        )
        await db.promotions.create_index([("upsell_config.trigger_categories", ASCENDING)])
        await db.promotions.create_index([("upsell_config.ai_priority_score", DESCENDING)])

        # Sessions (TTL index removes documents at ``expires_at``)
        await db.sessions.create_index([("session_id", ASCENDING)], unique=True)
        await db.sessions.create_index([("expires_at", ASCENDING)], expireAfterSeconds=0)
        await db.sessions.create_index([("is_active", ASCENDING), ("last_activity", DESCENDING)])
        await db.sessions.create_index([("last_activity", DESCENDING)])

        logger.info("Database indexes ensured")

    async def ensure_menu_cache_document(self) -> None:
        """Create the ``menu_cache`` bookkeeping document if it does not exist."""
        existing = await self.db.menu_cache.find_one({"_id": "active_menu"})
        if not existing:
            await self.db.menu_cache.insert_one(
                {
                    "_id": "active_menu",
                    "menu_data": {},
                    "promotions": [],
                    "last_updated": datetime.now(),
                    "version": 1,
                    "scheduled_items": [],
                }
            )
            logger.info("Menu cache document initialised")

    async def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
            self._db = None
            logger.info("MongoDB connection closed")
