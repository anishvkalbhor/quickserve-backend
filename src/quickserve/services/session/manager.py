"""Session manager: persistent order/conversation state with a hot cache.

Behaviour matches the legacy ``MongoDBSessionManager``. Database errors are
logged and swallowed (methods return ``None``/``False``), as before.

Known limitation (documented, kept for parity): the hot cache lives in
process memory, so with more than one backend instance a session could be
served stale from another instance's cache. Single-instance deployments
(the free-tier target) are unaffected; a shared cache (e.g. Redis) is the
planned fix for horizontal scaling.
"""

import logging
import time
import uuid
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from quickserve.repositories.session_repository import SessionRepository

logger = logging.getLogger(__name__)


def _empty_order(now: datetime) -> Dict[str, Any]:
    return {"items": [], "total": 0.0, "order_version": 0, "last_modified": now}


class SessionManager:
    def __init__(self, repository: SessionRepository, session_timeout: int = 1800) -> None:
        self._repo = repository
        self.session_timeout = session_timeout
        self._cache: Dict[str, Dict[str, Any]] = {}

    # ── creation / lookup ────────────────────────────────────────────────

    @staticmethod
    def generate_session_id() -> str:
        return f"session_{int(time.time())}_{str(uuid.uuid4())[:8]}"

    async def create_session(self, menu_version: int) -> Dict[str, Any]:
        session_id = self.generate_session_id()
        now = datetime.now()

        session_data = {
            "session_id": session_id,
            "conversation_history": [],
            "current_order": _empty_order(now),
            "order_history": [],
            "created_at": now,
            "last_activity": now,
            "expires_at": now + timedelta(seconds=self.session_timeout),
            "is_active": True,
            "completed": False,
            "menu_version_at_creation": menu_version,
            "user_preferences": {"favorite_items": [], "order_count": 0},
            "payment": {
                "status": "none",
                "provider": None,
                "amount": 0.0,
                "currency": "INR",
                "updated_at": now,
            },
        }

        # insert a copy: the driver adds ``_id`` to the dict it is given
        await self._repo.insert(session_data.copy())
        self._cache[session_id] = session_data
        logger.info("Created session %s (menu v%s)", session_id, menu_version)
        return session_data

    async def get_session(self, session_id: Optional[str]) -> Optional[Dict[str, Any]]:
        if not session_id:
            return None

        if session_id in self._cache:
            await self._touch(session_id)
            return self._cache[session_id]

        try:
            session = await self._repo.find_active(session_id)
            if not session:
                return None

            if session["expires_at"] < datetime.now():
                await self.end_session(session_id)
                return None

            session["_id"] = str(session["_id"])
            self._cache[session_id] = session
            await self._touch(session_id)
            return session
        except Exception as exc:
            logger.error("Error fetching session %s: %s", session_id, exc)
            return None

    async def get_or_create_session(
        self, session_id: Optional[str] = None, menu_version: int = 0
    ) -> Dict[str, Any]:
        if session_id:
            session = await self.get_session(session_id)
            if session:
                return session
        return await self.create_session(menu_version)

    async def get_conversation_context(
        self, session_id: str, max_messages: int = 8
    ) -> List[Dict[str, Any]]:
        session = await self.get_session(session_id)
        if not session:
            return []
        history = session.get("conversation_history", [])
        return history[-max_messages:] if history else []

    # ── conversation ─────────────────────────────────────────────────────

    async def add_messages_batch(
        self, session_id: str, messages: List[Dict[str, str]]
    ) -> bool:
        """Append several messages in a single database write."""
        try:
            now = datetime.now()
            stamped = [
                {"role": m["role"], "content": m["content"], "timestamp": now}
                for m in messages
            ]
            modified = await self._repo.push_messages(session_id, stamped, now)

            cached = self._cache.get(session_id)
            if cached is not None:
                cached["conversation_history"].extend(stamped)
                cached["last_activity"] = now
            return modified
        except Exception as exc:
            logger.error("Error batch-adding messages: %s", exc)
            return False

    # ── order ────────────────────────────────────────────────────────────

    def remember(self, session_id: str, **fields: Any) -> None:
        """Update the cached session right away (no I/O).

        The database write follows in the background; without this, a quick
        next turn could read the previous cart or dialogue state from the cache.
        """
        cached = self._cache.get(session_id)
        if cached is not None:
            cached.update(fields)

    async def set_order_from_llm(
        self, session_id: str, cart: list, order_total: float, version: Optional[int] = None
    ) -> bool:
        """Replace the order with the engine's authoritative cart.

        The engines return the COMPLETE cart each turn, so it is written
        verbatim: no delta parsing needed. *version* is the order version the
        caller already reported; without it the stored version is incremented.
        """
        try:
            now = datetime.now()
            order_items = [
                {
                    "name": str(item.get("item_name", "")).strip(),
                    "price": float(item.get("unit_price", 0)),
                    "quantity": max(1, int(item.get("quantity", 1))),
                    "modifiers": item.get("modifiers") or [],
                    "subtotal": float(item.get("subtotal", 0)),
                    "added_at": now,
                }
                for item in (cart or [])
            ]
            total = round(float(order_total), 2)

            if version is not None:
                new_version = version
            else:
                session = await self.get_session(session_id)
                current_version = (
                    session.get("current_order", {}).get("order_version", 0) if session else 0
                )
                new_version = current_version + 1

            modified = await self._repo.set_order(
                session_id, order_items, total, new_version, now
            )

            cached = self._cache.get(session_id)
            # a later turn may already have remembered a newer order: never go back
            if cached is not None and cached["current_order"].get("order_version", 0) <= new_version:
                cached["current_order"]["items"] = order_items
                cached["current_order"]["total"] = total
                cached["current_order"]["order_version"] = new_version

            logger.info(
                "Order synced from LLM: %d items, total %.2f", len(order_items), total
            )
            return modified
        except Exception as exc:
            logger.error("Error syncing order from LLM: %s", exc)
            return False

    # ── dialogue state (rules engine: the question it is waiting on) ─────

    async def get_dialogue_state(self, session_id: str) -> Dict[str, Any]:
        session = await self.get_session(session_id)
        return dict((session or {}).get("dialogue_state") or {})

    async def set_dialogue_state(self, session_id: str, state: Dict[str, Any]) -> bool:
        try:
            self.remember(session_id, dialogue_state=state or {})
            return await self._repo.set_dialogue_state(session_id, state or {})
        except Exception as exc:
            logger.error("Error saving dialogue state: %s", exc)
            return False

    async def complete_order(self, session_id: str) -> bool:
        """Move the current order into history and start a fresh one."""
        try:
            session = await self.get_session(session_id)
            if not session or not session["current_order"]["items"]:
                return False

            order_id = f"order_{int(time.time())}_{uuid.uuid4().hex[:6]}"
            completed_order = {
                "order_id": order_id,
                "items": session["current_order"]["items"],
                "total": session["current_order"]["total"],
                "completed_at": datetime.now(),
                "status": "completed",
            }

            modified = await self._repo.archive_order(
                session_id, completed_order, _empty_order(datetime.now())
            )

            cached = self._cache.get(session_id)
            if cached is not None:
                cached["order_history"].append(completed_order)
                cached["current_order"] = _empty_order(datetime.now())

            logger.info("Order completed: %s", order_id)
            return modified
        except Exception as exc:
            logger.error("Error completing order: %s", exc)
            return False

    # ── payment ──────────────────────────────────────────────────────────

    async def set_payment_details(self, session_id: str, payment: Dict[str, Any]) -> bool:
        try:
            now = datetime.now()
            payment_data = {**(payment or {}), "updated_at": now}
            modified = await self._repo.set_payment(session_id, payment_data, now)

            cached = self._cache.get(session_id)
            if cached is not None:
                cached["payment"] = payment_data
                cached["last_activity"] = now
            return modified
        except Exception as exc:
            logger.error("Error setting payment details: %s", exc)
            return False

    async def update_payment_status(
        self, session_id: str, status: str, extra: Optional[Dict[str, Any]] = None
    ) -> bool:
        try:
            session = await self.get_session(session_id)
            if not session:
                return False

            payment = (session.get("payment") or {}).copy()
            payment["status"] = status
            payment["updated_at"] = datetime.now()
            if extra:
                payment.update(extra)
            return await self.set_payment_details(session_id, payment)
        except Exception as exc:
            logger.error("Error updating payment status: %s", exc)
            return False

    # ── lifecycle ────────────────────────────────────────────────────────

    async def end_session(self, session_id: str) -> bool:
        try:
            modified = await self._repo.deactivate(session_id)
            self._cache.pop(session_id, None)
            return modified
        except Exception as exc:
            logger.error("Error ending session: %s", exc)
            return False

    async def cleanup_expired_sessions(self) -> None:
        try:
            now = datetime.now()
            count = await self._repo.deactivate_expired(now)
            if count > 0:
                logger.info("Cleaned up %d expired sessions", count)

            for sid in [
                sid for sid, sess in self._cache.items() if sess["expires_at"] < now
            ]:
                del self._cache[sid]
        except Exception as exc:
            logger.error("Session cleanup failed: %s", exc)

    async def _touch(self, session_id: str) -> None:
        """Slide the expiry window forward on activity."""
        try:
            now = datetime.now()
            expires_at = now + timedelta(seconds=self.session_timeout)
            await self._repo.touch(session_id, now, expires_at)

            cached = self._cache.get(session_id)
            if cached is not None:
                cached["last_activity"] = now
                cached["expires_at"] = expires_at
        except Exception as exc:
            logger.error("Error updating activity: %s", exc)
