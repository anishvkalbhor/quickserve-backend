"""In-memory test doubles. Same interfaces as the real repositories/services."""

import copy
from datetime import datetime
from typing import Any, Dict, List, Optional

from quickserve.container import Services
from quickserve.core.config import Settings
from quickserve.services.conversation.service import ConversationService
from quickserve.services.session.manager import SessionManager


class FakeSessionRepository:
    def __init__(self) -> None:
        self.docs: Dict[str, Dict[str, Any]] = {}

    async def insert(self, document):
        doc = copy.deepcopy(document)
        doc["_id"] = f"oid-{document['session_id']}"  # the driver would add this
        self.docs[document["session_id"]] = doc

    async def find_active(self, session_id):
        doc = self.docs.get(session_id)
        return copy.deepcopy(doc) if doc and doc.get("is_active") else None

    async def push_messages(self, session_id, messages, now):
        doc = self.docs.get(session_id)
        if not doc:
            return False
        doc["conversation_history"].extend(copy.deepcopy(messages))
        doc["last_activity"] = now
        return True

    async def set_order(self, session_id, items, total, version, now):
        doc = self.docs.get(session_id)
        if not doc:
            return False
        doc["current_order"].update(
            items=copy.deepcopy(items), total=total, order_version=version, last_modified=now
        )
        return True

    async def archive_order(self, session_id, completed_order, fresh_order):
        doc = self.docs.get(session_id)
        if not doc:
            return False
        doc["order_history"].append(copy.deepcopy(completed_order))
        doc["current_order"] = copy.deepcopy(fresh_order)
        doc["user_preferences"]["order_count"] += 1
        return True

    async def set_payment(self, session_id, payment, now):
        doc = self.docs.get(session_id)
        if not doc:
            return False
        doc["payment"] = copy.deepcopy(payment)
        return True

    async def touch(self, session_id, now, expires_at):
        doc = self.docs.get(session_id)
        if doc:
            doc["last_activity"] = now
            doc["expires_at"] = expires_at

    async def deactivate(self, session_id):
        doc = self.docs.get(session_id)
        if not doc or not doc["is_active"]:
            return False  # like Mongo: modified_count is 0 when nothing changes
        doc["is_active"] = False
        doc["completed"] = True
        return True

    async def deactivate_expired(self, now):
        count = 0
        for doc in self.docs.values():
            if doc["is_active"] and doc["expires_at"] < now:
                doc["is_active"] = False
                count += 1
        return count


class FakeMenu:
    def __init__(self, items: Optional[List[Dict[str, Any]]] = None) -> None:
        self.items = items if items is not None else [
            {"name": "Zinger Burger", "price": 199, "category": "burgers", "canonical_id": "zinger_burger"},
            {"name": "Regular Fries", "price": 99, "category": "sides", "canonical_id": "regular_fries"},
        ]

    def get_cache_version(self) -> int:
        return 3

    async def get_menu_items_flat(self):
        return self.items

    async def get_full_menu(self):
        grouped: Dict[str, list] = {}
        for item in self.items:
            grouped.setdefault(item["category"], []).append(item)
        return grouped

    async def get_active_promotions(self, promo_type=None):
        return [{"name": "Student Combo", "type": "combo"}]


class FakeLLM:
    """Scripted LLM. Set ``result`` or ``error`` before the call."""

    def __init__(self) -> None:
        self.is_initialized = True
        self.model_name = "fake/model"
        self.result: Dict[str, Any] = {
            "response": "Added one Zinger Burger. Anything else?",
            "cart": [
                {"item_name": "Zinger Burger", "quantity": 1, "unit_price": 199.0,
                 "modifiers": [], "subtotal": 199.0}
            ],
            "order_total": 199.0,
            "confirm_order": False,
            "language_detected": "en",
        }
        self.error: Optional[Exception] = None
        self.calls: List[Dict[str, Any]] = []

    async def generate_order_turn(self, user_message, conversation_history, menu_items,
                                  on_response_ready=None):
        self.calls.append(
            {"message": user_message, "history": conversation_history,
             "has_callback": on_response_ready is not None}
        )
        if self.error:
            raise self.error
        if on_response_ready:
            await on_response_ready(self.result["response"])
        return copy.deepcopy(self.result)


class FakePayment:
    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []
        self.error: Optional[Exception] = None

    async def create_or_get_payment_session(self, session_id, current_order, provider=None):
        self.calls.append({"session_id": session_id, "order": current_order})
        if self.error:
            raise self.error
        return {"status": "pending", "amount": current_order["total"], "payment_id": "pay_test"}


class FakeDatabase:
    def __init__(self, up: bool = True) -> None:
        self.up = up

    async def ping(self) -> bool:
        return self.up


def make_services(**overrides) -> Services:
    settings = overrides.pop("settings", None) or Settings(_env_file=None)
    repo = overrides.pop("repo", None) or FakeSessionRepository()
    menu = overrides.pop("menu", None) or FakeMenu()
    llm = overrides.pop("llm", None) or FakeLLM()
    payment = overrides.pop("payment", None) or FakePayment()
    database = overrides.pop("database", None) or FakeDatabase()
    sessions = SessionManager(repo, session_timeout=settings.session_timeout_seconds)
    conversation = ConversationService(menu, sessions, llm, payment, history_messages=12)
    return Services(
        settings=settings,
        database=database,
        menu=menu,
        sessions=sessions,
        llm=llm,
        payment=payment,
        conversation=conversation,
    )
