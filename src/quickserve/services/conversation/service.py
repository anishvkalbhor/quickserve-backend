"""Shared turn orchestrator (LLM-first).

Called by the REST chat/voice endpoints and by the WebSocket stream, so every
channel behaves identically.

Flow of ``process_turn``:
  1. get / create the session
  2. load recent conversation history
  3. read the menu from the in-memory cache
  4. ask the LLM for the turn (reply + COMPLETE cart + confirm flag)
  5. persist user + assistant messages in one database write
  6. build ``current_order`` straight from the LLM result (no re-fetch)
  7. sync the cart to MongoDB in the background
  8. on confirmation, create/reuse a payment session
  9. return one unified turn dict
"""

import asyncio
import logging
from datetime import datetime
from typing import Any, Awaitable, Callable, Dict, Optional, Set

from quickserve.services.llm.order_llm import OrderLLMService
from quickserve.services.menu.service import MenuService
from quickserve.services.payment.service import PaymentService
from quickserve.services.session.manager import SessionManager

logger = logging.getLogger(__name__)

LLM_FAILURE_REPLY = "Sorry, I'm having a moment. Could you repeat that?"


class ConversationService:
    def __init__(
        self,
        menu: MenuService,
        sessions: SessionManager,
        llm: OrderLLMService,
        payment: PaymentService,
        history_messages: int = 12,
    ) -> None:
        self._menu = menu
        self._sessions = sessions
        self._llm = llm
        self._payment = payment
        self._history_messages = history_messages
        self._background: Set[asyncio.Task] = set()  # keeps task refs alive

    async def process_turn(
        self,
        user_message: str,
        session_id: Optional[str] = None,
        language: str = "english",
        channel: str = "api",
        on_response_ready: Optional[Callable[[str], Awaitable[None]]] = None,
    ) -> Dict[str, Any]:
        # 1-3. session, history, menu
        session = await self._sessions.get_or_create_session(
            session_id, self._menu.get_cache_version()
        )
        sid = session["session_id"]
        history = await self._sessions.get_conversation_context(
            sid, max_messages=self._history_messages
        )
        menu_items = await self._menu.get_menu_items_flat()

        # 4. LLM
        text = (user_message or "").strip()
        try:
            llm_result = await self._llm.generate_order_turn(
                user_message=text,
                conversation_history=history,
                menu_items=menu_items,
                on_response_ready=on_response_ready,
            )
        except Exception as exc:
            logger.error("LLM call failed: %s", exc)
            # ``_parse_failed`` makes step 6 keep the existing order. (The legacy
            # code fed session-format items back in as an LLM cart, which blanked
            # every item name and price whenever the LLM was unavailable.)
            llm_result = {
                "response": LLM_FAILURE_REPLY,
                "cart": [],
                "order_total": 0.0,
                "confirm_order": False,
                "language_detected": "en",
                "_parse_failed": True,
            }

        # 5. persist the exchange
        await self._sessions.add_messages_batch(
            sid,
            [
                {"role": "user", "content": text},
                {"role": "assistant", "content": llm_result["response"]},
            ],
        )

        # 6-7. current order from the LLM cart; DB sync in the background
        sync_task: Optional[asyncio.Task] = None
        if not llm_result.get("_parse_failed"):
            cart = llm_result.get("cart", [])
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
                for item in cart
            ]
            current_order = {
                "items": order_items,
                "total": round(llm_result.get("order_total", 0.0), 2),
                "order_version": session.get("current_order", {}).get("order_version", 0) + 1,
                "last_modified": now,
            }
            sync_task = self._spawn(
                self._sessions.set_order_from_llm(
                    session_id=sid,
                    cart=cart,
                    order_total=llm_result.get("order_total", 0.0),
                )
            )
        else:
            current_order = session.get("current_order", {"items": [], "total": 0.0})

        # 8. confirmation -> payment
        order_finalized = bool(llm_result.get("confirm_order"))
        ai_response = llm_result["response"]
        ai_action = "general"
        payment_required = False
        payment: Optional[Dict[str, Any]] = None

        if order_finalized and current_order.get("items"):
            try:
                payment = await self._payment.create_or_get_payment_session(
                    session_id=sid, current_order=current_order
                )
                payment_required = str(payment.get("status") or "").lower() in {
                    "created",
                    "pending",
                }
                if payment_required:
                    ai_action = "payment_required"
                    ai_response = (
                        f"Your total is Rs {float(payment.get('amount', 0.0)):.2f}. "
                        "A payment window is now open. Please complete payment to place "
                        "your order. Thank you for choosing QuickServe. Visit again!"
                    )
                    # The cart sync must land BEFORE the order is archived;
                    # otherwise it can re-write the archived cart afterwards
                    # (legacy race: cart reappears, order archived twice).
                    if sync_task is not None:
                        await asyncio.gather(sync_task, return_exceptions=True)
                    await self._sessions.complete_order(sid)
                    logger.info("Order finalized: payment session created for %s", sid)
            except Exception as exc:
                logger.error("Payment session creation failed: %s", exc)

        # 9. unified result
        return {
            "session_id": sid,
            "ai_response": ai_response,
            "current_order": current_order,
            "order_finalized": order_finalized,
            "language_detected": llm_result.get("language_detected", "en"),
            "ai_action": ai_action,
            "payment_required": payment_required,
            "payment": payment,
            # Legacy fields kept so existing clients keep working
            "detected_items": [],
            "order_action": "llm_managed",
            "nlu": {},
            "upsell_suggestions": [],
        }

    def _spawn(self, coro) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self._background.add(task)
        task.add_done_callback(self._background.discard)
        return task

    async def drain_background(self) -> None:
        """Wait for in-flight background syncs (used on shutdown and in tests)."""
        if self._background:
            await asyncio.gather(*list(self._background), return_exceptions=True)
