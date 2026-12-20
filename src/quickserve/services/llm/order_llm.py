"""LLM-first order turn: transcript + history in, structured turn out."""

import json
import logging
from typing import Any, Dict, List, Optional

from quickserve.core.config import Settings
from quickserve.services.llm.client import OpenRouterClient, ResponseCallback
from quickserve.services.llm.parsing import fallback_order_turn, parse_order_turn
from quickserve.services.llm.prompts import PromptBuilder

logger = logging.getLogger(__name__)


def cart_context(cart: List[Dict[str, Any]]) -> str:
    lines = [
        {"item_name": c.get("item_name"), "quantity": c.get("quantity"),
         "unit_price": c.get("unit_price"), "modifiers": c.get("modifiers") or [],
         "subtotal": c.get("subtotal")}
        for c in cart
    ]
    return (
        "CURRENT CART (authoritative, from the order system; start from this, not from "
        "the conversation): " + json.dumps(lines, ensure_ascii=False)
    )


class OrderLLMService:
    """Builds the prompt, calls the model, parses the JSON turn.

    The model is the single source of truth for intent, cart state and order
    confirmation; it returns {response, cart, order_total, confirm_order,
    language_detected} every turn.
    """

    def __init__(self, client: OpenRouterClient, settings: Settings) -> None:
        self._client = client
        self._prompts = PromptBuilder(settings.restaurant_name)

    @property
    def is_initialized(self) -> bool:
        return self._client.is_initialized

    @property
    def model_name(self) -> str:
        return self._client.model_name

    async def initialize(self) -> None:
        await self._client.start()

    async def close(self) -> None:
        await self._client.close()

    async def generate_order_turn(
        self,
        user_message: str,
        conversation_history: List[Dict[str, Any]],
        menu_items: List[Dict[str, Any]],
        on_response_ready: Optional[ResponseCallback] = None,
        current_cart: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Run one turn.

        With *on_response_ready* the streaming API is used and the callback
        fires as soon as the reply text is available (so TTS can begin before
        the full JSON is parsed). *current_cart* (the order as stored) is given
        to the model, so it starts from the real cart even when earlier turns
        were handled by the rules engine (hybrid mode).
        """
        if not self._client.is_initialized:
            await self.initialize()  # lazy retry after a failed startup

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self._prompts.build(menu_items)}
        ]
        if current_cart:
            messages.append({"role": "system", "content": cart_context(current_cart)})
        for msg in conversation_history:  # strip Mongo timestamps
            messages.append(
                {
                    "role": str(msg.get("role", "user")),
                    "content": str(msg.get("content", "")),
                }
            )
        messages.append({"role": "user", "content": user_message})

        raw = await self._call(messages, on_response_ready)
        if not raw:
            return fallback_order_turn()

        try:
            result = parse_order_turn(raw)
        except Exception as exc:
            logger.error("LLM JSON parse failed: %s. Raw: %s", exc, raw[:300])
            return fallback_order_turn(spoken_text=raw)

        logger.info(
            "LLM turn: cart_items=%d total=%.2f confirm=%s lang=%s",
            len(result["cart"]),
            result["order_total"],
            result["confirm_order"],
            result["language_detected"],
        )
        return result

    async def _call(
        self,
        messages: List[Dict[str, Any]],
        on_response_ready: Optional[ResponseCallback],
    ) -> Optional[str]:
        if not on_response_ready:
            return await self._client.complete(messages)

        try:
            raw = await self._client.stream(messages, on_response_ready)
            if raw is None:
                logger.warning("Streaming returned nothing; falling back to standard API")
                raw = await self._client.complete(messages)
            return raw
        except Exception as exc:
            logger.warning(
                "Streaming failed (%s); falling back to standard API", type(exc).__name__
            )
            return await self._client.complete(messages)
