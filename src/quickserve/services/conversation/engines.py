"""Order engines: who decides the reply and the cart for a customer turn.

All engines take the same inputs and return the same turn dict
(``response``, ``cart``, ``order_total``, ``confirm_order``, ``language_detected``,
plus ``dialogue_state``, ``engine`` and ``nlu`` for the caller), so
``ConversationService`` does not care which one runs. Chosen by ``NLU_MODE``:

  rules   RulesEngine only. No network, no API key, replies in a few milliseconds.
  hybrid  RulesEngine first; the LLM only for turns it did not understand, and only
          when an OpenRouter key is configured. If the LLM fails, the rules reply is used.
  llm     LLM for every turn (the original design).
"""

import logging
from typing import Any, Awaitable, Callable, Dict, List, Optional, Protocol

from quickserve.services.nlu import cart as carts
from quickserve.services.nlu.engine import RulesEngine, TurnResult

logger = logging.getLogger(__name__)

ResponseCallback = Callable[[str], Awaitable[None]]


class OrderEngine(Protocol):
    name: str

    async def run_turn(
        self,
        *,
        user_message: str,
        history: List[Dict[str, Any]],
        menu_items: List[Dict[str, Any]],
        cart: List[Dict[str, Any]],
        state: Dict[str, Any],
        language: str = "english",
        on_response_ready: Optional[ResponseCallback] = None,
    ) -> Dict[str, Any]: ...


def _rules_turn_dict(result: TurnResult) -> Dict[str, Any]:
    return {
        "response": result.response,
        "cart": result.cart,
        "order_total": carts.total(result.cart),
        "confirm_order": result.confirm_order,
        "language_detected": "en",
        "dialogue_state": result.state,
        "engine": "rules",
        "nlu": {"intent": result.intent, "confidence": round(result.confidence, 3),
                "understood": result.handled},
    }


async def _speak_early(callback: Optional[ResponseCallback], result: Dict[str, Any]) -> None:
    """Start TTS right away, except when the order is being placed: then the reply is
    replaced by the payment message, which the caller speaks instead."""
    if callback and not result.get("confirm_order"):
        try:
            await callback(result["response"])
        except Exception as exc:
            logger.warning("on_response_ready callback error: %s", exc)


class LLMEngine:
    name = "llm"

    def __init__(self, llm) -> None:
        self._llm = llm

    async def run_turn(self, *, user_message, history, menu_items, cart, state,
                       language="english", on_response_ready=None) -> Dict[str, Any]:
        result = await self._llm.generate_order_turn(
            user_message=user_message,
            conversation_history=history,
            menu_items=menu_items,
            on_response_ready=on_response_ready,
            current_cart=cart,
        )
        result.setdefault("engine", "llm")
        result["dialogue_state"] = {}  # the LLM keeps context through the history
        return result


class RulesOrderEngine:
    name = "rules"

    def __init__(self, rules: RulesEngine) -> None:
        self.rules = rules

    def _process(self, user_message, history, menu_items, cart, state) -> TurnResult:
        return self.rules.process(user_message, cart, state, menu_items, first_turn=not history)

    async def run_turn(self, *, user_message, history, menu_items, cart, state,
                       language="english", on_response_ready=None) -> Dict[str, Any]:
        result = _rules_turn_dict(self._process(user_message, history, menu_items, cart, state))
        await _speak_early(on_response_ready, result)
        return result


class HybridEngine(RulesOrderEngine):
    name = "hybrid"

    def __init__(self, rules: RulesEngine, llm, llm_configured: bool) -> None:
        super().__init__(rules)
        self._llm_engine = LLMEngine(llm)
        self.llm_configured = llm_configured

    async def run_turn(self, *, user_message, history, menu_items, cart, state,
                       language="english", on_response_ready=None) -> Dict[str, Any]:
        rules_result: Optional[Dict[str, Any]] = None
        if self.rules.is_ready:
            rules_result = _rules_turn_dict(self._process(user_message, history, menu_items, cart, state))
            if rules_result["nlu"]["understood"] or not self.llm_configured:
                await _speak_early(on_response_ready, rules_result)
                return rules_result

        if self.llm_configured:
            try:
                result = await self._llm_engine.run_turn(
                    user_message=user_message, history=history, menu_items=menu_items, cart=cart,
                    state=state, language=language, on_response_ready=on_response_ready,
                )
                if not result.get("_parse_failed") or rules_result is None:
                    if rules_result is not None:
                        result["nlu"] = {**rules_result["nlu"], "fallback": "llm"}
                    logger.info("Hybrid: rules did not understand, LLM answered")
                    return result
            except Exception as exc:
                if rules_result is None:
                    raise
                logger.warning("Hybrid: LLM fallback failed (%s); using the rules reply", exc)

        if rules_result is None:
            raise RuntimeError("No order engine available (rules not trained, no LLM key)")
        await _speak_early(on_response_ready, rules_result)
        return rules_result


def build_engine(mode: str, rules: Optional[RulesEngine], llm, llm_configured: bool):
    if mode == "llm" or rules is None:
        return LLMEngine(llm)
    if mode == "rules":
        return RulesOrderEngine(rules)
    return HybridEngine(rules, llm, llm_configured)
