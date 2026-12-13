"""Pure helpers for reading OpenRouter responses. No I/O."""

import json
import re
from typing import Any, Dict, Optional


def try_extract_response(partial_json: str) -> Optional[str]:
    """Extract the ``response`` string from a partially streamed JSON object.

    Returns the text only once its closing quote has arrived, so TTS can start
    before the rest of the JSON (cart, totals) has finished streaming.
    """
    match = re.search(r'"response"\s*:\s*"', partial_json)
    if not match:
        return None

    start = match.end()
    i = start
    while i < len(partial_json):
        ch = partial_json[i]
        if ch == "\\":
            i += 2  # skip the escaped character
            continue
        if ch == '"':
            # A real closing quote is followed by ',' or '}'
            after = partial_json[i + 1:].lstrip()
            if after and after[0] in (",", "}"):
                response_raw = partial_json[start:i]
                try:
                    return json.loads(f'"{response_raw}"')
                except (json.JSONDecodeError, ValueError):
                    return response_raw.replace('\\"', '"').replace("\\n", "\n")
            return None  # not fully received yet
        i += 1
    return None  # closing quote not found yet


def extract_message_content(data: Dict[str, Any]) -> Optional[str]:
    """Pull the text out of a non-streaming chat-completion payload."""
    choice = (data.get("choices") or [{}])[0] or {}
    message = choice.get("message") or {}
    content = message.get("content")

    if isinstance(content, list):  # multi-part content
        parts = []
        for part in content:
            if isinstance(part, dict):
                text_part = part.get("text")
                if text_part:
                    parts.append(str(text_part))
            elif isinstance(part, str):
                parts.append(part)
        content = "".join(parts).strip()

    if not content and isinstance(choice.get("text"), str):
        content = choice["text"].strip()

    return content.strip() if content else None


def strip_code_fences(raw: str) -> str:
    clean = raw.strip()
    if clean.startswith("```"):
        clean = re.sub(r"^```(?:json)?\s*", "", clean)
        clean = re.sub(r"\s*```$", "", clean)
    return clean


def parse_order_turn(raw: str) -> Dict[str, Any]:
    """Parse and sanitise the model's JSON turn.

    Raises ``ValueError``/``json.JSONDecodeError`` when the payload is not a
    valid turn; the caller decides how to fall back.
    """
    result = json.loads(strip_code_fences(raw))

    for required in ("response", "cart", "confirm_order"):
        if required not in result:
            raise ValueError(f"Missing '{required}' field")

    cart = result.get("cart") or []
    if not isinstance(cart, list):
        cart = []

    sanitized = []
    for item in cart:
        if not isinstance(item, dict):
            continue
        sanitized.append(
            {
                "item_name": str(item.get("item_name", "")).strip(),
                "quantity": max(1, int(item.get("quantity", 1))),
                "unit_price": float(item.get("unit_price", 0)),
                "modifiers": item.get("modifiers") or [],
                "subtotal": float(item.get("subtotal", 0)),
            }
        )
    result["cart"] = sanitized

    # never trust the model's arithmetic
    result["order_total"] = round(sum(i["subtotal"] for i in sanitized), 2)
    result["confirm_order"] = bool(result.get("confirm_order", False))
    result.setdefault("language_detected", "en")
    return result


GENERIC_FALLBACK_REPLY = "Sorry, I'm having trouble understanding. Could you say that again?"


def salvage_reply(raw: str) -> str:
    """Best spoken reply we can recover from unparseable model output.

    - truncated/invalid JSON whose ``"response"`` text is complete -> that text
    - JSON without a usable reply -> the generic apology (never read JSON aloud)
    - plain prose (model ignored JSON mode) -> the prose itself
    """
    text = strip_code_fences((raw or "").strip())
    if not text:
        return GENERIC_FALLBACK_REPLY

    extracted = try_extract_response(text)
    if extracted and extracted.strip():
        return extracted.strip()

    if text.lstrip().startswith(("{", "[", '"response"')):
        return GENERIC_FALLBACK_REPLY
    return text


def fallback_order_turn(spoken_text: str = "") -> Dict[str, Any]:
    """Safe turn used when the LLM call or JSON parsing fails.

    The cart is left untouched (``_parse_failed``). The legacy service spoke
    the raw model output as-is, which meant a truncated JSON blob was read
    aloud to the customer; ``salvage_reply`` recovers the reply text instead.
    """
    return {
        "response": salvage_reply(spoken_text),
        "cart": [],
        "order_total": 0.0,
        "confirm_order": False,
        "language_detected": "en",
        "_parse_failed": True,
    }
