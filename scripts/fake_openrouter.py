"""A tiny stand-in for OpenRouter, for offline / deterministic end-to-end tests.

    python scripts/fake_openrouter.py            # listens on 127.0.0.1:9100

Point the backend at it (the key can be any non-empty string):

    OPENROUTER_API_KEY=fake LLM_BASE_URL=http://127.0.0.1:9100/v1/chat/completions \
    LLM_MODEL=fake/model LLM_FALLBACK_MODELS= LLM_WARMUP_ENABLED=false \
    uvicorn quickserve.main:app --port 8001

It speaks the same wire format as OpenRouter (plain and SSE streaming) and
answers with the JSON turn the real prompt asks for. The "understanding" is a
few keyword rules over the Chicken Zinger Burger / Large Fries menu items, and
the cart is kept in memory, so it supports exactly one conversation at a time.
It exists to exercise the REAL ASR, TTS, WebSocket, payment and UI code without
spending LLM quota or needing an API key. It is not a model.
"""

import asyncio
import json
import re
import sys

from aiohttp import web

NUMBER_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
MENU = {
    "Chicken Zinger Burger": (169, re.compile(r"(?:(\d+|one|two|three|four|five|a|an)\s+)?(?:chicken\s+)?zinger", re.I)),
    "Large Fries": (129, re.compile(r"(?:(\d+|one|two|three|four|five|a|an)\s+)?(?:large\s+)?fries", re.I)),
}
CONFIRM = ("confirm", "that's it", "that is it", "place the order", "ready to pay")

cart: dict[str, int] = {}
turns = 0


def quantity(raw: str | None) -> int:
    if not raw:
        return 1
    return int(raw) if raw.isdigit() else NUMBER_WORDS.get(raw.lower(), 1)


def turn_for(text: str) -> dict:
    global turns
    turns += 1
    lowered = text.lower()
    said: list[str] = []

    if "start again" in lowered or "clear" in lowered:
        cart.clear()
        response = "Okay, I've cleared your order. What would you like?"
    else:
        for name, (_price, pattern) in MENU.items():
            match = pattern.search(text)
            if match:
                qty = quantity(match.group(1))
                cart[name] = cart.get(name, 0) + qty
                said.append(f"{qty} {name}")
        if said:
            response = f"Added {' and '.join(said)}. Anything else?"
        elif any(w in lowered for w in CONFIRM) and cart:
            response = "Great, confirming your order now."
        else:
            response = "Welcome to QuickServe! What would you like to order?"

    lines = [
        {
            "item_name": name,
            "quantity": qty,
            "unit_price": MENU[name][0],
            "modifiers": [],
            "subtotal": MENU[name][0] * qty,
        }
        for name, qty in cart.items()
    ]
    return {
        "response": response,
        "cart": lines,
        "order_total": sum(line["subtotal"] for line in lines),
        "currency": "INR",
        "confirm_order": bool(cart) and any(w in lowered for w in CONFIRM),
        "language_detected": "en",
    }


async def chat(request: web.Request) -> web.StreamResponse:
    body = await request.json()
    messages = body.get("messages", [])
    is_order_turn = any(m.get("role") == "system" for m in messages)
    user_text = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
    content = json.dumps(turn_for(user_text)) if is_order_turn else "Hi"
    print(f"[fake-openrouter] {'turn' if is_order_turn else 'probe'}: {user_text!r} -> {content[:110]}", flush=True)

    if not body.get("stream"):
        return web.json_response(
            {
                "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            }
        )

    response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    await response.prepare(request)
    for i in range(0, len(content), 12):
        chunk = {"choices": [{"delta": {"content": content[i : i + 12]}}]}
        await response.write(f"data: {json.dumps(chunk)}\n\n".encode())
        await asyncio.sleep(0.02)
    await response.write(b"data: [DONE]\n\n")
    return response


def main() -> None:
    app = web.Application()
    app.router.add_post("/v1/chat/completions", chat)
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 9100
    web.run_app(app, host="127.0.0.1", port=port, print=lambda *_: print(f"fake OpenRouter on :{port}", flush=True))


if __name__ == "__main__":
    main()
