import json

import pytest

from quickserve.services.llm.parsing import (
    GENERIC_FALLBACK_REPLY,
    extract_message_content,
    fallback_order_turn,
    parse_order_turn,
    salvage_reply,
    strip_code_fences,
    try_extract_response,
)
from quickserve.services.llm.prompts import PromptBuilder, compress_menu_for_prompt


# ── streaming extraction ────────────────────────────────────────────────

def test_extract_waits_for_closing_quote():
    assert try_extract_response('{"response": "Hello there') is None
    assert try_extract_response('{"resp') is None


def test_extract_returns_text_once_complete():
    assert try_extract_response('{"response": "Hello there", "cart": [') == "Hello there"
    assert try_extract_response('{"response":"Hi"}') == "Hi"


def test_extract_handles_escapes():
    assert try_extract_response(r'{"response": "Say \"cheese\"", "cart"') == 'Say "cheese"'
    assert try_extract_response(r'{"response": "line1\nline2", "x"') == "line1\nline2"


def test_extract_ignores_quote_not_followed_by_delimiter():
    # A quote mid-sentence is not the end of the value
    assert try_extract_response('{"response": "abc" def') is None


# ── completion payloads ─────────────────────────────────────────────────

def test_extract_message_content_variants():
    assert extract_message_content({"choices": [{"message": {"content": " hi "}}]}) == "hi"
    parts = {"choices": [{"message": {"content": [{"text": "a"}, "b", {"text": ""}]}}]}
    assert extract_message_content(parts) == "ab"
    assert extract_message_content({"choices": [{"text": " legacy "}]}) == "legacy"
    assert extract_message_content({"choices": [{"message": {"content": ""}}]}) is None
    assert extract_message_content({}) is None


def test_strip_code_fences():
    assert strip_code_fences('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert strip_code_fences('```\n{"a": 1}\n```') == '{"a": 1}'
    assert strip_code_fences('  {"a": 1} ') == '{"a": 1}'


# ── turn parsing ────────────────────────────────────────────────────────

def _turn(**over):
    base = {
        "response": "Added!",
        "cart": [{"item_name": " Zinger Burger ", "quantity": 2, "unit_price": 100, "subtotal": 200}],
        "order_total": 9999,  # wrong on purpose
        "confirm_order": False,
    }
    base.update(over)
    return json.dumps(base)


def test_parse_recomputes_total_and_sanitises():
    result = parse_order_turn(_turn())
    assert result["order_total"] == 200.0  # model arithmetic ignored
    assert result["cart"][0]["item_name"] == "Zinger Burger"
    assert result["cart"][0]["modifiers"] == []
    assert result["language_detected"] == "en"
    assert result["confirm_order"] is False


def test_parse_accepts_markdown_fenced_json():
    assert parse_order_turn("```json\n" + _turn() + "\n```")["response"] == "Added!"


def test_parse_clamps_quantity_and_skips_bad_items():
    raw = _turn(cart=[{"item_name": "A", "quantity": 0, "unit_price": 5, "subtotal": 5}, "junk", 7])
    cart = parse_order_turn(raw)["cart"]
    assert len(cart) == 1 and cart[0]["quantity"] == 1


def test_parse_non_list_cart_becomes_empty():
    result = parse_order_turn(_turn(cart="oops"))
    assert result["cart"] == [] and result["order_total"] == 0.0


def test_parse_coerces_confirm_flag():
    assert parse_order_turn(_turn(confirm_order=1))["confirm_order"] is True
    assert parse_order_turn(_turn(confirm_order=0))["confirm_order"] is False


@pytest.mark.parametrize("missing", ["response", "cart", "confirm_order"])
def test_parse_requires_core_fields(missing):
    data = json.loads(_turn())
    del data[missing]
    with pytest.raises(ValueError):
        parse_order_turn(json.dumps(data))


def test_parse_rejects_non_json():
    with pytest.raises(ValueError):
        parse_order_turn("Sure! I added that for you.")


def test_fallback_turn():
    default = fallback_order_turn()
    assert default["_parse_failed"] and default["cart"] == []
    assert "trouble understanding" in default["response"]
    assert fallback_order_turn("  spoken  ")["response"] == "spoken"


# ── salvaging a reply from broken model output (legacy read raw JSON aloud) ──

TRUNCATED = (
    '{"response": "I\'ve added 2 Chicken Zinger Burgers. Anything else?", "cart": '
    '[{"item_name": "Chicken Zinger Burger", "quantity": 2, "unit_price": 169, "modifiers": [], "sub'
)


def test_truncated_json_still_speaks_the_complete_reply_not_the_json():
    turn = fallback_order_turn(TRUNCATED)
    assert turn["response"] == "I've added 2 Chicken Zinger Burgers. Anything else?"
    assert turn["_parse_failed"] is True and turn["cart"] == []        # the order is left untouched


def test_unusable_json_becomes_the_generic_apology_never_raw_json():
    for raw in ['{"cart": [{"item_na', '{"response": "unfinished', "[1, 2", '{"response": ""}']:
        reply = fallback_order_turn(raw)["response"]
        assert reply == GENERIC_FALLBACK_REPLY, raw
        assert "{" not in reply


def test_markdown_fenced_truncated_json_is_handled():
    assert salvage_reply('```json\n{"response": "Hello there", "cart": [') == "Hello there"


def test_plain_prose_answer_is_spoken_as_is():
    assert salvage_reply("Sure, one moment please.") == "Sure, one moment please."
    assert salvage_reply("   ") == GENERIC_FALLBACK_REPLY and salvage_reply(None) == GENERIC_FALLBACK_REPLY


# ── prompt builder ──────────────────────────────────────────────────────

MENU = [
    {"name": "Zinger Burger", "price": 199, "canonical_id": "zinger_burger", "extra": "dropped"},
    {"name": "Fries", "price": 99},
]


def test_compress_menu_keeps_only_name_price_id():
    assert compress_menu_for_prompt(MENU) == [
        {"name": "Zinger Burger", "price": 199, "id": "zinger_burger"},
        {"name": "Fries", "price": 99},
    ]


def test_prompt_contains_menu_and_restaurant_and_is_cached():
    builder = PromptBuilder("Test Diner")
    first = builder.build(MENU)
    assert "Test Diner" in first
    assert '{"name":"Zinger Burger","price":199,"id":"zinger_burger"}' in first
    assert "STRICT JSON ONLY" in first and '"confirm_order"' in first  # braces rendered
    assert builder.build(MENU) is first  # cache hit returns the same object
    assert builder.build(MENU + [{"name": "Cola", "price": 50}]) is not first
