"""Built-in order engine: matcher, cart, dialogue rules, and its wiring (rules / hybrid)."""

import pytest

from quickserve.core.config import Settings
from quickserve.services.conversation.engines import HybridEngine, LLMEngine, RulesOrderEngine, build_engine
from quickserve.services.llm.order_llm import cart_context
from quickserve.services.nlu import cart as carts
from quickserve.services.nlu.classifier import DATA_DIR, IntentClassifier, load_examples
from quickserve.services.nlu.engine import RulesEngine, amount
from quickserve.services.nlu.matcher import MenuMatcher
from quickserve.services.nlu.text import normalize, parse_number, stem
from tests.fakes import FakeLLM, FakeMenu, FakePayment, make_services

MENU = [
    {"name": "2 Pc Hot & Crispy Chicken", "price": 179, "category": "chicken", "popular": True,
     "aliases": ["2 hot crispy", "hot and crispy chicken", "2 piece hot crispy chicken"]},
    {"name": "6 Pc Hot & Crispy Chicken", "price": 499, "category": "chicken", "popular": True,
     "aliases": ["6 hot crispy", "hot and crispy chicken"]},
    {"name": "Chicken Strips", "price": 169, "category": "chicken", "aliases": ["tenders", "strips"]},
    {"name": "Veg Zinger Burger", "price": 139, "category": "burgers", "aliases": ["zinger", "singer"]},
    {"name": "Chicken Zinger Burger", "price": 169, "category": "burgers", "aliases": ["zinger", "zinger burger"]},
    {"name": "Tandoori Zinger Burger", "price": 189, "category": "burgers", "aliases": ["zinger"]},
    {"name": "Zinger Burger Box", "price": 299, "category": "combos", "aliases": ["zinger"]},
    {"name": "French Fries", "price": 109, "category": "sides", "aliases": ["chips"]},
    {"name": "Large Fries", "price": 129, "category": "sides", "aliases": ["chips", "big fries"]},
    {"name": "Cheese Fries", "price": 149, "category": "sides", "aliases": ["chips"]},
    {"name": "Chocolate Lava Cake", "price": 99, "category": "desserts", "description": "Warm cake.",
     "aliases": ["coke", "cola"]},
    {"name": "Chocolate Sundae", "price": 99, "category": "desserts", "aliases": ["coke", "cola"]},
    {"name": "Pepsi", "price": 60, "category": "beverages", "aliases": ["pepsy"]},
    {"name": "Mirinda", "price": 60, "category": "beverages", "aliases": ["miranda"]},
    {"name": "7Up", "price": 60, "category": "beverages", "aliases": ["7 up", "seven up"]},
    {"name": "Mountain Dew", "price": 60, "category": "beverages", "aliases": ["dew", "mtn dew"]},
]


@pytest.fixture(scope="module")
def classifier():
    return IntentClassifier.from_files()


@pytest.fixture
def engine(classifier):
    eng = RulesEngine("QuickServe", classifier=classifier)
    eng.train()  # keeps the trained classifier, loads the modifier list
    return eng


@pytest.fixture(scope="module")
def matcher():
    return MenuMatcher(MENU, ["no mayo", "extra cheese", "extra spicy"])


def talk(engine, *lines, cart=None):
    """Run a conversation; returns the last TurnResult."""
    cart, state, result = list(cart or []), {}, None
    for i, line in enumerate(lines):
        result = engine.process(line, cart, state, MENU, first_turn=(i == 0 and not cart))
        cart, state = result.cart, result.state
    return result


def lines_of(result):
    return {line["item_name"]: line["quantity"] for line in result.cart}


# ── text ─────────────────────────────────────────────────────────────────

def test_normalize_and_numbers():
    assert normalize("Hot & Crispy, that's   it!") == "hot and crispy thats it"
    assert normalize("4pc") == "4 pc"
    assert stem("pepsis") == stem("pepsi") and stem("pieces") == "pc"
    assert parse_number("two") == 2 and parse_number("ek") == 1 and parse_number("don") == 2
    assert parse_number("0") is None and parse_number("500") is None and parse_number("to") is None


# ── matcher ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text, expected, qty", [
    ("one mountain dew please", ["Mountain Dew"], 1),
    ("two pepsis", ["Pepsi"], 2),
    ("pepsy", ["Pepsi"], None),                                  # alias
    ("zingar burger box", ["Zinger Burger Box"], None),          # fuzzy
    ("chicken tenders", ["Chicken Strips"], None),
    ("seven up", ["7Up"], None),
    ("a six piece hot and crispy chicken", ["6 Pc Hot & Crispy Chicken"], 1),
    ("lava cake", ["Chocolate Lava Cake"], None),                # part of a name
    ("ek pepsi chahiye", ["Pepsi"], 1),
    ("mountain dew x2", ["Mountain Dew"], 2),
])
def test_matcher_finds_items(matcher, text, expected, qty):
    mentions = matcher.analyze(text).mentions
    assert [m.candidates for m in mentions] == [expected]
    assert mentions[0].quantity == qty


def test_matcher_keeps_ambiguity_and_the_quantity(matcher):
    (m,) = matcher.analyze("I want 2 hot and crispy chicken").mentions
    assert m.quantity == 2  # a quantity, not "2 Pc": that alias is ignored
    assert m.candidates == ["2 Pc Hot & Crispy Chicken", "6 Pc Hot & Crispy Chicken"]
    (fries,) = matcher.analyze("fries").mentions
    assert fries.candidates == ["French Fries", "Large Fries", "Cheese Fries"]


def test_matcher_ignores_wrong_shared_aliases(matcher):
    # legacy menu data gives both desserts the alias "coke"
    assert matcher.analyze("a coke").mentions == []
    assert matcher.analyze("chips").mentions == []


def test_matcher_modifiers_stay_modifiers(matcher):
    (m,) = matcher.analyze("chicken zinger burger with no mayo and extra cheese").mentions
    assert m.candidates == ["Chicken Zinger Burger"] and m.modifiers == ["no mayo", "extra cheese"]


def test_matcher_resolves_choices(matcher):
    pair = ["2 Pc Hot & Crispy Chicken", "6 Pc Hot & Crispy Chicken"]
    assert matcher.resolve_choice("the 6 piece", pair) == pair[1]
    assert matcher.resolve_choice("six piece one", pair) == pair[1]
    assert matcher.resolve_choice("the first one", pair) == pair[0]
    assert matcher.resolve_choice("veg", ["Veg Zinger Burger", "Chicken Zinger Burger"]) == "Veg Zinger Burger"
    assert matcher.resolve_choice("what do you recommend", pair) is None  # "do" is not "2"


def test_size_variant(matcher):
    assert matcher.size_variant("French Fries", "large") == "Large Fries"
    assert matcher.size_variant("Pepsi", "large") is None


# ── cart ─────────────────────────────────────────────────────────────────

def test_cart_operations_use_menu_prices():
    cart = []
    carts.add(cart, "Pepsi", 60, 2)
    carts.add(cart, "Pepsi", 60, 1, ["no ice"])
    assert cart == [{"item_name": "Pepsi", "quantity": 3, "unit_price": 60.0,
                     "modifiers": ["no ice"], "subtotal": 180.0}]
    assert carts.remove(cart, "Pepsi", 1) == 1 and carts.total(cart) == 120.0
    assert carts.replace(cart, "Pepsi", "Mirinda", 60) and cart[0]["item_name"] == "Mirinda"
    assert carts.remove(cart, "Mirinda") == 2 and cart == []
    session_items = [{"name": "Pepsi", "price": 60, "quantity": 2, "modifiers": [], "subtotal": 120}]
    assert carts.from_order_items(session_items)[0]["subtotal"] == 120.0


def test_amount_reads_naturally():
    assert amount(1, "Pepsi") == "one Pepsi"
    assert amount(2, "6 Pc Hot & Crispy Chicken") == "2 of the 6 Pc Hot & Crispy Chicken"


# ── classifier ───────────────────────────────────────────────────────────

def test_training_data_loads_and_strips_entity_markup():
    texts, labels = load_examples([DATA_DIR / "nlu.yml", DATA_DIR / "extra.yml"])
    assert len(texts) > 2400 and len(set(labels)) == 24
    assert not any("](" in t or "]{" in t for t in texts)


@pytest.mark.parametrize("text, intent", [
    ("show me my cart", "view_cart"),
    ("that's all, place the order", "confirm_order"),
    ("cancel my order", "clear_order"),
    ("what do you recommend", "ask_recommendation"),
    ("bas itna hi", "confirm_order"),
])
def test_classifier_common_sentences(classifier, text, intent):
    assert classifier.predict(text)[0] == intent


def test_classifier_on_held_out_set(classifier):
    """unseen.yml is never trained on; it is deliberately unusual phrasing (slang etc.)."""
    texts, labels = load_examples([DATA_DIR / "unseen.yml"])
    correct = sum(classifier.predict(t)[0] == g for t, g in zip(texts, labels))
    assert correct / len(texts) >= 0.72  # measured 0.75; see scripts/nlu_eval.py


# ── dialogue ─────────────────────────────────────────────────────────────

def test_greet_then_order_then_confirm(engine):
    first = engine.process("hi", [], {}, MENU, first_turn=True)
    assert "welcome to QuickServe" in first.response
    r = talk(engine, "one mountain dew please", "and two pepsis")
    assert lines_of(r) == {"Mountain Dew": 1, "Pepsi": 2}
    assert r.response == "Added 2 Pepsi. Anything else?" and r.state["pending"]["type"] == "anything_else"
    done = talk(engine, "one mountain dew please", "that's all")
    assert done.confirm_order is True


def test_ambiguous_item_is_asked_then_resolved(engine):
    asked = talk(engine, "I want 2 hot and crispy chicken")
    assert asked.cart == [] and asked.response.startswith("Which one would you like")
    r = talk(engine, "I want 2 hot and crispy chicken", "the 6 piece")
    assert lines_of(r) == {"6 Pc Hot & Crispy Chicken": 2}
    assert r.response == "Added 2 of the 6 Pc Hot & Crispy Chicken. Anything else?"
    # "6 piece" names the size; it is not a quantity of six (found in a live run)
    assert lines_of(talk(engine, "I want hot and crispy chicken", "the 6 piece")) == {"6 Pc Hot & Crispy Chicken": 1}
    assert lines_of(talk(engine, "hot and crispy chicken", "two of the 6 piece")) == {"6 Pc Hot & Crispy Chicken": 2}


def test_remove_update_and_swap(engine):
    r = talk(engine, "two pepsi and a french fries", "remove one pepsi", "make the fries large",
             "replace the pepsi with mirinda")
    assert lines_of(r) == {"Large Fries": 1, "Mirinda": 1}
    r = talk(engine, "two pepsi", "make it 4")
    assert lines_of(r) == {"Pepsi": 4}
    r = talk(engine, "pepsi", "remove the fries")
    assert r.response.startswith("There's no fries in your order") and lines_of(r) == {"Pepsi": 1}


def test_compound_remove_and_add_keeps_order(engine):
    r = talk(engine, "two pepsi", "remove the pepsi and add a mirinda")
    assert lines_of(r) == {"Mirinda": 1}
    assert r.response == "Removed the Pepsi. Added one Mirinda. Anything else?"


def test_hinglish_order(engine):
    r = talk(engine, "ek pepsi chahiye", "aur do zinger burger box", "pepsi hata do")
    assert lines_of(r) == {"Zinger Burger Box": 2}
    assert talk(engine, "ek pepsi chahiye", "bas itna hi").confirm_order is True


def test_no_after_anything_else_asks_before_placing(engine):
    r = talk(engine, "one pepsi", "no")
    assert r.confirm_order is False and "Shall I place the order?" in r.response
    assert talk(engine, "one pepsi", "no", "yes").confirm_order is True
    assert talk(engine, "one pepsi", "no", "haan").confirm_order is True


def test_unsure_destructive_intents_are_asked_first(engine):
    engine.confirm_threshold = 1.01  # pretend the classifier is never sure enough
    placed = talk(engine, "one pepsi", "lock it in")
    assert placed.confirm_order is False and placed.state["pending"]["type"] == "confirm_order"
    cleared = talk(engine, "one pepsi", "cancel my order")
    assert lines_of(cleared) == {"Pepsi": 1} and cleared.state["pending"]["type"] == "confirm_clear"
    assert talk(engine, "one pepsi", "cancel my order", "yes").cart == []


def test_large_quantity_is_checked(engine):
    asked = talk(engine, "15 pepsi")
    assert asked.cart == [] and asked.response == "Just to check, 15 Pepsi?"
    assert lines_of(talk(engine, "15 pepsi", "yes")) == {"Pepsi": 15}


def test_modifiers_and_special_requests(engine):
    r = talk(engine, "chicken zinger burger with no mayo", "add extra spicy")
    assert r.cart[0]["modifiers"] == ["no mayo", "extra spicy"]
    assert r.response == "Noted extra spicy on the Chicken Zinger Burger. Anything else?"


def test_information_turns_do_not_change_the_cart(engine):
    assert talk(engine, "how much is the zinger burger box").response == "Zinger Burger Box is 299 rupees."
    menu = talk(engine, "what burgers do you have")
    assert menu.response.startswith("Our burgers include") and menu.cart == []
    assert lines_of(talk(engine, "what burgers do you have", "the tandoori one")) == {"Tandoori Zinger Burger": 1}
    cart = talk(engine, "two pepsi", "whats in my order")
    assert cart.response == "You have 2 Pepsi, total 120 rupees. Shall I place the order?"


def test_unknown_items_and_gibberish_are_not_understood(engine):
    assert talk(engine, "add a coke").handled is False
    unclear = talk(engine, "purple monkey dishwasher")
    assert unclear.handled is False and unclear.cart == []


def test_empty_cart_cannot_be_placed(engine):
    r = talk(engine, "place the order")
    assert r.confirm_order is False and r.response == "Sure! What would you like to order?"


# ── real voice session (2026-12-20), Whisper transcripts verbatim ───────

LIVE_MENU = MENU + [
    {"name": "Regular Chicken Popcorn", "price": 129, "category": "chicken"},
    {"name": "Soft Serve Ice Cream", "price": 59, "category": "desserts", "aliases": ["ice cream"]},
]


def live(engine, *lines, cart=None, state=None):
    cart, state, result = list(cart or []), dict(state or {}), None
    for line in lines:
        result = engine.process(line, cart, state, LIVE_MENU)
        cart, state = result.cart, result.state
    return result


def test_live_session_offered_choice_does_not_swallow_a_full_order(engine):
    r = live(engine,
             "Please add 6 piece Hot & Crispy Chicken, 1 regular Chicken Popcorn, 1 Chicken Strips "
             "and also suggest something in desserts.",
             "Please add one Soft Serve Ice Cream and also in Beverages I would like let's say "
             "7-Up and one Mountain Dew as well please.")
    assert lines_of(r) == {"6 Pc Hot & Crispy Chicken": 1, "Regular Chicken Popcorn": 1, "Chicken Strips": 1,
                           "Soft Serve Ice Cream": 1, "7Up": 1, "Mountain Dew": 1}


def test_live_session_each_verb_applies_to_its_own_item(engine):
    start = [{"item_name": "Soft Serve Ice Cream", "quantity": 1, "unit_price": 59.0, "modifiers": [], "subtotal": 59.0},
             {"item_name": "Regular Chicken Popcorn", "quantity": 1, "unit_price": 129.0, "modifiers": [],
              "subtotal": 129.0}]
    r = live(engine, "Do one thing, remove the Soft Serve Ice Cream and double the regular Chicken Popcorn "
                     "and also add one Mirinda. Make it two Mirinda.", cart=start)
    assert lines_of(r) == {"Regular Chicken Popcorn": 2, "Mirinda": 2}
    assert r.response == ("Removed the Soft Serve Ice Cream. You now have 2 Regular Chicken Popcorn. "
                          "Added 2 Mirinda. Anything else?")


def test_live_session_corrections_set_the_amount(engine):
    one = [{"item_name": "Mirinda", "quantity": 3, "unit_price": 60.0, "modifiers": [], "subtotal": 180.0}]
    assert lines_of(live(engine, "No, no, I only want two Mirinda, not three.", cart=one)) == {"Mirinda": 2}
    assert lines_of(live(engine, "Give me 2 regular Chicken Popcorn, 1 Mirinda, actual 2 Mirinda.")) == {
        "Regular Chicken Popcorn": 2, "Mirinda": 2}
    # restating what is already there changes nothing; asking for more still adds
    two = [{"item_name": "Pepsi", "quantity": 2, "unit_price": 60.0, "modifiers": [], "subtotal": 120.0}]
    assert live(engine, "give me 2 pepsi", cart=two).response.startswith("You already have 2 Pepsi")
    assert lines_of(live(engine, "add 2 more pepsi", cart=two)) == {"Pepsi": 4}
    assert lines_of(live(engine, "and two pepsis as well", cart=two)) == {"Pepsi": 4}


def test_live_session_starting_an_order(engine):
    assert live(engine, "I would like to place an order.").response == "Sure! What would you like to order?"


# ── engines / wiring ─────────────────────────────────────────────────────

def rules_services(engine, mode="rules", llm=None, configured=True):
    llm = llm or FakeLLM()
    built = build_engine(mode, engine, llm, llm_configured=configured)
    return make_services(menu=FakeMenu(MENU), llm=llm, payment=FakePayment(), engine=built, rules=engine), llm


def test_build_engine_modes(engine):
    llm = FakeLLM()
    assert isinstance(build_engine("llm", engine, llm, True), LLMEngine)
    assert isinstance(build_engine("rules", engine, llm, True), RulesOrderEngine)
    assert isinstance(build_engine("hybrid", engine, llm, True), HybridEngine)
    assert isinstance(build_engine("hybrid", None, llm, True), LLMEngine)  # rules disabled


async def test_rules_mode_full_turns_without_llm(engine):
    services, llm = rules_services(engine)
    conv = services.conversation
    first = await conv.process_turn("two pepsi please")
    sid = first["session_id"]
    assert first["current_order"]["total"] == 120.0 and first["order_action"] == "rules_managed"
    assert first["nlu"]["understood"] is True

    unclear = await conv.process_turn("purple monkey dishwasher", session_id=sid)
    assert unclear["ai_response"].startswith("Sorry, I didn't understand")
    assert unclear["current_order"]["total"] == 120.0 and unclear["nlu"]["understood"] is False

    done = await conv.process_turn("that's all", session_id=sid)
    assert done["order_finalized"] is True and done["payment_required"] is True
    assert done["ai_response"].startswith("Your total is Rs 120.00")
    assert llm.calls == []  # the LLM was never asked


async def test_dialogue_state_survives_between_turns(engine):
    services, _ = rules_services(engine)
    conv = services.conversation
    asked = await conv.process_turn("I want 2 hot and crispy chicken")
    await conv.drain_background()
    sid = asked["session_id"]
    stored = await services.sessions.get_session(sid)
    assert stored["dialogue_state"]["pending"]["type"] == "choose"

    picked = await conv.process_turn("the six piece", session_id=sid)
    assert [(i["name"], i["quantity"]) for i in picked["current_order"]["items"]] == [
        ("6 Pc Hot & Crispy Chicken", 2)]


async def test_rules_reply_starts_tts_early_except_when_placing(engine):
    services, _ = rules_services(engine)
    spoken = []

    async def early(text):
        spoken.append(text)

    turn = await services.conversation.process_turn("one pepsi", on_response_ready=early)
    assert spoken == ["Added one Pepsi. Anything else?"]
    await services.conversation.process_turn("thats all, place the order", session_id=turn["session_id"],
                                             on_response_ready=early)
    assert len(spoken) == 1  # the payment message replaces the reply; the caller speaks it


async def test_hybrid_asks_llm_only_when_rules_do_not_understand(engine):
    services, llm = rules_services(engine, mode="hybrid")
    conv = services.conversation
    turn = await conv.process_turn("one pepsi")
    assert llm.calls == []

    llm.result = {"response": "We don't have Coke, but Pepsi is close!", "cart": turn["current_order"]["items"] and [
        {"item_name": "Pepsi", "quantity": 1, "unit_price": 60.0, "modifiers": [], "subtotal": 60.0}],
        "order_total": 60.0, "confirm_order": False, "language_detected": "en"}
    reply = await conv.process_turn("add a coke", session_id=turn["session_id"])
    assert reply["ai_response"] == "We don't have Coke, but Pepsi is close!"
    assert reply["nlu"]["fallback"] == "llm" and reply["order_action"] == "llm_managed"
    # the LLM is told the real cart, which the rules engine built
    assert llm.calls[0]["cart"][0]["item_name"] == "Pepsi"


async def test_hybrid_without_key_or_with_failing_llm_uses_rules_reply(engine):
    services, llm = rules_services(engine, mode="hybrid", configured=False)
    reply = await services.conversation.process_turn("add a coke")
    assert reply["ai_response"].startswith("Sorry, I couldn't find that") and llm.calls == []

    services, llm = rules_services(engine, mode="hybrid")
    llm.error = RuntimeError("all free models rate limited")
    reply = await services.conversation.process_turn("add a coke")
    assert reply["ai_response"].startswith("Sorry, I couldn't find that")


def test_llm_gets_cart_context():
    text = cart_context([{"item_name": "Pepsi", "quantity": 2, "unit_price": 60, "modifiers": [], "subtotal": 120}])
    assert text.startswith("CURRENT CART") and '"Pepsi"' in text


def test_settings_default_to_hybrid():
    s = Settings(_env_file=None)
    assert s.nlu_mode == "hybrid" and s.nlu_confirm_threshold > s.nlu_min_confidence
