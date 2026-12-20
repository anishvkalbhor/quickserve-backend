"""Rule-based order engine: intent classifier + menu matcher + cart rules + replies.

One call per customer turn. It returns the complete cart (same shape as the LLM
engine), the spoken reply, whether to place the order, and a small dialogue state
(the question it just asked) that the caller stores in the session and passes back
next turn. ``handled`` is False when it did not understand; the hybrid engine then
asks the LLM instead.

Safety: placing or clearing an order only happens straight away when the
classifier is confident (``confirm_threshold``) or the customer is answering our
own "Shall I place the order?" question. Otherwise the engine asks first.
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from quickserve.services.nlu import cart as carts
from quickserve.services.nlu.classifier import DATA_DIR, IntentClassifier, load_lookup
from quickserve.services.nlu.matcher import Analysis, MenuMatcher, Mention
from quickserve.services.nlu.text import normalize

logger = logging.getLogger(__name__)

Cart = List[Dict[str, Any]]

REPEAT = "Sorry, I didn't catch that. Could you say it again?"
NOT_UNDERSTOOD = "Sorry, I didn't understand. You can order by item name, like one Zinger Burger Box."
NOT_ON_MENU = "Sorry, I couldn't find that on our menu."
ANYTHING_ELSE = "Anything else?"
MAX_WITHOUT_CHECK = 10  # larger quantities are confirmed first

YES_WORDS = {
    "yes", "yeah", "yep", "yup", "ya", "yea", "sure", "ok", "okay", "haan", "han", "ha", "haa",
    "ho", "hoy", "ji", "correct", "right", "alright", "absolutely", "definitely", "please",
    "go", "ahead", "fine", "theek", "thik", "hai", "sahi", "barobar", "of", "course", "do", "it",
    "that", "thats", "perfect", "great", "cool", "हाँ", "हां", "हो", "जी",
}
NO_WORDS = {"no", "nope", "nah", "nahi", "nahin", "nako", "na", "not", "dont", "never", "नहीं", "नको"}
FILLER = {"um", "uh", "hmm", "well", "thanks", "thank", "you", "sir", "bhai", "please", "its", "is"}

CONFIRM_PHRASES = (
    "place the order", "place my order", "place order", "confirm", "thats all", "thats it",
    "checkout", "check out", "ho gaya", "bas itna", "order kar do", "order kara", "finalize",
    "im done", "done ordering", "nothing else",
)
CLEAR_PHRASES = ("cancel my order", "cancel the order", "cancel everything", "clear", "start over",
                 "cancel the whole", "sab cancel", "sagla cancel")
PRICE_WORDS = ("price", "cost", "how much", "kitne", "kitna", "kiti", "kimmat", "rate")
TOTAL_WORDS = ("total", "bill")
REQUEST_WORDS = {"have", "want", "get", "give", "serve", "order", "sell", "chahiye", "pahije"}

REMOVE_CUES = (
    "remove", "delete", "take out", "take off", "take away", "drop", "ditch", "scratch", "lose",
    "get rid", "no more", "dont want", "do not want", "dont need", "cancel", "minus", "hata",
    "hatao", "nikal", "nikalo", "nahi chahiye", "kadhun", "kadha", "nako",
)
UPDATE_CUES = ("change", "replace", "swap", "switch", "instead", "make it", "make that", "make the",
               "update", "upgrade", "bump", "turn it", "double", "triple", "twice")
SWAP_CUES = ("replace", "swap", "switch", "instead", "change", "exchange")
MULTIPLIERS = {"double": 2, "twice": 2, "triple": 3}
# the customer states the amount they want in total, not an extra amount
SET_CUES = ("only", "just", "in total", "total", "actually", "actual", "make it", "make that",
            "instead", "sorry", "correction")
# ...or explicitly asks for more of it
MORE_CUES = ("add", "another", "more", "extra", "also", "plus", "additional", "aur", "ek aur")
MORE_AFTER_CUES = ("as well", "too", "also", "more", "bhi", "pan")
ADD_CUES = ("add", "want", "get", "give", "have", "put", "throw in", "order", "need", "take",
            "include", "bring", "another", "more", "chahiye", "de do", "dedo", "dena", "lao",
            "pahije", "dya", "aur")
INTENT_ACTION = {"add_item": "add", "remove_item": "remove", "update_item": "update",
                 "add_special_request": "modify"}
INFO_INTENTS = {"ask_price", "ask_item_details", "compare_items"}


def _has(text: str, phrases: Sequence[str]) -> bool:
    return any(re.search(rf"(?<!\w){re.escape(p)}(?!\w)", text) for p in phrases)


def join(parts: Sequence[str], last: str = "and") -> str:
    parts = [p for p in parts if p]
    if len(parts) <= 1:
        return "".join(parts)
    return f"{', '.join(parts[:-1])} {last} {parts[-1]}"


def rupees(amount: float) -> str:
    value = float(amount)
    return f"{int(value)} rupees" if value.is_integer() else f"{value:.2f} rupees"


def amount(quantity: int, name: str) -> str:
    """"one Pepsi", "2 Pepsi", "2 of the 6 Pc Hot & Crispy Chicken" (not "2 6 Pc ...")."""
    if int(quantity) == 1:
        return f"one {name}"
    if name[:1].isdigit():
        return f"{quantity} of the {name}"
    return f"{quantity} {name}"


def describe(cart: Cart) -> str:
    return join([amount(line["quantity"], line["item_name"]) for line in cart])


def summary(cart: Cart) -> str:
    return f"You have {describe(cart)}, total {rupees(carts.total(cart))}."


@dataclass
class TurnResult:
    response: str
    cart: Cart
    confirm_order: bool = False
    handled: bool = True
    intent: str = ""
    confidence: float = 0.0
    state: Dict[str, Any] = field(default_factory=dict)


@dataclass
class _Turn:
    """Working notes while one utterance is processed."""

    cart: Cart
    events: List[Tuple[str, str]] = field(default_factory=list)  # (added|removed|note, text), in order
    question: Optional[str] = None
    pending: Optional[Dict[str, Any]] = None

    @property
    def did_something(self) -> bool:
        return bool(self.events)

    def added(self, text: str) -> None:
        self.events.append(("added", text))

    def removed(self, text: str) -> None:
        self.events.append(("removed", text))

    def note(self, sentence: str) -> None:
        self.events.append(("note", sentence))

    def ask(self, question: str, pending: Dict[str, Any]) -> None:
        if self.question is None:  # one question per turn
            self.question, self.pending = question, pending

    def report(self) -> str:
        """Events in the order they happened; neighbours of one kind share a sentence."""
        parts: List[str] = []
        i = 0
        while i < len(self.events):
            kind = self.events[i][0]
            j = i
            while j < len(self.events) and self.events[j][0] == kind:
                j += 1
            texts = [t for _, t in self.events[i:j]]
            if kind == "added":
                parts.append(f"Added {join(texts)}.")
            elif kind == "removed":
                parts.append(f"Removed {join(texts)}.")
            else:
                parts.extend(texts)
            i = j
        return " ".join(parts)


class RulesEngine:
    def __init__(
        self,
        restaurant_name: str = "QuickServe",
        confirm_threshold: float = 0.7,
        min_confidence: float = 0.4,
        classifier: Optional[IntentClassifier] = None,
    ) -> None:
        self.restaurant_name = restaurant_name
        self.confirm_threshold = confirm_threshold
        self.min_confidence = min_confidence
        self.classifier = classifier
        self.matcher: Optional[MenuMatcher] = None
        self._menu_signature: Optional[Tuple] = None
        self._modifiers: List[str] = []

    @property
    def is_ready(self) -> bool:
        return self.classifier is not None and self.classifier.is_trained

    def train(self) -> None:
        """Blocking (~2 s): call from a worker thread."""
        if self.classifier is None or not self.classifier.is_trained:
            self.classifier = IntentClassifier.from_files()
        self._modifiers = load_lookup(DATA_DIR / "nlu.yml", "modifier")

    def set_menu(self, menu_items: Sequence[Dict[str, Any]]) -> None:
        signature = tuple(
            (str(i.get("name")), i.get("price"), i.get("available", True), tuple(i.get("aliases") or ()))
            for i in menu_items
        )
        if signature != self._menu_signature:
            self.matcher = MenuMatcher(menu_items, self._modifiers)
            self._menu_signature = signature

    # ── entry point ──────────────────────────────────────────────────────

    def process(
        self,
        text: str,
        cart: Optional[Cart],
        state: Optional[Dict[str, Any]],
        menu_items: Sequence[Dict[str, Any]],
        first_turn: bool = False,
    ) -> TurnResult:
        if not self.is_ready:
            raise RuntimeError("RulesEngine is not trained")
        self.set_menu(menu_items)
        work = _Turn(cart=carts.clone(cart))
        norm = normalize(text)
        if not norm:
            return TurnResult(REPEAT, work.cart, intent="empty", state=dict(state or {}))

        analysis = self.matcher.analyze(text)
        intent, confidence = self.classifier.predict(text)
        intent, confidence = self._override(norm, analysis, intent, confidence)

        pending = (state or {}).get("pending")
        result = None
        if pending:
            result = self._resume(pending, text, norm, analysis, intent, confidence, work)
        if result is None:
            result = self._route(norm, analysis, intent, confidence, work, first_turn)
        logger.info("Rules turn: intent=%s p=%.2f handled=%s%s items=%d reply=%r",
                    intent, confidence, result.handled, " (answer to our question)" if pending else "",
                    len(result.cart), result.response[:160])
        return result

    # ── understanding ────────────────────────────────────────────────────

    @staticmethod
    def _yes_no(norm: str) -> Optional[str]:
        words = norm.split()
        if not words or len(words) > 4:
            return None
        if any(w in NO_WORDS for w in words) and all(w in NO_WORDS | YES_WORDS | FILLER for w in words):
            if not (words[0] in {"no", "nahi"} and "problem" in words):
                return "deny"
        if all(w in YES_WORDS | FILLER for w in words) and any(w in YES_WORDS for w in words):
            return "affirm"
        return None

    def _override(self, norm: str, a: Analysis, intent: str, p: float) -> Tuple[str, float]:
        if not a.mentions:
            quick = self._yes_no(norm)
            if quick:
                return quick, 1.0
            if _has(norm, TOTAL_WORDS) and ("ask_price" in intent or "view_cart" in intent):
                return "view_cart", max(p, 0.9)
            # "make it 4", "change it to large": a change word plus a number/size
            if (a.loose_numbers or a.sizes) and _has(norm, UPDATE_CUES):
                return "update_item", max(p, 0.8)
        elif _has(norm, PRICE_WORDS) and not _has(norm, ADD_CUES[:3]):
            return "ask_price", max(p, 0.9)
        if "confirm_order" in intent and _has(norm, CONFIRM_PHRASES):
            p = max(p, 0.9)  # explicit wording: no need to double-check
        if intent == "clear_order" and _has(norm, CLEAR_PHRASES):
            p = max(p, 0.9)
        return intent, p

    @staticmethod
    def _is_yes(intent: str, a: Analysis) -> bool:
        return not a.mentions and intent in {"affirm", "confirm_order"}

    @staticmethod
    def _is_no(intent: str, a: Analysis) -> bool:
        return not a.mentions and intent == "deny"

    # ── answers to our own questions ─────────────────────────────────────

    def _resume(self, pending, text, norm, a, intent, p, work: _Turn) -> Optional[TurnResult]:
        kind = pending.get("type")
        cart = work.cart

        if kind == "confirm_order":
            if self._is_yes(intent, a) and cart:
                return self._confirm(work, intent, p, force=True)
            if self._is_no(intent, a):
                return self._reply("Okay. What would you like to change?", work, intent, p)
            return None

        if kind == "confirm_clear":
            if self._is_yes(intent, a) or (intent == "clear_order" and not a.mentions):
                cart.clear()
                return self._reply("Okay, I've cleared your order. What would you like instead?", work, intent, p)
            if self._is_no(intent, a):
                return self._reply("Okay, I'll keep your order. Anything else?", work, intent, p,
                                   pending={"type": "anything_else"})
            return None

        if kind == "anything_else":
            if intent == "affirm" and not a.mentions:
                return self._reply("Sure, what would you like?", work, intent, p)
            if self._is_no(intent, a) and cart:
                return self._reply(f"{summary(cart)} Shall I place the order?", work, intent, p,
                                   pending={"type": "confirm_order"})
            return None

        if kind == "confirm_quantity":
            name, qty = pending.get("item"), int(pending.get("quantity") or 1)
            item = self.matcher.item(name) if name else None
            if item and self._is_yes(intent, a):
                carts.add(cart, name, item["price"], qty, pending.get("modifiers") or [])
                return self._after_order(work, [amount(qty, name)], intent, p)
            if item and a.loose_numbers and not a.mentions:
                qty = a.loose_numbers[0][1]
                carts.add(cart, name, item["price"], qty, pending.get("modifiers") or [])
                return self._after_order(work, [amount(qty, name)], intent, p)
            if self._is_no(intent, a):
                return self._reply(f"Okay. How many {name} would you like?", work, intent, p,
                                   pending={**pending, "type": "confirm_quantity"})
            return None

        if kind == "choose":
            candidates = list(pending.get("candidates") or [])
            # a whole new order ("one Soft Serve and also a 7-Up and a Mountain Dew") is
            # handled as an order, not as a pick from the list we offered
            if len(a.mentions) > 1 or any(set(m.candidates) - set(candidates) for m in a.mentions):
                return None
            picked = self.matcher.resolve_choice(text, candidates)
            if picked is None and len(candidates) == 1 and self._is_yes(intent, a):
                picked = candidates[0]
            if picked:
                return self._finish_choice(pending, picked, a, work, intent, p)
            if self._is_no(intent, a):
                return self._reply("No problem. What else can I get you?", work, intent, p)
            if self._is_yes(intent, a):
                return self._reply(self._which(candidates), work, intent, p, pending=pending)
            return None
        return None

    def _finish_choice(self, pending, picked, a: Analysis, work: _Turn, intent, p) -> TurnResult:
        action = pending.get("action", "add")
        item = self.matcher.item(picked) or {}
        cart = work.cart
        if action == "price":
            return self._reply(f"{picked} is {rupees(item.get('price', 0))}.", work, intent, p)
        if action == "details":
            return self._reply(self._details(picked), work, intent, p)
        if action == "remove":
            n = carts.remove(cart, picked, pending.get("quantity"))
            work.removed(amount(n, picked) if pending.get("quantity") else f"the {picked}")
            return self._after_order(work, [], intent, p)
        if action == "replace":
            old = pending.get("old")
            if old and carts.replace(cart, old, picked, item.get("price", 0)):
                work.note(f"Swapped the {old} for {picked}.")
                return self._after_order(work, [], intent, p)
        qty = pending.get("quantity") or (a.loose_numbers[0][1] if a.loose_numbers else None)
        qty = qty or next((m.quantity for m in a.mentions if m.quantity), None) or 1
        if qty > MAX_WITHOUT_CHECK:
            return self._reply(f"Just to check, {qty} {picked}?", work, intent, p,
                               pending={"type": "confirm_quantity", "item": picked, "quantity": qty,
                                        "modifiers": pending.get("modifiers") or []})
        carts.add(cart, picked, item.get("price", 0), qty, pending.get("modifiers") or [])
        return self._after_order(work, [amount(qty, picked)], intent, p)

    # ── main routing ─────────────────────────────────────────────────────

    def _route(self, norm, a: Analysis, intent, p, work: _Turn, first_turn) -> TurnResult:
        parts = intent.split("+")
        cart = work.cart

        if intent in INFO_INTENTS and a.mentions:
            return self._info(intent, a, work, p)
        if intent == "ask_category_menu" or (intent == "ask_full_menu" and a.categories):
            return self._category_menu(a, work, intent, p)
        if intent == "ask_full_menu" and not a.mentions:
            return self._reply(self._full_menu(), work, intent, p)
        if intent == "ask_recommendation" and not a.mentions:
            names = self.matcher.popular(3)
            return self._reply(f"Our most popular are {join(names)}. Would you like one?", work, intent, p,
                               pending={"type": "choose", "action": "add", "candidates": names})

        ordering = parts[0] in INTENT_ACTION or bool(a.mentions)
        if ordering and (a.mentions or a.categories or a.loose_numbers or a.sizes or a.modifiers):
            self._apply_order(norm, a, intent, work)
            if work.question:
                text = f"{work.report()} {work.question}".strip()
                return self._reply(text, work, intent, p, pending=work.pending)
            if work.did_something:
                if "confirm_order" in parts or (intent == "confirm_order" and _has(norm, CONFIRM_PHRASES)):
                    return self._confirm(work, intent, p, prefix=work.report())
                if "view_cart" in parts:
                    return self._reply(f"{work.report()} {summary(cart)}".strip(), work, intent, p)
                return self._after_order(work, [], intent, p)

        if ordering and parts[0] in INTENT_ACTION and p >= self.min_confidence:
            # an order request we could not map to the menu: the LLM may know better
            return self._reply(f"{NOT_ON_MENU} What would you like?", work, intent, p, handled=False)

        if p < self.min_confidence:
            return self._reply(NOT_UNDERSTOOD, work, intent, p, handled=False)

        if intent == "view_cart" or (intent == "ask_price" and _has(norm, TOTAL_WORDS)):
            if not cart:
                return self._reply("Your order is empty. What would you like?", work, intent, p)
            return self._reply(f"{summary(cart)} Shall I place the order?", work, intent, p,
                               pending={"type": "confirm_order"})
        if "confirm_order" in parts:
            return self._confirm(work, intent, p)
        if intent == "clear_order":
            if not cart:
                return self._reply("Your order is already empty. What would you like?", work, intent, p)
            if p >= self.confirm_threshold:
                cart.clear()
                return self._reply("Okay, I've cleared your order. What would you like instead?", work, intent, p)
            return self._reply("Do you want me to cancel your whole order?", work, intent, p,
                               pending={"type": "confirm_clear"})
        if intent == "greet":
            if first_turn:
                return self._reply(f"Hi, welcome to {self.restaurant_name}! What would you like to order today?",
                                   work, intent, p)
            return self._reply("Hello! What can I get you?", work, intent, p)
        if intent == "goodbye":
            if cart:
                return self._reply(f"Before you go, {summary(cart)[0].lower()}{summary(cart)[1:]} "
                                   "Shall I place the order?", work, intent, p,
                                   pending={"type": "confirm_order"})
            return self._reply(f"Thank you for visiting {self.restaurant_name}. Have a great day!", work, intent, p)
        if intent == "affirm":
            text = "Great! What else can I get you?" if cart else "Great! What would you like to order?"
            return self._reply(text, work, intent, p)
        if intent == "deny":
            if cart:
                return self._reply("Okay. Shall I place your order?", work, intent, p,
                                   pending={"type": "confirm_order"})
            return self._reply("No problem. Let me know what you'd like.", work, intent, p)
        if intent == "out_of_scope" and p >= 0.6:
            if set(norm.split()) & REQUEST_WORDS:
                return self._reply(f"Sorry, we don't have that. {self._full_menu()}", work, intent, p)
            return self._reply("Sorry, I can only help with your food order. Would you like to hear the menu?",
                               work, intent, p)
        if intent == "add_special_request" and cart and a.modifiers:
            line = cart[-1]
            self._modify(line["item_name"], [m for _, m in a.modifiers], work)
            return self._after_order(work, [], intent, p)
        return self._reply(NOT_UNDERSTOOD, work, intent, p, handled=False)

    # ── ordering ─────────────────────────────────────────────────────────

    @staticmethod
    def _cue(text: str) -> Optional[str]:
        """The action word closest to the end of *text* (the one right before an item).

        "remove the ice cream and double the popcorn": for the popcorn the nearest
        word is "double", not "remove". Overlapping phrases prefer the longer one
        ("dont want" over "want", "take out" over "take").
        """
        best: Optional[Tuple[int, int, str]] = None
        for action, phrases in (("remove", REMOVE_CUES), ("update", UPDATE_CUES), ("add", ADD_CUES)):
            for phrase in phrases:
                for match in re.finditer(rf"(?<!\w){re.escape(phrase)}(?!\w)", text):
                    key = (match.end(), len(phrase), action)
                    if best is None or key[:2] > best[:2]:
                        best = key
        return best[2] if best else None

    @staticmethod
    def _merge_repeats(mentions: List[Mention]) -> Tuple[List[Mention], set]:
        """The same item said twice in one sentence is a self-correction:
        "one Mirinda, actually 2 Mirinda" / "add one Mirinda, make it two" -> 2 Mirinda."""
        last: Dict[str, Mention] = {}
        corrected = set()
        for m in mentions:
            if not m.resolved:
                continue
            if m.resolved in last:
                earlier = last[m.resolved]
                corrected.add(m.resolved)
                if m.quantity is None:
                    m.quantity = earlier.quantity
                m.modifiers = earlier.modifiers + [x for x in m.modifiers if x not in earlier.modifiers]
            last[m.resolved] = m
        keep = [m for m in mentions if not m.resolved or last[m.resolved] is m]
        return keep, corrected

    def _apply_order(self, norm: str, a: Analysis, intent: str, work: _Turn) -> None:
        words = a.tokens
        covered = {i for m in a.mentions for i in range(m.start, m.end)}

        def text(start: int, end: int) -> str:
            return " ".join(w for i, w in enumerate(words[start:end], start) if i not in covered)

        default = INTENT_ACTION.get(intent.split("+")[0], "add")
        mentions, corrected = self._merge_repeats(a.mentions)
        previous: Optional[str] = None
        for start, end in a.clauses():
            numbers = [n for pos, n in a.loose_numbers if start <= pos < end]
            sizes = list(a.sizes)
            if not any(start <= m.start < end for m in a.mentions):
                # no item in this clause: "make it 3", "something in desserts", "extra spicy"
                action = self._cue(text(start, end)) or previous or default
                previous = action
                # with any item in the sentence, every modifier is already attached to one
                mods = [] if a.mentions else [m for pos, m in a.modifiers if start <= pos < end]
                self._clause_without_item(action, a, numbers, mods, sizes, work)
                continue

            in_clause = [m for m in mentions if start <= m.start < end]
            distinct = [m for m in in_clause if m.resolved] or in_clause
            if len(distinct) >= 2 and _has(text(start, end), SWAP_CUES):
                previous = "update"
                self._update(words, distinct[:2], numbers, sizes, work)  # "replace X with Y"
                continue

            gap_start = start
            for idx, m in enumerate(in_clause):
                before = text(gap_start, m.start)
                stop = in_clause[idx + 1].start if idx + 1 < len(in_clause) else end
                after = text(m.end, stop)
                # Hindi/Marathi put the verb after the item: "pepsi hata do", "mirinda dya"
                action = self._cue(before) or self._cue(after) or previous or default
                previous = action
                gap_start = m.end
                self._act(action, m, before, after, m.resolved in corrected, numbers, sizes, words, work)

    def _act(self, action, m: Mention, before: str, after: str, corrected: bool,
             numbers, sizes, words, work: _Turn) -> None:
        if action == "remove":
            self._remove(m, work)
            return
        name = self._in_cart(m, work)
        factor = next((f for w, f in MULTIPLIERS.items() if _has(before, (w,))), None)
        if action == "update" and factor and name:
            qty = int(carts.find(work.cart, name)["quantity"]) * factor
            carts.set_quantity(work.cart, name, qty)
            work.note(f"You now have {amount(qty, name)}.")
            return
        if action == "update":
            self._update(words, [m], numbers, sizes, work)
            return
        if action == "modify" and name:
            self._modify(name, m.modifiers, work)
            return
        # adding something already in the cart: "add another" adds, but a restated or
        # corrected amount ("I only want two Mirinda", "1 Mirinda, actually 2") sets it
        if name and (m.quantity or corrected):
            setting = corrected or _has(before + " " + after, SET_CUES)
            more = _has(before, MORE_CUES) or _has(after, MORE_AFTER_CUES)
            if setting or not more:
                qty = m.quantity or 1
                line = carts.find(work.cart, name)
                if int(line["quantity"]) == qty and not m.modifiers:
                    work.note(f"You already have {amount(qty, name)}.")
                    return
                carts.set_quantity(work.cart, name, qty)
                if m.modifiers:
                    self._modify(name, m.modifiers, work)
                work.note(f"You now have {amount(qty, name)}.")
                return
        self._add(m, work)

    def _clause_without_item(self, action, a: Analysis, numbers, mods, sizes, work: _Turn) -> None:
        cart = work.cart
        last = cart[-1]["item_name"] if cart else None
        if action == "update" and last and numbers:
            carts.set_quantity(cart, last, numbers[0])
            work.note(f"Changed the {last} to {numbers[0]}.")
        elif action == "update" and last and sizes:
            self._resize(last, sizes[0], work)
        elif mods and last and action in {"modify", "update", "add"}:
            self._modify(last, mods, work)
        elif action == "add" and a.categories:
            names = self.matcher.in_category(a.categories[0])
            if names:
                work.ask(self._which(names), {"type": "choose", "action": "add", "candidates": names,
                                              "quantity": numbers[0] if numbers else None})

    def _in_cart(self, m: Mention, work: _Turn) -> Optional[str]:
        hits = [c for c in m.candidates if carts.find(work.cart, c)]
        return hits[0] if len(hits) == 1 else None

    def _add(self, m: Mention, work: _Turn) -> None:
        qty = m.quantity or 1
        if not m.resolved:
            work.ask(self._which(m.candidates), {"type": "choose", "action": "add", "candidates": m.candidates,
                                                 "quantity": m.quantity, "modifiers": m.modifiers})
            return
        name = m.resolved
        if qty > MAX_WITHOUT_CHECK:
            work.ask(f"Just to check, {qty} {name}?", {"type": "confirm_quantity", "item": name,
                                                       "quantity": qty, "modifiers": m.modifiers})
            return
        carts.add(work.cart, name, self.matcher.item(name)["price"], qty, m.modifiers)
        extra = f" with {join(m.modifiers)}" if m.modifiers else ""
        work.added(f"{amount(qty, name)}{extra}")

    def _remove(self, m: Mention, work: _Turn) -> None:
        hits = [c for c in m.candidates if carts.find(work.cart, c)]
        if not hits:
            work.note(f"There's no {m.resolved or m.text} in your order.")
        elif len(hits) > 1:
            work.ask(f"Which one should I remove: {join(hits, 'or')}?",
                     {"type": "choose", "action": "remove", "candidates": hits, "quantity": m.quantity})
        else:
            n = carts.remove(work.cart, hits[0], m.quantity)
            work.removed(amount(n, hits[0]) if m.quantity else f"the {hits[0]}")

    def _update(self, words, mentions: List[Mention], numbers, sizes, work: _Turn) -> None:
        cart = work.cart
        if len(mentions) >= 2:
            first, second = mentions[0], mentions[1]
            # "pepsi instead of mirinda": the item after "instead of" is the old one
            between = words[first.end:second.start]
            old, new = (second, first) if "instead" in between else (first, second)
            old_name = self._in_cart(old, work)
            if not old_name:
                work.note(f"There's no {old.resolved or old.text} in your order.")
                return
            if not new.resolved:
                work.ask(self._which(new.candidates), {"type": "choose", "action": "replace",
                                                       "candidates": new.candidates, "old": old_name})
                return
            carts.replace(cart, old_name, new.resolved, self.matcher.item(new.resolved)["price"])
            work.note(f"Swapped the {old_name} for {new.resolved}.")
            return

        m = mentions[0]
        name = self._in_cart(m, work)
        qty = m.quantity or (numbers[0] if numbers else None)
        if name is None:
            if qty or not sizes:
                self._add(Mention(m.start, m.end, m.text, m.candidates, m.kind, qty, m.modifiers), work)
                return
            work.note(f"There's no {m.resolved or m.text} in your order.")
            return
        if qty:
            carts.set_quantity(cart, name, qty)
            work.note(f"Changed the {name} to {qty}.")
        elif sizes:
            self._resize(name, sizes[0], work)
        elif m.modifiers:
            self._modify(name, m.modifiers, work)
        else:
            work.ask(f"What would you like to change about the {name}?", {"type": "anything_else"})

    def _resize(self, name: str, size: str, work: _Turn) -> None:
        variant = self.matcher.size_variant(name, size)
        if variant and variant != name:
            carts.replace(work.cart, name, variant, self.matcher.item(variant)["price"])
            work.note(f"Changed the {name} to {variant}.")
        elif variant == name:
            work.note(f"The {name} is already {size}.")
        else:
            work.note(f"Sorry, the {name} only comes in one size.")

    def _modify(self, name: str, mods: List[str], work: _Turn) -> None:
        line = carts.find(work.cart, name)
        if not line or not mods:
            return
        for mod in mods:
            if mod not in line["modifiers"]:
                line["modifiers"].append(mod)
        work.note(f"Noted {join(mods)} on the {name}.")

    # ── information ──────────────────────────────────────────────────────

    def _details(self, name: str) -> str:
        item = self.matcher.item(name) or {}
        desc = str(item.get("description") or "").strip().rstrip(".")
        price = rupees(item.get("price", 0))
        return f"{name}: {desc}. It's {price}." if desc else f"{name} is {price}."

    def _info(self, intent: str, a: Analysis, work: _Turn, p: float) -> TurnResult:
        if intent == "ask_price":
            lines = []
            for m in a.mentions[:3]:
                for name in m.candidates[:3]:
                    lines.append(f"{name} is {rupees(self.matcher.item(name)['price'])}")
            return self._reply(f"{join(lines)}.", work, intent, p)
        if intent == "compare_items" and len(a.mentions) >= 2:
            names = [m.candidates[0] for m in a.mentions[:2]]
            return self._reply(" ".join(self._details(n) for n in names), work, intent, p)
        m = a.mentions[0]
        if m.resolved:
            return self._reply(self._details(m.resolved), work, intent, p)
        return self._reply(self._which(m.candidates), work, intent, p,
                           pending={"type": "choose", "action": "details", "candidates": m.candidates})

    def _category_menu(self, a: Analysis, work: _Turn, intent: str, p: float) -> TurnResult:
        if not a.categories:
            return self._reply(self._full_menu(), work, intent, p)
        category = a.categories[0]
        names = self.matcher.in_category(category)
        if not names:
            return self._reply(f"Sorry, we don't have any {category.replace('_', ' ')}. {self._full_menu()}",
                               work, intent, p)
        label = category.replace("_", " ")
        shown = [f"{n} at {rupees(self.matcher.item(n)['price'])}" for n in names[:3]]
        more = f", plus {len(names) - 3} more" if len(names) > 3 else ""
        return self._reply(f"Our {label} include {join(shown)}{more}. Which would you like?", work, intent, p,
                           pending={"type": "choose", "action": "add", "candidates": names})

    def _full_menu(self) -> str:
        cats = [c.replace("_", " ") for c in self.matcher.categories()]
        return f"We have {join(cats)}. What would you like?"

    @staticmethod
    def _which(candidates: Sequence[str]) -> str:
        if len(candidates) <= 3:
            return f"Which one would you like: {join(list(candidates), 'or')}?"
        return f"Which one would you like? For example {join(list(candidates[:3]), 'or')}."

    # ── replies ──────────────────────────────────────────────────────────

    def _confirm(self, work: _Turn, intent: str, p: float, prefix: str = "", force: bool = False) -> TurnResult:
        cart = work.cart
        if not cart:  # "I'd like to place an order" at the start means: let's begin
            return self._reply(f"{prefix} Sure! What would you like to order?".strip(), work, intent, p)
        if force or p >= self.confirm_threshold:
            text = f"{prefix} Great, placing your order. {summary(cart)}".strip()
            return TurnResult(text, cart, confirm_order=True, intent=intent, confidence=p, state={})
        return self._reply(f"{prefix} {summary(cart)} Shall I place the order?".strip(), work, intent, p,
                           pending={"type": "confirm_order"})

    def _after_order(self, work: _Turn, added: List[str], intent: str, p: float) -> TurnResult:
        for text in added:
            work.added(text)
        text = f"{work.report()} {ANYTHING_ELSE}".strip()
        return self._reply(text, work, intent, p, pending={"type": "anything_else"})

    @staticmethod
    def _reply(text: str, work: _Turn, intent: str, p: float, pending: Optional[Dict[str, Any]] = None,
               handled: bool = True) -> TurnResult:
        state = {"pending": pending} if pending else {}
        return TurnResult(text, work.cart, handled=handled, intent=intent, confidence=p, state=state)
