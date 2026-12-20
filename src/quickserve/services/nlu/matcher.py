"""Find menu items, quantities, modifiers and categories in a sentence.

Every spoken phrase is matched against keys built from the menu, strongest first:

  4  full name           "chicken zinger burger"
  3  name without count  "hot and crispy chicken"   (from "6 Pc Hot & Crispy Chicken")
  2  alias               "dew", "tenders"            (the menu's ``aliases``)
  1  part of a name      "fries", "lava cake"

The longest phrase wins, and for one phrase only the strongest kind counts. When
several items share it ("fries", "zinger") all of them are returned, so the
engine can ask which one instead of guessing. Near-misses ("zingar burger box",
"pepsy") are caught with a fuzzy comparison against names and aliases.

Aliases are menu data and some are wrong (legacy data gives the desserts the
alias "coke"); an alias shared by several items that has nothing in common with
an item's name is ignored for that item.
"""

import difflib
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from quickserve.services.nlu.text import NUMBER_WORDS, normalize, parse_number, stem

KIND_NAME, KIND_CORE, KIND_ALIAS, KIND_PART = 4, 3, 2, 1

# words that mean nothing on their own in a dish name
GENERIC = {
    "chicken", "and", "pc", "large", "regular", "classic", "box", "veg", "hot", "the",
    "with", "of", "double", "pro", "meal", "bucket", "in", "one", "all", "small",
    "medium", "big",
}
# never the start of a menu phrase
STOPWORDS = {
    "a", "an", "the", "and", "i", "to", "for", "of", "me", "my", "please", "some", "want",
    "with", "can", "get", "give", "have", "add", "it", "is", "do", "you", "one", "also",
    "then", "plus", "more", "remove", "make", "change", "that", "this", "its", "thats",
    "no", "not", "dont", "would", "like", "id", "ill", "im", "we", "us", "on", "in",
    "your", "what", "how", "much", "price", "be", "will", "just", "only", "too", "very",
    "aur", "ek", "bhi", "ani", "pan", "mala", "mujhe", "chahiye", "pahije", "dena", "de",
}
CONJUNCTIONS = {"and", "then", "also", "plus", "aur", "ani", "but", "or", "phir", "mag"}
SIZE_WORDS = {"large", "regular", "small", "medium", "big", "bigger", "smaller"}
SIZE_ALIASES = {"big": "large", "bigger": "large", "smaller": "regular", "small": "regular", "medium": "regular"}

CATEGORY_WORDS = {
    "burger": "burgers", "burgers": "burgers",
    "chicken": "chicken",
    "combo": "combos", "combos": "combos", "meal": "combos", "meals": "combos",
    "box": "combos", "boxes": "combos", "bucket": "combos", "buckets": "combos",
    "side": "sides", "sides": "sides", "snack": "sides", "snacks": "sides",
    "rice": "rice_bowls", "bowl": "rice_bowls", "bowls": "rice_bowls",
    "dessert": "desserts", "desserts": "desserts", "sweet": "desserts", "sweets": "desserts",
    "drink": "beverages", "drinks": "beverages", "beverage": "beverages",
    "beverages": "beverages", "soda": "beverages", "cold": "beverages",
}

CATEGORY_STEMS = {stem(w) for w in CATEGORY_WORDS}

MODIFIER_LEADS ={"no", "without", "extra", "less", "more", "light", "double", "not"}
DEFAULT_MODIFIERS = (
    "extra spicy", "less spicy", "not spicy", "very spicy", "mild", "no mayo", "no onions",
    "no onion", "extra sauce", "extra cheese", "no cheese", "no ice", "less ice", "extra ice",
    "less salt", "no salt", "extra crispy", "no ketchup", "extra ketchup", "no pickles",
)

FUZZY_MIN = 0.85


@dataclass
class Mention:
    start: int
    end: int
    text: str
    candidates: List[str]          # menu item names, menu order
    kind: int
    quantity: Optional[int] = None
    modifiers: List[str] = field(default_factory=list)

    @property
    def resolved(self) -> Optional[str]:
        return self.candidates[0] if len(self.candidates) == 1 else None


@dataclass
class Analysis:
    tokens: List[str]
    mentions: List[Mention]
    modifiers: List[Tuple[int, str]]           # (token position, modifier)
    categories: List[str]
    loose_numbers: List[Tuple[int, int]]       # (position, value) not tied to an item
    sizes: List[str]

    def clauses(self) -> List[Tuple[int, int]]:
        """Token ranges split at conjunctions that are not inside an item name."""
        inside = {i for m in self.mentions for i in range(m.start, m.end)}
        bounds, start = [], 0
        for i, tok in enumerate(self.tokens):
            if tok in CONJUNCTIONS and i not in inside:
                if i > start:
                    bounds.append((start, i))
                start = i + 1
        if start < len(self.tokens):
            bounds.append((start, len(self.tokens)))
        return bounds


def _stems(words: Iterable[str]) -> Tuple[str, ...]:
    return tuple(stem(w) for w in words)


def _match_stream(words: Sequence[str]) -> List[str]:
    """Stems with number words before "pc" written as digits ("two piece" -> "2 pc")."""
    out = []
    for i, w in enumerate(words):
        nxt = stem(words[i + 1]) if i + 1 < len(words) else ""
        value = NUMBER_WORDS.get(w)
        if isinstance(value, int) and nxt == "pc" and w not in {"a", "an", "do"}:
            out.append(str(value))
        elif w in {"seven"} and nxt == "up":
            out.append("7")
        else:
            out.append(stem(w))
    return out


def _similar(a: str, b: str) -> bool:
    return a == b or difflib.SequenceMatcher(None, a, b).ratio() >= 0.8


class MenuMatcher:
    def __init__(self, menu_items: Sequence[Dict[str, Any]], modifiers: Iterable[str] = ()) -> None:
        self.items: Dict[str, Dict[str, Any]] = {}
        self._order: Dict[str, int] = {}
        for item in menu_items:
            name = str(item.get("name") or "").strip()
            if name and name not in self.items and item.get("available", True) is not False:
                self._order[name] = len(self._order)
                self.items[name] = dict(item)
        self._index: Dict[Tuple[str, ...], Dict[str, int]] = {}
        self._name_tokens: Dict[str, Tuple[str, ...]] = {}
        self._build()
        self._fuzzy: Dict[int, List[Tuple[str, Tuple[str, ...]]]] = {}
        for key, entries in self._index.items():
            if max(entries.values()) >= KIND_ALIAS:
                self._fuzzy.setdefault(len(key), []).append((" ".join(key), key))
        self._max_len = max((len(k) for k in self._index), default=1)
        mods = {normalize(m) for m in list(modifiers) + list(DEFAULT_MODIFIERS) if normalize(m)}
        # one-word "modifiers" in the Rasa list ("crispy", "fresh", "plain") clash with
        # ordinary speech and dish names; keep the explicit ones only
        self._modifiers = sorted(
            (tuple(m.split()) for m in mods if len(m.split()) > 1 or m in {"mild", "plain"}),
            key=len, reverse=True,
        )

    # ── index ────────────────────────────────────────────────────────────

    def _add(self, key: Tuple[str, ...], name: str, kind: int) -> None:
        if not key:
            return
        entry = self._index.setdefault(key, {})
        entry[name] = max(kind, entry.get(name, 0))

    def _build(self) -> None:
        word_freq: Dict[str, int] = {}
        for name in self.items:
            for tok in set(_stems(normalize(name).split())):
                word_freq[tok] = word_freq.get(tok, 0) + 1

        alias_owners: Dict[Tuple[str, ...], Set[str]] = {}
        for name, item in self.items.items():
            for alias in item.get("aliases") or []:
                alias_owners.setdefault(_stems(normalize(str(alias)).split()), set()).add(name)

        for name, item in self.items.items():
            words = normalize(name).split()
            key = _stems(words)
            self._name_tokens[name] = key
            self._add(key, name, KIND_NAME)
            self._add(tuple(t for t in key if t != "and"), name, KIND_NAME)
            if len(key) > 2 and key[0].isdigit() and key[1] == "pc":
                core = key[2:]
                self._add(core, name, KIND_CORE)
                self._add(tuple(t for t in core if t != "and"), name, KIND_CORE)

            for alias in item.get("aliases") or []:
                akey = _stems(normalize(str(alias)).split())
                if not akey or not self._alias_ok(akey, key, alias_owners.get(akey, set())):
                    continue
                self._add(akey, name, KIND_ALIAS)

            # parts of the name: "fries", "lava cake", "strips bucket"
            for i in range(len(key)):
                for j in range(i + 1, len(key) + 1):
                    part = key[i:j]
                    if part == key or all(t in GENERIC or t.isdigit() for t in part):
                        continue
                    if part[0] in {"and", "pc"} or part[-1] in {"and"}:
                        continue
                    if len(part) == 1:
                        tok = part[0]
                        # "burger" alone is the category (asked as "which burger?")
                        if len(tok) < 4 or word_freq.get(tok, 0) > 4 or tok in CATEGORY_STEMS:
                            continue
                    self._add(part, name, KIND_PART)

    @staticmethod
    def _alias_ok(alias: Tuple[str, ...], name: Tuple[str, ...], owners: Set[str]) -> bool:
        # a leading bare number is the customer's quantity, not part of the dish
        # ("2 hot crispy" -> two of something), unless it is "N pc" or the name ("7 up")
        if alias[0].isdigit():
            pc = len(alias) > 1 and alias[1] == "pc"
            spelled = len(alias) > 1 and alias[0] + alias[1] == name[0]
            if not (pc or spelled):
                return False
        if len(owners) > 1:
            related = any(_similar(a, n) for a in alias for n in name if len(a) > 2)
            if not related:
                return False
        return True

    # ── matching ─────────────────────────────────────────────────────────

    def _best(self, key: Tuple[str, ...]) -> Tuple[int, List[str]]:
        entries = self._index.get(key)
        if not entries:
            return 0, []
        top = max(entries.values())
        names = sorted((n for n, k in entries.items() if k == top), key=self._order.__getitem__)
        return top, names

    def _fuzzy_match(self, span: Tuple[str, ...]) -> Optional[Tuple[str, ...]]:
        text = " ".join(span)
        if len(text) < 4 or span[0] in STOPWORDS or span[-1] in STOPWORDS:
            return None
        best, best_key = FUZZY_MIN, None
        for candidate, key in self._fuzzy.get(len(span), []):
            # every word must resemble its counterpart: "drop chicken rice bowl" is not
            # "popcorn chicken rice bowl", even though the strings are close overall
            if any(difflib.SequenceMatcher(None, a, b).ratio() < 0.6 for a, b in zip(span, key)):
                continue
            matcher = difflib.SequenceMatcher(None, text, candidate)
            if matcher.real_quick_ratio() < best or matcher.quick_ratio() < best:
                continue
            ratio = matcher.ratio()
            if ratio > best or (ratio == best and best_key is None):
                best, best_key = ratio, key
        return best_key

    def analyze(self, text: str) -> Analysis:
        words = normalize(text).split()
        stream = _match_stream(words)
        mentions: List[Mention] = []
        i = 0
        while i < len(stream):
            if stream[i] in STOPWORDS and stream[i] not in self._index:
                i += 1
                continue
            found = None
            for length in range(min(self._max_len, len(stream) - i), 0, -1):
                kind, names = self._best(tuple(stream[i:i + length]))
                if names:
                    found = (length, kind, names)
                    break
            exact_len = found[0] if found else 0
            for length in range(min(4, len(stream) - i), exact_len, -1):
                key = self._fuzzy_match(tuple(stream[i:i + length]))
                if key:
                    kind, names = self._best(key)
                    found = (length, kind, names)
                    break
            if found and found[1] <= KIND_PART and i > 0 and words[i - 1] in MODIFIER_LEADS:
                found = None  # "extra cheese" is a modifier, not Cheese Fries
            if found:
                length, kind, names = found
                mentions.append(Mention(i, i + length, " ".join(words[i:i + length]), names, kind))
                i += length
            else:
                i += 1

        covered = {p for m in mentions for p in range(m.start, m.end)}
        used: Set[int] = set()
        for m in mentions:
            m.quantity = self._quantity_before(words, m.start, covered, used)
            if m.quantity is None:
                m.quantity = self._quantity_after(words, m.end, covered, used)

        modifiers = self._find_modifiers(words, covered)
        for pos, _ in modifiers:
            used.update(range(pos, pos + 2))
        self._attach_modifiers(mentions, modifiers)

        # numbers not tied to an item ("make it 3", "change pepsi to 2"); "a"/"an" and the
        # verb "do" are only quantities right before an item
        # "the 4 piece" is a size, not four of something
        loose = [
            (p, n) for p, w in enumerate(words)
            if p not in covered and p not in used and w not in {"a", "an", "do"}
            and (n := parse_number(w)) is not None
            and not (p + 1 < len(words) and stem(words[p + 1]) == "pc")
        ]
        categories = []
        for p, w in enumerate(words):
            cat = CATEGORY_WORDS.get(w)
            if cat and p not in covered and cat not in categories:
                if w == "cold" and (p + 1 >= len(words) or words[p + 1] not in {"drink", "drinks"}):
                    continue
                categories.append(cat)
        sizes = [SIZE_ALIASES.get(w, w) for p, w in enumerate(words) if w in SIZE_WORDS and p not in covered]
        return Analysis(words, mentions, modifiers, categories, loose, sizes)

    @staticmethod
    def _quantity_before(words, start, covered, used) -> Optional[int]:
        # "2 pepsi", "two of the pepsi", "ek pepsi", "a pepsi"
        p = start - 1
        while p >= 0 and words[p] in {"of", "the", "more", "x"} and p not in covered:
            p -= 1
        if p >= 0 and p not in covered:
            value = parse_number(words[p])
            if value is not None:
                used.add(p)
                return value
        return None

    @staticmethod
    def _quantity_after(words, end, covered, used) -> Optional[int]:
        # "pepsi x2", "pepsi times 2", "pepsi 2" (only when the number ends the clause)
        p = end
        if p < len(words) and p not in covered and re.fullmatch(r"x\d+", words[p]):
            used.add(p)
            return parse_number(words[p][1:])
        if p < len(words) and words[p] in {"x", "times"}:
            p += 1
        if p < len(words) and p not in covered and words[p].isdigit():
            nxt = words[p + 1] if p + 1 < len(words) else ""
            if not nxt or nxt in CONJUNCTIONS or nxt == "please":
                used.add(p)
                return parse_number(words[p])
        return None

    def _find_modifiers(self, words, covered) -> List[Tuple[int, str]]:
        found: List[Tuple[int, str]] = []
        p = 0
        while p < len(words):
            if p in covered:
                p += 1
                continue
            hit = None
            for phrase in self._modifiers:
                n = len(phrase)
                if tuple(words[p:p + n]) == phrase and not covered.intersection(range(p, p + n)):
                    hit = (p, " ".join(phrase), n)
                    break
            if hit is None and words[p] in MODIFIER_LEADS and p + 1 < len(words):
                nxt = words[p + 1]
                if (p + 1) not in covered and nxt not in STOPWORDS and parse_number(nxt) is None \
                        and not (words[p] == "not" and nxt not in {"spicy", "too"}):
                    hit = (p, f"{words[p]} {nxt}", 2)
            if hit:
                found.append((hit[0], hit[1]))
                p += hit[2]
            else:
                p += 1
        return found

    @staticmethod
    def _attach_modifiers(mentions: List[Mention], modifiers: List[Tuple[int, str]]) -> None:
        """Each modifier goes to the nearest item before it, else the next one after it."""
        for pos, mod in modifiers:
            before = [m for m in mentions if m.end <= pos]
            after = [m for m in mentions if m.start > pos]
            target = before[-1] if before else (after[0] if after else None)
            if target is not None and mod not in target.modifiers:
                target.modifiers.append(mod)

    # ── helpers for the engine ───────────────────────────────────────────

    def item(self, name: str) -> Optional[Dict[str, Any]]:
        return self.items.get(name)

    def in_category(self, category: str) -> List[str]:
        return [n for n, it in self.items.items() if it.get("category") == category]

    def categories(self) -> List[str]:
        seen: List[str] = []
        for item in self.items.values():
            cat = item.get("category")
            if cat and cat not in seen:
                seen.append(cat)
        return seen

    def popular(self, limit: int = 3) -> List[str]:
        names = [n for n, it in self.items.items() if it.get("popular")]
        return (names or list(self.items))[:limit]

    def size_variant(self, name: str, size: str) -> Optional[str]:
        """"French Fries" + large -> "Large Fries"; "Regular Chicken Popcorn" -> "Large ..."."""
        tokens = self._name_tokens.get(name, ())
        if size in tokens:
            return name
        base = [t for t in tokens if t not in SIZE_WORDS]
        best = None
        for other, otokens in self._name_tokens.items():
            if other == name or size not in otokens:
                continue
            rest = [t for t in otokens if t not in SIZE_WORDS]
            if rest == base:
                return other
            if base and rest and rest[-1] == base[-1] and best is None:
                best = other  # same kind of dish ("... fries")
        return best

    def resolve_choice(self, text: str, candidates: Sequence[str]) -> Optional[str]:
        """Which of *candidates* did the customer pick? ("the 8 piece", "veg", "second one")."""
        if not candidates:
            return None
        analysis = self.analyze(text)
        for m in analysis.mentions:
            picked = [c for c in m.candidates if c in candidates]
            if len(picked) == 1:
                return picked[0]
        words = analysis.tokens
        ordinals = {"first": 0, "1st": 0, "pehla": 0, "pahila": 0, "second": 1, "2nd": 1,
                    "dusra": 1, "dusri": 1, "third": 2, "3rd": 2, "teesra": 2, "last": -1}
        for w in words:
            if w in ordinals:
                idx = ordinals[w]
                if -len(candidates) <= idx < len(candidates):
                    return candidates[idx]
        numbers = [
            (str(n), i + 1 < len(words) and stem(words[i + 1]) == "pc")
            for i, w in enumerate(words)
            if (n := parse_number(w)) is not None and w not in {"a", "an", "do", "one"}
        ]
        # "two of the 6 piece": the number before "piece" picks; the other is a quantity
        pieces = {n for n, before_pc in numbers if before_pc}
        said = set(_match_stream(words)) - STOPWORDS - {n for n, _ in numbers}
        said |= pieces or {n for n, _ in numbers}
        scores = []
        for c in candidates:
            own = set(self._name_tokens.get(c, ()))
            others = set().union(*(set(self._name_tokens.get(o, ())) for o in candidates if o != c))
            scores.append((len((own - others) & said), c))
        scores.sort(reverse=True)
        if scores[0][0] > 0 and (len(scores) == 1 or scores[0][0] > scores[1][0]):
            return scores[0][1]
        return None
