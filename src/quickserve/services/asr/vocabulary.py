"""Menu vocabulary hint for speech recognition (pure functions).

Whisper is a general model: a short, unusual phrase like "Mountain Dew" or
"Mirinda" spoken on its own is easily pulled towards common English
("Continue"). Giving it the menu names as preceding context ("prompt") biases
it towards the words this restaurant actually sells.

The prompt shares Whisper's 448-token decoder window with the reply, so it has
a budget. Terms are ordered short-first: short names are the distinctive brand
words that need the help most, while long names ("Hot & Crispy Chicken
Bucket") are built from everyday words the model already knows.
"""

import re
from typing import Iterable, List

# "6 Pc Hot & Crispy Chicken" and "2 Pc Hot & Crispy Chicken" are one term
_QUANTITY_PREFIX = re.compile(r"^\s*\d+\s*(?:pc|pcs|piece|pieces)\b\.?\s*", re.IGNORECASE)


def menu_terms(names: Iterable[str]) -> List[str]:
    """Distinct, speakable terms from menu item names, shortest first."""
    seen = set()
    terms: List[str] = []
    for raw in names:
        name = _QUANTITY_PREFIX.sub("", " ".join(str(raw or "").split()))
        key = name.lower()
        if name and key not in seen:
            seen.add(key)
            terms.append(name)
    return sorted(terms, key=lambda t: (len(t), t.lower()))


def build_hint(terms: List[str]) -> str:
    """The prompt text: a plain comma-separated list, like a written menu."""
    return ", ".join(terms) + "." if terms else ""
