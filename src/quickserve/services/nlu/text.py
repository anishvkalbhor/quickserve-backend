"""Text normalisation shared by the intent classifier and the menu matcher."""

import re
from typing import List, Optional

_AMP = re.compile(r"\s*&\s*")
_NON_WORD = re.compile(r"[^\w\s]", re.UNICODE)
_SPACES = re.compile(r"\s+")
# "2pc", "4pcs" -> "2 pc"; "x2" stays a token
_DIGIT_WORD = re.compile(r"(\d+)(pc|pcs|piece|pieces)\b")


def normalize(text: str) -> str:
    """Lower-case, '&' -> 'and', punctuation removed (apostrophes dropped: "that's" -> "thats")."""
    value = (text or "").lower().replace("’", "'").replace("'", "")
    value = _AMP.sub(" and ", value)
    value = value.replace("-", " ").replace("_", " ")
    value = _NON_WORD.sub(" ", value)
    value = _DIGIT_WORD.sub(r"\1 \2", value)
    return _SPACES.sub(" ", value).strip()


def tokens(text: str) -> List[str]:
    return normalize(text).split()


_STEM_EXCEPTIONS = {"less", "glass", "plus", "this", "yes", "has", "was", "is", "us", "its", "pcs"}


def stem(token: str) -> str:
    """Very light plural folding so "pepsis" == "pepsi", "wings" == "wing", "pcs" == "pc"."""
    if token == "pcs" or token == "pieces":
        return "pc"
    if token == "piece":
        return "pc"
    if token in _STEM_EXCEPTIONS or len(token) <= 3 or token.isdigit():
        return token
    if token.endswith("ies") and len(token) > 4:
        return token  # "fries", "pastries": keep (consistent on both sides)
    if token.endswith("es") and token[-3] in "sxz":
        return token[:-2]
    if token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


# Quantities. Hindi/Marathi words that are also English words ("do") are only
# read as numbers right before a menu item (the matcher enforces that).
NUMBER_WORDS = {
    "a": 1, "an": 1, "one": 1, "single": 1, "two": 2, "couple": 2, "pair": 2,
    "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "dozen": 12, "fifteen": 15, "twenty": 20,
    # Hindi
    "ek": 1, "do": 2, "teen": 3, "char": 4, "chaar": 4, "paanch": 5, "panch": 5,
    "chhe": 6, "che": 6, "saat": 7, "aath": 8, "nau": 9, "das": 10,
    # Marathi
    "don": 2, "pach": 5, "saha": 6, "daha": 10,
    # Devanagari
    "एक": 1, "दो": 2, "दोन": 2, "तीन": 3, "चार": 4, "पांच": 5, "पाच": 5,
    # Whisper sometimes writes these
    "to": None, "too": None, "for": None,  # never numbers: listed so callers can skip them
}
MAX_QUANTITY = 50


def parse_number(token: str) -> Optional[int]:
    if token.isdigit():
        value = int(token)
        return value if 0 < value <= MAX_QUANTITY else None
    value = NUMBER_WORDS.get(token)
    return value if isinstance(value, int) else None
