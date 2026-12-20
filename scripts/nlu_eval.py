"""Measure the built-in order engine (NLU_MODE=rules|hybrid).

    python -B scripts/nlu_eval.py                       # intents only
    python -B scripts/nlu_eval.py --menu-url http://localhost:8001/api/menu

Reports, on the held-out ``services/nlu/data/unseen.yml`` (never trained on):

  * intent accuracy, strict and by first action ("add_item+view_cart" ~ "add_item")
  * risky mistakes: sentences wrongly read as "place order" / "clear order", and how many
    of those the confirm threshold still lets through without asking first
  * with a menu: how often the item named in the sentence is found by the menu matcher
    (only items that exist on the menu; unseen.yml also names items from an older menu)
"""

import argparse
import json
import re
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from quickserve.core.config import Settings  # noqa: E402
from quickserve.services.nlu.classifier import DATA_DIR, TEST_FILE, IntentClassifier, load_examples  # noqa: E402
from quickserve.services.nlu.matcher import MenuMatcher  # noqa: E402
from quickserve.services.nlu.text import normalize  # noqa: E402

DESTRUCTIVE = {"confirm_order", "clear_order"}
ITEM = re.compile(r"\[([^\]]+)\](?:\((item)\)|\{\"entity\":\"item\"[^}]*\})")


def load_menu(url: str):
    data = json.load(urllib.request.urlopen(url, timeout=10))
    menu = data.get("menu", data)
    if isinstance(menu, dict):
        return [item for items in menu.values() for item in items]
    return list(menu)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--menu-url", help="e.g. http://localhost:8001/api/menu (enables the item check)")
    parser.add_argument("--errors", type=int, default=15, help="how many misclassified examples to list")
    args = parser.parse_args()
    threshold = Settings(_env_file=None).nlu_confirm_threshold

    started = time.time()
    clf = IntentClassifier.from_files()
    print(f"trained in {time.time() - started:.1f}s on {len(clf.intents)} intents")

    texts, gold = load_examples([DATA_DIR / TEST_FILE])
    started = time.time()
    predictions = [clf.predict(t) for t in texts]
    per_ms = (time.time() - started) * 1000 / len(texts)

    strict = sum(p == g for (p, _), g in zip(predictions, gold))
    first = sum(p.split("+")[0] == g.split("+")[0] for (p, _), g in zip(predictions, gold))
    print(f"\nheld-out set: {len(texts)} sentences ({per_ms:.1f} ms each)")
    print(f"  intent accuracy        {strict / len(texts):6.1%}")
    print(f"  first-action accuracy  {first / len(texts):6.1%}")

    risky = [(t, g, p, c) for t, (p, c), g in zip(texts, predictions, gold)
             if p in DESTRUCTIVE and p.split("+")[0] not in g.split("+")]
    through = [r for r in risky if r[3] >= threshold]
    print(f"  wrongly 'place/clear order': {len(risky)}; acted on without asking "
          f"(confidence >= {threshold}): {len(through)}")
    for t, g, p, c in through:
        print(f"      {c:.2f} {g:>24s} -> {p:14s} {t!r}")

    print("\n  per intent (correct / total):")
    totals, hits = Counter(gold), Counter(g for (p, _), g in zip(predictions, gold) if p == g)
    for intent in sorted(totals):
        print(f"    {intent:26s} {hits[intent]:3d} / {totals[intent]:3d}")

    errors = [(t, g, p, c) for t, (p, c), g in zip(texts, predictions, gold) if p != g]
    if errors and args.errors:
        print(f"\n  first {min(args.errors, len(errors))} mistakes:")
        for t, g, p, c in errors[: args.errors]:
            print(f"    {c:.2f} {g:>24s} -> {p:24s} {t!r}")

    if args.menu_url:
        items = load_menu(args.menu_url)
        matcher = MenuMatcher(items)
        known = {normalize(i["name"]) for i in items}
        raw = (DATA_DIR / TEST_FILE).read_text(encoding="utf-8")
        found = checked = 0
        misses = []
        for line in raw.splitlines():
            line = line.strip()
            if not line.startswith("- "):
                continue
            plain = re.sub(r"\[([^\]]+)\](?:\([^)]*\)|\{[^}]*\})", r"\1", line[2:])
            for name, _ in ITEM.findall(line[2:]):
                if normalize(name) not in known:
                    continue  # item from an older menu
                checked += 1
                mentions = matcher.analyze(plain).mentions
                if any(name.lower() in (c.lower() for c in m.candidates) for m in mentions):
                    found += 1
                else:
                    misses.append((name, plain))
        print(f"\nmenu matcher: {found}/{checked} named menu items found ({found / max(checked, 1):.1%})")
        for name, text in misses[:10]:
            print(f"    missed {name!r} in {text!r}")


if __name__ == "__main__":
    main()
