"""Copy the menu between MongoDB databases via a JSON file in the repo.

A new MongoDB Atlas database starts empty, and the backend cannot take orders
without a menu. Export the menu you have locally once, commit the file, then
load it into any database:

    # 1. local MongoDB -> seed/menu.json   (also drops known-bad aliases, see below)
    python -B scripts/menu_seed.py export

    # 2. seed/menu.json -> Atlas (or any URL); existing items with the same id are replaced
    python -B scripts/menu_seed.py import --url "mongodb+srv://USER:PASS@cluster.../"

The URL can also come from the MONGODB_URL environment variable. Collections:
``menu_items`` and ``promotions`` (sessions and orders are never copied).

Alias clean-up on export: the legacy data gives some items aliases that belong to
other things ("coke"/"cola" on both desserts, "peri peri chicken" on the fries).
Those listed in BAD_ALIASES are removed, and the removals are printed.
"""

import argparse
import os
import sys
from pathlib import Path

from bson import json_util
from pymongo import MongoClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quickserve.services.nlu.text import normalize  # noqa: E402

DEFAULT_FILE = ROOT / "seed" / "menu.json"
COLLECTIONS = ("menu_items", "promotions")
# alias -> remove it from items whose name contains this text ("" = from every item).
# Legacy data mistakes: Coke is not on the menu (it was attached to both desserts),
# and "peri peri chicken" is a chicken dish, not the fries.
BAD_ALIASES = {"coke": "", "coca cola": "", "cola": "", "colas": "", "peri peri chicken": "fries"}


def clean_aliases(items):
    """Drop the known-bad aliases listed in BAD_ALIASES; returns (item, alias) removed."""
    removed = []
    for item in items:
        name = normalize(item["name"])
        keep = []
        for alias in item.get("aliases") or []:
            key = normalize(alias)
            if key in BAD_ALIASES and BAD_ALIASES[key] in name:
                removed.append((item["name"], alias))
                continue
            keep.append(alias)
        if "aliases" in item:
            item["aliases"] = keep
    return removed


def export(args) -> None:
    client = MongoClient(args.url or os.environ.get("MONGODB_URL") or "mongodb://localhost:27017",
                         serverSelectionTimeoutMS=5000)
    db = client[args.db]
    data = {}
    for name in COLLECTIONS:
        docs = list(db[name].find({}))
        for doc in docs:
            doc.pop("_id", None)
        data[name] = docs
    if not data["menu_items"]:
        sys.exit(f"No menu items in database {args.db!r}: nothing to export")
    if not args.keep_aliases:
        for item_name, alias in clean_aliases(data["menu_items"]):
            print(f"  removed alias {alias!r} from {item_name!r}")
    Path(args.file).parent.mkdir(parents=True, exist_ok=True)
    Path(args.file).write_text(json_util.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"exported {len(data['menu_items'])} menu items, {len(data['promotions'])} promotions -> {args.file}")


def import_(args) -> None:
    url = args.url or os.environ.get("MONGODB_URL")
    if not url:
        sys.exit("Give --url or set MONGODB_URL (the target database)")
    data = json_util.loads(Path(args.file).read_text(encoding="utf-8"))
    client = MongoClient(url, serverSelectionTimeoutMS=10000)
    db = client[args.db]
    for doc in data["menu_items"]:
        db.menu_items.replace_one({"id": doc["id"]}, doc, upsert=True)
    for doc in data.get("promotions") or []:
        key = {"name": doc["name"]} if "name" in doc else doc
        db.promotions.replace_one(key, doc, upsert=True)
    # make running backends reload the menu on their next start
    db.menu_cache.update_one({"_id": "active_menu"}, {"$inc": {"version": 1}}, upsert=True)
    print(f"imported {len(data['menu_items'])} menu items, {len(data.get('promotions') or [])} promotions "
          f"into database {args.db!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["export", "import"])
    parser.add_argument("--url", help="MongoDB URL (default: MONGODB_URL, or localhost for export)")
    parser.add_argument("--db", default=os.environ.get("MONGODB_DB_NAME", "quickserve"))
    parser.add_argument("--file", default=str(DEFAULT_FILE))
    parser.add_argument("--keep-aliases", action="store_true", help="export aliases unchanged")
    args = parser.parse_args()
    export(args) if args.action == "export" else import_(args)


if __name__ == "__main__":
    main()
