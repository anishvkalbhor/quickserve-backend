"""List OpenRouter models, to pick LLM_MODEL / LLM_FALLBACK_MODELS.

    python scripts/list_openrouter_models.py            # free models that can return JSON
    python scripts/list_openrouter_models.py --all-free # every free model
    python scripts/list_openrouter_models.py --check openai/gpt-oss-120b:free some/other:free

Uses OpenRouter's public model list (no API key needed). Free models are
retired and renamed often, so re-run this when the app reports
"No usable OpenRouter model".
"""

import argparse
import json
import sys
import urllib.request

URL = "https://openrouter.ai/api/v1/models"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--all-free", action="store_true", help="include free models without JSON-output support")
    p.add_argument("--check", nargs="+", metavar="MODEL", help="report whether these model ids exist")
    p.add_argument("--min-context", type=int, default=16000)
    args = p.parse_args()

    models = {m["id"]: m for m in json.load(urllib.request.urlopen(URL, timeout=30))["data"]}

    if args.check:
        missing = 0
        for model_id in args.check:
            ok = model_id in models
            missing += not ok
            print(f"{'EXISTS ' if ok else 'MISSING'} {model_id}")
        return 1 if missing else 0

    rows = []
    for model_id, m in models.items():
        if not model_id.endswith(":free"):
            continue
        params = m.get("supported_parameters") or []
        json_ok = "response_format" in params or "structured_outputs" in params
        if (json_ok or args.all_free) and (m.get("context_length") or 0) >= args.min_context:
            rows.append((m.get("context_length") or 0, model_id, json_ok))

    print(f"{len(models)} models total; showing free models"
          f"{'' if args.all_free else ' with JSON output'} (context >= {args.min_context}):\n")
    for ctx, model_id, json_ok in sorted(rows, reverse=True):
        print(f"  {ctx:>8}  {model_id}{'' if json_ok else '   (no JSON mode)'}")
    print("\nThe app needs JSON output (it asks for response_format=json_object).")
    print("Set e.g.  LLM_MODEL=<first>  LLM_FALLBACK_MODELS=<second>,<third>")
    return 0


if __name__ == "__main__":
    sys.exit(main())
