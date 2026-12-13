"""Transcribe audio files with the configured ASR backend (no server needed).

    set PYTHONPATH=src
    set WHISPER_MODEL_DIR=D:\\path\\to\\whisper_merged
    python scripts/transcribe_file.py sample1.wav sample2.mp3 [--language hindi] [--json]

Useful for checking the model loads, measuring latency, and comparing engines
on the same audio. Needs ``requirements/ml.txt`` for ``local_whisper``.
"""

import argparse
import asyncio
import json
import sys
import time

from quickserve.core.config import get_settings
from quickserve.services.asr.factory import build_asr


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("files", nargs="+")
    parser.add_argument("--language", default="english", help="english | hindi | marathi")
    parser.add_argument("--json", action="store_true", help="print machine-readable results")
    args = parser.parse_args()

    asr = build_asr(get_settings())
    if asr is None:
        print("ASR_BACKEND is 'none'; nothing to run.", file=sys.stderr)
        return 2

    started = time.perf_counter()
    if not await asr.initialize():
        print("ASR failed to initialise; see the log above.", file=sys.stderr)
        return 1
    load_seconds = time.perf_counter() - started

    results = []
    for path in args.files:
        t0 = time.perf_counter()
        result = await asr.transcribe(path, args.language)
        results.append({"file": path, "seconds": round(time.perf_counter() - t0, 2), **result.to_dict()})

    if args.json:
        print(json.dumps({"load_seconds": round(load_seconds, 1), "info": asr.info(), "results": results},
                         ensure_ascii=False, indent=2))
    else:
        print(f"loaded in {load_seconds:.1f}s on {asr.info().get('device')}")
        for r in results:
            print(f"{r['file']}  ({r['seconds']}s)  [{r['language']}]  {r['text']!r}")

    await asr.close()
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
