"""A/B-test speech-recognition settings on recorded utterances.

    set PYTHONPATH=src
    python scripts/asr_compare.py D:\\asr-samples                 # a folder (e.g. ASR_DEBUG_DIR)
    python scripts/asr_compare.py a.wav b.wav --variants legacy,hint

For every audio file it runs each variant and prints what was heard. The
expected text comes from a JSON sidecar next to the file (field "expected",
which you fill in for samples captured by ASR_DEBUG_DIR); with it, each
variant gets a word-accuracy score and a total.

Variants:
  legacy     trim 20 dB, no menu hint, no speech gate (the old backend's behaviour)
  soft-trim  trim 40 dB, no menu hint, no gate
  hint       trim 40 dB + menu vocabulary hint, no gate
  new        trim 40 dB + menu hint + speech gate (the new defaults)

Each line also shows how much speech the speech detector found (speech=...). For clips
with an empty "expected" (noise), the right answer is an empty transcript.

The model loads once, on the GPU if available. To force the CPU while the app is
using the GPU: cmd `set CUDA_VISIBLE_DEVICES=-1`, PowerShell `$env:CUDA_VISIBLE_DEVICES="-1"`
(an empty value in PowerShell deletes the variable). The menu comes from a running
backend (--menu-url).
"""

import argparse
import difflib
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from quickserve.core.config import get_settings  # noqa: E402
from quickserve.services.asr.local_whisper import LocalWhisperASR  # noqa: E402
from quickserve.services.asr.vocabulary import menu_terms  # noqa: E402

VARIANTS = {
    "legacy": {"trim_top_db": 20, "use_hint": False, "speech_gate": False},
    "soft-trim": {"trim_top_db": 40, "use_hint": False, "speech_gate": False},
    "hint": {"trim_top_db": 40, "use_hint": True, "speech_gate": False},
    "new": {},  # the configured defaults: trim 40 + hint + speech gate
}
AUDIO = {".wav", ".mp3", ".webm", ".ogg", ".m4a", ".flac"}


def words(text: str) -> list[str]:
    return re.sub(r"[^\w\s]", " ", (text or "").lower()).split()


def accuracy(expected: str, heard: str) -> float:
    """Share of expected words recovered, in order (1.0 = perfect)."""
    exp, got = words(expected), words(heard)
    if not exp:
        return 0.0
    matcher = difflib.SequenceMatcher(None, exp, got)
    return sum(block.size for block in matcher.get_matching_blocks()) / len(exp)


def collect(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for p in map(Path, paths):
        files += sorted(f for f in p.iterdir() if f.suffix.lower() in AUDIO) if p.is_dir() else [p]
    return files


def expected_for(audio: Path) -> str | None:
    """Expected text from the JSON sidecar; "" means 'no speech here'; None means unknown."""
    sidecar = audio.with_suffix(".json")
    if sidecar.exists():
        try:
            return json.loads(sidecar.read_text(encoding="utf-8")).get("expected")
        except Exception:
            return None
    return None


def score(expected: str | None, heard: str) -> float | None:
    if expected is None:
        return None
    if expected == "":  # noise: only silence is correct
        return 1.0 if not heard.strip() else 0.0
    return accuracy(expected, heard)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--variants", default="legacy,soft-trim,hint,new")
    ap.add_argument("--language", default="english")
    ap.add_argument("--menu-url", default="http://localhost:8001/api/menu")
    ap.add_argument("--json", help="also write all results to this file")
    args = ap.parse_args()

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    asr = LocalWhisperASR(get_settings())
    if not asr._load():
        print("Whisper failed to load; see the log above.", file=sys.stderr)
        return 1
    asr._available = True
    print(f"model on {asr.info()['device']}")

    try:
        menu = json.load(urllib.request.urlopen(args.menu_url, timeout=10))["menu"]
        asr.set_vocabulary(menu_terms(i["name"] for items in menu.values() for i in items))
    except Exception as exc:
        print(f"(no menu from {args.menu_url}: {exc}; 'hint' runs without vocabulary)")

    speech = {v: [] for v in variants}
    noise = {v: [] for v in variants}
    rows = []
    for audio in collect(args.paths):
        expected = expected_for(audio)
        label = "" if expected is None else ("   (noise: expect nothing)" if expected == "" else f"   expected: {expected!r}")
        print(f"\n{audio.name}{label}")
        for v in variants:
            t0 = time.time()
            result = asr._transcribe_sync(str(audio), args.language, **VARIANTS[v])
            s = score(expected, result.text)
            if s is not None:
                (noise if expected == "" else speech)[v].append(s)
            sp = "   - " if result.speech_seconds is None else f"{result.speech_seconds:4.2f}s"
            print(f"   {v:10s} {time.time() - t0:5.1f}s  speech={sp}  {'' if s is None else f'{s:4.0%}  '}{result.text!r}")
            rows.append({"file": audio.name, "variant": v, "heard": result.text, "expected": expected,
                         "score": s, "speech_seconds": result.speech_seconds})

    if any(speech.values()):
        print("\nword accuracy on speech clips:")
        for v, s in speech.items():
            if s:
                print(f"   {v:10s} {sum(s) / len(s):6.1%}   ({sum(1 for x in s if x == 1.0)}/{len(s)} perfect)")
    if any(noise.values()):
        print("\nnoise clips correctly left empty (no invented words):")
        for v, s in noise.items():
            if s:
                print(f"   {v:10s} {int(sum(s))}/{len(s)}")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
