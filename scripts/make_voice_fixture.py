"""Build a WAV for a browser's fake microphone: silences and synthesized speech.

    python scripts/make_voice_fixture.py out.wav \
        silence:2  say:"I would like two chicken zinger burgers please"  silence:45 \
        say:"That's it, I would like to confirm and pay"  silence:6

Segments run in order: ``silence:<seconds>`` or ``say:<text>`` (optionally
``say:<text>@<voice>``, e.g. ``@hi-IN-SwaraNeural``). Output is 16 kHz mono
16-bit PCM, which Chromium accepts via
``--use-file-for-fake-audio-capture=out.wav%noloop``.

Needs internet (edge-tts) and ffmpeg on PATH.
"""

import sys
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from live_voice_check import synthesize_pcm  # noqa: E402

RATE = 16000


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    out, segments = Path(argv[0]), argv[1:]
    pcm = bytearray()

    for segment in segments:
        kind, _, value = segment.partition(":")
        if kind == "silence":
            pcm += b"\x00\x00" * int(float(value) * RATE)
        elif kind == "say":
            text, _, voice = value.partition("@")
            speech = synthesize_pcm(text, voice or "en-US-AriaNeural")
            print(f"say {text!r}: {len(speech) / (RATE * 2):.1f}s")
            pcm += speech
        else:
            print(f"unknown segment {segment!r}", file=sys.stderr)
            return 2

    with wave.open(str(out), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(RATE)
        wav.writeframes(bytes(pcm))
    print(f"wrote {out} ({len(pcm) / (RATE * 2):.1f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
