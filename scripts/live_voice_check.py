"""End-to-end voice check against a RUNNING backend.

    python scripts/live_voice_check.py --text "I would like two zinger burgers"
    python scripts/live_voice_check.py --url ws://localhost:8001/ws/audio-stream \\
        --text "मुझे दो बर्गर चाहिए" --voice hi-IN-SwaraNeural --language hindi
    python scripts/live_voice_check.py --rest        # also test POST /api/process-voice-order

It speaks the text with edge-tts (internet needed), streams it to the server as
16 kHz PCM exactly like the browser does, then prints every protocol event,
the transcript and whether spoken audio came back. Requires ffmpeg on PATH and
the ``websockets`` package. Exit code 0 = the loop worked.
"""

import argparse
import asyncio
import base64
import difflib
import json
import subprocess
import sys
import tempfile
import time
import urllib.request
import wave
from pathlib import Path

CHUNK_BYTES = 3200  # 0.1 s of 16 kHz / 16-bit mono


def synthesize_pcm(text: str, voice: str, wav_out: Path | None = None) -> bytes:
    """Text -> raw 16 kHz mono s16le PCM (via edge-tts + ffmpeg)."""
    import edge_tts

    with tempfile.TemporaryDirectory() as tmp:
        mp3 = Path(tmp) / "speech.mp3"
        asyncio.run(edge_tts.Communicate(text, voice).save(str(mp3)))
        pcm_path = Path(tmp) / "speech.pcm"
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(mp3), "-f", "s16le", "-ar", "16000", "-ac", "1", str(pcm_path)],
            check=True, capture_output=True,
        )
        pcm = pcm_path.read_bytes()

    if wav_out:
        with wave.open(str(wav_out), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(pcm)
    return pcm


def similarity(expected: str, heard: str) -> float:
    norm = lambda s: "".join(c for c in s.lower() if c.isalnum() or c.isspace()).split()
    return difflib.SequenceMatcher(None, norm(expected), norm(heard)).ratio()


async def run_websocket(url: str, pcm: bytes, language: str, voice: str, reply_out: Path | None):
    import websockets

    events: list[tuple[float, dict]] = []
    t0 = time.perf_counter()

    async with websockets.connect(url, max_size=None) as ws:
        await ws.send(json.dumps({
            "type": "start", "language": language, "tts_voice": voice,
            "config": {"sample_rate": 16000, "channels": 1, "sample_width": 2},
        }))

        async def reader():
            async for raw in ws:
                events.append((time.perf_counter() - t0, json.loads(raw)))

        reader_task = asyncio.create_task(reader())

        while not any(e["type"] == "listening" for _, e in events):
            await asyncio.sleep(0.05)

        for i in range(0, len(pcm), CHUNK_BYTES):          # the utterance
            await ws.send(pcm[i:i + CHUNK_BYTES])
        for _ in range(15):                                 # 1.5 s of silence ends it
            await ws.send(b"\x00" * CHUNK_BYTES)
            await asyncio.sleep(0.1)

        deadline = time.perf_counter() + 180
        want = {"ai_response", "tts_audio_end"}
        while time.perf_counter() < deadline and not want <= {e["type"] for _, e in events}:
            await asyncio.sleep(0.1)

        await ws.send(json.dumps({"type": "client_tts_done"}))
        await ws.send(json.dumps({"type": "stop"}))
        try:
            await asyncio.wait_for(asyncio.shield(_wait_for(events, "stream_stopped")), 15)
        except asyncio.TimeoutError:
            pass
        reader_task.cancel()

    if reply_out:
        audio = next((base64.b64decode(e["audio"]) for _, e in events if e["type"] == "tts_audio"), b"")
        reply_out.write_bytes(audio)
    return events


async def _wait_for(events, type_):
    while not any(e["type"] == type_ for _, e in events):
        await asyncio.sleep(0.05)


def http_url(ws_url: str) -> str:
    return ws_url.replace("ws://", "http://").replace("wss://", "https://").split("/ws/")[0]


def post_audio(base: str, pcm: bytes) -> tuple[int, dict]:
    """POST a webm/opus upload to /api/process-voice-order (exercises ffmpeg conversion)."""
    with tempfile.TemporaryDirectory() as tmp:
        raw, webm = Path(tmp) / "a.pcm", Path(tmp) / "a.webm"
        raw.write_bytes(pcm)
        subprocess.run(["ffmpeg", "-y", "-f", "s16le", "-ar", "16000", "-ac", "1", "-i", str(raw), str(webm)],
                       check=True, capture_output=True)
        boundary = "----qsboundary"
        body = (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"audio\"; filename=\"a.webm\"\r\n"
            "Content-Type: audio/webm\r\n\r\n"
        ).encode() + webm.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
        req = urllib.request.Request(
            f"{base}/api/process-voice-order", data=body, method="POST",
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read() or b"{}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--url", default="ws://localhost:8001/ws/audio-stream")
    p.add_argument("--text", default="I would like two zinger burgers and one large fries please")
    p.add_argument("--voice", default="en-US-AriaNeural")
    p.add_argument("--language", default="english")
    p.add_argument("--save-wav", type=Path, help="save the synthesized request audio")
    p.add_argument("--save-reply", type=Path, help="save the spoken reply (mp3) the server sent back")
    p.add_argument("--rest", action="store_true", help="also test POST /api/process-voice-order")
    args = p.parse_args()

    print(f"speaking: {args.text!r}  (voice {args.voice})")
    pcm = synthesize_pcm(args.text, args.voice, args.save_wav)
    print(f"audio: {len(pcm) / 32000:.1f}s")

    events = asyncio.run(run_websocket(args.url, pcm, args.language, args.voice, args.save_reply))

    print("\nevents (seconds since connect):")
    shown = set()
    for t, e in events:
        if e["type"] in {"vad", "tts_audio_chunk"}:         # noisy; summarised below
            continue
        label = e["type"]
        detail = ""
        if label == "transcript":
            detail = f"{e.get('text')!r} lang={e.get('language')}"
        elif label == "ai_response":
            detail = f"{e.get('text')!r} action={e.get('action')}"
        elif label == "order_update":
            detail = f"total={e['order'].get('total')} items={[i.get('name') for i in e['order'].get('items', [])]}"
        elif label == "tts_audio":
            detail = f"{e.get('size')} bytes"
        elif label == "error":
            detail = e.get("message", "")
        print(f"  {t:7.2f}s  {label:16s} {detail}")
        shown.add(label)

    transcript = next((e for _, e in events if e["type"] == "transcript" and e.get("text")), None)
    tts_audio = next((e for _, e in events if e["type"] == "tts_audio"), None)
    chunks = sum(1 for _, e in events if e["type"] == "tts_audio_chunk")

    results = []
    heard = transcript["text"] if transcript else ""
    score = similarity(args.text, heard)
    results.append(("transcript recognised", bool(heard), f"similarity to spoken text {score:.2f}"))
    results.append(("order/ai events arrived", {"ai_response"} <= shown, ""))
    results.append(("spoken reply received", bool(tts_audio and tts_audio["size"] > 1000),
                    f"{tts_audio['size'] if tts_audio else 0} bytes in {chunks} chunks"))
    results.append(("mic released after reply (listening or stream_stopped)",
                    "stream_stopped" in shown or "listening" in shown, ""))

    if args.rest:
        status, body = post_audio(http_url(args.url), pcm)
        print(f"\nREST /api/process-voice-order -> {status}: "
              f"{ {k: body.get(k) for k in ('transcription', 'ai_response', 'ai_audio_url', 'detail')} }")
        results.append(("REST voice order", status == 200 and bool(body.get("transcription")), f"HTTP {status}"))
        if status == 200 and body.get("ai_audio_url"):
            with urllib.request.urlopen(http_url(args.url) + body["ai_audio_url"], timeout=30) as resp:
                results.append(("REST reply audio downloadable", resp.status == 200 and len(resp.read()) > 1000, ""))

    print()
    for name, ok, detail in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}".rstrip())
    return 0 if all(ok for _, ok, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main())
