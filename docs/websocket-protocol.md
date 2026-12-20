# WebSocket protocol: `/ws/audio-stream`

Real-time voice ordering. The browser streams microphone audio; the server
detects the end of each utterance, transcribes it, runs one conversation turn
(order engine + cart + payment) and streams the spoken reply back.

Source of truth in code: [`ws/protocol.py`](../src/quickserve/ws/protocol.py) (message
builders) and [`ws/audio_stream.py`](../src/quickserve/ws/audio_stream.py) (behaviour).
The wire format is identical to the legacy backend, so the existing frontend works unchanged.

## Connection lifecycle

```
Client                                              Server
  │── WS connect ───────────────────────────────────▶│
  │── {"type":"start", ...} ────────────────────────▶│  creates stream + order session
  │◀─ {"type":"listening","session_id","ws_session_id"}
  │                                                   │
  │── binary PCM chunks ────────────────────────────▶│  VAD buffers speech
  │◀─ {"type":"vad", ...}                (every 5th chunk)
  │      ... silence >= 0.8 s ends the utterance ...  │
  │◀─ {"type":"processing"}                           │
  │◀─ {"type":"transcript","text":...}                │  ASR
  │◀─ {"type":"tts_start"}  ┐ may arrive before        │  TTS starts as soon as the
  │◀─ {"type":"order_update", ...}  │ order_update /   │  reply text is known, while
  │◀─ {"type":"ai_response", ...}   │ ai_response      │  the cart JSON is still parsed
  │◀─ {"type":"payment_required"}   (only on confirm)  │
  │◀─ {"type":"tts_audio_chunk"} × N                  │
  │◀─ {"type":"tts_audio"}          (whole clip)      │
  │◀─ {"type":"tts_audio_end"}                        │
  │       client plays the clip, mic is ignored ...   │
  │── {"type":"client_tts_done"} ───────────────────▶│
  │◀─ {"type":"listening"}                            │  mic live again
  │                                                   │
  │── {"type":"stop"} ──────────────────────────────▶│  flushes any buffered audio
  │◀─ {"type":"stream_stopped"}                       │  then the server closes
```

## Client → server

| Message | Fields | Notes |
|---|---|---|
| `start` (JSON, **first message**) | `session_id?`, `language?` (`english`/`hindi`/`marathi`), `tts_voice?`, `config?` `{sample_rate, channels, sample_width, silence_threshold, silence_duration, min_speech_duration, preroll_duration}` | Anything else as the first message closes the socket with code **4000**. Omit `session_id` to start a new order session. Defaults: 16 kHz, mono, 16-bit, silence threshold 0.01, 0.8 s silence, 0.3 s minimum speech, 0.5 s pre-roll (audio kept from before speech was detected, so the first syllable is not lost). |
| binary frame | raw PCM, **16-bit little-endian, mono** | Any chunk size; the browser client sends 100 ms (3200 bytes). Ignored while the reply is playing. |
| `client_tts_done` | none | Reply finished playing; resumes the microphone. |
| `stop` | none | Process what is still buffered, answer, then `stream_stopped`. |

Unparseable or unknown JSON commands after the handshake are ignored.

## Server → client

| `type` | Payload | Meaning |
|---|---|---|
| `listening` | handshake ack: `session_id`, `ws_session_id`; later: none | Ready for audio. |
| `vad` | `is_speaking`, `rms`, `buffer_duration` | Voice-activity feedback, every 5th chunk. |
| `processing` | none | Utterance ended; transcribing. |
| `transcript` | `text`, `language`, `confidence` (or `text:""` + `message:"No speech detected"`) | The recognised speech. `confidence` is a fixed placeholder (0.95). Loud noise without speech (cough, knock) gives the empty form. |
| `order_update` | `order`, `session_id`, `order_version` | Cart snapshot after the turn. |
| `ai_response` | `text`, `order`, `action` (`general`/`payment_required`), `session_id`, `payment`, `language`, `order_finalized` | The assistant's reply. On a processing failure: `text` + `error:"processing_failed"`. |
| `payment_required` | `session_id`, `payment`, `order` | Order confirmed; open the payment window. |
| `tts_start` | none | Reply audio is coming: **pause the mic**. |
| `tts_audio_chunk` | `audio` (base64 mp3), `seq`, `format` | Progressive chunk for streaming playback. |
| `tts_audio` | `audio` (base64 mp3), `size`, `format` | The whole clip (what the current frontend plays). |
| `tts_audio_end` | `format` | Audio finished. |
| `tts_end` | none | **No audio will play** (TTS failed): resume the mic. Sent right after `tts_audio_end` in that case. |
| `stream_stopped` | none | Server finished after `stop`. |
| `error` | `message` | Speech recognition unavailable (`ASR_BACKEND=none` or model not loaded) or transcription failed. Followed by `listening`. |

## Echo prevention

The server sets *tts playing* when it delivers audio and drops all microphone
frames until it receives `client_tts_done`. If a reply produced **no** audio
(TTS unavailable), the server sends `tts_end` + `listening` instead and does
not hold the mic; the legacy implementation waited forever for a
`client_tts_done` that could never arrive.

## Session handling

`session_id` identifies the persistent **order session** (cart, history,
payment) in MongoDB; `ws_session_id` identifies only this connection. If the
client supplies an unknown `session_id`, the server creates a new order
session on the first turn and follows it from then on (the id is reported in
`order_update` / `ai_response`).

## Close codes

| Code | Reason |
|---|---|
| 4000 | First message was not a valid `start`. |
| 4500 | Unexpected server error. |
| 1000/1001 | Normal close / client went away. |

## Trying it

```bash
python scripts/live_voice_check.py --text "I would like two zinger burgers" --rest
```

It synthesizes speech, streams it like the browser does, and prints every event
(needs the server running, ffmpeg, and internet for edge-tts).
