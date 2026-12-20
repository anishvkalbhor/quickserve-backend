"""Fine-tuned Whisper (LoRA merged into whisper-large-v2) running locally.

Heavy dependencies (torch, transformers, librosa) are imported lazily, so the
rest of the app runs without ``requirements/ml.txt``; this backend then simply
reports itself unavailable.

Inference runs on a single dedicated thread: it never blocks the event loop,
and concurrent requests are serialised so they cannot fight over GPU memory.

Differences from the legacy loader (see MIGRATION_MAP.md):
- The merged model is detected correctly for any shard layout. The legacy
  check only recognised ``model.safetensors`` or a 2-shard layout, so a valid
  4-shard model was treated as missing and re-merged (minutes, multi-GB) on
  every start.
- A genuinely missing model is never auto-downloaded and merged at startup;
  run ``scripts/merge_whisper_lora.py`` once instead.
"""

import asyncio
import gc
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

from quickserve.audio.convert import convert_to_wav
from quickserve.audio.speech_detector import SpeechDetector
from quickserve.core.config import Settings
from quickserve.services.asr.base import ASRService, ASRUnavailableError, TranscriptionResult
from quickserve.services.asr.language import (
    detect_code_switching,
    language_label,
    normalize_whisper_language,
)
from quickserve.services.asr.vocabulary import build_hint

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000


def has_model_weights(model_dir: Path) -> bool:
    """True if *model_dir* holds loadable weights in any HF layout."""
    if not model_dir.is_dir():
        return False
    if (model_dir / "model.safetensors.index.json").exists():
        return True
    if (model_dir / "pytorch_model.bin").exists():
        return True
    return any(model_dir.glob("*.safetensors"))


class LocalWhisperASR(ASRService):
    name = "local_whisper"

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._model_dir = Path(settings.whisper_model_dir)
        self._model: Any = None
        self._processor: Any = None
        self._device = "cpu"
        self._available = False
        # one thread: serialises GPU inference and keeps the event loop free
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="whisper")
        # filters noise before Whisper (see audio/speech_detector.py)
        self._speech_detector = SpeechDetector(threshold=settings.asr_speech_threshold)
        # menu vocabulary hint (see services/asr/vocabulary.py); token ids built lazily
        self._vocab_terms: List[str] = []
        self._hint_ids: Any = None
        self._hint_term_count = 0

    def set_vocabulary(self, terms: List[str]) -> None:
        self._vocab_terms = list(terms)
        self._hint_ids = None  # rebuilt on the next transcription
        logger.info("Whisper vocabulary hint: %d menu terms", len(self._vocab_terms))

    def _hint_prompt_ids(self):
        """Prompt token ids for the vocabulary hint, trimmed to the token budget."""
        if self._hint_ids is None:
            self._hint_ids = False  # "no hint" unless built below
            terms = list(self._vocab_terms)
            while terms:
                ids = self._processor.get_prompt_ids(build_hint(terms), return_tensors="pt")
                if ids.shape[-1] <= self._settings.whisper_hint_max_tokens:
                    self._hint_ids = ids.to(self._device)
                    self._hint_term_count = len(terms)
                    break
                terms = terms[:-1]  # drop the longest (least distinctive) term
        return self._hint_ids if self._hint_ids is not False else None

    @property
    def is_available(self) -> bool:
        return self._available

    @property
    def gpu_status(self) -> str:
        if not self._available:
            return "not_detected"
        return "available" if self._device == "cuda" else "cpu_only"

    # ── loading ──────────────────────────────────────────────────────────

    async def initialize(self) -> bool:
        loop = asyncio.get_running_loop()
        self._available = await loop.run_in_executor(self._executor, self._load)
        return self._available

    def _load(self) -> bool:
        if not has_model_weights(self._model_dir):
            logger.error(
                "Merged Whisper model not found in %s. Create it once with "
                "scripts/merge_whisper_lora.py, or point WHISPER_MODEL_DIR at an "
                "existing merged model.",
                self._model_dir,
            )
            return False

        try:
            import torch
            from transformers import WhisperForConditionalGeneration, WhisperProcessor
        except ImportError as exc:
            logger.error(
                "Local Whisper needs the ML stack (pip install -r requirements/ml.txt): %s", exc
            )
            return False

        try:
            self._clear_gpu_memory()
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = self._optimal_dtype(torch)
            logger.info("Loading Whisper from %s (device=%s, dtype=%s)", self._model_dir, self._device, dtype)

            self._processor = WhisperProcessor.from_pretrained(str(self._model_dir))

            if self._settings.whisper_use_8bit and self._device == "cuda":
                try:
                    from transformers import BitsAndBytesConfig

                    self._model = WhisperForConditionalGeneration.from_pretrained(
                        str(self._model_dir),
                        quantization_config=BitsAndBytesConfig(
                            load_in_8bit=True,
                            llm_int8_threshold=6.0,
                            llm_int8_has_fp16_weight=True,
                        ),
                        device_map="auto",
                        low_cpu_mem_usage=True,
                    )
                except ImportError:
                    logger.warning("bitsandbytes not available, falling back to half precision")
                    self._model = self._load_standard(WhisperForConditionalGeneration, dtype)
            else:
                self._model = self._load_standard(WhisperForConditionalGeneration, dtype)
                if self._device == "cpu":
                    self._model = self._model.to("cpu")

            self._model.eval()
            if hasattr(self._model.config, "use_cache"):
                self._model.config.use_cache = True

            if self._device == "cuda":
                logger.info(
                    "GPU memory: %.2f GB allocated",
                    torch.cuda.memory_allocated() / 1024**3,
                )
            logger.info("Whisper model loaded")
            return True

        except Exception as exc:
            logger.error("Failed to load Whisper model: %s", exc, exc_info=True)
            self._model = None
            self._processor = None
            return False

    def _load_standard(self, model_cls, dtype):
        return model_cls.from_pretrained(
            str(self._model_dir),
            torch_dtype=dtype,
            device_map="auto" if self._device == "cuda" else None,
            low_cpu_mem_usage=True,
        )

    @staticmethod
    def _optimal_dtype(torch):
        if not torch.cuda.is_available():
            return torch.float32
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    @staticmethod
    def _clear_gpu_memory() -> None:
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        except ImportError:
            pass

    # ── inference ────────────────────────────────────────────────────────

    async def transcribe(self, audio_path: str, language: str = "english") -> TranscriptionResult:
        if not self._available or self._model is None:
            raise ASRUnavailableError("Whisper model not available. Check startup logs.")
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self._transcribe_sync, audio_path, language)

    def _preprocess(self, audio_path: str, trim_top_db: float):
        """Load, mono-mix, resample to 16 kHz, peak-normalise and trim edge silence."""
        import librosa
        import numpy as np

        converted = None
        try:
            converted = convert_to_wav(audio_path)
            audio, _ = librosa.load(converted, sr=SAMPLE_RATE, mono=True)
            if np.max(np.abs(audio)) > 0:
                audio = audio / np.max(np.abs(audio))
            if trim_top_db > 0:
                audio, _ = librosa.effects.trim(audio, top_db=trim_top_db)
            return audio
        finally:
            if converted and converted != audio_path and os.path.exists(converted):
                try:
                    os.remove(converted)
                except OSError:
                    pass

    def _transcribe_sync(
        self,
        audio_path: str,
        language: str,
        *,
        trim_top_db: Optional[float] = None,
        use_hint: Optional[bool] = None,
        no_speech_threshold: Optional[float] = None,
        speech_gate: Optional[bool] = None,
    ) -> TranscriptionResult:
        """Blocking transcription. The keyword overrides exist for
        ``scripts/asr_compare.py`` (A/B-testing settings on saved samples)."""
        import torch

        trim_top_db = self._settings.whisper_trim_top_db if trim_top_db is None else trim_top_db
        use_hint = self._settings.whisper_vocabulary_hint if use_hint is None else use_hint
        no_speech_threshold = (
            self._settings.whisper_no_speech_threshold if no_speech_threshold is None else no_speech_threshold
        )
        speech_gate = self._settings.asr_speech_gate if speech_gate is None else speech_gate
        whisper_language = normalize_whisper_language(language)

        with torch.inference_mode():
            audio = self._preprocess(audio_path, trim_top_db)
            duration = len(audio) / SAMPLE_RATE

            # Noise that got past the streaming VAD (cough, knock, hum): say nothing
            # rather than let Whisper invent words for it.
            speech_seconds = self._speech_detector.speech_seconds(audio) if speech_gate else None
            if self._is_not_speech(speech_seconds):
                logger.info("No speech found in %.2fs of audio (%.2fs speech): not transcribing", duration, speech_seconds)
                return TranscriptionResult(
                    text="", language="en", detected_languages=["english"],
                    confidence=0.0, speech_seconds=speech_seconds,
                )
            logger.info("Transcribing %.2fs of audio", duration)

            # The menu hint is English text, so only English-mode decoding gets it
            # (a Latin-script prompt could push Hindi/Marathi output towards romanisation).
            hint_ids = self._hint_prompt_ids() if use_hint and whisper_language == "english" else None
            hint_kwargs = {"prompt_ids": hint_ids} if hint_ids is not None else {}

            inputs = self._processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
            model_dtype = getattr(self._model, "dtype", torch.float16)
            input_features = inputs.input_features.to(device=self._device, dtype=model_dtype)

            # Whisper's own no-speech signal (off by default: the fine-tune lost it).
            no_speech_prob = self._no_speech_probability(input_features) if no_speech_threshold < 1.0 else None
            if no_speech_prob is not None and no_speech_prob >= no_speech_threshold:
                logger.info("No speech (p=%.2f >= %.2f): not transcribing", no_speech_prob, no_speech_threshold)
                return TranscriptionResult(
                    text="", language="en", detected_languages=["english"],
                    confidence=0.0, no_speech_prob=no_speech_prob, speech_seconds=speech_seconds,
                )

            # explicit all-ones mask avoids the "attention_mask is not set" warning
            attention_mask = torch.ones(
                input_features.shape[:2], dtype=torch.long, device=self._device
            )

            try:
                forced_decoder_ids = self._processor.get_decoder_prompt_ids(
                    language=whisper_language, task="transcribe"
                )
                generated_ids = self._model.generate(
                    input_features=input_features,
                    attention_mask=attention_mask,
                    forced_decoder_ids=forced_decoder_ids,
                    max_new_tokens=self._settings.whisper_max_new_tokens,
                    num_beams=self._settings.whisper_num_beams,
                    temperature=0.0,
                    do_sample=False,
                    return_timestamps=False,
                    compression_ratio_threshold=1.35,
                    logprob_threshold=-1.0,
                    no_speech_threshold=0.6,
                    **hint_kwargs,
                )
            except torch.cuda.OutOfMemoryError:
                logger.warning("GPU out of memory; retrying with reduced settings")
                self._clear_gpu_memory()
                generated_ids = self._model.generate(
                    input_features=input_features,
                    attention_mask=attention_mask,
                    max_new_tokens=128,
                    num_beams=1,
                    do_sample=False,
                )

            text = self._processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()

            del input_features, generated_ids, attention_mask
            if self._device == "cuda":
                torch.cuda.empty_cache()

        detected = detect_code_switching(text)
        logger.info("Transcription: %r (no-speech p=%s)", text[:100], f"{no_speech_prob:.2f}" if no_speech_prob is not None else "n/a")
        return TranscriptionResult(
            text=text,
            language=language_label(detected),
            detected_languages=detected,
            # placeholder: Whisper does not expose a calibrated utterance score here
            confidence=0.95 if text else 0.0,
            no_speech_prob=no_speech_prob,
            speech_seconds=speech_seconds,
        )

    def _is_not_speech(self, speech_seconds: Optional[float]) -> bool:
        """``None`` (detector off or unavailable) never blocks: fail open."""
        return speech_seconds is not None and speech_seconds < self._settings.asr_min_speech_seconds

    def _no_speech_token_id(self) -> Optional[int]:
        """Whisper's "no speech" token: <|nocaptions|> in large-v2, <|nospeech|> in v3."""
        tokenizer = self._processor.tokenizer
        for token in ("<|nospeech|>", "<|nocaptions|>"):
            token_id = tokenizer.convert_tokens_to_ids(token)
            if token_id is not None and token_id != tokenizer.unk_token_id:
                return token_id
        return None

    def _no_speech_probability(self, input_features) -> Optional[float]:
        """P(no speech) as Whisper predicts it right after <|startoftranscript|>
        (the same signal OpenAI's reference implementation uses)."""
        import torch

        try:
            token_id = self._no_speech_token_id()
            if token_id is None:
                return None
            sot = self._processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
            decoder_input_ids = torch.tensor([[sot]], device=self._device)
            logits = self._model(input_features=input_features, decoder_input_ids=decoder_input_ids).logits
            return float(torch.softmax(logits[0, -1].float(), dim=-1)[token_id])
        except Exception as exc:  # the gate is a safeguard, never a point of failure
            logger.warning("Could not compute no-speech probability: %s", exc)
            return None

    # ── introspection / teardown ─────────────────────────────────────────

    def info(self) -> Dict[str, Any]:
        info: Dict[str, Any] = {
            "available": self._available,
            "backend": self.name,
            "device": self._device,
            "model_path": str(self._model_dir),
            "base_model": self._settings.whisper_base_model,
            "adapter": self._settings.whisper_adapter_model,
            "trim_top_db": self._settings.whisper_trim_top_db,
            "no_speech_threshold": self._settings.whisper_no_speech_threshold,
            "speech_gate": self._settings.asr_speech_gate,
            "vocabulary_hint": self._settings.whisper_vocabulary_hint,
            "vocabulary_terms": len(self._vocab_terms),
            "vocabulary_terms_in_prompt": self._hint_term_count,
        }
        if self._available and self._model is not None:
            import torch

            info["dtype"] = str(getattr(self._model, "dtype", "unknown"))
            info["parameters"] = sum(p.numel() for p in self._model.parameters())
            if self._device == "cuda":
                info["gpu_memory_allocated_gb"] = round(torch.cuda.memory_allocated() / 1024**3, 2)
                info["gpu_memory_reserved_gb"] = round(torch.cuda.memory_reserved() / 1024**3, 2)
        return info

    async def close(self) -> None:
        self._available = False
        self._model = None
        self._processor = None
        self._clear_gpu_memory()
        self._executor.shutdown(wait=False)
