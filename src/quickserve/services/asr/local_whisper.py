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
from typing import Any, Dict, Optional

from quickserve.audio.convert import convert_to_wav
from quickserve.core.config import Settings
from quickserve.services.asr.base import ASRService, ASRUnavailableError, TranscriptionResult
from quickserve.services.asr.language import (
    detect_code_switching,
    language_label,
    normalize_whisper_language,
)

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

    def _preprocess(self, audio_path: str):
        """Load, mono-mix, resample to 16 kHz, peak-normalise and trim silence."""
        import librosa
        import numpy as np

        converted = None
        try:
            converted = convert_to_wav(audio_path)
            audio, _ = librosa.load(converted, sr=SAMPLE_RATE, mono=True)
            if np.max(np.abs(audio)) > 0:
                audio = audio / np.max(np.abs(audio))
            audio, _ = librosa.effects.trim(audio, top_db=20)
            return audio
        finally:
            if converted and converted != audio_path and os.path.exists(converted):
                try:
                    os.remove(converted)
                except OSError:
                    pass

    def _transcribe_sync(self, audio_path: str, language: str) -> TranscriptionResult:
        import torch

        with torch.inference_mode():
            audio = self._preprocess(audio_path)
            duration = len(audio) / SAMPLE_RATE
            logger.info("Transcribing %.2fs of audio", duration)

            inputs = self._processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
            model_dtype = getattr(self._model, "dtype", torch.float16)
            input_features = inputs.input_features.to(device=self._device, dtype=model_dtype)

            # explicit all-ones mask avoids the "attention_mask is not set" warning
            attention_mask = torch.ones(
                input_features.shape[:2], dtype=torch.long, device=self._device
            )

            try:
                forced_decoder_ids = self._processor.get_decoder_prompt_ids(
                    language=normalize_whisper_language(language), task="transcribe"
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
        logger.info("Transcription: %r", text[:100])
        return TranscriptionResult(
            text=text,
            language=language_label(detected),
            detected_languages=detected,
            # placeholder: Whisper does not expose a calibrated utterance score here
            confidence=0.95 if text else 0.0,
        )

    # ── introspection / teardown ─────────────────────────────────────────

    def info(self) -> Dict[str, Any]:
        info: Dict[str, Any] = {
            "available": self._available,
            "backend": self.name,
            "device": self._device,
            "model_path": str(self._model_dir),
            "base_model": self._settings.whisper_base_model,
            "adapter": self._settings.whisper_adapter_model,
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
