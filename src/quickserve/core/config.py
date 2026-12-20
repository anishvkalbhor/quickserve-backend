"""Central application settings.

Every tunable value lives here and is read from environment variables
(or a local ``.env`` file). There are deliberately **no default values for
secrets**: a missing key means the feature is disabled, never that a real
key is silently baked into the source.

Environment variable names are kept identical to the legacy project where
the legacy code actually honoured them. The LLM tuning knobs use new
``LLM_*`` names on purpose: the legacy ``.env`` contains ``OPENROUTER_MODEL``
and ``OPENROUTER_MAX_TOKENS`` values that the legacy code *ignored*, and
reusing those names would silently change behaviour.
"""

from functools import lru_cache
from typing import List, Literal, Optional

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Application ──────────────────────────────────────────────────────
    app_name: str = "QuickServe Voice Assistant"
    app_version: str = "2.0.0"
    restaurant_name: str = "QuickServe"
    environment: str = "development"  # development | staging | production
    debug: bool = False
    host: str = "0.0.0.0"
    port: int = 8001  # legacy backend uses 8000; v2 runs beside it during migration
    log_level: str = "INFO"

    # ── CORS ─────────────────────────────────────────────────────────────
    # Comma-separated list of allowed origins, e.g.
    #   CORS_ORIGINS=http://localhost:3000,https://quickserve.vercel.app
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"

    # ── Database ─────────────────────────────────────────────────────────
    mongodb_url: str = "mongodb://localhost:27017"
    mongodb_db_name: str = "quickserve"

    # ── Sessions ─────────────────────────────────────────────────────────
    session_timeout_seconds: int = 1800
    session_cleanup_interval_seconds: int = 300
    conversation_history_messages: int = 12  # messages of history sent to the LLM

    # ── Order understanding ──────────────────────────────────────────────
    # rules:  built-in engine only (intent classifier + menu matcher); no LLM, no API key
    # hybrid: built-in engine first; the LLM only for sentences it does not understand
    #         (skipped when no OPENROUTER_API_KEY is set)
    # llm:    every turn through the LLM (the original behaviour)
    nlu_mode: Literal["rules", "hybrid", "llm"] = "hybrid"
    # Below this classifier confidence (and with no menu item heard) a sentence counts as
    # not understood. "Place order" / "clear order" below nlu_confirm_threshold are asked
    # back ("Shall I place the order?") instead of acted on.
    nlu_min_confidence: float = 0.4
    nlu_confirm_threshold: float = 0.7

    # ── LLM (OpenRouter) ─────────────────────────────────────────────────
    openrouter_api_key: Optional[SecretStr] = None
    llm_base_url: str = "https://openrouter.ai/api/v1/chat/completions"
    # Free models are retired often (the legacy default, openai/gpt-oss-120b:free, is gone).
    # These defaults were verified on 2026-12-20 against the real order prompt; when they
    # stop working run scripts/list_openrouter_models.py and set LLM_MODEL / LLM_FALLBACK_MODELS.
    llm_model: str = "z-ai/glm-5.3:free"
    llm_fallback_models: str = "nvidia/nemotron-3.5-super-vl:free,prime-intellect/intellect-4:free"
    llm_max_tokens: int = 1024  # 512 truncated the JSON turn on reasoning models
    # Reasoning models spend max_tokens on hidden "thinking" and can return an empty reply
    # (finish_reason=length). "low" keeps them within budget; muse-ember needs it. Models
    # without reasoning support ignore the setting. "" sends nothing.
    llm_reasoning_effort: str = "low"
    llm_temperature: float = 0.5
    llm_top_p: float = 0.9
    llm_timeout_seconds: float = 20
    llm_connect_timeout_seconds: float = 5
    llm_referer: str = "http://localhost:8000"
    llm_warmup_enabled: bool = True  # one throwaway call at startup (counts against free-tier quota)

    # ── Speech recognition (ASR) ─────────────────────────────────────────
    # local_whisper: fine-tuned Whisper on this machine (needs requirements/ml.txt + GPU)
    # hosted:        a Whisper speech-to-text API (Groq by default; any OpenAI-compatible
    #                /audio/transcriptions endpoint). For GPU-less hosting. Needs ASR_API_KEY.
    # none:          no ASR (chat/text still works, voice endpoints answer 503)
    asr_backend: str = "local_whisper"
    asr_api_key: Optional[SecretStr] = None
    asr_api_url: str = "https://api.groq.com/openai/v1/audio/transcriptions"
    # whisper-large-v3 (most accurate) or whisper-large-v3-turbo (cheaper on paid plans)
    asr_api_model: str = "whisper-large-v3"
    asr_api_timeout_seconds: float = 30
    # The hosted (stock) Whisper reports a working no-speech probability, unlike the local
    # fine-tune: utterances where every segment is at least this likely to be silence/noise
    # come back empty. 1.0 = off.
    asr_api_no_speech_threshold: float = 0.6
    whisper_model_dir: str = "models/whisper_merged"  # merged LoRA model (see scripts/merge_whisper_lora.py)
    whisper_base_model: str = "openai/whisper-large-v2"
    whisper_adapter_model: str = "tannmayy14/whisper-finetuned-final"
    whisper_use_8bit: bool = False  # set true on GPUs with < 10 GB VRAM
    whisper_num_beams: int = 2
    whisper_max_new_tokens: int = 256
    # Before transcribing, edge audio quieter than this many dB below the loudest point is
    # trimmed (0 = no trim). The legacy value, 20, could cut soft first syllables.
    whisper_trim_top_db: float = 40.0
    # Give Whisper the menu item names as context so short, unusual words ("Mountain Dew",
    # "Mirinda", "Zinger") are not pulled towards common English. Applied in English mode.
    whisper_vocabulary_hint: bool = True
    whisper_hint_max_tokens: int = 150  # prompt + reply must fit Whisper's 448-token window
    # Whisper's own no-speech probability gate. Off (1.0) by default: the project's LoRA
    # fine-tune always reports 0 (verified 2026-12-20; the base model reports 0.85-0.94 on
    # noise). Useful again if the model is replaced. Costs one extra encoder pass when on.
    whisper_no_speech_threshold: float = 1.0
    # Dedicated speech detector (Silero VAD) run before Whisper: utterances with less speech
    # than this are treated as silence, so noise is never "transcribed" into words.
    asr_speech_gate: bool = True
    asr_min_speech_seconds: float = 0.2
    asr_speech_threshold: float = 0.5
    max_upload_bytes: int = 25 * 1024 * 1024  # largest accepted voice upload
    # When set, every utterance sent to speech recognition is saved here (audio + JSON with
    # what was heard) for diagnosing accuracy. Contains customers' voices: leave empty in production.
    asr_debug_dir: str = ""

    # ── Text-to-speech ───────────────────────────────────────────────────
    tts_rate: str = "+10%"
    tts_audio_ttl_seconds: int = 600  # generated mp3 files are deleted after this

    # ── Live audio stream defaults (a client may override per connection) ─
    stream_silence_threshold: float = 0.01  # RMS below this counts as silence
    stream_silence_duration: float = 0.8  # seconds of silence that end an utterance
    stream_min_speech_duration: float = 0.3  # shorter utterances are treated as noise
    stream_preroll_seconds: float = 0.5  # quiet audio kept before speech, so word starts aren't cut

    # ── Payment ──────────────────────────────────────────────────────────
    payment_gateway_mode: str = "mock"  # mock | live
    payment_provider: str = "razorpay"  # razorpay | stripe
    payment_currency: str = "INR"
    payment_mock_use_upi: bool = False
    upi_vpa: str = "quickserve@upi"
    razorpay_key_id: Optional[SecretStr] = None
    razorpay_key_secret: Optional[SecretStr] = None
    stripe_secret_key: Optional[SecretStr] = None

    # ── Other external services (secrets: no defaults) ───────────────────
    deepgram_api_key: Optional[SecretStr] = None
    hf_token: Optional[SecretStr] = None

    @property
    def llm_fallback_models_list(self) -> List[str]:
        return [m.strip() for m in self.llm_fallback_models.split(",") if m.strip()]

    @property
    def cors_origins_list(self) -> List[str]:
        # Browsers send origins without a trailing slash; tolerate "https://site.app/".
        return [o.strip().rstrip("/") for o in self.cors_origins.split(",") if o.strip()]

    @property
    def is_production(self) -> bool:
        return self.environment.lower() == "production"


@lru_cache
def get_settings() -> Settings:
    """Cached settings accessor (also usable as a FastAPI dependency)."""
    return Settings()
