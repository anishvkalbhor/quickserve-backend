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
from typing import List, Optional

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

    # ── LLM (OpenRouter) ─────────────────────────────────────────────────
    openrouter_api_key: Optional[SecretStr] = None
    llm_base_url: str = "https://openrouter.ai/api/v1/chat/completions"
    llm_model: str = "openai/gpt-oss-120b:free"
    llm_max_tokens: int = 512
    llm_temperature: float = 0.5
    llm_top_p: float = 0.9
    llm_timeout_seconds: float = 20
    llm_connect_timeout_seconds: float = 5
    llm_referer: str = "http://localhost:8000"
    llm_warmup_enabled: bool = True  # one throwaway call at startup (counts against free-tier quota)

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
    def cors_origins_list(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def is_production(self) -> bool:
        return self.environment.lower() == "production"


@lru_cache
def get_settings() -> Settings:
    """Cached settings accessor (also usable as a FastAPI dependency)."""
    return Settings()
