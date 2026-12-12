"""Central application settings.

Every tunable value lives here and is read from environment variables
(or a local ``.env`` file). There are deliberately **no default values for
secrets**: a missing key means the feature is disabled, never that a real
key is silently baked into the source.

Environment variable names are kept identical to the legacy project so an
existing ``.env`` keeps working.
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

    # ── External services (secrets: no defaults) ─────────────────────────
    openrouter_api_key: Optional[SecretStr] = None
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
