"""Application settings loaded from environment variables / .env."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Read-only static corpus SQLite DB
    database_path: str = Field(default=str(REPO_ROOT / "data" / "mastery.db"))

    # Single-user Firebase Auth allowlist
    allowed_user_email: str = Field(default="")
    dev_auth_bypass: bool = Field(default=True)

    # Dynamic user state (Firestore in prod, JSON fallback in dev/test)
    use_local_state: bool = Field(default=True)
    local_state_path: str = Field(default=str(REPO_ROOT / "data" / "local_state.json"))
    firebase_project_id: str = Field(default="")
    google_application_credentials: str = Field(default="")
    firebase_service_account_json: str = Field(default="")
    firestore_emulator_host: str = Field(default="")

    # Media storage (local ./media in dev, url_prefix for HF Dataset/CDN, GCS in prod)
    media_dir: str = Field(default=str(REPO_ROOT / "media"))
    media_mode: Literal["local", "url_prefix", "gcs_public", "gcs_signed"] = Field(default="local")
    media_base_url: str = Field(default="")
    gcs_bucket: str = Field(default="")
    gcs_signed_url_ttl_sec: int = Field(default=3600)

    # Pluggable AI provider (OpenCode OpenAI-compatible default + Gemini fallback)
    ai_provider: Literal["opencode", "gemini"] = Field(default="opencode")
    ai_base_url: str = Field(default="https://opencode.ai/zen/v1")
    ai_api_key: str = Field(default="")
    ai_model: str = Field(default="gpt-4.1-mini")
    ai_timeout_sec: float = Field(default=45.0)
    gemini_api_key: str = Field(default="")
    gemini_model: str = Field(default="gemini-2.5-flash")

    # CORS
    cors_origins: str = Field(default="http://localhost:3000,http://127.0.0.1:3000")

    @property
    def resolved_db_path(self) -> Path:
        p = Path(self.database_path)
        return p if p.is_absolute() else (REPO_ROOT / p).resolve()

    @property
    def resolved_media_dir(self) -> Path:
        p = Path(self.media_dir)
        return p if p.is_absolute() else (REPO_ROOT / p).resolve()

    @property
    def resolved_local_state_path(self) -> Path:
        p = Path(self.local_state_path)
        return p if p.is_absolute() else (REPO_ROOT / p).resolve()

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
