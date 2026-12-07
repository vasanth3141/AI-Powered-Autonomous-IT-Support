"""Centralized application settings loaded from environment variables."""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed configuration for the AI IT Support & RCA Agent."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = Field(default="AI IT Support & RCA Agent")
    app_env: Literal["development", "test", "production"] = Field(default="development")
    debug: bool = Field(default=True)
    log_level: str = Field(default="INFO")

    # LLM Provider
    llm_provider: Literal["mock", "gemini"] = Field(default="mock")
    gemini_api_key: str = Field(default="")
    gemini_model: str = Field(default="gemini-2.5-flash")
    llm_timeout_seconds: int = Field(default=30, ge=1, le=300)
    llm_max_retries: int = Field(default=3, ge=0, le=10)

    # Embeddings
    embedding_provider: Literal["mock", "local", "gemini"] = Field(default="mock")
    embedding_model: str = Field(default="all-MiniLM-L6-v2")

    # Storage
    database_url: str = Field(default="sqlite:///./storage/app.db")
    chroma_persist_dir: str = Field(default="./storage/chroma")

    # Auth
    jwt_secret_key: str = Field(default="change-me-in-local-env-only")
    jwt_algorithm: str = Field(default="HS256")
    jwt_expire_minutes: int = Field(default=60, ge=5, le=1440)
    auth_dev_password: str = Field(default="DevPass123!")
    auth_viewer_password: str | None = Field(default=None)
    auth_analyst_password: str | None = Field(default=None)
    auth_approver_password: str | None = Field(default=None)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
