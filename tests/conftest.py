"""Global test fixtures isolating automated tests from local developer .env overrides."""

from collections.abc import Generator

import pytest

from backend.main import app
from config.settings import Settings, get_settings


@pytest.fixture(autouse=True)
def _isolate_env_from_local_dotenv(monkeypatch: pytest.MonkeyPatch) -> Generator[None, None, None]:
    """Ensure local .env edits (e.g. custom passwords or live Gemini keys) do not break tests."""
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "mock")
    monkeypatch.setenv("AUTH_DEV_PASSWORD", "DevPass123!")
    monkeypatch.setenv("JWT_SECRET_KEY", "test-jwt-secret-key-at-least-32-bytes-long")
    monkeypatch.delenv("AUTH_VIEWER_PASSWORD", raising=False)
    monkeypatch.delenv("AUTH_ANALYST_PASSWORD", raising=False)
    monkeypatch.delenv("AUTH_APPROVER_PASSWORD", raising=False)
    get_settings.cache_clear()

    clean_settings = Settings(_env_file=None)
    app.dependency_overrides[get_settings] = lambda: clean_settings
    try:
        yield
    finally:
        app.dependency_overrides.pop(get_settings, None)
        get_settings.cache_clear()
