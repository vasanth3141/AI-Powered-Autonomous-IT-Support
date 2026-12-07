"""Phase 1 environment and configuration smoke tests."""

from pathlib import Path

from config.settings import Settings, get_settings


def test_hello_environment() -> None:
    """Verify pytest runs and project root structure is present."""
    root = Path(__file__).resolve().parents[2]
    assert (root / "config" / "settings.py").is_file()
    assert (root / ".env.example").is_file()
    assert (root / "requirements.txt").is_file()


def test_settings_load_defaults(monkeypatch) -> None:
    """Verify Settings loads cleanly with safe mock defaults and no network."""
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "mock")
    get_settings.cache_clear()

    settings = get_settings()
    assert isinstance(settings, Settings)
    assert settings.llm_provider == "mock"
    assert settings.embedding_provider == "mock"
    assert settings.llm_timeout_seconds >= 1
