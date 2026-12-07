"""Unit tests for LogRedactor secret and PII scrubbing."""

from backend.services.redactor import LogRedactor


def test_redactor_scrubs_secrets_and_pii() -> None:
    redactor = LogRedactor()
    raw = (
        "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ0ZXN0In0.sig123\n"
        "Connecting to postgresql://admin:SuperSecretPass123@10.0.2.15:5432/prod\n"
        "User alice.ops@example.com failed login with api_key=AIzaSyDummyKeyForTest1234567890\n"
        "password=my-secret-value\n"
    )
    result = redactor.redact(raw)

    assert "SuperSecretPass123" not in result.redacted_text
    assert "eyJhbGciOiJIUzI1NiJ9" not in result.redacted_text
    assert "alice.ops@example.com" not in result.redacted_text
    assert "AIzaSyDummyKeyForTest1234567890" not in result.redacted_text
    assert "my-secret-value" not in result.redacted_text
    # Diagnostic port/host remain preserved for root cause analysis
    assert "10.0.2.15:5432/prod" in result.redacted_text
    assert result.redaction_count >= 5
    assert "dsn_credentials" in result.redacted_types
    assert "email" in result.redacted_types
