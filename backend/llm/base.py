"""Abstract LLM provider interface, typed errors, and usage telemetry."""

from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T", bound=BaseModel)


class LLMProviderError(RuntimeError):
    """Base error raised when an LLM provider fails to produce a valid response."""


class LLMConfigurationError(LLMProviderError):
    """Raised when required provider configuration (such as API key) is missing or invalid."""


class LLMRateLimitError(LLMProviderError):
    """Raised when provider rate limits or quotas are exhausted after retries."""


class LLMTimeoutError(LLMProviderError):
    """Raised when provider requests time out after retries."""


class LLMValidationError(LLMProviderError):
    """Raised when structured output fails Pydantic validation even after repair retries."""


class LLMUsage(BaseModel):
    """Token and latency telemetry captured from an LLM call."""

    model_name: str
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    attempts: int = Field(default=1, ge=1)
    repaired: bool = False


def sanitize_secret_text(message: str, secret: str | None = None) -> str:
    """Strip any accidental occurrence of an API key from error/log messages."""
    cleaned = message
    if secret and len(secret) >= 6:
        cleaned = cleaned.replace(secret, "[REDACTED_CREDENTIAL]")
    return cleaned


class LLMProvider(ABC):
    """Common interface for Mock and real LLM providers."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the identifier of the underlying model."""

    @abstractmethod
    def generate_structured_with_usage(
        self,
        prompt: str,
        response_model: type[T],
        system_prompt: str | None = None,
        **context: object,
    ) -> tuple[T, LLMUsage]:
        """Generate a Pydantic-validated response along with token/latency usage."""

    def generate_structured(
        self,
        prompt: str,
        response_model: type[T],
        system_prompt: str | None = None,
        **context: object,
    ) -> T:
        """Generate a response validated against a Pydantic model."""
        result, _ = self.generate_structured_with_usage(
            prompt=prompt,
            response_model=response_model,
            system_prompt=system_prompt,
            **context,
        )
        return result

    def stream_text(
        self,
        prompt: str,
        system_prompt: str | None = None,
        **context: object,
    ) -> Iterator[str]:
        """Yield incremental text deltas for streaming responses."""
        yield f"Streaming is not implemented for {self.model_name}."
