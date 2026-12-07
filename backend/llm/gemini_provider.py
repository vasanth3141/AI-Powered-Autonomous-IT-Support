"""Google Gemini LLMProvider implementation with retries, backoff, usage tracking, and JSON repair."""

import logging
import random
import re
import time
from collections.abc import Callable, Iterator
from typing import Any, TypeVar

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel, ValidationError

from backend.llm.base import (
    LLMConfigurationError,
    LLMProvider,
    LLMProviderError,
    LLMRateLimitError,
    LLMTimeoutError,
    LLMUsage,
    LLMValidationError,
    sanitize_secret_text,
)
from backend.llm.prompts import build_json_repair_prompt

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)
_GEMINI_PROVIDER_ERRORS: tuple[type[Exception], ...] = (
    genai_errors.APIError,
    httpx.HTTPError,
    OSError,
    RuntimeError,
    ValueError,
    TypeError,
    LLMProviderError,
)


def _strip_json_fences(raw_text: str) -> str:
    stripped = raw_text.strip()
    match = _CODE_FENCE_RE.match(stripped)
    if match:
        return match.group(1).strip()
    return stripped


def _is_rate_limit_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    if code == 429:
        return True
    msg = str(exc).lower()
    return "429" in msg or "rate limit" in msg or "resource_exhausted" in msg or "quota" in msg


def _is_timeout_error(exc: Exception) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    msg = str(exc).lower()
    return "timeout" in msg or "timed out" in msg or "deadline_exceeded" in msg


def _is_transient_server_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    if isinstance(code, int) and 500 <= code < 600:
        return True
    if isinstance(exc, genai_errors.ServerError):
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in ("500", "502", "503", "504", "unavailable", "connection reset"))


class GeminiProvider(LLMProvider):
    """Gemini API provider using google-genai with backoff retries and JSON repair."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-2.5-flash",
        timeout_seconds: int = 30,
        max_retries: int = 3,
        max_repair_attempts: int = 1,
        base_backoff_seconds: float = 1.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        client: Any | None = None,
    ) -> None:
        cleaned_key = api_key.strip()
        if not cleaned_key and client is None:
            raise LLMConfigurationError(
                "GEMINI_API_KEY is missing. Set GEMINI_API_KEY in your environment or use LLM_PROVIDER=mock."
            )
        self._api_key = cleaned_key
        self._model = model
        self._timeout_seconds = timeout_seconds
        self._max_retries = max(0, max_retries)
        self._max_repair_attempts = max(0, max_repair_attempts)
        self._base_backoff_seconds = max(0.0, base_backoff_seconds)
        self._sleep = sleep_fn
        self._client = client or genai.Client(
            api_key=self._api_key,
            http_options=genai_types.HttpOptions(timeout=self._timeout_seconds * 1000),
        )

    @property
    def model_name(self) -> str:
        return self._model

    def _call_with_retries(
        self,
        *,
        user_prompt: str,
        system_prompt: str | None,
        response_model: type[T],
    ) -> tuple[str, int, int, int, int]:
        """Call Gemini models.generate_content with exponential backoff for transient errors."""
        config = genai_types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.1,
            response_mime_type="application/json",
            response_schema=response_model,
        )

        last_exc: Exception | None = None
        total_attempts = self._max_retries + 1

        for attempt in range(1, total_attempts + 1):
            try:
                response = self._client.models.generate_content(
                    model=self._model,
                    contents=user_prompt,
                    config=config,
                )
                raw_text = getattr(response, "text", None) or ""
                if not raw_text.strip():
                    raise LLMProviderError("Gemini returned an empty response body.")

                usage_meta = getattr(response, "usage_metadata", None)
                prompt_tokens = int(getattr(usage_meta, "prompt_token_count", 0) or 0)
                completion_tokens = int(getattr(usage_meta, "candidates_token_count", 0) or 0)
                total_tokens = int(getattr(usage_meta, "total_token_count", 0) or (prompt_tokens + completion_tokens))
                return raw_text, prompt_tokens, completion_tokens, total_tokens, attempt

            except _GEMINI_PROVIDER_ERRORS as exc:
                last_exc = exc
                safe_msg = sanitize_secret_text(str(exc), self._api_key)
                retryable = (
                    _is_rate_limit_error(exc)
                    or _is_timeout_error(exc)
                    or _is_transient_server_error(exc)
                )
                if not retryable or attempt >= total_attempts:
                    if _is_rate_limit_error(exc):
                        raise LLMRateLimitError(f"Gemini rate limit exceeded: {safe_msg}") from None
                    if _is_timeout_error(exc):
                        raise LLMTimeoutError(f"Gemini request timed out: {safe_msg}") from None
                    raise LLMProviderError(f"Gemini request failed: {safe_msg}") from None

                delay = self._base_backoff_seconds * (2 ** (attempt - 1))
                if delay > 0:
                    delay += random.uniform(0.0, 0.25 * delay)
                logger.warning(
                    "Transient Gemini error on attempt %d/%d (%s); retrying in %.2fs",
                    attempt,
                    total_attempts,
                    safe_msg,
                    delay,
                )
                self._sleep(delay)

        raise LLMProviderError(
            f"Gemini request failed after {total_attempts} attempts: "
            f"{sanitize_secret_text(str(last_exc), self._api_key)}"
        )

    def generate_structured_with_usage(
        self,
        prompt: str,
        response_model: type[T],
        system_prompt: str | None = None,
        **context: object,
    ) -> tuple[T, LLMUsage]:
        start_time = time.perf_counter()
        raw_text, p_tok, c_tok, t_tok, attempts = self._call_with_retries(
            user_prompt=prompt,
            system_prompt=system_prompt,
            response_model=response_model,
        )

        repaired = False
        total_attempts = attempts
        total_p, total_c, total_t = p_tok, c_tok, t_tok

        for repair_round in range(self._max_repair_attempts + 1):
            cleaned = _strip_json_fences(raw_text)
            try:
                parsed = response_model.model_validate_json(cleaned)
                latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
                usage = LLMUsage(
                    model_name=self._model,
                    prompt_tokens=total_p,
                    completion_tokens=total_c,
                    total_tokens=total_t,
                    latency_ms=latency_ms,
                    attempts=total_attempts,
                    repaired=repaired,
                )
                return parsed, usage
            except ValidationError as val_err:
                if repair_round >= self._max_repair_attempts:
                    raise LLMValidationError(
                        f"Gemini output failed {response_model.__name__} validation after repair: {val_err}"
                    ) from None

                repaired = True
                repair_sys, repair_usr = build_json_repair_prompt(
                    invalid_output=raw_text,
                    validation_error=str(val_err),
                    response_model=response_model,
                )
                logger.warning("Gemini returned invalid JSON; attempting repair round %d", repair_round + 1)
                raw_text, rp, rc, rt, r_attempts = self._call_with_retries(
                    user_prompt=repair_usr,
                    system_prompt=repair_sys,
                    response_model=response_model,
                )
                total_p += rp
                total_c += rc
                total_t += rt
                total_attempts += r_attempts

        raise LLMValidationError(f"Unable to validate {response_model.__name__} response.")

    def stream_text(
        self,
        prompt: str,
        system_prompt: str | None = None,
        **context: object,
    ) -> Iterator[str]:
        """Stream incremental text chunks via google-genai generate_content_stream."""
        config = genai_types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.2,
        )
        try:
            for chunk in self._client.models.generate_content_stream(
                model=self._model,
                contents=prompt,
                config=config,
            ):
                delta = getattr(chunk, "text", None)
                if delta:
                    yield delta
        except _GEMINI_PROVIDER_ERRORS as exc:
            safe_msg = sanitize_secret_text(str(exc), self._api_key)
            if _is_rate_limit_error(exc):
                raise LLMRateLimitError(f"Gemini rate limit exceeded during stream: {safe_msg}") from None
            if _is_timeout_error(exc):
                raise LLMTimeoutError(f"Gemini stream timed out: {safe_msg}") from None
            raise LLMProviderError(f"Gemini stream failed: {safe_msg}") from None
