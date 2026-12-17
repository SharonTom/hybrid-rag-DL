"""Provider-independent LLM adapters for Gemini and Groq (Step 13).

Both providers share one interface: ``generate(system_prompt, user_prompt)``
returns a ``GenerationResult`` with the text, token usage and latency.

Failures are classified. Timeouts, connection errors, HTTP 408, 429 and
5xx are *transient*: the provider retries them with exponential backoff,
and ``LLMFallback`` may switch to the secondary provider. Other 4xx errors
(bad key, bad request) are *permanent* and are raised immediately.
API keys are sent in headers, never in URLs, so they do not end up in logs.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, replace
from time import perf_counter
from typing import Callable, Protocol

import httpx

logger = logging.getLogger(__name__)

TRANSIENT_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})


@dataclass(frozen=True)
class GenerationResult:
    text: str
    provider: str
    model: str
    finish_reason: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: float = 0.0
    attempts: int = 1


class LLMProviderError(RuntimeError):
    """A provider call failed. ``transient`` marks errors worth retrying."""

    def __init__(
        self,
        message: str,
        *,
        transient: bool = False,
        status_code: int | None = None,
        provider: str | None = None,
    ) -> None:
        super().__init__(message)
        self.transient = transient
        self.status_code = status_code
        self.provider = provider


class LLMProvider(Protocol):
    name: str
    model: str

    def generate(self, system_prompt: str, user_prompt: str) -> GenerationResult:
        ...


class _HTTPProvider:
    """Shared retry, timeout and error classification for HTTP providers."""

    name = "base"

    def __init__(
        self,
        api_key: str,
        model: str,
        timeout: float = 60.0,
        max_retries: int = 2,
        backoff_seconds: float = 1.0,
        temperature: float = 0.1,
        max_output_tokens: int = 1024,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not api_key:
            raise LLMProviderError(f"{self.name} API key is not configured", provider=self.name)
        if max_retries < 0:
            raise ValueError("max_retries cannot be negative")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self._transport = transport
        self._sleep = sleep

    # Subclasses build the request and parse the response.
    def _request(self, system_prompt: str, user_prompt: str) -> tuple[str, dict, dict]:
        raise NotImplementedError

    def _parse(self, data: dict) -> GenerationResult:
        raise NotImplementedError

    def _call_once(self, system_prompt: str, user_prompt: str) -> GenerationResult:
        url, headers, payload = self._request(system_prompt, user_prompt)
        try:
            with httpx.Client(timeout=self.timeout, transport=self._transport) as client:
                response = client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            raise LLMProviderError(
                f"{self.name} request timed out", transient=True, provider=self.name
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMProviderError(
                f"{self.name} request failed: {type(exc).__name__}",
                transient=True,
                provider=self.name,
            ) from exc

        if response.status_code >= 400:
            raise LLMProviderError(
                f"{self.name} returned HTTP {response.status_code}",
                transient=response.status_code in TRANSIENT_STATUS_CODES,
                status_code=response.status_code,
                provider=self.name,
            )
        try:
            data = response.json()
        except ValueError as exc:
            raise LLMProviderError(
                f"{self.name} returned invalid JSON", provider=self.name
            ) from exc
        return self._parse(data)

    def generate(self, system_prompt: str, user_prompt: str) -> GenerationResult:
        start = perf_counter()
        attempt = 0
        while True:
            attempt += 1
            try:
                result = self._call_once(system_prompt, user_prompt)
            except LLMProviderError as exc:
                if not exc.transient or attempt > self.max_retries:
                    logger.warning(
                        "%s generation failed after %d attempt(s): %s",
                        self.name, attempt, exc,
                    )
                    raise
                delay = self.backoff_seconds * (2 ** (attempt - 1))
                logger.info("%s transient error (%s); retrying in %.1fs", self.name, exc, delay)
                self._sleep(delay)
                continue
            latency = (perf_counter() - start) * 1000
            logger.info(
                "%s/%s generated %s output tokens in %.0f ms (%d attempt(s))",
                self.name, self.model, result.output_tokens, latency, attempt,
            )
            return replace(result, latency_ms=latency, attempts=attempt)


class GeminiProvider(_HTTPProvider):
    name = "gemini"

    def __init__(self, api_key: str, model: str = "gemini-3.5-flash-lite", **kwargs) -> None:
        super().__init__(api_key, model, **kwargs)

    def _request(self, system_prompt, user_prompt):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_output_tokens,
            },
        }
        return url, {"x-goog-api-key": self.api_key}, payload

    def _parse(self, data):
        candidates = data.get("candidates") or []
        if not candidates:
            raise LLMProviderError("gemini returned no candidates", provider=self.name)
        parts = candidates[0].get("content", {}).get("parts", []) or []
        text = "".join(part.get("text", "") for part in parts).strip()
        if not text:
            raise LLMProviderError("gemini returned empty content", provider=self.name)
        if candidates[0].get("finishReason") == "MAX_TOKENS":
            raise LLMProviderError(
                "gemini output was cut off at the token limit (raise LLM_MAX_OUTPUT_TOKENS)",
                provider=self.name,
            )
        usage = data.get("usageMetadata") or {}
        return GenerationResult(
            text=text,
            provider=self.name,
            model=self.model,
            finish_reason=candidates[0].get("finishReason"),
            input_tokens=usage.get("promptTokenCount"),
            output_tokens=usage.get("candidatesTokenCount"),
        )


class GroqProvider(_HTTPProvider):
    name = "groq"

    def __init__(self, api_key: str, model: str = "openai/gpt-oss-120b", **kwargs) -> None:
        super().__init__(api_key, model, **kwargs)

    def _request(self, system_prompt, user_prompt):
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_output_tokens,
        }
        if "gpt-oss" in self.model:
            # Reasoning model: keep its hidden reasoning short and out of the reply.
            payload["reasoning_effort"] = "low"
            payload["include_reasoning"] = False
        return (
            "https://api.groq.com/openai/v1/chat/completions",
            {"Authorization": f"Bearer {self.api_key}"},
            payload,
        )

    def _parse(self, data):
        choices = data.get("choices") or []
        if not choices:
            raise LLMProviderError("groq returned no choices", provider=self.name)
        text = (choices[0].get("message", {}).get("content") or "").strip()
        if not text:
            raise LLMProviderError("groq returned empty content", provider=self.name)
        if choices[0].get("finish_reason") == "length":
            raise LLMProviderError(
                "groq output was cut off at the token limit (raise LLM_MAX_OUTPUT_TOKENS)",
                provider=self.name,
            )
        usage = data.get("usage") or {}
        return GenerationResult(
            text=text,
            provider=self.name,
            model=self.model,
            finish_reason=choices[0].get("finish_reason"),
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
        )


class LLMFallback:
    """Use the primary provider; switch to the fallback only after a transient failure.

    The fallback is bounded: one call to the secondary provider (which
    has its own retries). Permanent errors such as a rejected key are
    raised as they are, so misconfiguration stays visible.
    """

    def __init__(self, primary: LLMProvider, fallback: LLMProvider | None = None) -> None:
        self.primary = primary
        self.fallback = fallback
        self.name = primary.name
        self.model = primary.model

    def generate(self, system_prompt: str, user_prompt: str) -> GenerationResult:
        try:
            return self.primary.generate(system_prompt, user_prompt)
        except LLMProviderError as exc:
            if self.fallback is None or not exc.transient:
                raise
            logger.warning("Falling back from %s to %s: %s", self.primary.name, self.fallback.name, exc)
            return self.fallback.generate(system_prompt, user_prompt)


def build_llm(settings, transport: httpx.BaseTransport | None = None) -> LLMFallback | None:
    """Build the primary LLM (settings.llm_provider) with the other as fallback; None without keys."""
    common = dict(
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
        backoff_seconds=settings.llm_retry_backoff_seconds,
        temperature=settings.llm_temperature,
        max_output_tokens=settings.llm_max_output_tokens,
        transport=transport,
    )
    providers: list[LLMProvider] = []
    if settings.gemini_api_key and settings.gemini_api_key.get_secret_value():
        providers.append(GeminiProvider(
            settings.gemini_api_key.get_secret_value(), settings.gemini_model, **common
        ))
    if settings.groq_api_key and settings.groq_api_key.get_secret_value():
        providers.append(GroqProvider(
            settings.groq_api_key.get_secret_value(), settings.groq_model, **common
        ))
    if not providers:
        return None
    # LLM_PROVIDER picks the primary; the other configured provider becomes the fallback.
    providers.sort(key=lambda p: p.name != getattr(settings, "llm_provider", "gemini"))
    return LLMFallback(providers[0], providers[1] if len(providers) > 1 else None)
