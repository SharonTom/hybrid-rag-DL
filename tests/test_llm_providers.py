"""LLM adapters: request shape, parsing, error classification, retries, fallback."""

import httpx
import pytest

from app.infrastructure.llm import (
    GeminiProvider,
    GroqProvider,
    LLMFallback,
    LLMProviderError,
    build_llm,
)
from app.core.config import Settings


def transport(responses, seen=None):
    queue = list(responses)

    def handler(request):
        if seen is not None:
            seen.append(request)
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    return httpx.MockTransport(handler)


GEMINI_OK = {
    "candidates": [{"content": {"parts": [{"text": "Answer [1]."}]}, "finishReason": "STOP"}],
    "usageMetadata": {"promptTokenCount": 120, "candidatesTokenCount": 8},
}
GROQ_OK = {
    "choices": [{"message": {"content": "Groq answer [1]."}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 100, "completion_tokens": 6},
}


def gemini(responses, seen=None, **kw):
    return GeminiProvider("g-key", transport=transport(responses, seen), sleep=lambda s: None, **kw)


def groq(responses, seen=None, **kw):
    return GroqProvider("q-key", transport=transport(responses, seen), sleep=lambda s: None, **kw)


def test_gemini_parses_text_usage_and_sends_key_in_header_not_url():
    seen = []
    result = gemini([httpx.Response(200, json=GEMINI_OK)], seen).generate("sys", "user")
    assert result.text == "Answer [1]."
    assert (result.input_tokens, result.output_tokens) == (120, 8)
    assert result.provider == "gemini" and result.attempts == 1
    assert seen[0].headers["x-goog-api-key"] == "g-key"
    assert "g-key" not in str(seen[0].url)


def test_groq_parses_text_and_usage():
    seen = []
    result = groq([httpx.Response(200, json=GROQ_OK)], seen).generate("sys", "user")
    assert result.text == "Groq answer [1]."
    assert result.output_tokens == 6
    assert seen[0].headers["authorization"] == "Bearer q-key"


def test_transient_errors_are_retried_then_succeed():
    provider = gemini([httpx.Response(503), httpx.Response(429), httpx.Response(200, json=GEMINI_OK)], max_retries=2)
    result = provider.generate("s", "u")
    assert result.attempts == 3


def test_retries_are_bounded():
    provider = gemini([httpx.Response(503)] * 3, max_retries=2)
    with pytest.raises(LLMProviderError) as info:
        provider.generate("s", "u")
    assert info.value.transient and info.value.status_code == 503


def test_permanent_errors_are_not_retried():
    provider = gemini([httpx.Response(401), httpx.Response(200, json=GEMINI_OK)], max_retries=2)
    with pytest.raises(LLMProviderError) as info:
        provider.generate("s", "u")
    assert info.value.transient is False and info.value.status_code == 401


def test_timeout_is_transient():
    provider = gemini([httpx.ReadTimeout("slow")], max_retries=0)
    with pytest.raises(LLMProviderError) as info:
        provider.generate("s", "u")
    assert info.value.transient


def test_empty_content_is_an_error():
    empty = {"candidates": [{"content": {"parts": [{"text": "  "}]}}]}
    with pytest.raises(LLMProviderError):
        gemini([httpx.Response(200, json=empty)]).generate("s", "u")


def test_fallback_after_transient_failure():
    llm = LLMFallback(gemini([httpx.Response(503)], max_retries=0), groq([httpx.Response(200, json=GROQ_OK)]))
    assert llm.generate("s", "u").provider == "groq"


def test_no_fallback_after_permanent_failure():
    llm = LLMFallback(gemini([httpx.Response(400)], max_retries=0), groq([httpx.Response(200, json=GROQ_OK)]))
    with pytest.raises(LLMProviderError):
        llm.generate("s", "u")


def test_missing_key_is_rejected():
    with pytest.raises(LLMProviderError):
        GeminiProvider("")


def test_build_llm_from_settings():
    assert build_llm(Settings(_env_file=None, gemini_api_key=None, groq_api_key=None)) is None
    only_groq = build_llm(Settings(_env_file=None, gemini_api_key=None, groq_api_key="k"))
    assert only_groq.primary.name == "groq" and only_groq.fallback is None
    both = build_llm(Settings(_env_file=None, gemini_api_key="a", groq_api_key="b"))
    assert (both.primary.name, both.fallback.name) == ("gemini", "groq")
    groq_first = build_llm(Settings(_env_file=None, llm_provider="groq", gemini_api_key="a", groq_api_key="b"))
    assert (groq_first.primary.name, groq_first.fallback.name) == ("groq", "gemini")
    only_gemini = build_llm(Settings(_env_file=None, llm_provider="groq", gemini_api_key="a", groq_api_key=None))
    assert only_gemini.primary.name == "gemini" and only_gemini.fallback is None


def test_gemini_output_cut_off_at_token_limit_is_an_error():
    cut = {"candidates": [{"content": {"parts": [{"text": "Partial ans"}]}, "finishReason": "MAX_TOKENS"}]}
    with pytest.raises(LLMProviderError) as exc:
        gemini([httpx.Response(200, json=cut)]).generate("s", "u")
    assert not exc.value.transient
    assert "cut off" in str(exc.value)


def test_groq_output_cut_off_at_token_limit_is_an_error():
    cut = {"choices": [{"message": {"content": "Partial"}, "finish_reason": "length"}]}
    with pytest.raises(LLMProviderError):
        groq([httpx.Response(200, json=cut)]).generate("s", "u")
