"""Provider-independent LLM adapters for Gemini and Groq."""

from __future__ import annotations

from dataclasses import dataclass

import httpx


@dataclass(frozen=True)
class GenerationResult:
    text: str
    provider: str
    model: str
    finish_reason: str | None = None


class LLMProviderError(RuntimeError):
    pass


class GeminiProvider:
    def __init__(self, api_key: str, model: str = "gemini-2.5-flash", timeout: float = 60.0) -> None:
        if not api_key:
            raise LLMProviderError("Gemini API key is not configured")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def generate(self, system_prompt: str, user_prompt: str) -> GenerationResult:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        }
        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(url, params={"key": self.api_key}, json=payload)
        except httpx.TimeoutException as exc:
            raise LLMProviderError("Gemini request timed out") from exc
        except httpx.HTTPError as exc:
            raise LLMProviderError("Gemini request failed") from exc

        if response.status_code >= 400:
            raise LLMProviderError(f"Gemini returned HTTP {response.status_code}")

        data = response.json()
        candidates = data.get("candidates") or []
        if not candidates:
            raise LLMProviderError("Gemini returned no candidates")
        content = candidates[0].get("content", {}).get("parts", [])
        text = "".join(part.get("text", "") for part in content).strip()
        if not text:
            raise LLMProviderError("Gemini returned empty content")
        return GenerationResult(text=text, provider="gemini", model=self.model,
                                finish_reason=candidates[0].get("finishReason"))


class GroqProvider:
    def __init__(self, api_key: str, model: str = "llama-3.3-70b-versatile", timeout: float = 60.0) -> None:
        if not api_key:
            raise LLMProviderError("Groq API key is not configured")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def generate(self, system_prompt: str, user_prompt: str) -> GenerationResult:
        url = "https://api.groq.com/openai/v1/chat/completions"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.1,
        }
        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(url, headers={"Authorization": f"Bearer {self.api_key}"}, json=payload)
        except httpx.TimeoutException as exc:
            raise LLMProviderError("Groq request timed out") from exc
        except httpx.HTTPError as exc:
            raise LLMProviderError("Groq request failed") from exc

        if response.status_code >= 400:
            raise LLMProviderError(f"Groq returned HTTP {response.status_code}")

        choices = response.json().get("choices") or []
        if not choices:
            raise LLMProviderError("Groq returned no choices")
        text = (choices[0].get("message", {}).get("content") or "").strip()
        if not text:
            raise LLMProviderError("Groq returned empty content")
        return GenerationResult(text=text, provider="groq", model=self.model,
                                finish_reason=choices[0].get("finish_reason"))


class LLMFallback:
    """Generate with the primary provider, falling back only after eligible errors."""

    def __init__(self, primary, fallback=None) -> None:
        self.primary = primary
        self.fallback = fallback

    def generate(self, system_prompt: str, user_prompt: str) -> GenerationResult:
        try:
            return self.primary.generate(system_prompt, user_prompt)
        except LLMProviderError:
            if self.fallback is None:
                raise
            return self.fallback.generate(system_prompt, user_prompt)
