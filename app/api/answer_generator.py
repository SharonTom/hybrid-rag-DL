"""Answer generation contract behind the chat API.

``AnswerGenerator`` is the interface; ``LLMAnswerGenerator`` in
``app/generation/llm_answer_generator.py`` is the main implementation.
``ExtractiveAnswerGenerator`` quotes the most relevant evidence sentences
and tags each with its citation number. It never writes text that is not
in the evidence, so the API uses it when no LLM key is configured or the
LLM providers are down.
"""

import re
from dataclasses import dataclass
from typing import Protocol

from app.generation.citation_validator import split_sentences

_WORD = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how in is it of on or "
    "that the this to was what when where which who why with".split()
)


@dataclass(frozen=True)
class Evidence:
    """A numbered chunk of evidence passed to the generator."""

    number: int
    text: str
    label: str | None = None  # e.g. "attention.pdf, p. 3" or "Web: Title (url)"


@dataclass(frozen=True)
class GeneratedAnswer:
    text: str
    cited_numbers: tuple[int, ...]
    abstained: bool = False
    provider: str | None = None
    model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None


class GenerationError(RuntimeError):
    """The generator could not produce an answer (for example, the LLM is down)."""


class AnswerGenerator(Protocol):
    name: str

    def generate(self, question: str, evidence: list[Evidence]) -> GeneratedAnswer:
        ...


def _terms(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOPWORDS}


class ExtractiveAnswerGenerator:
    """Builds an answer only from sentences found in the evidence."""

    name = "extractive"

    def __init__(self, max_sentences: int = 3, max_sources: int = 3):
        self.max_sentences = max_sentences
        self.max_sources = max_sources

    def generate(self, question: str, evidence: list[Evidence]) -> GeneratedAnswer:
        query_terms = _terms(question)
        scored: list[tuple[float, int, int, str]] = []

        for position, item in enumerate(evidence[: self.max_sources]):
            sentences = [
                " ".join(s.split())
                for s in split_sentences(item.text)
                if len(s.split()) >= 4
            ]
            for order, sentence in enumerate(sentences):
                overlap = len(query_terms & _terms(sentence))
                # Prefer overlap, then higher-ranked evidence, then earlier text.
                scored.append((overlap - 0.1 * position, item.number, order, sentence))

        if not scored:
            return GeneratedAnswer(text="", cited_numbers=())

        scored.sort(key=lambda row: (-row[0], row[1], row[2]))
        picked = scored[: self.max_sentences]
        # Keep the reading order of the evidence.
        picked.sort(key=lambda row: (row[1], row[2]))

        parts = [f"{sentence} [{number}]" for _, number, _, sentence in picked]
        numbers = tuple(dict.fromkeys(number for _, number, _, _ in picked))
        return GeneratedAnswer(text=" ".join(parts), cited_numbers=numbers)
