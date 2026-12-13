"""Answer generation behind the chat API.

Phase 4 (LLM answer synthesis with Gemini/Groq) is not built yet, so the
API ships with an extractive stand-in: it quotes the most relevant
sentences from the top reranked chunks and tags each one with its
citation number. It never writes text that is not in the evidence.

When Phase 4 lands, implement ``AnswerGenerator`` with the LLM and pass
it to ``ChatService``; the API and UI do not need to change.
"""

import re
from dataclasses import dataclass
from typing import Protocol

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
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


@dataclass(frozen=True)
class GeneratedAnswer:
    text: str
    cited_numbers: tuple[int, ...]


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
                for s in _SENTENCE_SPLIT.split(item.text)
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
