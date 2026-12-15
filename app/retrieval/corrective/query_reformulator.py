"""Query reformulation and decomposition for corrective retrieval (CRAG step 7E).

Produces at most ``max_queries`` new search queries per attempt. The
reformulation must keep the user's information need: queries identical
to the original, empty, or longer than ``max_query_chars`` are dropped.

With an LLM the model rewrites the question (attempt 1) or splits it into
focused sub-questions that target the missing aspects (attempt 2+).
Without an LLM, or when its output is invalid, a deterministic fallback
is used: a keyword query first, then a split of multi-part questions.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from app.infrastructure.llm import LLMProviderError
from app.retrieval.corrective.llm_json import extract_json_object

logger = logging.getLogger(__name__)

_TOKEN = re.compile(r"[A-Za-z0-9_\-+./^]+")
_STOPWORDS = frozenset(
    "a an and are as at be by can could did do does for from how i in is it me of on or "
    "please should tell that the their this to was what when where which who whom why "
    "will with would you your explain describe give".split()
)
_SPLIT = re.compile(r"\?\s+|;\s+|\band also\b|\bas well as\b|,?\s+and\s+(?=(?:what|how|why|when|which|who|where)\b)", re.I)

SYSTEM_PROMPT = """You rewrite search queries for a document retrieval system.
Keep the user's exact information need. Do not add facts, assumptions or new topics.
Reply with one JSON object and nothing else: {"queries": ["query 1", "query 2"]}"""


@dataclass(frozen=True)
class ReformulatedQuery:
    text: str
    strategy: str  # "rewrite", "decompose", "keywords", "split", "missing_aspect"
    reason: str


class QueryReformulator:
    def __init__(self, llm=None, max_queries: int = 2, max_query_chars: int = 300) -> None:
        if llm is not None and not callable(getattr(llm, "generate", None)):
            raise ValueError("llm must provide a callable generate method.")
        if max_queries <= 0:
            raise ValueError("max_queries must be positive.")
        self.llm = llm
        self.max_queries = max_queries
        self.max_query_chars = max_query_chars

    def _clean(self, question: str, texts: list[str], strategy: str, reason: str) -> list[ReformulatedQuery]:
        seen = {question.strip().casefold()}
        out: list[ReformulatedQuery] = []
        for text in texts:
            if not isinstance(text, str):
                continue
            text = " ".join(text.split())
            key = text.casefold()
            if not text or key in seen or len(text) > self.max_query_chars or not _TOKEN.search(text):
                continue
            seen.add(key)
            out.append(ReformulatedQuery(text, strategy, reason))
            if len(out) >= self.max_queries:
                break
        return out

    def _llm_queries(self, question: str, attempt: int, missing: tuple[str, ...]) -> list[ReformulatedQuery]:
        if attempt == 1 and not missing:
            task = (
                "Rewrite the question as one or two clear search queries that use the "
                "technical terms a textbook would use."
            )
            strategy = "rewrite"
        else:
            task = (
                "Split the question into at most two focused sub-questions"
                + (f" that cover these missing parts: {'; '.join(missing)}" if missing else "")
                + "."
            )
            strategy = "decompose"
        try:
            reply = self.llm.generate(SYSTEM_PROMPT, f"{task}\n\nQuestion: {question}")
        except LLMProviderError as exc:
            logger.warning("Query rewriter unavailable: %s", exc)
            return []
        data = extract_json_object(reply.text) or {}
        queries = data.get("queries")
        if not isinstance(queries, list):
            logger.warning("Query rewriter returned no query list")
            return []
        return self._clean(question, queries, strategy, f"LLM {strategy} (attempt {attempt})")

    def _keywords(self, question: str) -> str:
        tokens = [t for t in _TOKEN.findall(question) if t.casefold() not in _STOPWORDS]
        return " ".join(tokens)

    def _fallback(self, question: str, attempt: int, missing: tuple[str, ...]) -> list[ReformulatedQuery]:
        if missing:
            texts = [f"{self._keywords(question)} {aspect}" for aspect in missing]
            found = self._clean(question, texts, "missing_aspect", "Target aspects the evidence did not cover")
            if found:
                return found
        if attempt == 1:
            return self._clean(question, [self._keywords(question)], "keywords", "Keyword-only query")
        parts = [p.strip(" ?.,") for p in _SPLIT.split(question) if p and p.strip(" ?.,")]
        if len(parts) >= 2:
            return self._clean(question, parts, "split", "Split a multi-part question")
        return []

    def reformulate(
        self, question: str, attempt: int, missing_aspects: tuple[str, ...] = ()
    ) -> list[ReformulatedQuery]:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string.")
        if attempt < 1:
            raise ValueError("attempt starts at 1.")
        if self.llm is not None:
            found = self._llm_queries(question, attempt, missing_aspects)
            if found:
                return found
        return self._fallback(question, attempt, missing_aspects)
