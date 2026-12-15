"""Context assembly (Step 12): pick, deduplicate and budget the evidence.

Input is the reranked candidate list (best first). Output is a numbered
evidence set that fits ``max_context_tokens``:

1. Exact duplicates (same normalized text) are dropped.
2. Near duplicates (overlapping chunks, or the same passage found by two
   sub-queries) are dropped when their word-shingle overlap with an
   already kept item reaches ``near_duplicate_threshold``, or when one
   text contains the other.
3. Items are added in rank order while they fit the token budget. The
   best item is always kept, truncated if it alone exceeds the budget,
   so the assembler can never silently discard all evidence.

Each item keeps its RetrievalResult, so source and page metadata survive.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from typing import Callable

from app.models.retrieval import RetrievalResult

logger = logging.getLogger(__name__)

_WORD = re.compile(r"\w+", re.UNICODE)
# Header line per item ("[3] attention.pdf, p. 4") and separators.
ITEM_OVERHEAD_TOKENS = 16


class ContextAssemblyError(ValueError):
    """Raised for invalid assembler configuration or input."""


@dataclass(frozen=True)
class ContextItem:
    number: int
    result: RetrievalResult
    text: str
    token_count: int
    truncated: bool = False


@dataclass(frozen=True)
class AssembledContext:
    items: list[ContextItem]
    total_tokens: int
    dropped_duplicates: int
    dropped_for_budget: int

    @property
    def is_empty(self) -> bool:
        return not self.items


def estimate_tokens(text: str) -> int:
    """Rough BPE token estimate (about 1.3 tokens per word)."""
    return max(1, math.ceil(len(_WORD.findall(text)) * 1.3))


def _normalize(text: str) -> str:
    return " ".join(_WORD.findall(text.casefold()))


def _shingles(words: list[str], size: int = 3) -> set[tuple[str, ...]]:
    if len(words) < size:
        return {tuple(words)} if words else set()
    return {tuple(words[i:i + size]) for i in range(len(words) - size + 1)}


class ContextAssembler:
    def __init__(
        self,
        max_context_tokens: int,
        max_items: int | None = None,
        near_duplicate_threshold: float = 0.7,
        token_counter: Callable[[str], int] | None = None,
    ) -> None:
        if isinstance(max_context_tokens, bool) or not isinstance(max_context_tokens, int) or max_context_tokens <= ITEM_OVERHEAD_TOKENS:
            raise ContextAssemblyError(
                f"max_context_tokens must be an integer above {ITEM_OVERHEAD_TOKENS}."
            )
        if max_items is not None and max_items <= 0:
            raise ContextAssemblyError("max_items must be positive.")
        if not 0 < near_duplicate_threshold <= 1:
            raise ContextAssemblyError("near_duplicate_threshold must be in (0, 1].")
        self.max_context_tokens = max_context_tokens
        self.max_items = max_items
        self.near_duplicate_threshold = near_duplicate_threshold
        self.token_counter = token_counter

    def _tokens(self, result: RetrievalResult, text: str) -> int:
        if self.token_counter is not None:
            return self.token_counter(text)
        return result.chunk.token_count or estimate_tokens(text)

    def _is_near_duplicate(self, words: list[str], kept: list[tuple[str, set]]) -> bool:
        normalized = " ".join(words)
        shingles = _shingles(words)
        for kept_text, kept_shingles in kept:
            if normalized in kept_text or kept_text in normalized:
                return True
            if not shingles or not kept_shingles:
                continue
            overlap = len(shingles & kept_shingles) / min(len(shingles), len(kept_shingles))
            if overlap >= self.near_duplicate_threshold:
                return True
        return False

    def _truncate(self, text: str, budget_tokens: int) -> str:
        words = text.split()
        keep = max(1, int(budget_tokens / 1.3))
        return " ".join(words[:keep]) + " …"

    def assemble(self, results: list[RetrievalResult]) -> AssembledContext:
        if not isinstance(results, list) or not all(isinstance(r, RetrievalResult) for r in results):
            raise ContextAssemblyError("results must be a list of RetrievalResult.")

        items: list[ContextItem] = []
        kept: list[tuple[str, set]] = []
        seen_exact: set[str] = set()
        total = 0
        dropped_duplicates = 0
        dropped_for_budget = 0

        for result in results:
            text = result.chunk.text.strip()
            normalized = _normalize(text)
            if not normalized:
                continue
            if normalized in seen_exact:
                dropped_duplicates += 1
                continue
            words = normalized.split()
            if self._is_near_duplicate(words, kept):
                dropped_duplicates += 1
                continue

            if self.max_items is not None and len(items) >= self.max_items:
                dropped_for_budget += 1
                continue

            tokens = self._tokens(result, text)
            cost = tokens + ITEM_OVERHEAD_TOKENS
            truncated = False
            if total + cost > self.max_context_tokens:
                if items:
                    dropped_for_budget += 1
                    continue
                # Always keep the best item, cut down to fit.
                text = self._truncate(text, self.max_context_tokens - ITEM_OVERHEAD_TOKENS)
                tokens = estimate_tokens(text)
                cost = tokens + ITEM_OVERHEAD_TOKENS
                truncated = True

            seen_exact.add(normalized)
            kept.append((normalized, _shingles(words)))
            items.append(ContextItem(len(items) + 1, result, text, tokens, truncated))
            total += cost

        logger.debug(
            "Assembled %d evidence items (%d tokens); dropped %d duplicates, %d over budget",
            len(items), total, dropped_duplicates, dropped_for_budget,
        )
        return AssembledContext(items, total, dropped_duplicates, dropped_for_budget)
