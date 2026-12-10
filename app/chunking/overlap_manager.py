
"""Select token-bounded overlap while preserving source-segment provenance."""

import re
from dataclasses import dataclass
from typing import Sequence

from app.chunking.text_segmenter import TextSegment
from app.chunking.token_counter import TokenCounter


DEFAULT_OVERLAP_TOKENS = 60


class OverlapManagerError(ValueError):
    """Raised when overlap configuration or input is invalid."""


@dataclass(frozen=True)
class OverlapPiece:
    """A portion of overlap text linked to its original text segment."""

    text: str
    segment: TextSegment


class OverlapManager:
    """Build a trailing text overlap without losing source provenance.

    Args:
        token_counter: Token counter configured with the embedding tokenizer.
        max_overlap_tokens: Maximum number of tokens allowed in the overlap.

    Returns:
        A sequence of OverlapPiece objects in their original text order.
    """

    def __init__(
        self,
        token_counter: TokenCounter,
        max_overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
    ) -> None:
        if max_overlap_tokens <= 0:
            raise OverlapManagerError(
                "max_overlap_tokens must be greater than zero."
            )

        self.token_counter = token_counter
        self.max_overlap_tokens = max_overlap_tokens

    def create_overlap(
        self,
        pieces: Sequence[OverlapPiece],
    ) -> list[OverlapPiece]:
        """Select the trailing text that fits within the overlap token limit.

        Pieces are examined from the end. Complete pieces are retained where
        possible; the first piece that exceeds the remaining budget is
        truncated at a word boundary. Each returned piece retains its source
        TextSegment reference.
        """
        if not pieces:
            return []

        for piece in pieces:
            if not isinstance(piece, OverlapPiece):
                raise OverlapManagerError(
                    "Every input item must be an OverlapPiece."
                )
            if not piece.text.strip():
                raise OverlapManagerError(
                    "OverlapPiece text must not be empty."
                )

        selected_reversed: list[OverlapPiece] = []
        selected_text = ""

        for piece in reversed(pieces):
            text = piece.text.strip()
            candidate = self._longest_fitting_suffix(
                text=text,
                existing_text=selected_text,
            )

            if not candidate:
                break

            selected_reversed.append(
                OverlapPiece(text=candidate, segment=piece.segment)
            )
            selected_text = (
                f"{candidate}\n\n{selected_text}".strip()
                if selected_text
                else candidate
            )

            if candidate != text:
                break

        return list(reversed(selected_reversed))


    def _longest_fitting_suffix(
        self,
        text: str,
        existing_text: str,
    ) -> str:
        """Return the longest word-boundary suffix within the token budget."""
        word_matches = list(re.finditer(r"\S+", text))

        for match in word_matches:
            candidate_suffix = text[match.start():].strip()
            candidate_text = (
                f"{candidate_suffix}\n\n{existing_text}".strip()
                if existing_text
                else candidate_suffix
            )

            if (
                self.token_counter.count(candidate_text)
                <= self.max_overlap_tokens
            ):
                return candidate_suffix

        return ""

