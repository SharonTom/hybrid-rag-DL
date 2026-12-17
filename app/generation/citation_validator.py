"""Citation validation (Step 14).

Checks a generated answer against the numbered evidence it was given:

* Citation markers like ``[2]`` or ``[1, 3]`` must point at evidence that
  was supplied. Markers with unknown numbers are removed from the text.
* Every claim sentence (four or more words) should carry a valid
  citation, and the cited evidence must share at least
  ``min_support_overlap`` of the sentence's content words. This is a
  cheap lexical faithfulness check, not proof of entailment.
* If fewer than ``min_citation_coverage`` of the claim sentences are
  supported, or the model returned the insufficient-evidence marker,
  the answer is rejected and the API abstains.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

INSUFFICIENT_EVIDENCE_MARKER = "INSUFFICIENT_EVIDENCE"
# Prefix of the line where a partial answer states what the evidence does not
# cover. That line describes the evidence, so it needs no citation.
NOT_COVERED_PREFIX = "Not covered:"

_MARKER = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_BOUNDARY = re.compile(r"[.!?]+\s+")
# A full stop after these words (or after an initial such as "F.") ends no sentence.
_ABBREVIATIONS = frozenset(
    "mr mrs ms dr prof sr jr st mt inc co corp ltd plc llc bros no nos vs etc approx est "
    "fig figs eq eqs vol pp ed eds dept univ gov jan feb mar apr jun jul aug sep sept oct nov dec".split()
)
_DOTTED = re.compile(r"(?:[A-Za-z]\.)+[A-Za-z]?\.?$")  # e.g. i.e. U.S. U.K.


def split_sentences(text: str) -> list[str]:
    """Split text into sentences without breaking on initials or abbreviations.

    "Founded by Thomas F. Frist Sr. and Jack C. Massey [2]." stays one
    sentence. A full stop followed by a lowercase word is not a boundary.
    """
    sentences: list[str] = []
    start = 0
    for match in _BOUNDARY.finditer(text):
        before = text[start:match.start()].split()
        word = before[-1] if before else ""
        rest = text[match.end():]
        if match.group(0).startswith(".") and word:
            bare = word.strip("([\"'")
            if (
                (len(bare) == 1 and bare.isalpha())
                or bare.lower() in _ABBREVIATIONS
                or _DOTTED.fullmatch(bare + ".")
            ):
                continue
        if rest[:1].islower():
            continue
        sentences.append(text[start:match.end()].strip())
        start = match.end()
    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return [s for s in sentences if s]
_LEADING_MARKERS = re.compile(r"^(?:\s*\[\d+(?:\s*,\s*\d+)*\])+")
_WORD = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be been by can do does for from has have how in into is it its "
    "of on or that the their them then there these this those to was were what when "
    "where which who why will with not but also than such each other more most only "
    "used use uses using".split()
)


def content_terms(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOPWORDS and len(w) > 1}


def parse_citations(text: str) -> list[int]:
    """All citation numbers in order of appearance (duplicates kept)."""
    numbers: list[int] = []
    for match in _MARKER.finditer(text):
        numbers.extend(int(n) for n in re.split(r"\s*,\s*", match.group(1)))
    return numbers


@dataclass(frozen=True)
class CitationCheck:
    is_valid: bool
    reason: str | None
    answer_text: str
    cited_numbers: tuple[int, ...]
    invalid_numbers: tuple[int, ...]
    claim_count: int
    supported_count: int
    unsupported_sentences: tuple[str, ...]

    @property
    def coverage(self) -> float:
        return self.supported_count / self.claim_count if self.claim_count else 0.0


class CitationValidator:
    def __init__(
        self,
        min_citation_coverage: float = 0.6,
        min_support_overlap: float = 0.2,
        insufficient_marker: str = INSUFFICIENT_EVIDENCE_MARKER,
    ) -> None:
        for name, value in (
            ("min_citation_coverage", min_citation_coverage),
            ("min_support_overlap", min_support_overlap),
        ):
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1.")
        self.min_citation_coverage = min_citation_coverage
        self.min_support_overlap = min_support_overlap
        self.insufficient_marker = insufficient_marker

    def _strip_invalid(self, text: str, valid: set[int]) -> tuple[str, list[int]]:
        invalid: list[int] = []

        def fix(match: re.Match) -> str:
            numbers = [int(n) for n in re.split(r"\s*,\s*", match.group(1))]
            good = [n for n in numbers if n in valid]
            invalid.extend(n for n in numbers if n not in valid)
            return "[" + ", ".join(str(n) for n in good) + "]" if good else ""

        cleaned = _MARKER.sub(fix, text)
        cleaned = re.sub(r"[ \t]+([.,;:!?])", r"\1", cleaned)
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
        return cleaned, invalid

    @staticmethod
    def _sentences(text: str) -> list[str]:
        raw = split_sentences(text)
        merged: list[str] = []
        for sentence in raw:
            # "...vectors. [1] Next sentence" puts [1] at the start of the next
            # fragment: move leading markers back to the sentence they close.
            lead = _LEADING_MARKERS.match(sentence)
            if lead and merged:
                merged[-1] = f"{merged[-1]} {lead.group(0).strip()}"
                sentence = sentence[lead.end():].strip()
            if sentence:
                merged.append(sentence)
        return merged

    def validate(self, answer: str, evidence: dict[int, str]) -> CitationCheck:
        if not isinstance(answer, str):
            raise ValueError("answer must be a string.")
        if not isinstance(evidence, dict) or not evidence:
            raise ValueError("evidence must be a non-empty dict of number -> text.")

        if not answer.strip() or self.insufficient_marker in answer:
            return CitationCheck(
                False,
                "The model reported that the evidence does not answer the question.",
                "", (), (), 0, 0, (),
            )

        text, invalid = self._strip_invalid(answer, set(evidence))
        claim_text = "\n".join(
            line for line in text.splitlines()
            if not line.strip().lower().startswith(NOT_COVERED_PREFIX.lower())
        )
        evidence_terms = {n: content_terms(t) for n, t in evidence.items()}

        claims = 0
        supported = 0
        unsupported: list[str] = []
        for sentence in self._sentences(claim_text):
            if sentence.lower().startswith(NOT_COVERED_PREFIX.lower()):
                continue
            words = _MARKER.sub("", sentence).split()
            if len(words) < 4:
                continue
            claims += 1
            cited = [n for n in parse_citations(sentence) if n in evidence]
            terms = content_terms(_MARKER.sub("", sentence))
            if cited and terms:
                support_terms = set().union(*(evidence_terms[n] for n in cited))
                if len(terms & support_terms) / len(terms) >= self.min_support_overlap:
                    supported += 1
                    continue
            unsupported.append(sentence)

        cited_numbers = tuple(dict.fromkeys(n for n in parse_citations(text) if n in evidence))
        reason = None
        if not cited_numbers:
            reason = "The answer did not cite any of the supplied evidence."
        elif claims and supported / claims < self.min_citation_coverage:
            reason = (
                f"Only {supported} of {claims} statements in the answer are backed "
                "by the cited evidence."
            )

        return CitationCheck(
            is_valid=reason is None,
            reason=reason,
            answer_text=text,
            cited_numbers=cited_numbers,
            invalid_numbers=tuple(invalid),
            claim_count=claims,
            supported_count=supported,
            unsupported_sentences=tuple(unsupported),
        )
