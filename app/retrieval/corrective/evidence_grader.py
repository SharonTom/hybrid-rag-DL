"""Local three-way evidence grading with the cross-encoder (CRAG step 7C).

Uses two calibrated edges on the highest rerank score:

* top >= ``correct_threshold``            -> CORRECT
* ``incorrect_threshold`` <= top < upper  -> AMBIGUOUS
* top < ``incorrect_threshold`` / no hits -> INCORRECT

The lower edge is the binary gate threshold already in use (-3.68213).
The upper edge (1.70 by default) sits just above the highest score any
unanswerable calibration question reached. Both are configuration
values; recalibrate if the model, corpus or chunking changes.
"""

from __future__ import annotations

import math

from app.models.retrieval import RetrievalResponse
from app.retrieval.corrective.retrieval_decision import EvidenceAssessment, EvidenceCategory


class EvidenceGraderError(ValueError):
    pass


class CrossEncoderEvidenceGrader:
    def __init__(self, incorrect_threshold: float, correct_threshold: float) -> None:
        for name, value in (("incorrect_threshold", incorrect_threshold), ("correct_threshold", correct_threshold)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise EvidenceGraderError(f"{name} must be a finite number.")
        if correct_threshold < incorrect_threshold:
            raise EvidenceGraderError("correct_threshold must be >= incorrect_threshold.")
        self.incorrect_threshold = float(incorrect_threshold)
        self.correct_threshold = float(correct_threshold)

    def assess(self, response: RetrievalResponse) -> EvidenceAssessment:
        if not isinstance(response, RetrievalResponse):
            raise EvidenceGraderError("response must be a RetrievalResponse.")
        scores = [r.rerank_score for r in response.results if r.rerank_score is not None]
        if not scores:
            return EvidenceAssessment(EvidenceCategory.INCORRECT, "No scored evidence was retrieved.")
        top = max(scores)
        if top >= self.correct_threshold:
            category = EvidenceCategory.CORRECT
            reason = f"Top relevance {top:.2f} is at or above the CORRECT edge {self.correct_threshold:.2f}."
        elif top >= self.incorrect_threshold:
            category = EvidenceCategory.AMBIGUOUS
            reason = (
                f"Top relevance {top:.2f} is between {self.incorrect_threshold:.2f} "
                f"and {self.correct_threshold:.2f}."
            )
        else:
            category = EvidenceCategory.INCORRECT
            reason = f"Top relevance {top:.2f} is below the minimum {self.incorrect_threshold:.2f}."
        return EvidenceAssessment(category, reason, top_score=top)
