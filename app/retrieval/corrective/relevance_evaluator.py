
"""Evaluates reranked retrieval results using a configurable relevance threshold."""

import math

from app.models.retrieval import RetrievalResponse, RetrievalResult
from app.retrieval.corrective.retrieval_decision import (
    RetrievalDecision,
)


class RelevanceEvaluationError(ValueError):
    """Raised when relevance evaluation receives invalid input."""


class RelevanceEvaluator:
    """Converts cross-encoder relevance scores into a binary decision."""

    def __init__(self, minimum_relevance_score: float):
        """Initialize the evaluator with an explicit score threshold."""

        if (
            isinstance(minimum_relevance_score, bool)
            or not isinstance(minimum_relevance_score, (int, float))
            or not math.isfinite(minimum_relevance_score)
        ):
            raise RelevanceEvaluationError(
                "minimum_relevance_score must be a finite number."
            )

        self.minimum_relevance_score = float(minimum_relevance_score)

    def evaluate(self, response: RetrievalResponse) -> RetrievalDecision:
        """Evaluate reranked candidates and return a binary relevance decision."""

        if not isinstance(response, RetrievalResponse):
            raise RelevanceEvaluationError(
                "response must be a RetrievalResponse instance."
            )

        if not isinstance(response.results, list):
            raise RelevanceEvaluationError(
                "response.results must be a list."
            )

        if not response.results:
            return RetrievalDecision(
                is_relevant=False,
                reason="No retrieval results were found.",
            )

        scores: list[float] = []

        for result in response.results:
            if not isinstance(result, RetrievalResult):
                raise RelevanceEvaluationError(
                    "Every result must be a RetrievalResult instance."
                )

            score = result.rerank_score

            if (
                isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not math.isfinite(score)
            ):
                raise RelevanceEvaluationError(
                    "Every retrieval result must have a finite rerank_score."
                )

            scores.append(float(score))

        highest_score = max(scores)

        if highest_score >= self.minimum_relevance_score:
            return RetrievalDecision(
                is_relevant=True,
                reason=(
                    f"Highest cross-encoder score ({highest_score:.4f}) "
                    f"meets the minimum threshold "
                    f"({self.minimum_relevance_score:.4f})."
                ),
            )

        return RetrievalDecision(
            is_relevant=False,
            reason=(
                f"Highest cross-encoder score ({highest_score:.4f}) "
                f"is below the minimum threshold "
                f"({self.minimum_relevance_score:.4f})."
            ),
        )
