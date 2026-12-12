
"""Cross-Encoder reranking for retrieved document chunks."""

import math
from dataclasses import replace
from time import perf_counter
from typing import Any

from sentence_transformers import CrossEncoder

from app.core.config import get_settings
from app.models.retrieval import RetrievalResponse, RetrievalResult


class RerankingError(Exception):
    """Raised when Cross-Encoder reranking fails."""


class CrossEncoderReranker:
    """Rerank retrieved chunks using joint query-document relevance scoring."""

    def __init__(
        self,
        model_name: str | None = None,
        device: str = "cpu",
        batch_size: int = 16,
        model: Any | None = None,
    ) -> None:
        """Initialize the Cross-Encoder model or accept an injected model."""
        if not isinstance(device, str) or not device.strip():
            raise RerankingError("device must be a non-empty string.")

        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size <= 0
        ):
            raise RerankingError("batch_size must be a positive integer.")

        settings = get_settings()
        self.model_name = model_name or settings.reranker_model
        self.device = device
        self.batch_size = batch_size

        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise RerankingError("model_name must be a non-empty string.")

        if model is not None:
            if not callable(getattr(model, "predict", None)):
                raise RerankingError(
                    "Injected model must provide a callable predict method."
                )
            self.model = model
        else:
            try:
                self.model = CrossEncoder(
                    self.model_name,
                    device=self.device,
                )
            except Exception as exc:
                raise RerankingError(
                    f"Failed to load Cross-Encoder model "
                    f"{self.model_name!r}."
                ) from exc

    def _predict_scores(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Calculate and validate relevance scores for query-chunk pairs."""
        try:
            raw_scores = self.model.predict(
                pairs,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        except Exception as exc:
            raise RerankingError(
                "Cross-Encoder prediction failed."
            ) from exc

        if hasattr(raw_scores, "tolist"):
            raw_scores = raw_scores.tolist()

        if not isinstance(raw_scores, (list, tuple)):
            raw_scores = [raw_scores]

        if len(raw_scores) != len(pairs):
            raise RerankingError(
                "Cross-Encoder returned an unexpected number of scores."
            )

        scores: list[float] = []

        for raw_score in raw_scores:
            try:
                score = float(raw_score)
            except (TypeError, ValueError, OverflowError) as exc:
                raise RerankingError(
                    "Cross-Encoder returned a non-numeric score."
                ) from exc

            if not math.isfinite(score):
                raise RerankingError(
                    "Cross-Encoder returned a non-finite score."
                )

            scores.append(score)

        return scores

    def rerank(
        self,
        response: RetrievalResponse,
    ) -> RetrievalResponse:
        """Rerank all candidates in a retrieval response.

        The original retrieval score and rank are retained. The
        Cross-Encoder score and new ordering are stored separately.
        """
        if not isinstance(response, RetrievalResponse):
            raise RerankingError(
                "response must be a RetrievalResponse instance."
            )

        if not isinstance(response.results, list):
            raise RerankingError("response.results must be a list.")

        if not response.results:
            return response

        pairs: list[tuple[str, str]] = []

        for result in response.results:
            if not isinstance(result, RetrievalResult):
                raise RerankingError(
                    "Every response result must be a RetrievalResult."
                )

            pairs.append((response.query, result.chunk.text))

        start_time = perf_counter()
        scores = self._predict_scores(pairs)
        elapsed_ms = (perf_counter() - start_time) * 1000

        scored_results = [
            replace(
                result,
                rerank_score=score,
                rerank_rank=None,
            )
            for result, score in zip(response.results, scores)
        ]

        ordered_results = sorted(
            scored_results,
            key=lambda result: (
                -result.rerank_score,
                result.rank,
                str(result.chunk.chunk_id),
            ),
        )

        reranked_results = [
            replace(result, rerank_rank=rank)
            for rank, result in enumerate(ordered_results, start=1)
        ]

        metadata = dict(response.metadata)
        metadata.update(
            {
                "reranking_applied": True,
                "reranker_model": self.model_name,
                "reranker_device": self.device,
                "reranker_batch_size": self.batch_size,
                "reranked_candidate_count": len(reranked_results),
            }
        )

        return RetrievalResponse(
            query=response.query,
            results=reranked_results,
            retrieval_time_ms=response.retrieval_time_ms + elapsed_ms,
            metadata=metadata,
        )
