
"""Orchestrate hybrid retrieval and cross-encoder reranking."""

from time import perf_counter
from uuid import UUID

from app.models.query import Query
from app.models.retrieval import RetrievalResponse


class RetrievalPipelineError(Exception):
    """Raised when retrieval pipeline orchestration fails."""


class RetrievalPipeline:
    """Coordinate hybrid retrieval and cross-encoder reranking."""

    def __init__(self, hybrid_retriever, reranker, final_top_k: int | None = None):
        """Initialize the pipeline with retrieval and reranking components.

        ``final_top_k`` keeps only the best reranked results. The hybrid
        retriever should return a wider candidate pool than this, so the
        cross-encoder can promote passages that RRF ranked lower.
        ``None`` keeps every reranked candidate.
        """

        if final_top_k is not None and (
            isinstance(final_top_k, bool) or not isinstance(final_top_k, int) or final_top_k <= 0
        ):
            raise RetrievalPipelineError("final_top_k must be a positive integer or None.")
        self.final_top_k = final_top_k

        if not callable(getattr(hybrid_retriever, "search", None)):
            raise RetrievalPipelineError(
                "hybrid_retriever must provide a callable search method."
            )

        if not callable(getattr(reranker, "rerank", None)):
            raise RetrievalPipelineError(
                "reranker must provide a callable rerank method."
            )

        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker

    def search(
        self,
        query: Query,
        document_id: UUID | None = None,
    ) -> RetrievalResponse:
        """Retrieve, fuse, rerank, and return the final candidate results."""

        if not isinstance(query, Query):
            raise RetrievalPipelineError("query must be a Query object.")

        if document_id is not None and not isinstance(document_id, UUID):
            raise RetrievalPipelineError("document_id must be a UUID or None.")

        start_time = perf_counter()

        try:
            # Stage 1: Dense + BM25 + RRF hybrid retrieval.
            hybrid_response = self.hybrid_retriever.search(
                query,
                document_id=document_id,
            )

            if not isinstance(hybrid_response, RetrievalResponse):
                raise RetrievalPipelineError(
                    "Hybrid retriever must return a RetrievalResponse."
                )

            if hybrid_response.query != query.text:
                raise RetrievalPipelineError(
                    "Hybrid retrieval response query does not match input query."
                )

            hybrid_time_ms = hybrid_response.retrieval_time_ms

            # Stage 2: Cross-Encoder reranking.
            reranked_response = self.reranker.rerank(hybrid_response)

            if not isinstance(reranked_response, RetrievalResponse):
                raise RetrievalPipelineError(
                    "Reranker must return a RetrievalResponse."
                )

            if reranked_response.query != query.text:
                raise RetrievalPipelineError(
                    "Reranked response query does not match input query."
                )

            reranking_time_ms = max(
                0.0,
                reranked_response.retrieval_time_ms - hybrid_time_ms,
            )

            ranked = sorted(
                reranked_response.results,
                key=lambda r: r.rerank_rank if r.rerank_rank is not None else r.rank,
            )
            final_results = ranked if self.final_top_k is None else ranked[: self.final_top_k]

            pipeline_time_ms = (perf_counter() - start_time) * 1000

            # Stage 3: Preserve metadata from both components.
            metadata = dict(hybrid_response.metadata)
            metadata.update(reranked_response.metadata)

            metadata.update(
                {
                    "retrieval_pipeline": "HYBRID_RRF_CROSS_ENCODER",
                    "hybrid_retrieval_time_ms": hybrid_time_ms,
                    "reranking_time_ms": reranking_time_ms,
                    "pipeline_latency_ms": pipeline_time_ms,
                    "input_candidate_count": len(hybrid_response.results),
                    "final_result_count": len(final_results),
                }
            )

            return RetrievalResponse(
                query=query.text,
                results=final_results,
                retrieval_time_ms=pipeline_time_ms,
                metadata=metadata,
            )

        except RetrievalPipelineError:
            raise

        except Exception as exc:
            raise RetrievalPipelineError(
                f"Retrieval pipeline execution failed: {exc}"
            ) from exc
