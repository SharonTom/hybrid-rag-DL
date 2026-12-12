
from uuid import uuid4

from app.core.config import get_settings
from app.models.chunk import Chunk
from app.models.retrieval import (
    RetrievalResponse,
    RetrievalResult,
    RetrievalSource,
)
from app.retrieval.corrective.relevance_evaluator import (
    RelevanceEvaluator,
)


def create_result(text, score, rank):
    chunk = Chunk(
        document_id=uuid4(),
        page_number=1,
        chunk_index=rank - 1,
        text=text,
        token_count=len(text.split()),
    )

    return RetrievalResult(
        chunk=chunk,
        score=0.01,
        source=RetrievalSource.HYBRID,
        rank=rank,
        rerank_score=score,
        rerank_rank=rank,
    )


def main():
    print("Starting configured relevance evaluator integration check...")

    settings = get_settings()
    threshold = settings.minimum_relevance_score

    print(f"Configured minimum relevance score: {threshold}")

    evaluator = RelevanceEvaluator(
        minimum_relevance_score=threshold
    )

    query = "How does self-attention calculate attention scores?"

    relevant_response = RetrievalResponse(
        query=query,
        results=[
            create_result(
                "Self-attention calculates attention scores using query and key vectors.",
                8.08,
                1,
            ),
            create_result(
                "Scaled dot-product attention uses query and key representations.",
                3.68,
                2,
            ),
        ],
        retrieval_time_ms=35.0,
    )

    irrelevant_response = RetrievalResponse(
        query=query,
        results=[
            create_result(
                "Gradient descent optimizes neural network parameters.",
                -10.69,
                1,
            ),
            create_result(
                "Convolutional neural networks extract image features.",
                -11.28,
                2,
            ),
        ],
        retrieval_time_ms=35.0,
    )

    print("\nScenario 1: Relevant retrieved evidence")
    relevant_decision = evaluator.evaluate(relevant_response)

    print(f"Relevant: {relevant_decision.is_relevant}")
    print(f"Reason: {relevant_decision.reason}")

    if not relevant_decision.is_relevant:
        raise AssertionError("Relevant evidence should pass the evaluator.")

    print("Answer generation: ALLOWED")

    print("\nScenario 2: Irrelevant retrieved evidence")
    irrelevant_decision = evaluator.evaluate(irrelevant_response)

    print(f"Relevant: {irrelevant_decision.is_relevant}")
    print(f"Reason: {irrelevant_decision.reason}")

    if irrelevant_decision.is_relevant:
        raise AssertionError("Irrelevant evidence should fail the evaluator.")

    print(
        "Response: I can't answer this question "
        "based on the available documents."
    )

    print("\nCONFIGURED RELEVANCE EVALUATOR INTEGRATION CHECK PASSED")


if __name__ == "__main__":
    main()

