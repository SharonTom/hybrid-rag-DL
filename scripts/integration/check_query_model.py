"""Manual integration check for the Query domain model."""

from app.models.query import Query
from app.models.retrieval import RetrievalResponse


def main() -> None:
    query = Query(
        text="Explain Multi-Head Attention and Grouped-Query Attention",
        metadata={
            "conversation_id": "demo-conversation",
            "source": "user",
        },
    )

    # Simulate an empty retrieval response for this query.
    retrieval_response = RetrievalResponse(
        query=query.text,
        results=[],
        retrieval_time_ms=12.5,
        metadata={"query_id": str(query.query_id)},
    )

    print("Query integration check successful")
    print("Query ID:", query.query_id)
    print("Query:", query.text)
    print("Created at:", query.created_at.isoformat())
    print("Retrieval query matches:", retrieval_response.query == query.text)
    print(
        "Query ID preserved:",
        retrieval_response.metadata["query_id"] == str(query.query_id),
    )


if __name__ == "__main__":
    main()