"""Request and response schemas for the chat API (Phase 5, Step 16)."""

from uuid import UUID

from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    """A question submitted from the UI."""

    question: str = Field(min_length=1, max_length=2000)
    document_id: UUID | None = None

    @field_validator("question")
    @classmethod
    def _strip_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question cannot be blank.")
        return value


class Citation(BaseModel):
    """One piece of evidence the answer cites, numbered like [1], [2]."""

    number: int
    chunk_id: UUID
    document_id: UUID
    filename: str
    page_number: int
    section_title: str | None = None
    text: str
    rerank_score: float | None = None


class SourceDocument(BaseModel):
    """A document that at least one citation comes from."""

    document_id: UUID
    filename: str
    pages: list[int]
    citation_numbers: list[int]


class AnswerMetrics(BaseModel):
    """Retrieval numbers shown under the answer."""

    chunks_searched: int
    candidates_reranked: int | None = None
    top_relevance_score: float | None = None


class ChatResponse(BaseModel):
    """The answer, its citations and the documents they come from."""

    question: str
    answer: str
    answered: bool
    abstain_reason: str | None = None
    generator: str
    citations: list[Citation]
    documents: list[SourceDocument]
    latency_ms: float
    metrics: AnswerMetrics | None = None


class DocumentInfo(BaseModel):
    """A document available for questions."""

    document_id: UUID
    filename: str
    page_count: int | None = None
    chunk_count: int


class HealthResponse(BaseModel):
    status: str
    ready: bool
    document_count: int
    detail: str | None = None
