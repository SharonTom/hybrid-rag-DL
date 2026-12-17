"""Request and response schemas for the chat API (Phase 5, Step 16)."""

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    """A question submitted from the UI."""

    question: str = Field(min_length=1, max_length=2000)
    document_id: UUID | None = None
    session_id: UUID | None = None

    @field_validator("question")
    @classmethod
    def _strip_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question cannot be blank.")
        return value


class Citation(BaseModel):
    """One piece of evidence the answer cites, numbered like [1], [2].

    ``source_type`` is "document" for indexed PDFs and "web" for results
    from the CRAG web fallback (then ``url`` is set and ``filename`` holds
    the page title).
    """

    number: int
    source_type: Literal["document", "web"] = "document"
    chunk_id: UUID
    document_id: UUID | None = None
    filename: str
    page_number: int | None = None
    section_title: str | None = None
    url: str | None = None
    text: str
    rerank_score: float | None = None


class SourceDocument(BaseModel):
    """A document that at least one citation comes from."""

    document_id: UUID
    filename: str
    pages: list[int]
    citation_numbers: list[int]


class WebSource(BaseModel):
    """A web page that at least one citation comes from."""

    url: str
    title: str
    citation_numbers: list[int]


class AnswerMetrics(BaseModel):
    """Retrieval numbers shown under the answer."""

    chunks_searched: int
    candidates_reranked: int | None = None
    top_relevance_score: float | None = None
    context_tokens: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None


class CorrectionAttemptInfo(BaseModel):
    number: int
    strategy: str
    queries: list[str]
    new_candidates: int
    top_score: float | None = None
    category: str


class CorrectionInfo(BaseModel):
    """What the CRAG step decided, for display and debugging."""

    status: str
    initial_category: str
    final_category: str
    reason: str
    attempts: list[CorrectionAttemptInfo] = []
    judge_used: bool = False
    web_used: bool = False
    web_error: str | None = None
    web_query: str | None = None  # what the web follow-up searched for, if it ran


class ChatResponse(BaseModel):
    """The answer, its citations and the documents they come from."""

    question: str
    answer: str
    answered: bool
    abstain_reason: str | None = None
    generator: str
    citations: list[Citation]
    documents: list[SourceDocument]
    web_sources: list[WebSource] = []
    latency_ms: float
    metrics: AnswerMetrics | None = None
    provider: str | None = None
    model: str | None = None
    correction: CorrectionInfo | None = None
    warnings: list[str] = []


class DocumentInfo(BaseModel):
    """A document available for questions."""

    document_id: UUID
    filename: str
    page_count: int | None = None
    chunk_count: int
    status: str = "INDEXED"
    source: str = "dataset"


class UploadResponse(BaseModel):
    document_id: UUID
    filename: str
    status: Literal["INDEXED", "DUPLICATE"]
    chunk_count: int
    page_count: int | None = None
    quality_status: str | None = None
    message: str | None = None


class DeleteResponse(BaseModel):
    document_id: UUID
    status: Literal["DELETED"]
    removed_chunks: int


class KaggleDatasetRequest(BaseModel):
    file_path: str | None = None
    sql_query: str | None = None


class HealthResponse(BaseModel):
    status: str
    ready: bool
    document_count: int
    detail: str | None = None
