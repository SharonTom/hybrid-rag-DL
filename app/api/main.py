"""FastAPI application for the Hybrid RAG system."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from shutil import copyfileobj
from uuid import UUID, uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from fastapi.responses import FileResponse

from app.application.rag_service import RAGService
from app.api.chat_service import ChatService
from app.api.schemas import ChatRequest as ChatSchemaRequest
from app.chunking.chunk_builder import ChunkBuilder
from app.chunking.chunk_validator import ChunkValidator
from app.chunking.metadata_enricher import MetadataEnricher
from app.chunking.section_builder import SectionBuilder
from app.chunking.structure_detector import StructureDetector
from app.chunking.text_segmenter import TextSegmenter
from app.chunking.token_counter import TokenCounter
from app.core.config import get_settings
from app.core.database import Database
from app.embeddings.bge_embedding_provider import BGEEmbeddingProvider
from app.embeddings.embedding_service import EmbeddingService
from app.embeddings.pdf_embedding_pipeline import PDFEmbeddingPipeline
from app.ingestion.pdf_ingestion import PDFIngestionService
from app.ingestion.pdf_quality import PDFQualityAnalyzer
from app.ingestion.kaggle_dataset import (
    KaggleDatasetLoader,
    KaggleMarkdownChunker,
)
from app.vector_store.collection_manager import CollectionManager
from app.vector_store.qdrant_connection import QdrantConnection
from app.vector_store.vector_upsert import VectorUpsert


settings = get_settings()
database = Database(settings.sqlite_db_path)
rag_service = RAGService()

app = FastAPI(title="Hybrid RAG", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    document_id: UUID | None = None
    session_id: UUID | None = None


class ChatResponse(BaseModel):
    answer: str
    citations: list[dict]
    correction_status: str
    provider: str | None
    model: str | None
    evidence_count: int
    abstained: bool


class KaggleDatasetRequest(BaseModel):
    file_path: str | None = None
    sql_query: str | None = None
    pandas_kwargs: dict[str, object] | None = None


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@app.get("/api/v1/health")
def health():
    return {"status": "healthy", "service": settings.app_name}


@app.get("/api/v1/ready")
def ready():
    try:
        connection = QdrantConnection()
        health = connection.health_check()
        connection.close()
        return {"status": "ready" if health.is_healthy else "degraded", "qdrant": health.is_healthy}
    except Exception as exc:
        raise HTTPException(status_code=503, detail={"status": "not_ready", "dependency": "qdrant", "message": str(exc)})


@app.post("/api/v1/documents")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required")
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted")

    raw_dir = Path("data/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    target = raw_dir / file.filename

    with target.open("wb") as destination:
        copyfileobj(file.file, destination)

    content_hash = sha256_file(target)
    existing = database.fetchone("SELECT * FROM documents WHERE content_hash = ?", (content_hash,))
    if existing:
        return {"document_id": existing["id"], "status": "DUPLICATE", "message": "Document is already indexed"}

    now = utc_now()
    document_id = str(uuid4())
    version_id = str(uuid4())
    job_id = str(uuid4())

    with database.connect() as connection:
        connection.execute(
            "INSERT INTO documents (id, filename, content_hash, current_version_id, status, source_path, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (document_id, target.name, content_hash, version_id, "PROCESSING", str(target.resolve()), now, now),
        )
        connection.execute(
            "INSERT INTO document_versions (id, document_id, version_number, content_hash, extraction_version, chunking_config, embedding_model, qdrant_collection, indexed_chunk_count, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (version_id, document_id, 1, content_hash, "pdf-v1", json.dumps({"target": 400, "max": 500, "overlap": 60}), settings.embedding_model, settings.qdrant_collection, 0, "PROCESSING", now),
        )
        connection.execute(
            "INSERT INTO ingestion_jobs (id, document_id, document_version_id, status, started_at, retry_count, error_message) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (job_id, document_id, version_id, "PROCESSING", now, 0, None),
        )

    try:
        token_counter = TokenCounter.from_pretrained(settings.embedding_model)
        provider = BGEEmbeddingProvider(model_name=settings.embedding_model, device=settings.embedding_device)
        pipeline = PDFEmbeddingPipeline(
            ingestion_service=PDFIngestionService(),
            quality_analyzer=PDFQualityAnalyzer(),
            structure_detector=StructureDetector(),
            text_segmenter=TextSegmenter(),
            section_builder=SectionBuilder(),
            chunk_builder=ChunkBuilder(token_counter),
            metadata_enricher=MetadataEnricher(),
            chunk_validator=ChunkValidator(token_counter),
            embedding_service=EmbeddingService(provider, settings.embedding_batch_size),
        )
        result = pipeline.run(target)

        connection = QdrantConnection()
        collection = CollectionManager(connection, vector_size=settings.embedding_dimensions)
        collection.ensure_collection()
        upsert = VectorUpsert(connection, vector_size=settings.embedding_dimensions)
        upsert_result = upsert.upsert(result.chunks, result.embeddings)
        connection.close()

        completed = utc_now()
        with database.connect() as db:
            db.execute("UPDATE documents SET status = ?, updated_at = ? WHERE id = ?", ("INDEXED", completed, document_id))
            db.execute("UPDATE document_versions SET indexed_chunk_count = ?, status = ? WHERE id = ?", (upsert_result.upserted_count, "INDEXED", version_id))
            db.execute("UPDATE ingestion_jobs SET status = ?, completed_at = ?, error_message = NULL WHERE id = ?", ("COMPLETED", completed, job_id))

        return {
            "document_id": document_id,
            "status": "INDEXED",
            "chunk_count": upsert_result.upserted_count,
            "quality_status": result.quality_report.status.value,
        }
    except Exception as exc:
        completed = utc_now()
        with database.connect() as db:
            db.execute("UPDATE documents SET status = ?, updated_at = ? WHERE id = ?", ("FAILED", completed, document_id))
            db.execute("UPDATE document_versions SET status = ? WHERE id = ?", ("FAILED", version_id))
            db.execute("UPDATE ingestion_jobs SET status = ?, completed_at = ?, error_message = ? WHERE id = ?", ("FAILED", completed, str(exc), job_id))
        raise HTTPException(status_code=500, detail={"status": "FAILED", "message": str(exc)})


@app.get("/api/v1/documents")
def list_documents():
    return {"documents": database.fetchall("SELECT id, filename, content_hash, status, created_at, updated_at FROM documents ORDER BY created_at DESC")}


@app.get("/api/v1/documents/{document_id}")
def document_status(document_id: UUID):
    document = database.fetchone("SELECT * FROM documents WHERE id = ?", (str(document_id),))
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    return document


@app.post("/api/v1/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    session_id = request.session_id or uuid4()
    try:
        answer = rag_service.answer(request.question, request.document_id)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    now = utc_now()
    database.execute(
        "INSERT INTO chat_messages (id, session_id, role, content, citations, metadata, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (str(uuid4()), str(session_id), "user", request.question, None, json.dumps({"document_id": str(request.document_id) if request.document_id else None}), now),
    )
    database.execute(
        "INSERT INTO chat_messages (id, session_id, role, content, citations, metadata, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (str(uuid4()), str(session_id), "assistant", answer.answer, json.dumps(answer.citations), json.dumps({"provider": answer.provider, "model": answer.model}), now),
    )

    return ChatResponse(
        answer=answer.answer,
        citations=answer.citations,
        correction_status=answer.correction_status,
        provider=answer.provider,
        model=answer.model,
        evidence_count=answer.evidence_count,
        abstained=answer.abstained,
    )


@app.delete("/api/v1/documents/{document_id}")
def delete_document(document_id: UUID):
    document = database.fetchone("SELECT * FROM documents WHERE id = ?", (str(document_id),))
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")

    now = utc_now()
    database.execute("UPDATE documents SET status = ?, updated_at = ? WHERE id = ?", ("DELETING", now, str(document_id)))

    try:
        connection = QdrantConnection()
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        connection.client.delete(
            collection_name=settings.qdrant_collection,
            points_selector=Filter(must=[FieldCondition(key="document_id", match=MatchValue(value=str(document_id)))]),
            wait=True,
        )
        connection.close()
        database.execute("UPDATE documents SET status = ?, updated_at = ? WHERE id = ?", ("DELETED", now, str(document_id)))
        return {"document_id": str(document_id), "status": "DELETED"}
    except Exception as exc:
        database.execute("UPDATE documents SET status = ?, updated_at = ? WHERE id = ?", ("FAILED", now, str(document_id)))
        raise HTTPException(status_code=500, detail=f"Document deletion failed: {exc}")


@app.post("/api/v1/datasets/kaggle")
def ingest_kaggle_dataset(request: KaggleDatasetRequest):
    """Load enterprise-rag-markdown records and index them for semantic search."""
    file_path = request.file_path or settings.kaggle_dataset_file
    if not file_path:
        raise HTTPException(
            status_code=400,
            detail="file_path is required (for example, 'data.csv' or 'dataset.parquet')",
        )

    now = utc_now()

    try:
        result = KaggleDatasetLoader().load(
            file_path=file_path,
            sql_query=request.sql_query or settings.kaggle_dataset_sql_query,
            pandas_kwargs=request.pandas_kwargs,
        )

        existing = database.fetchone(
            "SELECT * FROM documents WHERE content_hash = ?",
            (result.content_hash,),
        )
        if existing:
            return {
                "document_id": existing["id"],
                "status": "DUPLICATE",
                "message": "Kaggle dataset is already indexed",
                "row_count": result.row_count,
            }

        from uuid import uuid5, NAMESPACE_URL

        document_id = str(uuid5(NAMESPACE_URL, f"kaggle:{result.handle}:{result.file_path}"))
        version_id = str(uuid4())
        job_id = str(uuid4())
        source_path = f"kaggle://{result.handle}/{result.file_path}"

        with database.connect() as connection:
            connection.execute(
                "INSERT INTO documents (id, filename, content_hash, current_version_id, status, source_path, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    document_id,
                    result.file_path,
                    result.content_hash,
                    version_id,
                    "PROCESSING",
                    source_path,
                    now,
                    now,
                ),
            )
            connection.execute(
                "INSERT INTO document_versions (id, document_id, version_number, content_hash, extraction_version, chunking_config, embedding_model, qdrant_collection, indexed_chunk_count, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    version_id,
                    document_id,
                    1,
                    result.content_hash,
                    "kaggle-pandas-v1",
                    json.dumps({"target": 400, "max": 500, "overlap": 60}),
                    settings.embedding_model,
                    settings.qdrant_collection,
                    0,
                    "PROCESSING",
                    now,
                ),
            )
            connection.execute(
                "INSERT INTO ingestion_jobs (id, document_id, document_version_id, status, started_at, retry_count, error_message) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    job_id,
                    document_id,
                    version_id,
                    "PROCESSING",
                    now,
                    0,
                    None,
                ),
            )

        token_counter = TokenCounter.from_pretrained(settings.embedding_model)
        chunker = KaggleMarkdownChunker(
            token_counter=token_counter,
            target_tokens=400,
            overlap_tokens=60,
        )
        chunks = chunker.chunk(UUID(document_id), result)
        if not chunks:
            raise RuntimeError("The Kaggle dataset produced no chunks")

        provider = BGEEmbeddingProvider(
            model_name=settings.embedding_model,
            device=settings.embedding_device,
        )
        embeddings = EmbeddingService(provider, settings.embedding_batch_size).generate(chunks)

        qdrant_connection = QdrantConnection()
        collection = CollectionManager(qdrant_connection, vector_size=settings.embedding_dimensions)
        collection.ensure_collection()
        upsert_result = VectorUpsert(
            qdrant_connection,
            vector_size=settings.embedding_dimensions,
        ).upsert(chunks, embeddings)
        qdrant_connection.close()

        completed = utc_now()
        with database.connect() as connection:
            connection.execute(
                "UPDATE documents SET status = ?, updated_at = ? WHERE id = ?",
                ("INDEXED", completed, document_id),
            )
            connection.execute(
                "UPDATE document_versions SET indexed_chunk_count = ?, status = ? WHERE id = ?",
                (upsert_result.upserted_count, "INDEXED", version_id),
            )
            connection.execute(
                "UPDATE ingestion_jobs SET status = ?, completed_at = ?, error_message = NULL WHERE id = ?",
                ("COMPLETED", completed, job_id),
            )

        return {
            "document_id": document_id,
            "status": "INDEXED",
            "file_path": file_path,
            "row_count": result.row_count,
            "chunk_count": upsert_result.upserted_count,
        }

    except HTTPException:
        raise
    except Exception as exc:
        document_id_value = locals().get("document_id")
        version_id_value = locals().get("version_id")
        job_id_value = locals().get("job_id")
        completed = utc_now()
        if document_id_value:
            with database.connect() as connection:
                connection.execute(
                    "UPDATE documents SET status = ?, updated_at = ? WHERE id = ?",
                    ("FAILED", completed, document_id_value),
                )
                if version_id_value:
                    connection.execute(
                        "UPDATE document_versions SET status = ? WHERE id = ?",
                        ("FAILED", version_id_value),
                    )
                if job_id_value:
                    connection.execute(
                        "UPDATE ingestion_jobs SET status = ?, completed_at = ?, error_message = ? WHERE id = ?",
                        ("FAILED", completed, str(exc), job_id_value),
                    )
        raise HTTPException(status_code=500, detail={"status": "FAILED", "message": str(exc)})


def create_app(service_factory) -> FastAPI:
    """Create a Chat API app with injectable startup service construction."""
    created_app = FastAPI(title="Hybrid RAG Chat API", version="0.2.0")
    created_app.state.chat_service = None
    created_app.state.close_callbacks = []
    created_app.state.startup_error = None

    @created_app.on_event("startup")
    def startup() -> None:
        try:
            created_app.state.chat_service = service_factory(created_app.state.close_callbacks)
        except Exception as exc:
            created_app.state.chat_service = None
            created_app.state.startup_error = str(exc)

    @created_app.on_event("shutdown")
    def shutdown() -> None:
        for callback in reversed(created_app.state.close_callbacks):
            try:
                callback()
            except Exception:
                pass

    @created_app.get("/health")
    def chat_health():
        service = created_app.state.chat_service
        return {
            "status": "ready" if service is not None else "not_ready",
            "ready": service is not None,
            "document_count": len(service.documents) if service is not None else 0,
            "detail": created_app.state.startup_error,
        }

    @created_app.post("/api/chat")
    def chat_api(request: ChatSchemaRequest):
        service = created_app.state.chat_service
        if service is None:
            detail = created_app.state.startup_error or "Chat service is unavailable"
            raise HTTPException(status_code=503, detail=detail)
        try:
            return service.ask(request.question, request.document_id)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @created_app.get("/api/documents")
    def chat_documents():
        service = created_app.state.chat_service
        if service is None:
            return []
        return [
            {
                "document_id": record.document_id,
                "filename": record.filename,
                "page_count": record.page_count,
                "chunk_count": record.chunk_count,
            }
            for record in service.documents.values()
        ]

    @created_app.get("/api/documents/{document_id}/file")
    def chat_document_file(document_id: UUID):
        service = created_app.state.chat_service
        if service is None:
            raise HTTPException(status_code=503, detail="Chat service is unavailable")
        record = service.documents.get(document_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Document not found")
        if not record.source_path.exists():
            raise HTTPException(status_code=404, detail="PDF file not found")
        return FileResponse(record.source_path, media_type="application/pdf", filename=record.filename)

    return created_app
