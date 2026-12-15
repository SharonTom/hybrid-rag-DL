"""FastAPI application for the Hybrid RAG system (Phase 5, Step 16).

Run:  uv run uvicorn app.api.main:app --port 8000

One app serves the chat, document and health endpoints that the UI in
``ui/rag_ui.py`` uses. Heavy services (models, Qdrant, indexing) are
built at startup by ``app.api.bootstrap.build_app_services``; tests pass
their own ``service_factory`` with fakes.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from uuid import UUID, uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.api.chat_service import ChatService
from app.api.schemas import (
    ChatRequest,
    ChatResponse,
    DeleteResponse,
    DocumentInfo,
    HealthResponse,
    KaggleDatasetRequest,
    UploadResponse,
)

logger = logging.getLogger(__name__)


@dataclass
class AppServices:
    """Everything the routes need. Only ``chat`` is required."""

    chat: ChatService
    documents: object | None = None  # DocumentService
    repository: object | None = None  # DocumentRepository
    readiness: Callable[[], bool] | None = None  # e.g. Qdrant health check
    kaggle_ingest: Callable[[KaggleDatasetRequest], object] | None = None


def create_app(service_factory=None) -> FastAPI:
    """Create the app. ``service_factory(close_callbacks)`` returns AppServices or a ChatService."""

    if service_factory is None:
        from app.api.bootstrap import build_app_services

        service_factory = build_app_services

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        close_callbacks: list = []
        app.state.services = None
        app.state.startup_error = None
        try:
            built = service_factory(close_callbacks)
            app.state.services = built if isinstance(built, AppServices) else AppServices(chat=built)
        except Exception as exc:  # keep serving /health with the reason
            app.state.startup_error = f"{type(exc).__name__}: {exc}"
            logger.error("Service failed to start: %s", app.state.startup_error)
        yield
        for close in reversed(close_callbacks):
            try:
                close()
            except Exception:  # pragma: no cover - best effort on shutdown
                logger.exception("Shutdown callback failed")

    app = FastAPI(title="Hybrid RAG", version="0.3.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["*"],
    )

    def services() -> AppServices:
        built = app.state.services
        if built is None:
            raise HTTPException(status_code=503, detail=app.state.startup_error or "Service is starting.")
        return built

    def document_service():
        built = services()
        if built.documents is None:
            raise HTTPException(status_code=503, detail="Document management is not available.")
        return built.documents

    @app.get("/health", response_model=HealthResponse)
    def health():
        built = app.state.services
        return HealthResponse(
            status="ready" if built is not None else "not_ready",
            ready=built is not None,
            document_count=len(built.chat.documents) if built is not None else 0,
            detail=app.state.startup_error,
        )

    @app.get("/ready")
    def ready():
        built = app.state.services
        if built is None:
            raise HTTPException(status_code=503, detail=app.state.startup_error or "starting")
        if built.readiness is not None:
            try:
                ok = built.readiness()
            except Exception as exc:
                raise HTTPException(status_code=503, detail=f"Dependency check failed: {exc}")
            if not ok:
                raise HTTPException(status_code=503, detail="Qdrant is not healthy")
        return {"status": "ready"}

    @app.post("/api/chat", response_model=ChatResponse)
    def chat(request: ChatRequest):
        built = services()
        try:
            response = built.chat.ask(request.question, request.document_id)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except RuntimeError as exc:
            logger.error("Chat failed: %s", exc)
            raise HTTPException(status_code=503, detail=str(exc))
        if built.repository is not None:
            try:
                built.repository.save_chat_turn(
                    str(request.session_id or uuid4()),
                    request.question,
                    response.answer,
                    [c.model_dump(mode="json", exclude={"text"}) for c in response.citations],
                    {"answered": response.answered, "provider": response.provider, "model": response.model,
                     "correction": response.correction.status if response.correction else None},
                )
            except Exception:
                logger.exception("Saving the chat turn failed")
        return response

    @app.get("/api/documents", response_model=list[DocumentInfo])
    def list_documents():
        built = app.state.services
        if built is None:
            return []
        return [
            DocumentInfo(
                document_id=r.document_id,
                filename=r.filename,
                page_count=r.page_count,
                chunk_count=r.chunk_count,
                source=r.source,
            )
            for r in list(built.chat.documents.values())
        ]

    @app.post("/api/documents", response_model=UploadResponse)
    def upload_document(file: UploadFile = File(...)):
        from app.application.document_service import (
            IngestionFailedError,
            InvalidUploadError,
            UploadTooLargeError,
        )

        service = document_service()
        try:
            result = service.ingest_upload(file.filename, file.file)
        except InvalidUploadError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except UploadTooLargeError as exc:
            raise HTTPException(status_code=413, detail=str(exc))
        except IngestionFailedError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        record = result.record
        return UploadResponse(
            document_id=record.document_id,
            filename=record.filename,
            status=result.status,
            chunk_count=record.chunk_count,
            page_count=record.page_count,
            quality_status=result.quality_status,
            message="This document is already indexed." if result.status == "DUPLICATE" else None,
        )

    @app.get("/api/documents/{document_id}")
    def document_status(document_id: UUID):
        built = services()
        if built.repository is None:
            record = built.chat.documents.get(document_id)
            if record is None:
                raise HTTPException(status_code=404, detail="Document not found")
            return {"id": str(document_id), "filename": record.filename, "status": "INDEXED"}
        row = built.repository.get(document_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Document not found")
        if row["status"] == "FAILED":
            row["error_message"] = built.repository.last_error(document_id)
        return row

    @app.delete("/api/documents/{document_id}", response_model=DeleteResponse)
    def delete_document(document_id: UUID):
        from app.application.document_service import DocumentError, DocumentNotFoundError

        service = document_service()
        try:
            removed = service.delete(document_id)
        except DocumentNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except DocumentError as exc:
            raise HTTPException(status_code=500, detail=str(exc))
        return DeleteResponse(document_id=document_id, status="DELETED", removed_chunks=removed)

    @app.get("/api/documents/{document_id}/file")
    def document_file(document_id: UUID):
        record = services().chat.documents.get(document_id)
        if record is None or not Path(record.source_path).is_file():
            raise HTTPException(status_code=404, detail="Document not found.")
        return FileResponse(
            record.source_path,
            media_type="application/pdf",
            filename=record.filename,
            content_disposition_type="inline",
        )

    @app.post("/api/datasets/kaggle")
    def ingest_kaggle_dataset(request: KaggleDatasetRequest):
        built = services()
        if built.kaggle_ingest is None:
            raise HTTPException(status_code=503, detail="Kaggle ingestion is not available.")
        try:
            return built.kaggle_ingest(request)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc))

    @app.get("/api/admin/consistency")
    def consistency():
        return document_service().consistency_report()

    return app


app = create_app()
