"""FastAPI app: chat, documents and health (Phase 5, Step 16, minimal).

Run:  uv run uvicorn app.api.main:app --port 8000
"""

from contextlib import asynccontextmanager
from pathlib import Path
from uuid import UUID

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from app.api.schemas import ChatRequest, ChatResponse, DocumentInfo, HealthResponse
from app.core.config import PROJECT_ROOT

DATASET_DIR = PROJECT_ROOT / "dataset"


def create_app(service_factory=None) -> FastAPI:
    """Create the app. ``service_factory(close_callbacks)`` returns a ChatService."""

    if service_factory is None:
        from app.api.bootstrap import build_chat_service

        def service_factory(close_callbacks):
            return build_chat_service(DATASET_DIR, close_callbacks)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        close_callbacks: list = []
        app.state.service = None
        app.state.startup_error = None
        try:
            app.state.service = service_factory(close_callbacks)
        except Exception as exc:  # keep serving /health with the reason
            app.state.startup_error = f"{type(exc).__name__}: {exc}"
            print(f"Chat service failed to start: {app.state.startup_error}")
        yield
        for close in close_callbacks:
            close()

    app = FastAPI(title="Hybrid RAG API", lifespan=lifespan)

    def get_service():
        if app.state.service is None:
            raise HTTPException(
                status_code=503,
                detail=app.state.startup_error or "Chat service is not ready.",
            )
        return app.state.service

    @app.get("/health", response_model=HealthResponse)
    def health():
        service = app.state.service
        return HealthResponse(
            status="ok" if service else "degraded",
            ready=service is not None,
            document_count=len(service.documents) if service else 0,
            detail=app.state.startup_error,
        )

    @app.post("/api/chat", response_model=ChatResponse)
    def chat(request: ChatRequest):
        service = get_service()
        if request.document_id and request.document_id not in service.documents:
            raise HTTPException(status_code=404, detail="Unknown document_id.")
        try:
            return service.ask(request.question, request.document_id)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Answering failed: {exc}")

    @app.get("/api/documents", response_model=list[DocumentInfo])
    def list_documents():
        service = get_service()
        return [
            DocumentInfo(
                document_id=d.document_id,
                filename=d.filename,
                page_count=d.page_count,
                chunk_count=d.chunk_count,
            )
            for d in sorted(service.documents.values(), key=lambda d: d.filename)
        ]

    @app.get("/api/documents/{document_id}/file")
    def document_file(document_id: UUID):
        record = get_service().documents.get(document_id)
        if record is None or not Path(record.source_path).is_file():
            raise HTTPException(status_code=404, detail="Document not found.")
        return FileResponse(
            record.source_path,
            media_type="application/pdf",
            filename=record.filename,
            content_disposition_type="inline",
        )

    return app


app = create_app()
