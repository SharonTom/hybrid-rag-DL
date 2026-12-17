"""Builds the real services from the Phase 1-4 components.

Startup: connect to Qdrant, load the embedding and reranker models,
register documents already indexed (from SQLite), index any new PDF in
``dataset/``, rebuild BM25, then wire CRAG and the LLM answer generator.
Heavy imports stay inside the function so the API module loads fast and
tests can run without torch.
"""

from __future__ import annotations

import logging
from uuid import NAMESPACE_URL, UUID, uuid5

from app.api.answer_generator import ExtractiveAnswerGenerator
from app.api.chat_service import ChatService
from app.core.config import get_settings
from app.core.logging import configure_logging

logger = logging.getLogger(__name__)


def wait_for_qdrant(connection, attempts: int = 30, delay_seconds: float = 2.0, sleep=None) -> None:
    """Qdrant can start after the API (for example in Docker Compose): wait for it."""
    import time

    sleep = sleep or time.sleep
    last = None
    for attempt in range(1, attempts + 1):
        try:
            if connection.health_check().is_healthy:
                return
        except Exception as exc:  # connection refused while Qdrant boots
            last = exc
        logger.info("Waiting for Qdrant (%d/%d)", attempt, attempts)
        sleep(delay_seconds)
    raise RuntimeError(f"Qdrant did not become healthy: {last or 'unhealthy'}")


def build_app_services(close_callbacks: list):
    from app.api.main import AppServices
    from app.application.document_service import DocumentService
    from app.chunking.chunk_builder import ChunkBuilder
    from app.chunking.chunk_validator import ChunkValidator
    from app.chunking.metadata_enricher import MetadataEnricher
    from app.chunking.section_builder import SectionBuilder
    from app.chunking.structure_detector import StructureDetector
    from app.chunking.text_segmenter import TextSegmenter
    from app.chunking.token_counter import TokenCounter
    from app.core.database import Database
    from app.core.document_repository import DocumentRepository
    from app.embeddings.bge_embedding_provider import BGEEmbeddingProvider
    from app.embeddings.embedding_service import EmbeddingService
    from app.embeddings.pdf_embedding_pipeline import PDFEmbeddingPipeline
    from app.generation.citation_validator import CitationValidator
    from app.generation.context_assembler import ContextAssembler
    from app.generation.llm_answer_generator import LLMAnswerGenerator
    from app.infrastructure.llm import build_llm
    from app.ingestion.pdf_ingestion import PDFIngestionService
    from app.ingestion.pdf_quality import PDFQualityAnalyzer
    from app.reranking.cross_encoder_reranker import CrossEncoderReranker
    from app.retrieval.corrective.correction_controller import CorrectiveRetrievalController
    from app.retrieval.corrective.evidence_grader import CrossEncoderEvidenceGrader
    from app.retrieval.corrective.llm_evidence_judge import LLMEvidenceJudge
    from app.retrieval.corrective.query_reformulator import QueryReformulator
    from app.retrieval.corrective.relevance_evaluator import RelevanceEvaluator
    from app.retrieval.corrective.web_search import TavilyWebSearch
    from app.retrieval.retrieval_pipeline import RetrievalPipeline
    from app.vector_store.bm25_retriever import BM25Retriever
    from app.vector_store.collection_manager import CollectionManager
    from app.vector_store.dense_retriever import DenseRetriever
    from app.vector_store.hybrid_retriever import HybridRetriever
    from app.vector_store.locked_bm25 import LockedBM25Retriever
    from app.vector_store.qdrant_connection import QdrantConnection
    from app.vector_store.sparse_bm25_retriever import SparseBM25Retriever
    from app.vector_store.vector_index import QdrantVectorIndex

    settings = get_settings()
    configure_logging(settings.log_level)
    collection = settings.qdrant_collection
    dims = settings.embedding_dimensions

    connection = QdrantConnection(url=settings.qdrant_url)
    close_callbacks.append(connection.close)
    wait_for_qdrant(connection)
    manager = CollectionManager(connection, collection_name=collection, vector_size=dims)
    manager.ensure_collection()
    manager.validate_collection()

    token_counter = TokenCounter.from_pretrained(settings.embedding_model)
    embedding_provider = BGEEmbeddingProvider(
        model_name=settings.embedding_model, device=settings.embedding_device
    )
    embedding_service = EmbeddingService(provider=embedding_provider, batch_size=settings.embedding_batch_size)
    pdf_pipeline = PDFEmbeddingPipeline(
        ingestion_service=PDFIngestionService(),
        quality_analyzer=PDFQualityAnalyzer(),
        structure_detector=StructureDetector(),
        text_segmenter=TextSegmenter(),
        section_builder=SectionBuilder(),
        chunk_builder=ChunkBuilder(token_counter),
        metadata_enricher=MetadataEnricher(),
        chunk_validator=ChunkValidator(token_counter),
        embedding_service=embedding_service,
    )

    repository = DocumentRepository(Database(settings.sqlite_db_path))
    vector_index = QdrantVectorIndex(connection, collection, dims)
    bm25_class = SparseBM25Retriever if settings.bm25_index == "inverted" else BM25Retriever
    bm25 = LockedBM25Retriever(bm25_class(default_top_k=settings.bm25_top_k))
    documents: dict = {}
    document_service = DocumentService(
        repository=repository,
        pdf_pipeline=pdf_pipeline,
        vector_index=vector_index,
        bm25=bm25,
        documents=documents,
        upload_dir=settings.upload_dir,
        max_upload_bytes=settings.max_upload_bytes,
        embedding_model=settings.embedding_model,
        collection_name=collection,
    )
    document_service.sync(settings.dataset_dir)
    logger.info("%d documents ready", len(documents))

    reranker = CrossEncoderReranker(model_name=settings.reranker_model, device=settings.embedding_device)
    pipeline = RetrievalPipeline(
        hybrid_retriever=HybridRetriever(
            dense_retriever=DenseRetriever(
                connection=connection,
                embedding_provider=embedding_provider,
                collection_name=collection,
                vector_size=dims,
                default_top_k=settings.dense_top_k,
            ),
            bm25_retriever=bm25,
            dense_top_k=settings.dense_top_k,
            bm25_top_k=settings.bm25_top_k,
            final_top_k=max(settings.rerank_candidates, settings.final_top_k),
        ),
        reranker=reranker,
        final_top_k=settings.final_top_k,
    )

    llm = build_llm(settings)
    if llm is None:
        logger.warning("No GEMINI_API_KEY or GROQ_API_KEY set: answers will be extractive quotes")
    web_search = None
    if settings.web_search_enabled:
        key = settings.tavily_api_key.get_secret_value() if settings.tavily_api_key else ""
        if key:
            web_search = TavilyWebSearch(
                api_key=key,
                allowed_domains=settings.web_search_allowed_domains,
                max_results=settings.web_search_max_results,
                timeout=settings.web_search_timeout_seconds,
            )
        else:
            logger.warning("WEB_SEARCH_ENABLED is true but TAVILY_API_KEY is empty: web fallback is off")

    controller = CorrectiveRetrievalController(
        retrieval_pipeline=pipeline,
        reranker=reranker,
        grader=CrossEncoderEvidenceGrader(settings.minimum_relevance_score, settings.crag_correct_threshold),
        reformulator=QueryReformulator(llm if settings.crag_use_llm_rewriter else None),
        judge=LLMEvidenceJudge(llm) if (llm is not None and settings.crag_use_llm_judge) else None,
        web_search=web_search,
        max_attempts=settings.crag_max_attempts,
        incorrect_straight_to_web=settings.crag_incorrect_straight_to_web,
        # Grade only evidence from active documents (deleted or orphaned chunks are not answered).
        keep=lambda r: r.chunk.metadata.get("source_type") == "web" or r.chunk.document_id in documents,
    )
    extractive = ExtractiveAnswerGenerator()
    chat = ChatService(
        retrieval_pipeline=pipeline,
        relevance_evaluator=RelevanceEvaluator(settings.minimum_relevance_score),
        answer_generator=LLMAnswerGenerator(llm) if llm is not None else extractive,
        documents=documents,
        context_assembler=ContextAssembler(settings.max_context_tokens),
        citation_validator=CitationValidator(settings.min_citation_coverage, settings.min_support_overlap)
        if llm is not None else None,
        corrective_controller=controller,
        fallback_generator=extractive if llm is not None else None,
        web_prefetch=settings.crag_web_prefetch,
    )

    def kaggle_ingest(request):
        from app.ingestion.kaggle_dataset import KaggleDatasetLoader, KaggleMarkdownChunker

        file_path = request.file_path or settings.kaggle_dataset_file
        if not file_path:
            raise ValueError("file_path is required (for example, 'data.csv' or 'dataset.parquet')")
        result = KaggleDatasetLoader().load(
            file_path=file_path, sql_query=request.sql_query or settings.kaggle_dataset_sql_query
        )
        document_id = uuid5(NAMESPACE_URL, f"kaggle:{result.handle}:{result.file_path}")
        chunks = KaggleMarkdownChunker(token_counter, target_tokens=400, overlap_tokens=60).chunk(
            UUID(str(document_id)), result
        )
        if not chunks:
            raise RuntimeError("The Kaggle dataset produced no chunks")
        embeddings = embedding_service.generate(chunks)
        ingest = document_service.ingest_chunks(
            document_id, result.file_path, result.content_hash,
            f"kaggle://{result.handle}/{result.file_path}", chunks, embeddings, "kaggle-pandas-v1",
        )
        return {"document_id": str(document_id), "status": ingest.status,
                "row_count": result.row_count, "chunk_count": ingest.record.chunk_count}

    return AppServices(
        chat=chat,
        documents=document_service,
        repository=repository,
        readiness=lambda: connection.health_check().is_healthy,
        kaggle_ingest=kaggle_ingest,
    )
