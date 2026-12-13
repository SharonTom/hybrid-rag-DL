"""Builds the real ChatService from the existing Phase 1-3 components.

At startup it indexes every PDF in the dataset folder (upserts are
idempotent, so re-runs don't duplicate points) and rebuilds the
in-memory BM25 corpus, which has to happen after every restart anyway.
Heavy imports stay inside the function so the API module loads fast
and tests can run without torch.
"""

from pathlib import Path

from app.api.answer_generator import ExtractiveAnswerGenerator
from app.api.chat_service import ChatService, DocumentRecord
from app.core.config import get_settings


def build_chat_service(dataset_dir: Path, close_callbacks: list) -> ChatService:
    from app.chunking.chunk_builder import ChunkBuilder
    from app.chunking.chunk_validator import ChunkValidator
    from app.chunking.metadata_enricher import MetadataEnricher
    from app.chunking.section_builder import SectionBuilder
    from app.chunking.structure_detector import StructureDetector
    from app.chunking.text_segmenter import TextSegmenter
    from app.chunking.token_counter import TokenCounter
    from app.embeddings.bge_embedding_provider import BGEEmbeddingProvider
    from app.embeddings.embedding_service import EmbeddingService
    from app.embeddings.pdf_embedding_pipeline import PDFEmbeddingPipeline
    from app.ingestion.pdf_ingestion import PDFIngestionService
    from app.ingestion.pdf_quality import PDFQualityAnalyzer
    from app.reranking.cross_encoder_reranker import CrossEncoderReranker
    from app.retrieval.corrective.relevance_evaluator import RelevanceEvaluator
    from app.retrieval.retrieval_pipeline import RetrievalPipeline
    from app.vector_store.bm25_retriever import BM25Retriever
    from app.vector_store.collection_manager import CollectionManager
    from app.vector_store.dense_retriever import DenseRetriever
    from app.vector_store.hybrid_retriever import HybridRetriever
    from app.vector_store.qdrant_connection import QdrantConnection
    from app.vector_store.vector_upsert import VectorUpsert

    settings = get_settings()
    collection = settings.qdrant_collection
    dims = settings.embedding_dimensions

    pdf_paths = sorted(
        p for p in Path(dataset_dir).iterdir()
        if p.is_file() and p.suffix.lower() == ".pdf"
    )
    if not pdf_paths:
        raise RuntimeError(f"No PDFs found in {dataset_dir}")

    connection = QdrantConnection(url=settings.qdrant_url)
    close_callbacks.append(connection.close)

    manager = CollectionManager(connection, collection_name=collection, vector_size=dims)
    manager.ensure_collection()
    manager.validate_collection()

    token_counter = TokenCounter.from_pretrained(settings.embedding_model)
    embedding_provider = BGEEmbeddingProvider(
        model_name=settings.embedding_model, device=settings.embedding_device
    )
    pdf_pipeline = PDFEmbeddingPipeline(
        ingestion_service=PDFIngestionService(),
        quality_analyzer=PDFQualityAnalyzer(),
        structure_detector=StructureDetector(),
        text_segmenter=TextSegmenter(),
        section_builder=SectionBuilder(),
        chunk_builder=ChunkBuilder(token_counter),
        metadata_enricher=MetadataEnricher(),
        chunk_validator=ChunkValidator(token_counter),
        embedding_service=EmbeddingService(
            provider=embedding_provider, batch_size=settings.embedding_batch_size
        ),
    )
    upsert = VectorUpsert(connection=connection, collection_name=collection, vector_size=dims)

    documents: dict = {}
    all_chunks = []
    for pdf_path in pdf_paths:
        result = pdf_pipeline.run(pdf_path)
        upsert.upsert(result.chunks, result.embeddings)
        doc = result.ingestion.document
        documents[doc.document_id] = DocumentRecord(
            document_id=doc.document_id,
            filename=doc.filename,
            source_path=Path(doc.source_path).resolve(),
            page_count=len(result.ingestion.pages),
            chunk_count=len(result.chunks),
        )
        all_chunks.extend(result.chunks)
        print(f"Indexed {doc.filename}: {len(result.chunks)} chunks")

    bm25 = BM25Retriever(default_top_k=settings.bm25_top_k)
    bm25.replace_corpus(all_chunks)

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
            final_top_k=settings.final_top_k,
        ),
        reranker=CrossEncoderReranker(
            model_name=settings.reranker_model,
            device=settings.embedding_device,
        ),
    )

    return ChatService(
        retrieval_pipeline=pipeline,
        relevance_evaluator=RelevanceEvaluator(settings.minimum_relevance_score),
        answer_generator=ExtractiveAnswerGenerator(),
        documents=documents,
    )
