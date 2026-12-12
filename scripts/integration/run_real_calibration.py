
"""Run real calibration using the isolated Qdrant collection."""

from pathlib import Path

from app.core.config import get_settings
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
from app.evaluation.calibration_runner import CalibrationRunner
from app.ingestion.pdf_ingestion import PDFIngestionService
from app.ingestion.pdf_quality import PDFQualityAnalyzer
from app.reranking.cross_encoder_reranker import CrossEncoderReranker
from app.retrieval.retrieval_pipeline import RetrievalPipeline
from app.vector_store.bm25_retriever import BM25Retriever
from app.vector_store.collection_manager import CollectionManager
from app.vector_store.dense_retriever import DenseRetriever
from app.vector_store.hybrid_retriever import HybridRetriever
from app.vector_store.qdrant_connection import QdrantConnection
from app.vector_store.vector_upsert import VectorUpsert


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_DIR = PROJECT_ROOT / "dataset"
QUESTIONS_CSV = (
    PROJECT_ROOT
    / "evaluation"
    / "hybrid_rag_calibration_questions.csv"
)
OUTPUT_CSV = PROJECT_ROOT / "evaluation" / "calibration_scores.csv"

CALIBRATION_COLLECTION = "iitb_calibration_evidence_chunks"
VECTOR_DIMENSIONS = 384


def main():
    settings = get_settings()

    print("=" * 65)
    print("REAL HYBRID RAG CALIBRATION")
    print("=" * 65)

    print(f"Dataset: {DATASET_DIR}")
    print(f"Questions: {QUESTIONS_CSV}")
    print(f"Output: {OUTPUT_CSV}")
    print(f"Qdrant collection: {CALIBRATION_COLLECTION}")

    if not DATASET_DIR.is_dir():
        raise RuntimeError(f"Dataset directory not found: {DATASET_DIR}")

    if not QUESTIONS_CSV.is_file():
        raise RuntimeError(f"Calibration CSV not found: {QUESTIONS_CSV}")

    connection = QdrantConnection(url=settings.qdrant_url)

    try:
        # 1. Validate the dedicated calibration collection.
        collection_manager = CollectionManager(
            connection=connection,
            collection_name=CALIBRATION_COLLECTION,
            vector_size=VECTOR_DIMENSIONS,
        )

        created = collection_manager.ensure_collection()
        collection_manager.validate_collection()

        print(f"\nCollection created during this run: {created}")

        # Prevent accidental mixing with previous or unrelated data.
        collection_count = connection.client.count(
            collection_name=CALIBRATION_COLLECTION,
            exact=True,
        ).count

        if collection_count != 0:
            raise RuntimeError(
                f"Calibration collection already contains "
                f"{collection_count} points. This run requires an empty "
                f"collection to avoid mixing datasets. Review the collection "
                f"before proceeding; do not delete data automatically."
            )

        # 2. Initialize the shared BGE embedding model.
        print("\nLoading BGE embedding model...")

        token_counter = TokenCounter.from_pretrained(
            settings.embedding_model
        )

        embedding_provider = BGEEmbeddingProvider(
            model_name=settings.embedding_model,
            device=settings.embedding_device,
        )

        embedding_service = EmbeddingService(
            provider=embedding_provider,
            batch_size=settings.embedding_batch_size,
        )

        # 3. Assemble the existing PDF-to-embedding pipeline.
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

        # 4. Configure vector upsert explicitly for calibration.
        vector_upsert = VectorUpsert(
            connection=connection,
            collection_name=CALIBRATION_COLLECTION,
            vector_size=VECTOR_DIMENSIONS,
            batch_size=64,
        )

        # 5. Configure dense retrieval for the same collection.
        dense_retriever = DenseRetriever(
            connection=connection,
            embedding_provider=embedding_provider,
            collection_name=CALIBRATION_COLLECTION,
            vector_size=VECTOR_DIMENSIONS,
            default_top_k=settings.dense_top_k,
        )

        # 6. Build the in-memory BM25 index during calibration.
        bm25_retriever = BM25Retriever(
            default_top_k=settings.bm25_top_k,
        )

        # 7. Assemble hybrid retrieval and cross-encoder reranking.
        hybrid_retriever = HybridRetriever(
            dense_retriever=dense_retriever,
            bm25_retriever=bm25_retriever,
            dense_top_k=settings.dense_top_k,
            bm25_top_k=settings.bm25_top_k,
            final_top_k=settings.final_top_k,
        )

        reranker = CrossEncoderReranker(
            model_name=settings.reranker_model,
            device="cpu",
            batch_size=16,
        )

        retrieval_pipeline = RetrievalPipeline(
            hybrid_retriever=hybrid_retriever,
            reranker=reranker,
        )

        # 8. Assemble the calibration runner.
        calibration_runner = CalibrationRunner(
            embedding_pipeline=pdf_pipeline,
            vector_upsert=vector_upsert,
            bm25_retriever=bm25_retriever,
            retrieval_pipeline=retrieval_pipeline,
        )

        # 9. Index PDFs, build BM25 and collect real scores.
        print("\nStarting real calibration run...")

        result = calibration_runner.run(
            dataset_dir=DATASET_DIR,
            questions_csv=QUESTIONS_CSV,
            output_csv=OUTPUT_CSV,
        )

        print("\n" + "=" * 65)
        print("REAL CALIBRATION COMPLETED")
        print("=" * 65)

        print(f"PDFs processed: {result.index_result.pdf_count}")
        print(f"Chunks generated: {result.index_result.chunk_count}")
        print(f"Embeddings generated: {result.index_result.embedding_count}")
        print(f"Qdrant points upserted: {result.index_result.qdrant_upsert_count}")
        print(f"BM25 indexed chunks: {result.index_result.bm25_indexed_count}")
        print(f"Questions processed: {len(result.question_results)}")
        print(f"Summary results saved: {result.output_csv}")
        print(f"Candidate evidence saved: {result.evidence_csv}")

        print("\nCollection verification:")
        final_count = connection.client.count(
            collection_name=CALIBRATION_COLLECTION,
            exact=True,
        ).count
        print(f"Qdrant points: {final_count}")

        if final_count != result.index_result.qdrant_upsert_count:
            raise RuntimeError(
                "Final Qdrant point count does not match the upsert count."
            )

        print("\nREAL CALIBRATION SCORE COLLECTION PASSED")

    finally:
        connection.close()


if __name__ == "__main__":
    main()
