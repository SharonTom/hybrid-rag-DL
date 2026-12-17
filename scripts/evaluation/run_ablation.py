"""Run the retrieval ablation on the labelled question set (Step 18).

Usage (Qdrant running, from the project root):

    uv run python -m scripts.evaluation.run_ablation
    uv run python -m scripts.evaluation.run_ablation --k 5 --with-answers

Strategies compared on the same index:
  dense            Qdrant vector search only
  bm25             keyword search only
  hybrid           dense + BM25 fused with RRF
  hybrid+rerank    hybrid, reordered by the cross-encoder, binary relevance gate
  hybrid+rerank+crag  the full CRAG step (grading, rewriting; web fallback off
                   unless --with-web, so runs are reproducible)
  full-answer      (--with-answers) the whole chat pipeline including the LLM
                   and citation checks; "answered" means a validated answer

Writes evaluation/results/ablation_<timestamp>.csv and .md.
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", default=str(PROJECT_ROOT / "evaluation" / "hybrid_rag_calibration_questions.json"))
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--with-web", action="store_true", help="allow the CRAG web fallback")
    parser.add_argument("--with-answers", action="store_true", help="also run the full answer pipeline (uses the LLM)")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "evaluation" / "results"))
    args = parser.parse_args()

    if not args.with_web:
        os.environ["WEB_SEARCH_ENABLED"] = "false"

    from app.api.bootstrap import build_app_services
    from app.core.config import get_settings
    from app.evaluation.ablation import AblationRunner, Strategy, StrategyOutput, load_questions
    from app.models.query import Query

    get_settings.cache_clear()
    settings = get_settings()
    close_callbacks: list = []
    services = build_app_services(close_callbacks)
    try:
        chat = services.chat
        controller = chat.corrective_controller
        pipeline = controller.pipeline
        hybrid = pipeline.hybrid_retriever
        dense, bm25 = hybrid.dense_retriever, hybrid.bm25_retriever
        gate = chat.relevance_evaluator
        k = args.k

        def ordered(response):
            return sorted(response.results, key=lambda r: r.rerank_rank if r.rerank_rank is not None else r.rank)

        def rerank_gate(q):
            response = pipeline.search(Query(text=q))
            return StrategyOutput(ordered(response), answered=gate.evaluate(response).is_relevant)

        def crag(q):
            outcome = controller.run(q)
            return StrategyOutput(ordered(outcome.response), answered=not outcome.abstained)

        strategies = [
            Strategy("dense", lambda q: StrategyOutput(dense.search(Query(text=q), top_k=k).results)),
            Strategy("bm25", lambda q: StrategyOutput(bm25.search(Query(text=q), top_k=k).results)),
            Strategy("hybrid", lambda q: StrategyOutput(hybrid.search(Query(text=q)).results)),
            Strategy("hybrid+rerank", rerank_gate),
            Strategy("hybrid+rerank+crag", crag),
        ]
        if args.with_answers:
            # Retrieval metrics for this row use the chunks the answer actually cited.
            strategies.append(Strategy("full-answer", _full_answer(chat), scores_retrieval_on_abstain=False))

        documents = chat.documents

        def filename_of(result):
            record = documents.get(result.chunk.document_id)
            return record.filename if record else result.chunk.metadata.get("url")

        questions = load_questions(args.questions)
        print(f"Evaluating {len(questions)} questions on {len(documents)} documents, k={k}")
        report = AblationRunner(strategies, filename_of, k=k).run(questions, progress=print)

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = Path(args.out)
        csv_path = report.write_csv(out / f"ablation_{stamp}.csv")
        header = (
            f"# Retrieval ablation ({stamp})\n\n"
            f"Questions: {args.questions} ({len(questions)}; "
            f"{sum(q.answerable for q in questions)} answerable). k = {k}. "
            f"Embedding: {settings.embedding_model}. Reranker: {settings.reranker_model}. "
            f"Gate: {settings.minimum_relevance_score}; CRAG CORRECT edge: {settings.crag_correct_threshold}; "
            f"web fallback: {'on' if args.with_web else 'off'}.\n\n"
        )
        md_path = out / f"ablation_{stamp}.md"
        md_path.write_text(header + report.to_markdown(), encoding="utf-8")
        print(report.to_markdown())
        print(f"Wrote {csv_path} and {md_path}")
    finally:
        for close in reversed(close_callbacks):
            close()


def _full_answer(chat):
    from app.evaluation.ablation import StrategyOutput
    from app.models.retrieval import RetrievalResult, RetrievalSource
    from app.models.chunk import Chunk

    def run(q):
        response = chat.ask(q)
        results = []
        for rank, c in enumerate(response.citations, start=1):
            if c.source_type != "document":
                continue
            chunk = Chunk(document_id=c.document_id, page_number=c.page_number or 1, chunk_index=0,
                          text=c.text, token_count=max(1, len(c.text.split())), chunk_id=c.chunk_id)
            results.append(RetrievalResult(chunk=chunk, score=1.0, source=RetrievalSource.HYBRID, rank=rank,
                                           rerank_score=c.rerank_score))
        return StrategyOutput(results, answered=response.answered)

    return run


if __name__ == "__main__":
    main()
