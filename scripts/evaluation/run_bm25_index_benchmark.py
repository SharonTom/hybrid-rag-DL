"""Compare keyword-search indexes: rank_bm25 scan vs sparse inverted index vs Qdrant sparse vectors.

Loads the indexed chunks from a Qdrant collection, then for growing corpus sizes (the real
corpus replicated with fresh chunk IDs) measures build time, query latency over the labelled
questions, the time to remove one document (a full rebuild for each index) and memory.
At 1x it also checks that the inverted index returns exactly the scan's results, and how far
Qdrant's server-side BM25 (slightly different IDF formula) agrees.

    PYTHONPATH=. uv run python scripts/evaluation/run_bm25_index_benchmark.py \
        --collection enterprise_rag_eval --scan-scales 1,2,5 --inverted-scales 1,2,5,10,17 --qdrant-scales 1,5
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from collections import Counter
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from uuid import UUID, uuid4

import numpy as np
import psutil

from app.models.chunk import Chunk
from app.models.query import Query
from app.vector_store.bm25_retriever import BM25Retriever
from app.vector_store.sparse_bm25_retriever import B, K1, SparseBM25Retriever

ROOT = Path(__file__).resolve().parents[2]
BENCH_COLLECTION = "bm25_sparse_benchmark"


def load_chunks(url: str, collection: str) -> list[Chunk]:
    from qdrant_client import QdrantClient

    client = QdrantClient(url)
    chunks, offset = [], None
    while True:
        points, offset = client.scroll(collection, limit=2000, offset=offset, with_payload=True)
        for p in points:
            pl = p.payload
            chunks.append(Chunk(document_id=UUID(pl["document_id"]), page_number=pl["page_number"],
                                chunk_index=pl["chunk_index"], text=pl["text"],
                                token_count=pl["token_count"], chunk_id=UUID(str(p.id))))
        if offset is None:
            return chunks


def replicate(chunks: list[Chunk], scale: int) -> list[Chunk]:
    out = list(chunks)
    for _ in range(scale - 1):
        out.extend(replace(c, chunk_id=uuid4()) for c in chunks)
    return out


def rss_mb() -> float:
    return psutil.Process().memory_info().rss / 2**20


def time_queries(retriever, questions: list[str]) -> list[float]:
    times = []
    for q in questions:
        started = time.perf_counter()
        retriever.search(Query(text=q), top_k=10)
        times.append((time.perf_counter() - started) * 1000)
    return times


def bench_local(name, cls, corpus, questions, removal_doc):
    gc.collect()
    before = rss_mb()
    started = time.perf_counter()
    retriever = cls(corpus, default_top_k=10)
    build_s = time.perf_counter() - started
    memory = rss_mb() - before
    times = time_queries(retriever, questions)
    remaining = [c for c in corpus if c.document_id != removal_doc]
    started = time.perf_counter()
    retriever.replace_corpus(remaining)
    update_s = time.perf_counter() - started
    retriever.replace_corpus(corpus)
    return retriever, {
        "index": name, "chunks": len(corpus), "build_s": build_s, "update_s": update_s,
        "memory_mb": memory, "query_ms_median": statistics.median(times),
        "query_ms_p95": float(np.percentile(times, 95)), "query_ms_mean": statistics.mean(times),
    }


def bench_qdrant(url, corpus, questions, scan_ref):
    """Qdrant sparse vectors with the IDF modifier: the BM25 term-frequency part is sent, IDF is server-side."""
    from qdrant_client import QdrantClient, models

    client = QdrantClient(url, timeout=120)
    if client.collection_exists(BENCH_COLLECTION):
        client.delete_collection(BENCH_COLLECTION)
    client.create_collection(BENCH_COLLECTION, vectors_config={},
                             sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)})
    vocabulary: dict[str, int] = {}
    token_lists = [BM25Retriever.tokenize(c.text) for c in corpus]
    avgdl = sum(map(len, token_lists)) / len(token_lists)
    started = time.perf_counter()
    batch = []
    for c, tokens in zip(corpus, token_lists):
        counts = Counter(tokens)
        norm = K1 * (1 - B + B * len(tokens) / avgdl)
        indices = [vocabulary.setdefault(t, len(vocabulary)) for t in counts]
        values = [tf * (K1 + 1) / (tf + norm) for tf in counts.values()]
        batch.append(models.PointStruct(id=str(c.chunk_id), payload={"document_id": str(c.document_id)},
                                        vector={"bm25": models.SparseVector(indices=indices, values=values)}))
        if len(batch) == 1000:
            client.upsert(BENCH_COLLECTION, batch, wait=False)
            batch = []
    if batch:
        client.upsert(BENCH_COLLECTION, batch, wait=True)
    while client.get_collection(BENCH_COLLECTION).status != models.CollectionStatus.GREEN:
        time.sleep(0.5)
    build_s = time.perf_counter() - started

    def query_vector(text):
        counts = Counter(t for t in BM25Retriever.tokenize(text) if t in vocabulary)
        return models.SparseVector(indices=[vocabulary[t] for t in counts], values=[float(v) for v in counts.values()])

    times, overlap = [], []
    for q in questions:
        vector = query_vector(q)
        started = time.perf_counter()
        hits = client.query_points(BENCH_COLLECTION, query=vector, using="bm25", limit=10).points
        times.append((time.perf_counter() - started) * 1000)
        if scan_ref is not None:
            ref = scan_ref.get(q, [])
            overlap.append(len({str(h.id) for h in hits} & set(ref)) / max(1, len(ref)))
    info = client.get_collection(BENCH_COLLECTION)
    client.delete_collection(BENCH_COLLECTION)
    return {"index": "qdrant-sparse", "chunks": len(corpus), "build_s": build_s, "update_s": None,
            "memory_mb": None, "query_ms_median": statistics.median(times),
            "query_ms_p95": float(np.percentile(times, 95)), "query_ms_mean": statistics.mean(times),
            "top10_overlap_with_scan": statistics.mean(overlap) if overlap else None,
            "points": info.points_count}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--qdrant-url", default="http://localhost:6333")
    parser.add_argument("--collection", default="enterprise_rag_eval")
    parser.add_argument("--questions", default=str(ROOT / "evaluation/enterprise_rag_questions.json"))
    parser.add_argument("--scan-scales", default="1,2,5")
    parser.add_argument("--inverted-scales", default="1,2,5,10,17")
    parser.add_argument("--qdrant-scales", default="1,5")
    parser.add_argument("--out", default=str(ROOT / "evaluation/results"))
    args = parser.parse_args()
    scales = lambda s: [int(x) for x in s.split(",") if x.strip()]

    base = load_chunks(args.qdrant_url, args.collection)
    questions = [q["question"] for q in json.loads(Path(args.questions).read_text())]
    removal_doc = Counter(c.document_id for c in base).most_common()[len(set(c.document_id for c in base)) // 2][0]
    print(f"{len(base):,} chunks, {len(questions)} questions", flush=True)

    results, scan_ref, agreement = [], None, None
    for scale in sorted(set(scales(args.scan_scales) + scales(args.inverted_scales) + scales(args.qdrant_scales))):
        corpus = replicate(base, scale)
        if scale in scales(args.scan_scales):
            scan, row = bench_local("scan (rank_bm25)", BM25Retriever, corpus, questions, removal_doc)
            results.append(row)
            print(row, flush=True)
            if scale == 1:
                scan_ref = {q: [str(r.chunk.chunk_id) for r in scan.search(Query(text=q), top_k=10).results]
                            for q in questions}
            del scan
        if scale in scales(args.inverted_scales):
            inverted, row = bench_local("inverted (sparse)", SparseBM25Retriever, corpus, questions, removal_doc)
            row["index_mb"] = inverted.index_bytes / 2**20
            results.append(row)
            print(row, flush=True)
            if scale == 1 and scan_ref is not None:
                same = [[str(r.chunk.chunk_id) for r in inverted.search(Query(text=q), top_k=10).results] == scan_ref[q]
                        for q in questions]
                agreement = sum(same) / len(same)
                print(f"inverted == scan top-10 for {agreement:.0%} of questions", flush=True)
            del inverted
        if scale in scales(args.qdrant_scales):
            row = bench_qdrant(args.qdrant_url, corpus, questions, scan_ref if scale == 1 else None)
            results.append(row)
            print(row, flush=True)
        del corpus
        gc.collect()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(args.out)
    (out / f"bm25_index_{stamp}.json").write_text(json.dumps({"agreement_inverted_vs_scan": agreement,
                                                              "results": results}, indent=1))
    fmt = lambda v, f="{:.1f}": "-" if v is None else f.format(v)
    lines = [f"# Keyword index comparison, {datetime.now():%Y-%m-%d %H:%M}", "",
             f"Corpus: {len(base):,} chunks from `{args.collection}`, replicated for larger sizes. "
             f"{len(questions)} questions, top 10. Inverted index returned the same top 10 as the scan "
             f"for {fmt(agreement and agreement * 100, '{:.0f}')}% of questions.", "",
             "| Index | Chunks | Build (s) | Remove one document (s) | Query median (ms) | Query p95 (ms) | Memory (MB) |",
             "|---|---|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r['index']} | {r['chunks']:,} | {fmt(r['build_s'])} | {fmt(r['update_s'])} | "
                     f"{fmt(r['query_ms_median'])} | {fmt(r['query_ms_p95'])} | {fmt(r['memory_mb'], '{:.0f}')} |")
    q1 = [r for r in results if r["index"] == "qdrant-sparse" and r.get("top10_overlap_with_scan") is not None]
    if q1:
        lines += ["", f"Qdrant sparse (IDF computed by the server, slightly different formula) shared "
                      f"{q1[0]['top10_overlap_with_scan']:.0%} of the scan's top 10 on average."]
    (out / f"bm25_index_{stamp}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
