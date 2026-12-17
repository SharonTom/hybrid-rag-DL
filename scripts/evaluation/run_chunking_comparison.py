"""Compare chunking strategies under identical retrieval conditions.

Every strategy starts from the same extracted, segmented text (see chunking_extract.py)
and goes through the same retrieval as the live system:
BGE-small dense search (top 10) + BM25 (top 10), reciprocal rank fusion (k = 60),
cross-encoder reranking (ms-marco-MiniLM-L6-v2) of the fused candidates, top 5 kept.

Scoring is passage-level: a question counts as answered by retrieval when one of the
top-5 chunks contains the answer text (a pattern checked against the report beforehand).

    PYTHONPATH=. uv run python scripts/evaluation/run_chunking_comparison.py --docs <cache.pkl>
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import statistics
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
DENSE_K = BM25_K = 10
RRF_K = 60
FINAL_K = 5


@dataclass
class Piece:
    text: str
    doc: int          # index into docs
    page: int
    tokens: int
    parent: int = -1  # parent-child: index of the parent piece


def norm(text: str) -> str:
    return " ".join(text.split())


def bm25_tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())  # same tokenizer as the app's BM25


# -- strategies ---------------------------------------------------------------

def fixed_windows(docs, tokenizer, size: int, overlap: int) -> list[Piece]:
    """Fixed token windows over the whole report text, ignoring structure."""
    pieces = []
    for d_index, doc in enumerate(docs):
        starts, parts, offset = [], [], 0
        for number, text in doc["pages"]:
            starts.append((offset, number))
            parts.append(text)
            offset += len(text) + 2
        full = "\n\n".join(parts)
        enc = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
        offsets = enc["offset_mapping"]
        step = size - overlap
        for begin in range(0, max(1, len(offsets)), step):
            window = offsets[begin:begin + size]
            if not window:
                break
            char_start, char_end = window[0][0], window[-1][1]
            page = max(n for s, n in starts if s <= char_start)
            pieces.append(Piece(full[char_start:char_end], d_index, page, len(window)))
            if begin + size >= len(offsets):
                break
    return pieces


def structure_aware(docs, token_counter, target: int, maximum: int, minimum: int, overlap: int) -> list[Piece]:
    """The app's chunker (sections never mixed, headings kept) with the given sizes."""
    import app.chunking.chunk_builder as cb

    saved = (cb.TARGET_CHUNK_TOKENS, cb.MAX_CHUNK_TOKENS, cb.MIN_CHUNK_TOKENS, cb.OVERLAP_TOKENS)
    cb.TARGET_CHUNK_TOKENS, cb.MAX_CHUNK_TOKENS, cb.MIN_CHUNK_TOKENS, cb.OVERLAP_TOKENS = (
        target, maximum, minimum, overlap)
    try:
        builder = cb.ChunkBuilder(token_counter)
        pieces = []
        for d_index, doc in enumerate(docs):
            for chunk in builder.build(doc["segments"], doc["sections"], doc["document_id"]):
                pieces.append(Piece(chunk.text, d_index, chunk.page_number, chunk.token_count))
        return pieces
    finally:
        cb.TARGET_CHUNK_TOKENS, cb.MAX_CHUNK_TOKENS, cb.MIN_CHUNK_TOKENS, cb.OVERLAP_TOKENS = saved


def parent_child(parents: list[Piece], tokenizer, size: int, overlap: int) -> list[Piece]:
    """Small child windows inside each parent chunk; search children, return parents."""
    children = []
    for p_index, parent in enumerate(parents):
        enc = tokenizer(parent.text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = enc["offset_mapping"]
        step = size - overlap
        for begin in range(0, max(1, len(offsets)), step):
            window = offsets[begin:begin + size]
            if not window:
                break
            children.append(Piece(parent.text[window[0][0]:window[-1][1]], parent.doc,
                                  parent.page, len(window), parent=p_index))
            if begin + size >= len(offsets):
                break
    return children


# -- retrieval ----------------------------------------------------------------

class Index:
    def __init__(self, pieces: list[Piece], embedder, cache: Path | None):
        from rank_bm25 import BM25Okapi

        self.pieces = pieces
        started = time.time()
        if cache and cache.exists():
            self.vectors = np.load(cache)
        else:
            self.vectors = embedder.encode([p.text for p in pieces], batch_size=32,
                                           normalize_embeddings=True, show_progress_bar=False)
            if cache:
                np.save(cache, self.vectors)
        self.embed_seconds = time.time() - started
        self.bm25 = BM25Okapi([bm25_tokens(p.text) for p in pieces])

    def candidates(self, question: str, q_vector) -> list[int]:
        dense = np.argsort(-(self.vectors @ q_vector))[:DENSE_K]
        scores = self.bm25.get_scores(bm25_tokens(question))
        lexical = np.argsort(-scores)[:BM25_K]
        fused: dict[int, float] = {}
        for ranking in (dense, lexical):
            for rank, index in enumerate(ranking, 1):
                fused[int(index)] = fused.get(int(index), 0.0) + 1.0 / (RRF_K + rank)
        return sorted(fused, key=fused.get, reverse=True)


def evaluate(name, pieces, parents, questions, docs, embedder, reranker, cache_dir):
    index = Index(pieces, embedder, cache_dir / f"{name}.npy" if cache_dir else None)
    q_vectors = embedder.encode([q["question"] for q in questions], normalize_embeddings=True)
    rows = []
    for q, q_vector in zip(questions, q_vectors):
        pattern = re.compile(q["answer_pattern"], re.IGNORECASE)
        cands = index.candidates(q["question"], q_vector)
        scores = reranker.predict([(q["question"], pieces[i].text) for i in cands])
        ranked = [cands[i] for i in np.argsort(-scores)]
        if parents is not None:  # map children to parents, keep first occurrence
            seen, top = set(), []
            for i in ranked:
                p = pieces[i].parent
                if p not in seen:
                    seen.add(p)
                    top.append(parents[p])
            top = top[:FINAL_K]
            candidate_texts = [parents[pieces[i].parent].text for i in cands]
        else:
            top = [pieces[i] for i in ranked[:FINAL_K]]
            candidate_texts = [pieces[i].text for i in cands]
        hits = [bool(pattern.search(norm(p.text))) for p in top]
        first = hits.index(True) + 1 if any(hits) else None
        right_doc = [docs[p.doc]["company"] for p in top]
        rows.append({
            "id": q["id"], "hit5": any(hits), "rank": first, "rr": 1 / first if first else 0.0,
            "candidate_hit": any(pattern.search(norm(t)) for t in candidate_texts),
            "doc_hit5": any(q["company"].lower().split()[0] in c.lower() for c in right_doc),
            "context_tokens": sum(p.tokens for p in top),
        })
    size_source = parents if parents is not None else pieces
    return {
        "strategy": name,
        "chunks": len(pieces),
        "mean_tokens": statistics.mean(p.tokens for p in size_source),
        "over_512": sum(p.tokens > 512 for p in size_source),
        "embed_seconds": index.embed_seconds,
        "hit5": sum(r["hit5"] for r in rows) / len(rows),
        "mrr5": sum(r["rr"] for r in rows) / len(rows),
        "candidate_recall": sum(r["candidate_hit"] for r in rows) / len(rows),
        "doc_hit5": sum(r["doc_hit5"] for r in rows) / len(rows),
        "context_tokens": statistics.mean(r["context_tokens"] for r in rows),
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--docs", required=True, help="cache from chunking_extract.py")
    parser.add_argument("--questions", default=str(ROOT / "evaluation/chunking_questions.json"))
    parser.add_argument("--out", default=str(ROOT / "evaluation/results"))
    parser.add_argument("--device", default="mps")
    parser.add_argument("--only", default="", help="comma-separated strategy names")
    args = parser.parse_args()

    from sentence_transformers import CrossEncoder, SentenceTransformer
    from transformers import AutoTokenizer

    from app.chunking.token_counter import TokenCounter

    docs = pickle.loads(Path(args.docs).read_bytes())
    questions = json.loads(Path(args.questions).read_text())
    tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL)
    token_counter = TokenCounter.from_pretrained(EMBED_MODEL)
    embedder = SentenceTransformer(EMBED_MODEL, device=args.device)
    reranker = CrossEncoder(RERANK_MODEL, device=args.device)
    cache_dir = Path(args.docs).parent / "vectors"
    cache_dir.mkdir(exist_ok=True)

    current = structure_aware(docs, token_counter, 400, 500, 100, 60)
    strategies = {
        "fixed-256": (lambda: fixed_windows(docs, tokenizer, 256, 32), None),
        "fixed-512": (lambda: fixed_windows(docs, tokenizer, 512, 64), None),
        "structure-400 (current)": (lambda: current, None),
        "structure-800": (lambda: structure_aware(docs, token_counter, 800, 1000, 200, 100), None),
        "parent-child 128 -> 400": (lambda: parent_child(current, tokenizer, 128, 16), current),
    }
    wanted = [s.strip() for s in args.only.split(",") if s.strip()]
    results = []
    for name, (build, parents) in strategies.items():
        if wanted and name not in wanted:
            continue
        started = time.time()
        pieces = build()
        print(f"{name}: {len(pieces)} pieces built in {time.time() - started:.0f} s; embedding...", flush=True)
        safe = re.sub(r"[^a-z0-9]+", "_", name.lower())
        result = evaluate(safe, pieces, parents, questions, docs, embedder, reranker, cache_dir)
        result["strategy"] = name
        results.append(result)
        print(f"  hit@5 {result['hit5']:.3f}  MRR@5 {result['mrr5']:.3f}  "
              f"candidates {result['candidate_recall']:.3f}  context {result['context_tokens']:.0f} tokens  "
              f"embed {result['embed_seconds']:.0f} s", flush=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(args.out)
    (out / f"chunking_{stamp}.json").write_text(json.dumps(results, indent=1))
    lines = [f"# Chunking comparison, {datetime.now():%Y-%m-%d %H:%M}", "",
             f"{len(docs)} reports ({sum(d['role'] == 'question' for d in docs)} with questions, "
             f"{sum(d['role'] == 'distractor' for d in docs)} distractors), {len(questions)} questions. "
             "Retrieval: BGE-small dense top 10 + BM25 top 10, RRF k=60, cross-encoder rerank, top 5.", "",
             "| Strategy | Chunks | Mean tokens | Chunks > 512 tokens | Answer in top 5 | MRR@5 | "
             "Answer in candidates | Right report in top 5 | Context tokens (top 5) | Embedding time |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r['strategy']} | {r['chunks']:,} | {r['mean_tokens']:.0f} | {r['over_512']} | "
                     f"{r['hit5']:.3f} | {r['mrr5']:.3f} | {r['candidate_recall']:.3f} | {r['doc_hit5']:.3f} | "
                     f"{r['context_tokens']:.0f} | {r['embed_seconds']:.0f} s |")
    lines += ["", "## Per question (rank of the first chunk containing the answer; - = not in top 5)", "",
              "| ID | " + " | ".join(r["strategy"] for r in results) + " |",
              "|---|" + "---|" * len(results)]
    for i, q in enumerate(questions):
        lines.append(f"| {q['id']} | " + " | ".join(
            str(r["rows"][i]["rank"] or "-") for r in results) + " |")
    (out / f"chunking_{stamp}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
