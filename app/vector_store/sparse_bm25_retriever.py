"""BM25 over a sparse inverted index: same scores as BM25Retriever, without scanning every chunk.

``BM25Retriever`` (rank_bm25) scores every chunk in the corpus for every question, so a
query costs time proportional to the corpus size. This retriever stores the BM25 weight of
each (term, chunk) pair in a sparse matrix with one column per term, which is an inverted
index: a question reads only the columns of its own words, i.e. only the chunks that
contain them. Scores are identical to rank_bm25's BM25Okapi (same k1, b, epsilon and IDF
floor), so rankings do not change.

Term IDs and counts are cached per chunk ID, so adding or removing a document re-tokenizes only
that document's chunks; the weights are then recomputed with sparse arithmetic.

Selected with ``BM25_INDEX=inverted`` (see .env.example).
"""

from __future__ import annotations

from collections import Counter
from time import perf_counter
from uuid import UUID

import numpy as np
from scipy import sparse

from app.models.chunk import Chunk
from app.models.query import Query
from app.models.retrieval import RetrievalResponse, RetrievalResult, RetrievalSource
from app.vector_store.bm25_retriever import BM25Retriever, BM25RetrievalError

# rank_bm25.BM25Okapi defaults
K1 = 1.5
B = 0.75
EPSILON = 0.25


class SparseBM25Retriever(BM25Retriever):
    """Drop-in replacement for BM25Retriever backed by an inverted index."""

    def __init__(self, chunks: list[Chunk] | None = None, default_top_k: int | None = None) -> None:
        # Per chunk: (term ids, term counts, length). Compact arrays instead of token lists, so a
        # rebuild after adding or removing a document only tokenizes that document's chunks.
        self._term_cache: dict[UUID, tuple[np.ndarray, np.ndarray, int]] = {}
        self._vocabulary: dict[str, int] = {}  # only grows; unused terms are ignored when scoring
        self._weights: sparse.csc_matrix | None = None  # chunks x terms
        super().__init__(chunks=None, default_top_k=default_top_k)
        if chunks is not None:
            self.replace_corpus(chunks)

    def _encode(self, tokens: list[str]) -> tuple[np.ndarray, np.ndarray, int]:
        counts = Counter(tokens)
        ids = np.fromiter((self._vocabulary.setdefault(t, len(self._vocabulary)) for t in counts),
                          dtype=np.int32, count=len(counts))
        return ids, np.fromiter(counts.values(), dtype=np.float32, count=len(counts)), len(tokens)

    def replace_corpus(self, chunks: list[Chunk]) -> int:
        if not isinstance(chunks, list):
            raise BM25RetrievalError("chunks must be a list.")
        seen: set[UUID] = set()
        encoded: list[tuple[np.ndarray, np.ndarray, int]] = []
        cache: dict[UUID, tuple[np.ndarray, np.ndarray, int]] = {}
        for chunk in chunks:
            if not isinstance(chunk, Chunk):
                raise BM25RetrievalError("Every corpus item must be a Chunk.")
            if chunk.chunk_id in seen:
                raise BM25RetrievalError(f"Duplicate chunk ID in corpus: {chunk.chunk_id}")
            seen.add(chunk.chunk_id)
            entry = self._term_cache.get(chunk.chunk_id)
            if entry is None:
                tokens = self.tokenize(chunk.text)
                if not tokens:
                    raise BM25RetrievalError(f"Chunk {chunk.chunk_id} contains no searchable tokens.")
                entry = self._encode(tokens)
            cache[chunk.chunk_id] = entry
            encoded.append(entry)

        weights = self._build(encoded, len(self._vocabulary))  # built before any state changes
        self._chunks = list(chunks)
        self._term_cache = cache
        self._weights = weights
        self._tokenized_corpus = []  # not kept: matched terms come from the index
        return len(self._chunks)

    @staticmethod
    def _build(encoded: list[tuple[np.ndarray, np.ndarray, int]], n_terms: int) -> sparse.csc_matrix | None:
        if not encoded:
            return None
        cols = np.concatenate([e[0] for e in encoded])
        tf = np.concatenate([e[1] for e in encoded]).astype(np.float64)
        rows = np.repeat(np.arange(len(encoded), dtype=np.int32), [len(e[0]) for e in encoded])
        lengths = np.array([e[2] for e in encoded], dtype=np.float64)

        n_docs = len(encoded)
        doc_freq = np.bincount(cols, minlength=n_terms).astype(np.float64)
        present = doc_freq > 0
        idf = np.zeros(n_terms)
        idf[present] = np.log(n_docs - doc_freq[present] + 0.5) - np.log(doc_freq[present] + 0.5)
        floor = EPSILON * idf[present].mean()  # rank_bm25: negative IDFs become eps * mean IDF
        idf[present & (idf < 0)] = floor

        norm = K1 * (1 - B + B * lengths / lengths.mean())
        values = idf[cols] * tf * (K1 + 1) / (tf + norm[rows])
        return sparse.csc_matrix((values, (rows, cols)), shape=(n_docs, n_terms))

    def search(self, query: Query, top_k: int | None = None, document_id: UUID | None = None) -> RetrievalResponse:
        if not isinstance(query, Query):
            raise BM25RetrievalError("query must be a Query instance.")
        result_limit = self.default_top_k if top_k is None else top_k
        self._validate_top_k(result_limit)
        if document_id is not None and not isinstance(document_id, UUID):
            raise BM25RetrievalError("document_id must be a UUID.")
        query_tokens = self.tokenize(query.text)
        if not query_tokens:
            raise BM25RetrievalError("Query must contain at least one searchable token.")

        start_time = perf_counter()
        results: list[RetrievalResult] = []
        candidate_count = 0
        term_counts = Counter(t for t in query_tokens if t in self._vocabulary)
        if self._weights is not None and term_counts:
            columns = [self._vocabulary[t] for t in term_counts]
            block = self._weights[:, columns]  # only chunks containing a query word
            scores = np.asarray(block @ np.array(list(term_counts.values()), dtype=np.float64)).ravel()
            touched = np.unique(block.indices)
            if document_id is not None:
                touched = np.array([i for i in touched if self._chunks[i].document_id == document_id], dtype=np.int64)
            candidate_count = len(touched)
            if candidate_count:
                touched_scores = scores[touched]
                if not np.all(np.isfinite(touched_scores)):
                    raise BM25RetrievalError("BM25 produced a non-finite score.")
                # Keep everything tied with the k-th score, then break ties like BM25Retriever.
                if candidate_count > result_limit:
                    kth = np.partition(touched_scores, -result_limit)[-result_limit]
                    keep = touched[touched_scores >= kth]
                else:
                    keep = touched
                ordered = sorted(
                    keep.tolist(),
                    key=lambda i: (-scores[i], self._chunks[i].chunk_index, str(self._chunks[i].chunk_id)),
                )[:result_limit]
                terms = list(term_counts)
                for rank, i in enumerate(ordered, start=1):
                    row = block.getrow(i)
                    matched = sorted(terms[c] for c in row.indices)
                    results.append(RetrievalResult(
                        chunk=self._chunks[i], score=float(scores[i]), source=RetrievalSource.BM25, rank=rank,
                        metadata={"matched_terms": matched, "query_id": str(query.query_id)},
                    ))
        elapsed_ms = (perf_counter() - start_time) * 1000
        return RetrievalResponse(
            query=query.text,
            results=results,
            retrieval_time_ms=elapsed_ms,
            metadata={
                "retrieval_source": RetrievalSource.BM25.value,
                "indexed_chunk_count": len(self._chunks),
                "candidate_count": candidate_count,
                "returned_count": len(results),
                "top_k": result_limit,
                "document_filter_applied": document_id is not None,
                "index": "inverted",
            },
        )

    @property
    def indexed_term_count(self) -> int:
        return len(self._vocabulary)

    @property
    def index_bytes(self) -> int:
        if self._weights is None:
            return 0
        w = self._weights
        return int(w.data.nbytes + w.indices.nbytes + w.indptr.nbytes)
