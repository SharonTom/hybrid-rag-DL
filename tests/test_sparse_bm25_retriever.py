"""The inverted index must rank exactly like the scanning rank_bm25 retriever."""

import random
from uuid import uuid4

import pytest

from app.models.chunk import Chunk
from app.models.query import Query
from app.vector_store.bm25_retriever import BM25Retriever
from app.vector_store.sparse_bm25_retriever import SparseBM25Retriever

WORDS = ("revenue profit hospital broadband dividend ebitda net debt the of and in to "
         "employees cash flow growth market share board report annual strategy risk").split()


def random_corpus(n: int, seed: int) -> list[Chunk]:
    rng = random.Random(seed)
    docs = [uuid4() for _ in range(5)]
    return [
        Chunk(document_id=rng.choice(docs), page_number=1, chunk_index=i,
              text=" ".join(rng.choices(WORDS, k=rng.randint(3, 60))), token_count=10)
        for i in range(n)
    ]


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_same_ranking_and_scores_as_scan(seed):
    corpus = random_corpus(400, seed)
    scan, inverted = BM25Retriever(corpus, default_top_k=10), SparseBM25Retriever(corpus, default_top_k=10)
    rng = random.Random(seed)
    for _ in range(30):
        query = Query(text=" ".join(rng.choices(WORDS, k=rng.randint(1, 6))) + " unseenword")
        document_id = rng.choice([None, corpus[0].document_id])
        a = scan.search(query, document_id=document_id)
        b = inverted.search(query, document_id=document_id)
        assert [r.chunk.chunk_id for r in a.results] == [r.chunk.chunk_id for r in b.results]
        assert [r.score for r in a.results] == pytest.approx([r.score for r in b.results], rel=1e-9)
        assert [r.metadata["matched_terms"] for r in a.results] == [r.metadata["matched_terms"] for r in b.results]
        assert a.metadata["candidate_count"] == b.metadata["candidate_count"]


def test_replace_corpus_reuses_cached_tokens():
    corpus = random_corpus(50, 4)
    retriever = SparseBM25Retriever(corpus)
    cached = retriever._term_cache[corpus[0].chunk_id]
    retriever.replace_corpus(corpus[:-1])
    assert retriever._term_cache[corpus[0].chunk_id] is cached
    assert corpus[-1].chunk_id not in retriever._term_cache
    assert retriever.indexed_chunk_count == 49
