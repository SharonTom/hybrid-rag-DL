"""Thread-safe wrapper so uploads can rebuild BM25 while questions are answered."""

import threading


class LockedBM25Retriever:
    def __init__(self, retriever) -> None:
        self._retriever = retriever
        self._lock = threading.Lock()

    def search(self, query, top_k=None, document_id=None):
        with self._lock:
            return self._retriever.search(query=query, top_k=top_k, document_id=document_id)

    def replace_corpus(self, chunks) -> int:
        with self._lock:
            return self._retriever.replace_corpus(chunks)

    @property
    def indexed_chunk_count(self) -> int:
        return self._retriever.indexed_chunk_count
