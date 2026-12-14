from types import SimpleNamespace

import pandas as pd

from app.ingestion.kaggle_dataset import (
    KaggleDatasetError,
    KaggleDatasetLoader,
    KaggleMarkdownChunker,
)


class FakeTokenCounter:
    def count(self, text: str, add_special_tokens: bool = False) -> int:
        return len(str(text).split())


def test_normalize_dataframe_extracts_text_and_metadata():
    loader = KaggleDatasetLoader()
    dataframe = pd.DataFrame([
        {
            "title": "Authentication",
            "content": "Use OAuth for authentication. Never share credentials.",
            "url": "https://example.test/auth",
        }
    ])

    result = loader._normalize(dataframe, "enterprise.csv")

    assert result.row_count == 1
    assert result.records[0].text.startswith("Use OAuth")
    assert result.records[0].title == "Authentication"
    assert result.records[0].source == "https://example.test/auth"
    assert len(result.content_hash) == 64


def test_normalize_dataframe_raises_when_text_is_empty():
    loader = KaggleDatasetLoader()

    try:
        loader._normalize(pd.DataFrame([{"id": None}]), "empty.csv")
    except KaggleDatasetError:
        return

    raise AssertionError("Expected KaggleDatasetError")


def test_chunker_produces_chunks_with_kaggle_metadata():
    loader = KaggleDatasetLoader()
    result = loader._normalize(
        pd.DataFrame([{
            "title": "Architecture",
            "markdown": "The API validates requests. The service performs semantic retrieval.",
            "source": "architecture.md",
        }]),
        "enterprise.parquet",
    )

    chunker = KaggleMarkdownChunker(FakeTokenCounter(), target_tokens=400, overlap_tokens=60)
    chunks = chunker.chunk(__import__("uuid").uuid4(), result)

    assert len(chunks) == 1
    assert chunks[0].text.startswith("The API")
    assert chunks[0].metadata["source_type"] == "kaggle_markdown"
    assert chunks[0].metadata["dataset_handle"] == "rrr3try/enterprise-rag-markdown"
