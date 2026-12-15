import pytest

from app.infrastructure.llm import LLMProviderError
from app.retrieval.corrective.query_reformulator import QueryReformulator
from tests.fakes import FakeLLM

Q = "How does dropout work and why does batch normalization help training?"


def test_llm_rewrite_is_cleaned_and_bounded():
    llm = FakeLLM('{"queries": ["dropout regularization mechanism", "' + Q + '", "", "batch normalization benefits", "third"]}')
    queries = QueryReformulator(llm, max_queries=2).reformulate(Q, attempt=1)
    assert [q.text for q in queries] == ["dropout regularization mechanism", "batch normalization benefits"]
    assert queries[0].strategy == "rewrite"


def test_llm_decomposition_uses_missing_aspects():
    llm = FakeLLM('{"queries": ["batch normalization training benefits"]}')
    queries = QueryReformulator(llm).reformulate(Q, attempt=2, missing_aspects=("batch normalization",))
    assert queries[0].strategy == "decompose"
    assert "batch normalization" in llm.calls[0][1]


def test_falls_back_to_keywords_when_llm_fails():
    queries = QueryReformulator(FakeLLM(LLMProviderError("down"))).reformulate(Q, attempt=1)
    assert queries[0].strategy == "keywords"
    assert "dropout" in queries[0].text and "How" not in queries[0].text


def test_deterministic_split_on_second_attempt():
    queries = QueryReformulator().reformulate(Q, attempt=2)
    assert [q.strategy for q in queries] == ["split", "split"]
    assert queries[0].text.lower().startswith("how does dropout work")


def test_no_reformulation_for_single_question_second_attempt():
    assert QueryReformulator().reformulate("What is dropout?", attempt=2) == []


def test_keywords_keep_technical_tokens():
    queries = QueryReformulator().reformulate("Why divide by sqrt(d_k) in attention?", attempt=1)
    assert "d_k" in queries[0].text


def test_invalid_arguments():
    with pytest.raises(ValueError):
        QueryReformulator().reformulate(" ", attempt=1)
    with pytest.raises(ValueError):
        QueryReformulator().reformulate("q", attempt=0)
