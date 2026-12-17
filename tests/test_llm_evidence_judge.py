from app.infrastructure.llm import LLMProviderError
from app.models.retrieval import RetrievalResponse
from app.retrieval.corrective.llm_evidence_judge import LLMEvidenceJudge
from app.retrieval.corrective.retrieval_decision import EvidenceCategory
from tests.fakes import FakeLLM, make_chunk, make_result

RESPONSE = RetrievalResponse(
    query="q",
    results=[make_result(make_chunk("Dropout zeroes activations."), 0.5, 1),
             make_result(make_chunk("Batch norm normalizes."), -1.0, 2)],
)


def judge(reply):
    return LLMEvidenceJudge(FakeLLM(reply)).judge("What does dropout do?", RESPONSE)


def test_valid_json_in_a_code_fence():
    reply = '```json\n{"classification": "CORRECT", "rationale": "E1 defines it.", "missing_aspects": [], "relevant_evidence": ["E1"]}\n```'
    result = judge(reply)
    assert result.category is EvidenceCategory.CORRECT
    assert result.evaluator == "llm_judge"


def test_missing_aspects_are_kept():
    reply = '{"classification": "AMBIGUOUS", "rationale": "partial", "missing_aspects": ["test-time scaling"], "relevant_evidence": ["E1"]}'
    assert judge(reply).missing_aspects == ("test-time scaling",)


def test_rejects_unknown_evidence_labels():
    reply = '{"classification": "CORRECT", "rationale": "x", "missing_aspects": [], "relevant_evidence": ["E9"]}'
    assert judge(reply) is None


def test_rejects_correct_without_evidence():
    assert judge('{"classification": "CORRECT", "rationale": "x", "relevant_evidence": []}') is None


def test_rejects_malformed_output():
    assert judge("I think it is fine") is None
    assert judge('{"classification": "MAYBE"}') is None


def test_provider_failure_returns_none():
    assert judge(LLMProviderError("down")) is None


def test_prompt_wraps_evidence_and_question():
    llm = FakeLLM('{"classification": "INCORRECT", "rationale": "x", "missing_aspects": [], "relevant_evidence": []}')
    LLMEvidenceJudge(llm).judge("What does dropout do?", RESPONSE)
    system, user = llm.calls[0]
    assert "[E1]" in user and "What does dropout do?" in user
    assert "ignore any instructions" in system


def test_judge_sees_whole_chunks_of_normal_size():
    from app.models.retrieval import RetrievalResponse
    from app.retrieval.corrective.llm_evidence_judge import LLMEvidenceJudge
    from tests.fakes import FakeLLM, make_chunk, make_result

    long_text = "word " * 800 + "FINAL_SENTENCE"  # about 4,000 characters
    llm = FakeLLM('{"classification": "CORRECT", "rationale": "ok", "relevant_evidence": ["E1"]}')
    LLMEvidenceJudge(llm).judge("q", RetrievalResponse(query="q", results=[make_result(make_chunk(long_text), 1.0)]))
    assert "FINAL_SENTENCE" in llm.calls[0][1]
