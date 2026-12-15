"""ChatService with the LLM generator, context assembly, citation checks and CRAG."""

from pathlib import Path
from uuid import uuid4

import pytest

from app.api.answer_generator import ExtractiveAnswerGenerator
from app.api.chat_service import ABSTAIN_MESSAGE, ChatService, DocumentRecord
from app.generation.citation_validator import CitationValidator
from app.generation.context_assembler import ContextAssembler
from app.generation.llm_answer_generator import LLMAnswerGenerator
from app.infrastructure.llm import LLMProviderError
from app.models.retrieval import RetrievalResponse
from app.retrieval.corrective.correction_controller import CorrectiveRetrievalController
from app.retrieval.corrective.evidence_grader import CrossEncoderEvidenceGrader
from app.retrieval.corrective.relevance_evaluator import RelevanceEvaluator
from app.retrieval.corrective.retrieval_decision import EvidenceCategory
from app.retrieval.corrective.web_search import WebSearchResult
from tests.fakes import CorpusPipeline, FakeLLM, KeywordReranker, make_chunk, make_result

DOC = uuid4()
DROPOUT = "Dropout randomly zeroes activations during training to prevent overfitting of the network."
MOMENTUM = "Momentum accelerates gradient descent along consistent directions of the loss surface."
DOCS = {DOC: DocumentRecord(DOC, "optim.pdf", Path("optim.pdf"), 5, 2)}


class StaticPipeline:
    def __init__(self, results):
        self.results = results

    def search(self, query, document_id=None):
        return RetrievalResponse(query=query.text, results=list(self.results), metadata={"input_candidate_count": 2})


def service(llm_replies, scores=(3.0, 1.0), orphan=False, validator=True, fallback=True):
    chunks = [make_chunk(DROPOUT, DOC, 2, 0, section_title="Regularization"), make_chunk(MOMENTUM, DOC, 4, 1)]
    if orphan:
        chunks[1] = make_chunk(MOMENTUM, uuid4(), 4, 1)  # not an active document
    results = [make_result(c, s, i) for i, (c, s) in enumerate(zip(chunks, scores), 1)]
    return ChatService(
        retrieval_pipeline=StaticPipeline(results),
        relevance_evaluator=RelevanceEvaluator(-3.68213),
        answer_generator=LLMAnswerGenerator(FakeLLM(*llm_replies)),
        documents=dict(DOCS),
        context_assembler=ContextAssembler(2000),
        citation_validator=CitationValidator() if validator else None,
        fallback_generator=ExtractiveAnswerGenerator() if fallback else None,
    )


def test_llm_answer_with_renumbered_citations():
    reply = "Momentum accelerates gradient descent along consistent directions [2]. Dropout zeroes activations during training [1]."
    body = service([reply]).ask("How do momentum and dropout work?")
    assert body.answered
    assert body.generator == "llm" and body.provider == "fake"
    # [2] was cited first, so it becomes [1].
    assert body.answer.startswith("Momentum accelerates gradient descent along consistent directions [1].")
    assert [c.page_number for c in body.citations] == [4, 2]
    assert body.metrics.context_tokens and body.metrics.output_tokens == 5


def test_hallucinated_answer_is_rejected():
    reply = "The Eiffel Tower was finished in 1889 in Paris [1]. It is made of wrought iron lattice [2]."
    body = service([reply]).ask("When was the Eiffel Tower finished?")
    assert not body.answered
    assert body.answer == ABSTAIN_MESSAGE
    assert "backed" in body.abstain_reason


def test_model_says_insufficient_evidence():
    body = service(["INSUFFICIENT_EVIDENCE"]).ask("What is the learning rate schedule?")
    assert not body.answered and body.citations == []


def test_weak_retrieval_abstains_before_calling_the_llm():
    svc = service(["unused"], scores=(-6.0, -7.0))
    body = svc.ask("Who won the world cup?")
    assert not body.answered
    assert svc.answer_generator.llm.calls == []


def test_llm_outage_falls_back_to_extractive_answer():
    body = service([LLMProviderError("down")]).ask("How does dropout prevent overfitting during training?")
    assert body.answered
    assert body.generator == "extractive"
    assert any("language model was unavailable" in w for w in body.warnings)


def test_llm_outage_without_fallback_is_an_error():
    with pytest.raises(RuntimeError):
        service([LLMProviderError("down")], fallback=False).ask("dropout?")


def test_chunks_of_inactive_documents_are_ignored():
    reply = "Dropout zeroes activations during training to prevent overfitting [1]."
    body = service([reply], orphan=True).ask("What does dropout do?")
    assert body.answered
    assert all(c.document_id == DOC for c in body.citations)


def test_crag_web_fallback_citations_are_labelled():
    chunks = [make_chunk(DROPOUT, DOC, 2, 0)]

    class Web:
        def search(self, query):
            return [WebSearchResult("Gluon", "https://en.wikipedia.org/wiki/Gluon",
                                    "Gluons are particles that bind quarks through the strong force.")]

    reranker = KeywordReranker(offset=2.0)
    controller = CorrectiveRetrievalController(
        CorpusPipeline(chunks, reranker), reranker,
        CrossEncoderEvidenceGrader(-1.0, 3.0), reformulator=type("R", (), {"reformulate": lambda *a, **k: []})(),
        web_search=Web(),
    )
    reply = "Gluons bind quarks through the strong force [1]."
    svc = ChatService(
        retrieval_pipeline=None, relevance_evaluator=None,
        answer_generator=LLMAnswerGenerator(FakeLLM(reply)), documents=dict(DOCS),
        context_assembler=ContextAssembler(2000), citation_validator=CitationValidator(),
        corrective_controller=controller,
    )
    body = svc.ask("What do gluons bind quarks with strong force?")
    assert body.answered
    assert body.citations[0].source_type == "web"
    assert body.citations[0].url == "https://en.wikipedia.org/wiki/Gluon"
    assert body.web_sources[0].citation_numbers == [1]
    assert body.documents == []
    assert body.correction.status == "web_fallback" and body.correction.web_used
    assert any("web" in w for w in body.warnings)


def test_crag_abstention_reason_is_reported():
    chunks = [make_chunk(DROPOUT, DOC, 2, 0)]
    reranker = KeywordReranker()
    controller = CorrectiveRetrievalController(
        CorpusPipeline(chunks, reranker), reranker, CrossEncoderEvidenceGrader(-1.0, 3.0),
        reformulator=type("R", (), {"reformulate": lambda *a, **k: []})(),
    )
    svc = ChatService(None, None, LLMAnswerGenerator(FakeLLM("x")), dict(DOCS),
                      corrective_controller=controller)
    body = svc.ask("Explain gluons")
    assert not body.answered
    assert body.correction.final_category == EvidenceCategory.INCORRECT.value
    assert "indexed documents" in body.abstain_reason
