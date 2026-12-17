"""ChatService with the LLM generator, context assembly, citation checks and CRAG."""

from pathlib import Path
from uuid import uuid4

import pytest

from app.api.answer_generator import ExtractiveAnswerGenerator
from app.api.chat_service import ABSTAIN_MESSAGE, ChatService, DocumentRecord
from app.generation.citation_validator import INSUFFICIENT_EVIDENCE_MARKER, CitationValidator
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
    body = service([INSUFFICIENT_EVIDENCE_MARKER]).ask("What is the learning rate schedule?")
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


def test_retrieval_failure_becomes_a_runtime_error():
    class Broken:
        def search(self, query, document_id=None):
            raise ValueError("qdrant down")

    svc = ChatService(Broken(), RelevanceEvaluator(0.0), ExtractiveAnswerGenerator(), DOCS)
    with pytest.raises(RuntimeError, match="Retrieval failed"):
        svc.ask("anything?")


# -- web follow-up for the part the documents did not cover ---------------------------------

MIXED_QUESTION = "Does dropout zero activations during training, and who introduced dropout?"
DOC_REPLY = "Dropout zeroes activations during training [1].\nNot covered: who introduced dropout."
FOUNDER_PAGE = WebSearchResult(
    "Dropout (neural networks)", "https://en.wikipedia.org/wiki/Dropout_(neural_networks)",
    "Dropout was introduced by Hinton and colleagues in 2012 to reduce overfitting.",
)


class ListWeb:
    def __init__(self, results):
        self.results, self.calls = results, []

    def search(self, query):
        self.calls.append(query)
        return list(self.results)


def mixed_service(replies, web=None, fallback=False, prefetch=False):
    """Local evidence grades CORRECT for the dropout part; the web may hold the rest."""
    reranker = KeywordReranker(offset=2.0)
    controller = CorrectiveRetrievalController(
        CorpusPipeline([make_chunk(DROPOUT, DOC, 2, 0)], reranker), reranker,
        CrossEncoderEvidenceGrader(-1.0, 3.0), reformulator=type("R", (), {"reformulate": lambda *a, **k: []})(),
        web_search=web,
    )
    llm = FakeLLM(*replies)
    svc = ChatService(
        retrieval_pipeline=None, relevance_evaluator=None,
        answer_generator=LLMAnswerGenerator(llm), documents=dict(DOCS),
        context_assembler=ContextAssembler(2000), citation_validator=CitationValidator(),
        corrective_controller=controller,
        fallback_generator=ExtractiveAnswerGenerator() if fallback else None,
        web_prefetch=prefetch,
    )
    return svc, llm


def test_not_covered_part_is_answered_from_the_web():
    web = ListWeb([FOUNDER_PAGE])
    second = ("Dropout zeroes activations during training [1]. "
              "Dropout was introduced by Hinton and colleagues in 2012 [2].")
    svc, llm = mixed_service([DOC_REPLY, second], web=web)
    body = svc.ask(MIXED_QUESTION)
    assert body.answered
    assert "Hinton" in body.answer and "Not covered" not in body.answer
    assert [c.source_type for c in body.citations] == ["document", "web"]
    assert body.documents[0].filename == "optim.pdf"
    assert body.web_sources[0].url == FOUNDER_PAGE.url
    assert body.correction.initial_category == "CORRECT"
    assert body.correction.status == "web_supplement" and body.correction.web_used
    assert any("web" in w for w in body.warnings)
    assert len(llm.calls) == 2 and web.calls == ["who introduced dropout"]


def test_no_web_follow_up_without_web_search():
    svc, llm = mixed_service([DOC_REPLY], web=None)
    body = svc.ask(MIXED_QUESTION)
    assert body.answered and "Not covered: who introduced dropout." in body.answer
    assert len(llm.calls) == 1


def test_no_web_follow_up_for_document_scoped_questions():
    web = ListWeb([FOUNDER_PAGE])
    svc, llm = mixed_service([DOC_REPLY], web=web)
    body = svc.ask(MIXED_QUESTION, document_id=DOC)
    assert body.answered and "Not covered" in body.answer
    assert web.calls == [] and len(llm.calls) == 1


def test_no_web_follow_up_when_the_answer_is_complete():
    web = ListWeb([FOUNDER_PAGE])
    svc, llm = mixed_service(["Dropout zeroes activations during training [1]."], web=web)
    body = svc.ask(MIXED_QUESTION)
    assert body.answered and web.calls == [] and len(llm.calls) == 1


def test_irrelevant_web_results_keep_the_document_answer():
    web = ListWeb([WebSearchResult("Cat", "https://en.wikipedia.org/wiki/Cat", "Cats are mammals.")])
    svc, llm = mixed_service([DOC_REPLY], web=web)
    body = svc.ask(MIXED_QUESTION)
    assert body.answered and "Not covered" in body.answer
    assert [c.source_type for c in body.citations] == ["document"]
    assert body.correction.web_error and not body.correction.web_used
    assert len(llm.calls) == 1


def test_follow_up_answer_that_fails_the_citation_check_keeps_the_document_answer():
    web = ListWeb([FOUNDER_PAGE])
    bad = "Dropout zeroes activations during training [1]. Bananas grow on tall tropical plants [2]."
    svc, _ = mixed_service([DOC_REPLY, bad], web=web)
    body = svc.ask(MIXED_QUESTION)
    assert body.answered and "Not covered" in body.answer and "Bananas" not in body.answer
    assert [c.source_type for c in body.citations] == ["document"]
    assert body.correction.status == "accepted"


def test_llm_failure_in_the_follow_up_keeps_the_document_answer():
    web = ListWeb([FOUNDER_PAGE])
    svc, _ = mixed_service([DOC_REPLY, LLMProviderError("down", transient=False)], web=web, fallback=True)
    body = svc.ask(MIXED_QUESTION)
    assert body.answered and body.generator == "llm"
    assert "Not covered" in body.answer
    assert not any("quotes the documents directly" in w for w in body.warnings)


def test_follow_up_answer_without_a_web_citation_keeps_the_not_covered_line():
    web = ListWeb([FOUNDER_PAGE])
    # The model drops the "Not covered" line but uses nothing from the web.
    svc, llm = mixed_service([DOC_REPLY, "Dropout zeroes activations during training [1]."], web=web)
    body = svc.ask(MIXED_QUESTION)
    assert body.answered and "Not covered: who introduced dropout." in body.answer
    assert [c.source_type for c in body.citations] == ["document"]
    assert len(llm.calls) == 2


def test_web_query_targets_the_missing_part():
    from app.api.chat_service import web_query_for

    assert web_query_for(
        "The provided evidence does not contain information about who founded Liberty Broadband.", "Q?"
    ) == "who founded Liberty Broadband"
    assert web_query_for("The evidence does not state who founded HCA.", "Q?") == "who founded HCA"
    assert web_query_for("Who founded Playtech.", "Q?") == "Who founded Playtech"
    assert web_query_for("everything.", "Full question?") == "Full question?"


def test_document_refusal_falls_back_to_the_web():
    web = ListWeb([FOUNDER_PAGE])
    second = "Dropout was introduced by Hinton and colleagues in 2012 [2]."
    svc, llm = mixed_service([INSUFFICIENT_EVIDENCE_MARKER, second], web=web)
    body = svc.ask(MIXED_QUESTION)
    assert body.answered and "Hinton" in body.answer
    assert [c.source_type for c in body.citations] == ["web"]
    assert body.correction.status == "web_supplement"
    assert web.calls == [MIXED_QUESTION]


def test_document_refusal_without_web_still_abstains():
    svc, llm = mixed_service([INSUFFICIENT_EVIDENCE_MARKER], web=None)
    body = svc.ask(MIXED_QUESTION)
    assert not body.answered and len(llm.calls) == 1


def test_unused_web_search_is_reported():
    web = ListWeb([WebSearchResult("Cat", "https://en.wikipedia.org/wiki/Cat", "Cats are mammals.")])
    svc, _ = mixed_service([DOC_REPLY], web=web)
    body = svc.ask(MIXED_QUESTION)
    assert "Not covered" in body.answer
    assert body.correction.web_query == "who introduced dropout"
    assert any('Searched the web for "who introduced dropout"' in w for w in body.warnings)


def test_web_answer_that_ignores_the_web_is_reported():
    web = ListWeb([FOUNDER_PAGE])
    svc, _ = mixed_service([DOC_REPLY, "Dropout zeroes activations during training [1]."], web=web)
    body = svc.ask(MIXED_QUESTION)
    assert any("none of the results answered it" in w for w in body.warnings)


def test_used_web_search_records_its_query():
    web = ListWeb([FOUNDER_PAGE])
    second = "Dropout zeroes activations during training [1]. Dropout was introduced by Hinton and colleagues in 2012 [2]."
    svc, _ = mixed_service([DOC_REPLY, second], web=web)
    body = svc.ask(MIXED_QUESTION)
    assert body.correction.web_query == "who introduced dropout"
    assert not any("Searched the web" in w for w in body.warnings)



def test_prefetched_web_results_are_used_without_a_second_search():
    web = ListWeb([FOUNDER_PAGE])
    second = ("Dropout zeroes activations during training [1]. "
              "Dropout was introduced by Hinton and colleagues in 2012 [2].")
    svc, _ = mixed_service([DOC_REPLY, second], web=web, prefetch=True)
    body = svc.ask(MIXED_QUESTION)
    assert "Hinton" in body.answer and body.correction.status == "web_supplement"
    assert web.calls == [MIXED_QUESTION]  # the prefetch only; the targeted search was not needed


def test_off_target_prefetch_falls_back_to_the_targeted_search():
    class TwoWeb:
        def __init__(self):
            self.calls = []

        def search(self, query):
            self.calls.append(query)
            if len(self.calls) == 1:
                return [WebSearchResult("Cat", "https://en.wikipedia.org/wiki/Cat", "Cats are mammals.")]
            return [FOUNDER_PAGE]

    web = TwoWeb()
    second = ("Dropout zeroes activations during training [1]. "
              "Dropout was introduced by Hinton and colleagues in 2012 [2].")
    svc, _ = mixed_service([DOC_REPLY, second], web=web, prefetch=True)
    body = svc.ask(MIXED_QUESTION)
    assert "Hinton" in body.answer
    assert web.calls == [MIXED_QUESTION, "who introduced dropout"]


def test_single_part_questions_do_not_prefetch():
    from app.api.chat_service import looks_multi_part

    web = ListWeb([FOUNDER_PAGE])
    svc, _ = mixed_service(["Dropout zeroes activations during training [1]."], web=web, prefetch=True)
    svc.ask("Does dropout zero activations during training?")
    assert web.calls == []
    assert looks_multi_part("How many hospitals, and who founded HCA?")
    assert looks_multi_part("What is X? Who founded Y?")
    assert not looks_multi_part("How many hospitals did HCA operate?")
