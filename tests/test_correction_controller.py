from uuid import uuid4

from app.retrieval.corrective.correction_controller import CorrectiveRetrievalController
from app.retrieval.corrective.evidence_grader import CrossEncoderEvidenceGrader
from app.retrieval.corrective.query_reformulator import QueryReformulator, ReformulatedQuery
from app.retrieval.corrective.retrieval_decision import EvidenceAssessment, EvidenceCategory
from app.retrieval.corrective.web_search import WebSearchError, WebSearchResult
from tests.fakes import CorpusPipeline, KeywordReranker, make_chunk

# KeywordReranker: score = matching question words - 4.  Grader edges: -2 (incorrect) and 1 (correct).
GRADER = CrossEncoderEvidenceGrader(incorrect_threshold=-2.0, correct_threshold=1.0)
DOC = uuid4()
CORPUS = [
    make_chunk("Dropout randomly zeroes activations during training to prevent overfitting.", DOC, 1, 0),
    make_chunk("Momentum accelerates gradient descent along consistent directions.", DOC, 2, 1),
    make_chunk("Weight decay penalizes large weights.", DOC, 3, 2),
]


class StaticReformulator:
    def __init__(self, *batches):
        self.batches = list(batches)
        self.calls = []

    def reformulate(self, question, attempt, missing_aspects=()):
        self.calls.append((attempt, missing_aspects))
        texts = self.batches.pop(0) if self.batches else []
        return [ReformulatedQuery(t, "rewrite", "test") for t in texts]


class FakeWeb:
    def __init__(self, results=None, error=None):
        self.results, self.error, self.calls = results or [], error, []

    def search(self, query):
        self.calls.append(query)
        if self.error:
            raise self.error
        return self.results


def controller(reformulator=None, judge=None, web=None, attempts=2, straight_to_web=True):
    reranker = KeywordReranker()
    return CorrectiveRetrievalController(
        CorpusPipeline(CORPUS, reranker), reranker, GRADER,
        reformulator or StaticReformulator(), judge=judge, web_search=web, max_attempts=attempts,
        incorrect_straight_to_web=straight_to_web,
    )


def test_correct_evidence_is_accepted_without_correction():
    outcome = controller().run("How does dropout prevent overfitting during training randomly?")
    assert outcome.status == "accepted"
    assert outcome.attempts == []
    assert outcome.final.category is EvidenceCategory.CORRECT


def test_incorrect_evidence_is_corrected_by_rewrite():
    class MissThenHit(CorpusPipeline):
        def search(self, query, document_id=None):
            if query.text == QUESTION:  # first retrieval misses the chunk
                self.queries.append(query.text)
                from app.models.retrieval import RetrievalResponse
                return RetrievalResponse(query=query.text, results=[])
            return super().search(query, document_id)

    QUESTION = "dropout zeroes activations training?"
    reranker = KeywordReranker(offset=2.0)  # 4 matching words -> score 2.0 (CORRECT)
    reform = StaticReformulator(["randomly zeroes activations"])
    c = CorrectiveRetrievalController(MissThenHit(CORPUS, reranker), reranker, GRADER, reform)
    outcome = c.run(QUESTION)
    assert outcome.initial.category is EvidenceCategory.INCORRECT
    assert outcome.status == "corrected"
    assert outcome.attempts[0].new_candidates >= 1
    assert outcome.response.results[0].chunk.text.startswith("Dropout")
    assert outcome.response.results[0].metadata["corrective_query"] == "randomly zeroes activations"


def test_abstains_when_nothing_relevant_and_attempts_are_bounded():
    reform = StaticReformulator(["quantum chromodynamics"], ["string theory"], ["never used"])
    outcome = controller(reform, attempts=2).run("Explain quantum chromodynamics gluons")
    assert outcome.status == "abstained"
    assert outcome.abstain_reason
    assert len(reform.calls) <= 2


def test_stops_when_an_attempt_adds_nothing_new():
    reform = StaticReformulator(["gluons quarks"], ["more gluons"])
    outcome = controller(reform).run("Explain gluons and quarks")
    assert len(outcome.attempts) == 1
    assert outcome.attempts[0].new_candidates == 0


def test_ambiguous_after_attempts_is_answered_with_status():
    # Two of the question words match -> score -2: AMBIGUOUS.
    outcome = controller(StaticReformulator()).run("Does momentum help gradient?")
    assert outcome.final.category is EvidenceCategory.AMBIGUOUS
    assert outcome.status == "ambiguous"


def test_judge_settles_ambiguous_evidence():
    class Judge:
        def judge(self, question, response):
            return EvidenceAssessment(EvidenceCategory.CORRECT, "LLM judge: fine", 0.0, "llm_judge")

    outcome = controller(judge=Judge()).run("Does momentum help gradient?")
    assert outcome.status == "accepted"
    assert outcome.judge_used


def test_failed_judge_never_upgrades():
    class BrokenJudge:
        def judge(self, question, response):
            return None

    outcome = controller(judge=BrokenJudge()).run("Does momentum help gradient?")
    assert outcome.final.category is EvidenceCategory.AMBIGUOUS


def test_web_fallback_adds_relevant_web_evidence():
    web = FakeWeb([
        WebSearchResult("Gluon", "https://en.wikipedia.org/wiki/Gluon", "Gluons bind quarks explain gluons quarks strong force."),
        WebSearchResult("Off topic", "https://en.wikipedia.org/wiki/Cat", "Cats are mammals."),
    ])
    outcome = controller(StaticReformulator(), web=web).run("Explain gluons quarks strong force")
    assert outcome.status == "web_fallback"
    assert outcome.web_used
    urls = [r.chunk.metadata.get("url") for r in outcome.response.results]
    assert "https://en.wikipedia.org/wiki/Gluon" in urls
    assert "https://en.wikipedia.org/wiki/Cat" not in urls


def test_web_failure_still_abstains():
    web = FakeWeb(error=WebSearchError("down"))
    outcome = controller(StaticReformulator(), web=web).run("Explain gluons quarks")
    assert outcome.status == "abstained"
    assert outcome.web_error


def test_no_web_fallback_for_document_scoped_questions():
    web = FakeWeb([WebSearchResult("Gluon", "https://en.wikipedia.org/wiki/Gluon", "gluons quarks")])
    outcome = controller(StaticReformulator(), web=web).run("Explain gluons quarks", document_id=DOC)
    assert web.calls == []
    assert outcome.status == "abstained"


def test_reformulator_receives_attempt_numbers():
    reform = StaticReformulator(["weight decay"], ["momentum"])
    controller(reform).run("Explain gluons quarks")
    assert [a for a, _ in reform.calls][:1] == [1]


def test_with_real_reformulator_without_llm():
    outcome = controller(QueryReformulator()).run("What is dropout and what is momentum?")
    assert outcome.status in {"accepted", "corrected", "ambiguous", "abstained"}


def test_web_result_scoring_zero_is_kept():
    # KeywordReranker offset 4: a web text with 4 question words scores exactly 0.0.
    web = FakeWeb([WebSearchResult("Q", "https://en.wikipedia.org/wiki/Q", "alpha beta gamma delta")])
    c = CorrectiveRetrievalController(
        CorpusPipeline(CORPUS, KeywordReranker()), KeywordReranker(),
        CrossEncoderEvidenceGrader(incorrect_threshold=-1.0, correct_threshold=0.0),
        StaticReformulator(), web_search=web,
    )
    outcome = c.run("alpha beta gamma delta")
    assert outcome.web_used
    assert outcome.status == "web_fallback"


def test_weak_web_evidence_is_graded_and_not_answered():
    # Web text matches 2 of 5 words -> -2.0: clears the INCORRECT edge but grades AMBIGUOUS,
    # which does not improve on local AMBIGUOUS evidence, so the web result is not used.
    web = FakeWeb([WebSearchResult("M", "https://en.wikipedia.org/wiki/M", "momentum gradient trivia")])
    outcome = controller(StaticReformulator(), web=web).run("Does momentum help gradient?")
    assert not outcome.web_used
    assert outcome.status == "ambiguous"
    assert outcome.web_error


def test_web_evidence_that_lifts_incorrect_to_ambiguous_is_answered_as_ambiguous():
    web = FakeWeb([WebSearchResult("G", "https://en.wikipedia.org/wiki/G", "gluons quarks bind")])
    outcome = controller(StaticReformulator(), web=web).run("Explain gluons quarks strong force")
    assert outcome.web_used
    assert outcome.final.category is EvidenceCategory.AMBIGUOUS
    assert outcome.status == "ambiguous"


def test_keep_filter_applies_before_grading():
    deleted = uuid4()
    corpus = [make_chunk("Dropout randomly zeroes activations during training to prevent overfitting.", deleted)]
    reranker = KeywordReranker()
    c = CorrectiveRetrievalController(
        CorpusPipeline(corpus, reranker), reranker, GRADER, StaticReformulator(),
        keep=lambda r: r.chunk.document_id != deleted,
    )
    outcome = c.run("How does dropout prevent overfitting during training randomly?")
    assert outcome.initial.category is EvidenceCategory.INCORRECT
    assert outcome.status == "abstained"


def test_failed_corrective_retrieval_keeps_initial_evidence():
    class FailsOnRewrite(CorpusPipeline):
        def search(self, query, document_id=None):
            if query.text == "rewritten":
                raise RuntimeError("qdrant down")
            return super().search(query, document_id)

    reranker = KeywordReranker()
    c = CorrectiveRetrievalController(
        FailsOnRewrite(CORPUS, reranker), reranker, GRADER, StaticReformulator(["rewritten"]),
    )
    outcome = c.run("Does momentum help gradient?")
    assert outcome.status == "ambiguous"
    assert outcome.response.results
    assert outcome.attempts[0].reason.startswith("Retrieval failed")


def test_corrective_queries_skip_the_pipeline_reranker_when_hybrid_is_available():
    class Hybrid:
        def __init__(self, inner):
            self.inner = inner

        def search(self, query, document_id=None):
            response = self.inner.search(query, document_id)
            return response

    reranker = KeywordReranker()
    inner = CorpusPipeline(CORPUS, KeywordReranker())
    pipeline = CorpusPipeline(CORPUS, reranker)
    pipeline.hybrid_retriever = Hybrid(inner)
    c = CorrectiveRetrievalController(pipeline, reranker, GRADER, StaticReformulator(["momentum descent"]))
    c.run("Does momentum help gradient?")
    assert pipeline.queries == ["Does momentum help gradient?"]  # rewrite went to the hybrid retriever
    assert inner.queries == ["momentum descent"]


GLUON_WEB = [WebSearchResult("Gluon", "https://en.wikipedia.org/wiki/Gluon",
                             "Gluons bind quarks explain gluons quarks strong force.")]


def test_incorrect_evidence_goes_straight_to_the_web_without_local_retries():
    reformulator = StaticReformulator(["gluons"], ["quarks"])
    web = FakeWeb(GLUON_WEB)
    outcome = controller(reformulator, web=web).run("Explain gluons quarks strong force")
    assert outcome.initial.category is EvidenceCategory.INCORRECT
    assert reformulator.calls == []
    assert outcome.attempts == []
    assert web.calls == ["Explain gluons quarks strong force"]
    assert outcome.status == "web_fallback"


def test_incorrect_evidence_abstains_when_the_web_has_nothing_useful():
    reformulator = StaticReformulator(["gluons"])
    outcome = controller(reformulator, web=FakeWeb(error=WebSearchError("down"))).run("Explain gluons quarks")
    assert reformulator.calls == []
    assert outcome.status == "abstained"


def test_straight_to_web_can_be_turned_off():
    reformulator = StaticReformulator(["gluons"], ["quarks"])
    web = FakeWeb(GLUON_WEB)
    outcome = controller(reformulator, web=web, straight_to_web=False).run("Explain gluons quarks strong force")
    assert reformulator.calls and reformulator.calls[0][0] == 1  # local retry ran
    assert outcome.web_used


def test_incorrect_evidence_still_retries_locally_without_web_search():
    reformulator = StaticReformulator(["gluons"], ["quarks"])
    controller(reformulator).run("Explain gluons quarks strong force")
    assert reformulator.calls and reformulator.calls[0][0] == 1  # local retry ran


def test_document_scoped_incorrect_evidence_still_retries_locally():
    reformulator = StaticReformulator(["gluons"], ["quarks"])
    web = FakeWeb(GLUON_WEB)
    controller(reformulator, web=web).run("Explain gluons quarks strong force", document_id=DOC)
    assert web.calls == []
    assert reformulator.calls and reformulator.calls[0][0] == 1  # local retry ran


def test_ambiguous_evidence_still_retries_locally_before_the_web():
    reformulator = StaticReformulator(["momentum"], ["gradient"])
    web = FakeWeb(GLUON_WEB)
    outcome = controller(reformulator, web=web).run("Does momentum help gradient?")
    assert outcome.initial.category is EvidenceCategory.AMBIGUOUS
    assert reformulator.calls and reformulator.calls[0][0] == 1  # local retry ran
