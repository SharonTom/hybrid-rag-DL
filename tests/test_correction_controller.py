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


def controller(reformulator=None, judge=None, web=None, attempts=2):
    reranker = KeywordReranker()
    return CorrectiveRetrievalController(
        CorpusPipeline(CORPUS, reranker), reranker, GRADER,
        reformulator or StaticReformulator(), judge=judge, web_search=web, max_attempts=attempts,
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
