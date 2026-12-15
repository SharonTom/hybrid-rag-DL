import pytest

from app.models.retrieval import RetrievalResponse
from app.retrieval.corrective.evidence_grader import CrossEncoderEvidenceGrader, EvidenceGraderError
from app.retrieval.corrective.retrieval_decision import EvidenceCategory
from tests.fakes import make_chunk, make_result

GRADER = CrossEncoderEvidenceGrader(incorrect_threshold=-3.68213, correct_threshold=1.70)


def response(*scores):
    return RetrievalResponse(
        query="q",
        results=[make_result(make_chunk(f"chunk {i}"), s, rank=i) for i, s in enumerate(scores, 1)],
    )


@pytest.mark.parametrize("scores, category", [
    ((2.5, -1.0), EvidenceCategory.CORRECT),
    ((1.70,), EvidenceCategory.CORRECT),
    ((0.1, -5.0), EvidenceCategory.AMBIGUOUS),
    ((-3.68213,), EvidenceCategory.AMBIGUOUS),
    ((-3.7, -9.0), EvidenceCategory.INCORRECT),
    ((), EvidenceCategory.INCORRECT),
])
def test_bands(scores, category):
    assessment = GRADER.assess(response(*scores))
    assert assessment.category is category
    if scores:
        assert assessment.top_score == max(scores)


def test_invalid_thresholds():
    with pytest.raises(EvidenceGraderError):
        CrossEncoderEvidenceGrader(2.0, 1.0)
    with pytest.raises(EvidenceGraderError):
        CrossEncoderEvidenceGrader(float("nan"), 1.0)
