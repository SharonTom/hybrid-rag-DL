
import math
import unittest
from uuid import uuid4

from app.models.chunk import Chunk
from app.models.retrieval import (
    RetrievalResponse,
    RetrievalResult,
    RetrievalSource,
)
from app.retrieval.corrective.relevance_evaluator import (
    RelevanceEvaluationError,
    RelevanceEvaluator,
)


class TestRelevanceEvaluator(unittest.TestCase):

    def setUp(self):
        self.evaluator = RelevanceEvaluator(
            minimum_relevance_score=1.0
        )

    def create_result(self, score, index=0):
        chunk = Chunk(
            document_id=uuid4(),
            page_number=1,
            chunk_index=index,
            text=f"Test retrieval content {index}",
            token_count=5,
        )

        return RetrievalResult(
            chunk=chunk,
            score=0.01,
            source=RetrievalSource.HYBRID,
            rank=index + 1,
            rerank_score=score,
            rerank_rank=index + 1,
        )

    def create_response(self, scores):
        return RetrievalResponse(
            query="What is attention?",
            results=[
                self.create_result(score, index)
                for index, score in enumerate(scores)
            ],
            retrieval_time_ms=10.0,
        )

    def test_relevant_when_score_exceeds_threshold(self):
        response = self.create_response([2.5, 1.5])
        decision = self.evaluator.evaluate(response)
        self.assertTrue(decision.is_relevant)

    def test_relevant_when_score_equals_threshold(self):
        response = self.create_response([1.0])
        decision = self.evaluator.evaluate(response)
        self.assertTrue(decision.is_relevant)

    def test_irrelevant_when_all_scores_below_threshold(self):
        response = self.create_response([0.5, -1.0])
        decision = self.evaluator.evaluate(response)
        self.assertFalse(decision.is_relevant)

    def test_uses_highest_score(self):
        response = self.create_response([-2.0, 1.5, 0.5])
        decision = self.evaluator.evaluate(response)

        self.assertTrue(decision.is_relevant)
        self.assertIn("1.5000", decision.reason)

    def test_empty_results_are_irrelevant(self):
        response = self.create_response([])
        decision = self.evaluator.evaluate(response)

        self.assertFalse(decision.is_relevant)
        self.assertIn("No retrieval results", decision.reason)

    def test_reject_invalid_response_type(self):
        with self.assertRaises(RelevanceEvaluationError):
            self.evaluator.evaluate(None)

    def test_reject_result_without_rerank_score(self):
        response = self.create_response([1.5])
        response.results[0].rerank_score = None

        with self.assertRaises(RelevanceEvaluationError):
            self.evaluator.evaluate(response)

    def test_reject_non_finite_score(self):
        response = self.create_response([1.5])
        response.results[0].rerank_score = math.nan

        with self.assertRaises(RelevanceEvaluationError):
            self.evaluator.evaluate(response)

    def test_reject_invalid_threshold(self):
        with self.assertRaises(RelevanceEvaluationError):
            RelevanceEvaluator(float("nan"))

    def test_reject_boolean_threshold(self):
        with self.assertRaises(RelevanceEvaluationError):
            RelevanceEvaluator(True)


if __name__ == "__main__":
    unittest.main()
