
import unittest

from app.retrieval.corrective.retrieval_decision import (
    RetrievalDecision,
    RetrievalDecisionError,
)


class TestRetrievalDecision(unittest.TestCase):

    def test_create_relevant_decision(self):
        decision = RetrievalDecision(
            is_relevant=True,
            reason="Retrieved chunks contain the required information.",
        )

        self.assertTrue(decision.is_relevant)

    def test_create_irrelevant_decision(self):
        decision = RetrievalDecision(
            is_relevant=False,
            reason="Retrieved chunks do not contain sufficient evidence.",
        )

        self.assertFalse(decision.is_relevant)

    def test_preserve_reason(self):
        reason = "Relevant evidence was found."
        decision = RetrievalDecision(True, reason)

        self.assertEqual(decision.reason, reason)

    def test_reject_non_boolean_decision(self):
        with self.assertRaises(RetrievalDecisionError):
            RetrievalDecision(
                is_relevant="yes",
                reason="Test reason",
            )

    def test_reject_empty_reason(self):
        with self.assertRaises(RetrievalDecisionError):
            RetrievalDecision(
                is_relevant=True,
                reason="",
            )

    def test_reject_whitespace_reason(self):
        with self.assertRaises(RetrievalDecisionError):
            RetrievalDecision(
                is_relevant=False,
                reason="   ",
            )

    def test_reject_non_string_reason(self):
        with self.assertRaises(RetrievalDecisionError):
            RetrievalDecision(
                is_relevant=True,
                reason=None,
            )

    def test_decision_is_immutable(self):
        decision = RetrievalDecision(
            is_relevant=True,
            reason="Evidence is sufficient.",
        )

        with self.assertRaises(AttributeError):
            decision.is_relevant = False


if __name__ == "__main__":
    unittest.main()
