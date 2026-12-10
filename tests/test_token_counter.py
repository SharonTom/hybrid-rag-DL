
import unittest

from app.chunking.token_counter import (
    TokenCounter,
    TokenCountingError,
)


class FakeTokenizer:
    """Simple deterministic tokenizer for unit testing."""

    model_max_length = 512

    def encode(self, text, add_special_tokens=False):
        tokens = text.split()

        if add_special_tokens:
            return [101, *range(len(tokens)), 102]

        return list(range(len(tokens)))

    def num_special_tokens_to_add(self, pair=False):
        return 2


class FailingTokenizer(FakeTokenizer):
    def encode(self, text, add_special_tokens=False):
        raise RuntimeError("Simulated tokenizer failure")


class TestTokenCounter(unittest.TestCase):

    def setUp(self):
        self.counter = TokenCounter(FakeTokenizer())

    def test_counts_tokens(self):
        self.assertEqual(
            self.counter.count("Hybrid RAG uses retrieval"),
            4,
        )

    def test_empty_text_returns_zero(self):
        self.assertEqual(self.counter.count(""), 0)

    def test_whitespace_text_returns_zero(self):
        self.assertEqual(self.counter.count("   \n  "), 0)

    def test_single_token(self):
        self.assertEqual(self.counter.count("Attention"), 1)

    def test_special_tokens_are_excluded_by_default(self):
        self.assertEqual(self.counter.count("Hello world"), 2)

    def test_special_tokens_can_be_included(self):
        self.assertEqual(
            self.counter.count("Hello world", add_special_tokens=True),
            4,
        )

    def test_model_max_length(self):
        self.assertEqual(self.counter.model_max_length, 512)

    def test_special_token_count(self):
        self.assertEqual(self.counter.special_tokens_count, 2)

    def test_max_content_tokens(self):
        self.assertEqual(self.counter.max_content_tokens, 510)

    def test_invalid_input_type(self):
        with self.assertRaises(ValueError):
            self.counter.count(123)

    def test_invalid_special_token_argument(self):
        with self.assertRaises(ValueError):
            self.counter.count("Hello", add_special_tokens="yes")

    def test_invalid_tokenizer(self):
        with self.assertRaises(ValueError):
            TokenCounter(object())

    def test_tokenizer_failure_is_wrapped(self):
        counter = TokenCounter(FailingTokenizer())

        with self.assertRaises(TokenCountingError):
            counter.count("This should fail")


if __name__ == "__main__":
    unittest.main()
