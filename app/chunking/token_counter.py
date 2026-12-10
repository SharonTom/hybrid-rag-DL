
from typing import Protocol


MODEL_NAME = "BAAI/bge-small-en-v1.5"


class TokenCountingError(Exception):
    """Raised when token counting fails."""


class TokenizerProtocol(Protocol):
    """Interface required from a tokenizer."""

    model_max_length: int

    def encode(
        self,
        text: str,
        add_special_tokens: bool = False,
    ) -> list[int]:
        ...

    def num_special_tokens_to_add(self, pair: bool = False) -> int:
        ...


class TokenCounter:
    """Counts tokens using an injected model tokenizer."""

    def __init__(self, tokenizer: TokenizerProtocol) -> None:
        if not callable(getattr(tokenizer, "encode", None)):
            raise ValueError("Tokenizer must provide an encode() method.")

        if not callable(
            getattr(tokenizer, "num_special_tokens_to_add", None)
        ):
            raise ValueError(
                "Tokenizer must provide num_special_tokens_to_add()."
            )

        self._tokenizer = tokenizer

    @classmethod
    def from_pretrained(
        cls,
        model_name: str = MODEL_NAME,
    ) -> "TokenCounter":
        """Load a tokenizer from Hugging Face."""
        try:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(model_name)
            return cls(tokenizer)
        except Exception as exc:
            raise TokenCountingError(
                f"Unable to load tokenizer '{model_name}': {exc}"
            ) from exc

    def count(
        self,
        text: str,
        add_special_tokens: bool = False,
    ) -> int:
        """Return the number of tokens in the supplied text."""
        if not isinstance(text, str):
            raise ValueError("Input text must be a string.")

        if not isinstance(add_special_tokens, bool):
            raise ValueError("add_special_tokens must be a boolean.")

        if not text.strip():
            return 0

        try:
            token_ids = self._tokenizer.encode(
                text,
                add_special_tokens=add_special_tokens,
            )
            return len(token_ids)
        except Exception as exc:
            raise TokenCountingError(
                f"Unable to count tokens: {exc}"
            ) from exc

    @property
    def model_max_length(self) -> int:
        """Return the tokenizer's configured maximum sequence length."""
        value = self._tokenizer.model_max_length

        # Hugging Face can use an extremely large sentinel value
        # when a model's maximum length is not configured.
        if not isinstance(value, int) or value <= 0 or value > 1_000_000:
            raise TokenCountingError(
                "Tokenizer does not expose a reliable maximum sequence length."
            )

        return value

    @property
    def special_tokens_count(self) -> int:
        """Return the number of special tokens added to a single input."""
        try:
            return self._tokenizer.num_special_tokens_to_add(pair=False)
        except Exception as exc:
            raise TokenCountingError(
                f"Unable to determine special-token count: {exc}"
            ) from exc

    @property
    def max_content_tokens(self) -> int:
        """Return the safe content-token limit before special tokens."""
        return self.model_max_length - self.special_tokens_count
