
from app.chunking.token_counter import MODEL_NAME, TokenCounter


def main() -> None:
    print("Loading BGE tokenizer...")

    counter = TokenCounter.from_pretrained(MODEL_NAME)

    sample_text = """
    Multi-head attention allows a transformer model to attend
    to information from different representation subspaces.
    Each attention head computes its own query, key and value
    representations before combining the results.
    """

    print("\nBGE Tokenizer Integration Check")
    print("--------------------------------")
    print(f"Model: {MODEL_NAME}")
    print(f"Maximum sequence length: {counter.model_max_length}")
    print(f"Special tokens: {counter.special_tokens_count}")
    print(f"Maximum content tokens: {counter.max_content_tokens}")
    print(f"Sample content tokens: {counter.count(sample_text)}")
    print(
        "Sample tokens including special tokens: "
        f"{counter.count(sample_text, add_special_tokens=True)}"
    )

    print("\nToken counter integration check completed.")


if __name__ == "__main__":
    main()
