import pytest

from app.generation.context_assembler import ITEM_OVERHEAD_TOKENS, ContextAssembler, ContextAssemblyError
from tests.fakes import make_chunk, make_result

A = "Self attention compares queries with keys to produce attention weights over all positions in the sequence."
B = "Dropout randomly zeroes activations during training which reduces co-adaptation of neurons."
C = "Batch normalization normalizes layer inputs using mini-batch statistics before scaling and shifting."


def results(*texts):
    return [make_result(make_chunk(t, page=i, index=i), 5.0 - i, rank=i) for i, t in enumerate(texts, 1)]


def test_keeps_order_and_numbers_from_one():
    ctx = ContextAssembler(1000).assemble(results(A, B, C))
    assert [i.number for i in ctx.items] == [1, 2, 3]
    assert ctx.items[0].text == A
    assert ctx.items[1].result.chunk.page_number == 2  # metadata preserved


def test_drops_exact_and_near_duplicates():
    near = A.replace("compares", "matches")
    contained = "Dropout randomly zeroes activations during training"
    ctx = ContextAssembler(1000).assemble(results(A, A.upper(), near, B, contained))
    assert [i.text for i in ctx.items] == [A, B]
    assert ctx.dropped_duplicates == 3


def test_enforces_token_budget():
    budget = 2 * (16 + ITEM_OVERHEAD_TOKENS)
    ctx = ContextAssembler(budget).assemble(results(A, B, C))
    assert ctx.total_tokens <= budget
    assert ctx.dropped_for_budget >= 1
    assert len(ctx.items) >= 1


def test_never_discards_all_evidence():
    long_text = " ".join(["attention"] * 500)
    ctx = ContextAssembler(ITEM_OVERHEAD_TOKENS + 50).assemble(results(long_text))
    assert len(ctx.items) == 1
    assert ctx.items[0].truncated
    assert ctx.total_tokens <= ITEM_OVERHEAD_TOKENS + 50 + 5


def test_max_items():
    assert len(ContextAssembler(1000, max_items=2).assemble(results(A, B, C)).items) == 2


def test_invalid_config_and_input():
    with pytest.raises(ContextAssemblyError):
        ContextAssembler(5)
    with pytest.raises(ContextAssemblyError):
        ContextAssembler(100).assemble(["not a result"])
