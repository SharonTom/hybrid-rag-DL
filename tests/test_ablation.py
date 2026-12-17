import math

import pytest

from app.evaluation.ablation import (
    AblationRunner,
    EvalQuestion,
    Strategy,
    StrategyOutput,
    load_questions,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from tests.fakes import make_chunk, make_result

QS = [
    EvalQuestion("Q1", "attention?", "ANSWERABLE", "a.pdf"),
    EvalQuestion("Q2", "dropout?", "ANSWERABLE", "b.pdf"),
    EvalQuestion("Q3", "world cup?", "UNANSWERABLE", None),
]


def test_metric_functions():
    rel = [False, True, False, True, False]
    assert recall_at_k(rel, 1) == 0 and recall_at_k(rel, 2) == 1
    assert precision_at_k(rel, 5) == pytest.approx(0.4)
    assert reciprocal_rank(rel, 5) == 0.5
    ideal = sum(1 / math.log2(i + 1) for i in range(1, 6))
    assert ndcg_at_k(rel, 5) == pytest.approx((1 / math.log2(3) + 1 / math.log2(5)) / ideal)
    assert ndcg_at_k([True] * 5, 5) == pytest.approx(1.0)


def test_load_questions_from_repo_files():
    for name in ("hybrid_rag_calibration_questions.json", "hybrid_rag_calibration_questions.csv"):
        questions = load_questions(f"evaluation/{name}")
        assert len(questions) == 30
        assert sum(q.answerable for q in questions) == 20


def test_runner_scores_strategies():
    def results_for(names, score=1.0):
        return [make_result(make_chunk("t", index=i, file=n), score, rank=i + 1) for i, n in enumerate(names)]

    perfect = Strategy("perfect", lambda q: StrategyOutput(
        results_for(["a.pdf"] if "attention" in q else ["b.pdf"] if "dropout" in q else ["c.pdf"]),
        answered="world" not in q,
    ))
    wrong = Strategy("wrong", lambda q: StrategyOutput(results_for(["z.pdf", "z.pdf"])))
    report = AblationRunner([perfect, wrong], lambda r: r.chunk.metadata["file"], k=2).run(QS)
    best, worst = report.summary
    assert best["recall"] == 1.0 and best["mrr"] == 1.0
    assert best["answer_rate"] == 1.0 and best["abstain_rate"] == 1.0 and best["false_accept_rate"] == 0.0
    assert worst["recall"] == 0.0 and worst["answer_rate"] is None
    assert len(report.rows) == 6
    table = report.to_markdown()
    assert "| perfect | 1.000 |" in table and "| wrong |" in table


def test_report_csv(tmp_path):
    s = Strategy("s", lambda q: StrategyOutput([]))
    report = AblationRunner([s], lambda r: None, k=3).run(QS)
    path = report.write_csv(tmp_path / "out" / "r.csv")
    assert path.read_text().splitlines()[0].startswith("strategy,question_id")


def test_bad_labels(tmp_path):
    bad = tmp_path / "q.json"
    bad.write_text('[{"question_id": "X", "question": "q", "expected_label": "MAYBE"}]')
    with pytest.raises(ValueError):
        load_questions(bad)


def test_abstained_full_answer_is_not_scored_as_a_retrieval_miss():
    from app.evaluation.ablation import AblationRunner, EvalQuestion, Strategy, StrategyOutput

    questions = [
        EvalQuestion("Q1", "a?", "ANSWERABLE", "doc.pdf"),
        EvalQuestion("Q2", "b?", "ANSWERABLE", "doc.pdf"),
    ]
    from tests.fakes import make_chunk, make_result

    hit = StrategyOutput([make_result(make_chunk("text"), 1.0)], answered=True)
    outputs = {"a?": hit, "b?": StrategyOutput([], answered=False)}
    strategy = Strategy("full-answer", lambda q: outputs[q], scores_retrieval_on_abstain=False)
    report = AblationRunner([strategy], filename_of=lambda r: "doc.pdf", k=5).run(questions)
    summary = report.summary[0]
    assert summary["recall"] == 1.0  # only the answered question is scored for retrieval
    assert summary["answer_rate"] == 0.5
