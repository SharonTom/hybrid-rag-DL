"""Retrieval ablation: dense vs BM25 vs hybrid vs reranking vs CRAG (Step 18).

Relevance is judged at document level: a retrieved chunk is relevant when
it comes from the question's labelled ``source_document``. Metrics over
the ANSWERABLE questions at cut-off k:

* Recall@k (hit rate): a relevant chunk appears in the top k.
* Precision@k: share of the top k that is relevant.
* MRR: 1 / rank of the first relevant chunk (0 if none in the top k).
* nDCG@k: binary gains; the ideal ranking has k relevant chunks (each
  source PDF has far more than k chunks).

Strategies that decide whether to answer (the relevance gate and CRAG)
are also scored on all questions: answer rate on ANSWERABLE, correct
abstention on UNANSWERABLE, and the false-accept rate.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Callable

from app.models.retrieval import RetrievalResult


@dataclass(frozen=True)
class EvalQuestion:
    question_id: str
    question: str
    label: str  # ANSWERABLE or UNANSWERABLE
    source_document: str | None

    @property
    def answerable(self) -> bool:
        return self.label == "ANSWERABLE"


@dataclass(frozen=True)
class StrategyOutput:
    results: list[RetrievalResult]
    answered: bool | None = None  # None: the strategy does not decide


@dataclass(frozen=True)
class Strategy:
    name: str
    run: Callable[[str], StrategyOutput]
    # False when the results are only meaningful for answered questions (full-answer scores its citations).
    scores_retrieval_on_abstain: bool = True


def load_questions(path: str | Path) -> list[EvalQuestion]:
    path = Path(path)
    if path.suffix.lower() == ".json":
        rows = json.loads(path.read_text(encoding="utf-8"))
    else:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
    questions = []
    for row in rows:
        label = str(row.get("expected_label", "")).strip().upper()
        if label not in {"ANSWERABLE", "UNANSWERABLE"}:
            raise ValueError(f"Bad expected_label for {row.get('question_id')}: {label!r}")
        source = str(row.get("source_document") or "").strip() or None
        if label == "ANSWERABLE" and not source:
            raise ValueError(f"{row.get('question_id')} is answerable but has no source_document")
        questions.append(EvalQuestion(str(row["question_id"]), str(row["question"]).strip(), label, source))
    return questions


def recall_at_k(relevance: list[bool], k: int) -> float:
    return 1.0 if any(relevance[:k]) else 0.0


def precision_at_k(relevance: list[bool], k: int) -> float:
    return sum(relevance[:k]) / k


def reciprocal_rank(relevance: list[bool], k: int) -> float:
    for position, relevant in enumerate(relevance[:k], start=1):
        if relevant:
            return 1.0 / position
    return 0.0


def ndcg_at_k(relevance: list[bool], k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, rel in enumerate(relevance[:k], start=1) if rel)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, k + 1))
    return dcg / ideal


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)]


@dataclass
class AblationReport:
    k: int
    rows: list[dict]
    summary: list[dict]

    def write_csv(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(self.rows[0].keys()))
            writer.writeheader()
            writer.writerows(self.rows)
        return path

    def to_markdown(self) -> str:
        k = self.k
        lines = [
            f"| Strategy | Recall@{k} | Precision@{k} | MRR | nDCG@{k} | Answers answerable | "
            "Abstains on unanswerable | False accepts | Mean latency (ms) | p95 latency (ms) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for s in self.summary:
            def pct(key):
                value = s.get(key)
                return "–" if value is None else f"{value * 100:.1f}%"
            lines.append(
                f"| {s['strategy']} | {s['recall']:.3f} | {s['precision']:.3f} | {s['mrr']:.3f} | "
                f"{s['ndcg']:.3f} | {pct('answer_rate')} | {pct('abstain_rate')} | {pct('false_accept_rate')} | "
                f"{s['mean_latency_ms']:.0f} | {s['p95_latency_ms']:.0f} |"
            )
        return "\n".join(lines) + "\n"


class AblationRunner:
    def __init__(self, strategies: list[Strategy], filename_of: Callable[[RetrievalResult], str | None], k: int = 5):
        if not strategies:
            raise ValueError("At least one strategy is required.")
        if k <= 0:
            raise ValueError("k must be positive.")
        self.strategies = strategies
        self.filename_of = filename_of
        self.k = k

    def run(self, questions: list[EvalQuestion], progress: Callable[[str], None] | None = None) -> AblationReport:
        rows: list[dict] = []
        for strategy in self.strategies:
            for q in questions:
                start = perf_counter()
                output = strategy.run(q.question)
                latency = (perf_counter() - start) * 1000
                names = [self.filename_of(r) for r in output.results]
                relevance = [q.source_document is not None and n == q.source_document for n in names]
                # A strategy that abstains (and has no retrieval of its own to score, such as
                # full-answer, which scores its citations) is judged on the abstain decision only.
                scored = q.answerable and not (output.answered is False and not strategy.scores_retrieval_on_abstain)
                rows.append({
                    "strategy": strategy.name,
                    "question_id": q.question_id,
                    "label": q.label,
                    "source_document": q.source_document or "",
                    "recall": recall_at_k(relevance, self.k) if scored else "",
                    "precision": precision_at_k(relevance, self.k) if scored else "",
                    "mrr": reciprocal_rank(relevance, self.k) if scored else "",
                    "ndcg": ndcg_at_k(relevance, self.k) if scored else "",
                    "answered": "" if output.answered is None else output.answered,
                    "top_document": names[0] if names else "",
                    "top_score": next((r.rerank_score for r in output.results if r.rerank_score is not None), ""),
                    "latency_ms": round(latency, 1),
                })
            if progress:
                progress(f"{strategy.name}: done")
        return AblationReport(self.k, rows, self._summarize(rows))

    def _summarize(self, rows: list[dict]) -> list[dict]:
        summary = []
        for strategy in self.strategies:
            mine = [r for r in rows if r["strategy"] == strategy.name]
            ans = [r for r in mine if r["label"] == "ANSWERABLE"]
            scored = [r for r in ans if r["recall"] != ""]
            unans = [r for r in mine if r["label"] == "UNANSWERABLE"]
            decided = [r for r in mine if r["answered"] != ""]
            entry = {
                "strategy": strategy.name,
                "questions": len(mine),
                "recall": statistics.fmean(r["recall"] for r in scored) if scored else 0.0,
                "precision": statistics.fmean(r["precision"] for r in scored) if scored else 0.0,
                "mrr": statistics.fmean(r["mrr"] for r in scored) if scored else 0.0,
                "ndcg": statistics.fmean(r["ndcg"] for r in scored) if scored else 0.0,
                "mean_latency_ms": statistics.fmean(r["latency_ms"] for r in mine) if mine else 0.0,
                "p95_latency_ms": _p95([r["latency_ms"] for r in mine]),
                "answer_rate": None,
                "abstain_rate": None,
                "false_accept_rate": None,
            }
            if decided:
                if ans:
                    entry["answer_rate"] = sum(1 for r in ans if r["answered"] is True) / len(ans)
                if unans:
                    entry["abstain_rate"] = sum(1 for r in unans if r["answered"] is False) / len(unans)
                    entry["false_accept_rate"] = 1 - entry["abstain_rate"]
            summary.append(entry)
        return summary
