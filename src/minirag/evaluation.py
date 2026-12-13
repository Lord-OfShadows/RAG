"""Retrieval evaluation: recall@k and mean reciprocal rank (MRR).

An eval set is a JSON list of ``{"question": str, "relevant": [doc_id, ...]}``
items. A retrieved chunk counts as relevant when its ``doc_id`` is listed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .retrieval import Retriever


@dataclass
class EvalItem:
    question: str
    relevant: set[str]


@dataclass
class EvalReport:
    k: int
    recall_at_k: float
    mrr: float
    misses: list[str] = field(default_factory=list)

    def format(self) -> str:
        lines = [f"recall@{self.k}: {self.recall_at_k:.3f}", f"MRR:       {self.mrr:.3f}"]
        if self.misses:
            lines.append(f"Missed ({len(self.misses)}):")
            lines.extend(f"  - {q}" for q in self.misses)
        return "\n".join(lines)


def load_eval_set(path: str | Path) -> list[EvalItem]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [EvalItem(item["question"], set(item["relevant"])) for item in data]


def first_relevant_rank(doc_ids: list[str], relevant: set[str]) -> int | None:
    """1-based rank of the first relevant doc_id, or None if absent."""
    for rank, doc_id in enumerate(doc_ids, start=1):
        if doc_id in relevant:
            return rank
    return None


def evaluate(index: "Retriever", items: list[EvalItem], k: int = 3) -> EvalReport:
    """Score retrieval over an eval set; recall@k here is the hit rate."""
    if k <= 0:
        raise ValueError("k must be positive")
    if not items:
        raise ValueError("eval set is empty")

    hits = 0
    reciprocal_ranks = 0.0
    misses = []
    for item in items:
        doc_ids = [r.chunk.doc_id for r in index.search(item.question, top_k=k)]
        rank = first_relevant_rank(doc_ids, item.relevant)
        if rank is None:
            misses.append(item.question)
        else:
            hits += 1
            reciprocal_ranks += 1 / rank
    return EvalReport(k, hits / len(items), reciprocal_ranks / len(items), misses)
