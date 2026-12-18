from __future__ import annotations

from collections.abc import Iterable, Sequence


def compute_retrieval_metrics(
    relevant_ids: Iterable[str], retrieved_ids: Sequence[str], cutoffs: Sequence[int] = (1, 3, 5)
) -> dict[str, float]:
    """Compute Recall@k, HitRate@k and reciprocal rank for one labeled query."""
    relevant = {str(item) for item in relevant_ids}
    retrieved = [str(item) for item in retrieved_ids]
    if not relevant:
        raise ValueError("At least one relevant page ID is required")
    first_rank = next((rank for rank, item in enumerate(retrieved, start=1) if item in relevant), None)
    result = {"mrr": 1.0 / first_rank if first_rank else 0.0}
    for cutoff in cutoffs:
        if cutoff < 1:
            raise ValueError("Metric cutoffs must be positive")
        found = relevant.intersection(retrieved[:cutoff])
        result[f"recall@{cutoff}"] = len(found) / len(relevant)
        result[f"hit_rate@{cutoff}"] = 1.0 if found else 0.0
    return result


def mean_metrics(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    """Macro-average per-query retrieval metrics."""
    if not rows:
        raise ValueError("At least one evaluated query is required")
    names = rows[0].keys()
    return {name: sum(row[name] for row in rows) / len(rows) for name in names}
