import pytest

from app.services.retrieval_evaluation import compute_retrieval_metrics, mean_metrics


def test_retrieval_metrics_report_recall_hit_rate_and_reciprocal_rank():
    metrics = compute_retrieval_metrics(["p2", "p4"], ["p1", "p2", "p3", "p4"])
    assert metrics == {
        "mrr": 0.5,
        "recall@1": 0.0,
        "hit_rate@1": 0.0,
        "recall@3": 0.5,
        "hit_rate@3": 1.0,
        "recall@5": 1.0,
        "hit_rate@5": 1.0,
    }


def test_retrieval_metrics_validate_gold_labels_and_cutoffs():
    with pytest.raises(ValueError, match="relevant page ID"):
        compute_retrieval_metrics([], ["p1"])
    with pytest.raises(ValueError, match="positive"):
        compute_retrieval_metrics(["p1"], ["p1"], cutoffs=(0,))


def test_macro_average_requires_queries_and_averages_per_query():
    assert mean_metrics([{"mrr": 1.0, "recall@5": 1.0}, {"mrr": 0.0, "recall@5": 0.5}]) == {
        "mrr": 0.5,
        "recall@5": 0.75,
    }
    with pytest.raises(ValueError, match="evaluated query"):
        mean_metrics([])
