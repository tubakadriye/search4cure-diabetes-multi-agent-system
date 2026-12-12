"""Synthetic engine verifies warm-up exclusion and latency summaries."""

from datetime import datetime, timezone
import json
import unittest

from benchmark_retrieval import benchmark, json_ready, percentile_95


class SyntheticEngine:
    def __init__(self):
        self.calls = 0

    def search(self, question, top_k):
        self.calls += 1
        return {"query_embedding_seconds": 0.01, "database_retrieval_seconds": 0.02,
                "end_to_end_seconds": 0.03, "results": ["synthetic"]}


class BenchmarkTests(unittest.TestCase):
    def test_warmups_are_not_returned_as_measurements(self):
        engine = SyntheticEngine()
        result = benchmark(engine, [{"id": "Q1", "question": "Synthetic"}], warmup_runs=2, repetitions=3)
        self.assertEqual(engine.calls, 5)
        self.assertEqual(result["sample_count"], 3)
        self.assertEqual(result["aggregate"]["end_to_end_seconds"]["median_seconds"], 0.03)

    def test_nearest_rank_p95_and_invalid_parameters(self):
        self.assertEqual(percentile_95([1, 2, 3, 4, 5]), 5)
        with self.assertRaises(ValueError):
            benchmark(SyntheticEngine(), [], repetitions=1)
        with self.assertRaises(ValueError):
            benchmark(SyntheticEngine(), [{"id": "Q", "question": "q"}], repetitions=0)

    def test_postgres_timestamp_values_are_json_ready(self):
        timestamp = datetime(2026, 12, 12, 15, 0, tzinfo=timezone.utc)
        converted = json_ready({"documents": [{"retrieved_at": timestamp}]})
        self.assertEqual(converted["documents"][0]["retrieved_at"], "2026-12-12T15:00:00+00:00")
        json.dumps(converted)


if __name__ == "__main__":
    unittest.main()
