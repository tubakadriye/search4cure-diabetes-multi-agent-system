"""Synthetic rankings verify formulas; no relevance label is inferred from source text."""

import json
from pathlib import Path
import tempfile
import unittest

from retrieval_evaluation import evaluate_rankings, load_annotations, metrics_at_k


class RetrievalMetricTests(unittest.TestCase):
    def test_metrics_use_only_binary_manual_relevance(self):
        metrics = metrics_at_k(["wrong", "A", "other", "B"], {"A", "B"}, 5)
        self.assertEqual(metrics["precision_at_5"], 2 / 5)
        self.assertEqual(metrics["recall_at_5"], 1.0)
        self.assertEqual(metrics["mrr"], 1 / 2)
        self.assertEqual(metrics["hit_rate_at_5"], 1.0)
        self.assertGreater(metrics["ndcg_at_5"], 0)

    def test_unreviewed_or_no_positive_question_does_not_make_quality_claim(self):
        result = evaluate_rankings({"one": ["A"], "two": ["B"]}, {
            "one": {"review_status": "unreviewed", "judgments": []},
            "two": {"review_status": "complete", "judgments": [{"chunk_id": "B", "relevance": "not_relevant"}]},
        })
        self.assertFalse(result["metrics_available"])
        self.assertEqual(len(result["unavailable_questions"]), 2)

    def test_complete_manual_labels_produce_macro_metrics(self):
        annotations = {
            "one": {"review_status": "complete", "judgments": [{"chunk_id": "A", "relevance": "relevant"}]},
            "two": {"review_status": "complete", "judgments": [{"chunk_id": "B", "relevance": "relevant"}]},
        }
        result = evaluate_rankings({"one": ["A"], "two": ["wrong", "B"]}, annotations)
        self.assertTrue(result["metrics_available"])
        self.assertEqual(result["question_count"], 2)
        self.assertEqual(result["macro_average"]["hit_rate_at_5"], 1.0)
        self.assertEqual(result["macro_average"]["mrr"], 0.75)


class AnnotationTemplateTests(unittest.TestCase):
    def test_empty_project_template_is_valid_but_not_ground_truth(self):
        template = Path(__file__).resolve().parents[1] / "evaluation/relevance_annotations.json"
        annotations = load_annotations(template)
        self.assertTrue(all(row["review_status"] == "unreviewed" and not row["judgments"] for row in annotations.values()))

    def test_duplicate_or_unknown_annotations_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            questions = root / "questions.json"
            questions.write_text(json.dumps({"questions": [{"id": "Q", "split": "development", "question": "Synthetic"}]}))
            annotations = root / "annotations.json"
            annotations.write_text(json.dumps({"questions": [
                {"question_id": "Q", "review_status": "complete", "judgments": [
                    {"chunk_id": "A", "relevance": "relevant"}, {"chunk_id": "A", "relevance": "not_relevant"}
                ]}
            ]}))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_annotations(annotations, questions)


if __name__ == "__main__":
    unittest.main()
