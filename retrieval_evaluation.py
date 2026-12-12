"""Calculate retrieval metrics only from complete manual relevance judgments."""

import argparse
import json
import math
from pathlib import Path


VALID_STATES = {"unreviewed", "in_progress", "complete"}


def load_annotations(path, questions_path="evaluation/questions.json"):
    """Validate an empty or manually reviewed template; never create relevance labels."""
    annotations = json.loads(Path(path).read_text(encoding="utf-8"))
    questions = json.loads(Path(questions_path).read_text(encoding="utf-8"))["questions"]
    known = {row["id"] for row in questions}
    seen, result = set(), {}
    for item in annotations.get("questions", []):
        question_id = item.get("question_id")
        if question_id not in known or question_id in seen:
            raise ValueError("Annotations require unique question IDs from questions.json.")
        seen.add(question_id)
        state = item.get("review_status")
        if state not in VALID_STATES:
            raise ValueError("Annotation review_status must be unreviewed, in_progress or complete.")
        judgments, chunks = item.get("judgments"), set()
        if not isinstance(judgments, list):
            raise ValueError("Annotation judgments must be a list.")
        for judgment in judgments:
            if judgment.get("relevance") not in {"relevant", "not_relevant"} or not isinstance(judgment.get("chunk_id"), str):
                raise ValueError("Every judgment needs a chunk ID and explicit relevance value.")
            if judgment["chunk_id"] in chunks:
                raise ValueError("A question cannot have duplicate chunk judgments.")
            chunks.add(judgment["chunk_id"])
        result[question_id] = {"review_status": state, "judgments": judgments}
    if seen != known:
        raise ValueError("Annotations must include every question, even when unreviewed.")
    return result


def metrics_at_k(retrieved_chunk_ids, relevant_chunk_ids, k=5):
    """Return standard binary retrieval metrics for one fully reviewed question."""
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer.")
    relevant = set(relevant_chunk_ids)
    if not relevant:
        return None
    top = list(retrieved_chunk_ids)[:k]
    hits = [index + 1 for index, chunk_id in enumerate(top) if chunk_id in relevant]
    precision = len(hits) / k
    recall = len(hits) / len(relevant)
    reciprocal_rank = 1 / hits[0] if hits else 0.0
    dcg = sum(1 / math.log2(rank + 1) for rank in hits)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(k, len(relevant)) + 1))
    return {"precision_at_5": precision, "recall_at_5": recall, "mrr": reciprocal_rank,
            "ndcg_at_5": dcg / ideal, "hit_rate_at_5": float(bool(hits)),
            "relevant_chunk_count": len(relevant), "retrieved_count": len(top)}


def evaluate_rankings(rankings, annotations, k=5):
    """Score only complete questions with at least one manually relevant chunk."""
    per_question, unavailable = {}, []
    for question_id, ranked in rankings.items():
        record = annotations.get(question_id)
        if record is None or record["review_status"] != "complete":
            unavailable.append({"question_id": question_id, "reason": "manual_annotation_not_complete"})
            continue
        relevant = [j["chunk_id"] for j in record["judgments"] if j["relevance"] == "relevant"]
        value = metrics_at_k(ranked, relevant, k)
        if value is None:
            unavailable.append({"question_id": question_id, "reason": "no_manually_relevant_chunks"})
            continue
        per_question[question_id] = value
    if not per_question:
        return {"metrics_available": False, "reason": "No complete manual relevance labels with positive judgments.",
                "per_question": {}, "unavailable_questions": unavailable}
    names = ("precision_at_5", "recall_at_5", "mrr", "ndcg_at_5", "hit_rate_at_5")
    return {"metrics_available": True, "question_count": len(per_question),
            "macro_average": {name: sum(row[name] for row in per_question.values()) / len(per_question) for name in names},
            "per_question": per_question, "unavailable_questions": unavailable}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", default="evaluation/relevance_annotations.json")
    parser.add_argument("--results", required=True, help="Retrieval JSON report with question_id and results entries")
    args = parser.parse_args()
    annotations = load_annotations(args.annotations)
    report = json.loads(Path(args.results).read_text(encoding="utf-8"))
    entries = report.get("queries", [])
    rankings = {row["question_id"]: [item["chunk_id"] for item in row.get("results", [])] for row in entries}
    print(json.dumps(evaluate_rankings(rankings, annotations), indent=2))


if __name__ == "__main__":
    main()
