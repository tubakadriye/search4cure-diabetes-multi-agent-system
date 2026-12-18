from __future__ import annotations

import argparse
import json
import os
import sys

from app.services.retrieval import search_article_pages
from app.services.retrieval_evaluation import compute_retrieval_metrics, mean_metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate article page retrieval against a small labeled JSONL set")
    parser.add_argument("--dataset", required=True, help="JSONL rows: {query, relevant_page_ids}")
    parser.add_argument("--user-id", default=os.getenv("EVAL_USER_ID"), help="Authorized Search4Cure user UUID")
    parser.add_argument("--admin", action="store_true", help="Use admin RLS scope when permitted")
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()
    if not args.user_id:
        parser.error("--user-id or EVAL_USER_ID is required")

    per_query = []
    with open(args.dataset, encoding="utf-8") as dataset:
        for line_number, raw in enumerate(dataset, start=1):
            if not raw.strip():
                continue
            item = json.loads(raw)
            query = str(item["query"]).strip()
            relevant = [str(value) for value in item["relevant_page_ids"]]
            results = search_article_pages(query, args.user_id, args.admin, limit=max(1, min(args.limit, 10)))
            metrics = compute_retrieval_metrics(relevant, [result["page_id"] for result in results])
            per_query.append(metrics)
            print(json.dumps({"line": line_number, **metrics}, sort_keys=True))

    if not per_query:
        print("No labeled queries found", file=sys.stderr)
        return 2
    print(json.dumps({"macro_average": mean_metrics(per_query), "query_count": len(per_query)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
