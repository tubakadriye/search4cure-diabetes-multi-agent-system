"""Benchmark repeated local semantic retrieval after explicit warm-up runs."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import statistics
import time

from data_inspection import inspect_database
from download_pdf import save_metadata
from embedding_comparison import load_questions
from semantic_retrieval import RetrievalEngine


def json_ready(value):
    """Convert report values from PostgreSQL into explicit JSON-compatible data."""
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_ready(item) for item in value]
    if isinstance(value, tuple):
        return [json_ready(item) for item in value]
    return value


def percentile_95(values):
    """Use the nearest-rank p95 and record that choice in the report."""
    if not values:
        raise ValueError("At least one latency value is required.")
    return sorted(values)[max(0, (len(values) * 95 + 99) // 100 - 1)]


def summarize(values):
    return {"count": len(values), "mean_seconds": statistics.fmean(values),
            "median_seconds": statistics.median(values), "p95_seconds": percentile_95(values),
            "p95_method": "nearest_rank"}


def hardware_details():
    """Record local runtime details, without making hardware-performance claims."""
    memory_bytes = None
    try:
        memory_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        pass
    return {"platform": platform.platform(), "machine": platform.machine(),
            "processor": platform.processor() or None, "python": platform.python_version(),
            "logical_cpu_count": os.cpu_count(), "reported_memory_bytes": memory_bytes}


def benchmark(engine, questions, *, top_k=5, warmup_runs=2, repetitions=10):
    """Warm up every selected question, then return per-query and aggregate timings."""
    if type(warmup_runs) is not int or warmup_runs < 0 or type(repetitions) is not int or repetitions < 1:
        raise ValueError("warmup_runs must be zero or greater and repetitions must be positive integers.")
    if not questions:
        raise ValueError("At least one question is required.")
    for _ in range(warmup_runs):
        for question in questions:
            engine.search(question["question"], top_k)
    samples = []
    for repetition in range(1, repetitions + 1):
        for question in questions:
            result = engine.search(question["question"], top_k)
            samples.append({"question_id": question["id"], "repetition": repetition,
                            "query_embedding_seconds": result["query_embedding_seconds"],
                            "database_retrieval_seconds": result["database_retrieval_seconds"],
                            "end_to_end_seconds": result["end_to_end_seconds"],
                            "result_count": len(result["results"])})
    dimensions = ("query_embedding_seconds", "database_retrieval_seconds", "end_to_end_seconds")
    return {"warmup_runs_per_question": warmup_runs, "repetitions_per_question": repetitions,
            "sample_count": len(samples), "samples": samples,
            "aggregate": {name: summarize([sample[name] for sample in samples]) for name in dimensions}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configuration-id", required=True)
    parser.add_argument("--questions", default="evaluation/questions.json")
    parser.add_argument("--split", choices=("development", "heldout"), default="development")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--warmup-runs", type=int, default=2)
    parser.add_argument("--repetitions", type=int, default=10)
    parser.add_argument("--allow-model-download", action="store_true")
    parser.add_argument("--output-dir", default="data/retrieval/benchmarks")
    args = parser.parse_args()
    try:
        started = time.perf_counter()
        engine = RetrievalEngine(args.configuration_id, offline=not args.allow_model_download)
        questions = load_questions(args.questions, args.split)
        result = {"started_at": datetime.now(timezone.utc).isoformat(),
                  "configuration_id": args.configuration_id, "top_k": args.top_k,
                  "model_load_seconds": engine.model_load_seconds, "hardware": hardware_details(),
                  "database_before": inspect_database(),
                  **benchmark(engine, questions, top_k=args.top_k, warmup_runs=args.warmup_runs,
                              repetitions=args.repetitions),
                  "finished_at": datetime.now(timezone.utc).isoformat(),
                  "overall_seconds": time.perf_counter() - started,
                  "limitations": "Local observations on the current corpus; no comparison across hardware, index types or dataset sizes."}
        output = Path(args.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        path = save_metadata(output, json_ready(result))
        print(json.dumps({"sample_count": result["sample_count"], "model_load_seconds": result["model_load_seconds"],
                          "aggregate": result["aggregate"], "report_path": str(path)}, indent=2))
        return 0
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Retrieval benchmark failed ({type(error).__name__}). Check the configuration, questions and local database.\n")


if __name__ == "__main__":
    raise SystemExit(main())
