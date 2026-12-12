"""Retrieve source-linked text chunks from one persisted MiniLM vector space."""

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import time

import psycopg

from database import open_connection
from download_pdf import save_metadata
from embedding_comparison import checked_encode, load_cpu_model, load_questions, validate_specs, validate_vectors
from store_embeddings import configuration_for


CONFIGURATION_SQL = """
SELECT configuration_id, configuration, dimension
FROM embedding_configurations WHERE configuration_id = %s;
"""
SEARCH_SQL = """
WITH scored AS (
    SELECT e.input_id, e.chunk_id, e.input_number, e.start_char, e.end_char,
           e.input_text, e.token_count, e.boundary,
           e.embedding OPERATOR(public.<=>) %s::public.vector AS cosine_distance,
           row_number() OVER (
               PARTITION BY e.chunk_id
               ORDER BY e.embedding OPERATOR(public.<=>) %s::public.vector, e.input_id
           ) AS input_rank
    FROM text_embeddings AS e
    WHERE e.configuration_id = %s
)
SELECT s.input_id, s.chunk_id, s.input_number, s.start_char, s.end_char,
       s.input_text, s.token_count, s.boundary,
       1.0 - s.cosine_distance AS similarity,
       c.arxiv_id, c.version, c.source_pdf_sha256, c.page_number,
       d.title, d.source_url
FROM scored AS s
JOIN text_chunks AS c ON c.chunk_id = s.chunk_id
JOIN document_versions AS d ON d.arxiv_id = c.arxiv_id AND d.version = c.version
WHERE s.input_rank = 1
ORDER BY s.cosine_distance, s.chunk_id
LIMIT %s;
"""


def load_stored_configuration(configuration_id, connection=None):
    """Load one explicit stored vector space; never infer a model from dimension alone."""
    if not isinstance(configuration_id, str) or len(configuration_id) != 64:
        raise ValueError("A 64-character embedding configuration ID is required.")
    context = open_connection() if connection is None else nullcontext(connection)
    with context as database:
        row = database.execute(CONFIGURATION_SQL, (configuration_id,)).fetchone()
    if row is None:
        raise ValueError("The requested embedding configuration is not stored locally.")
    if row["dimension"] != 384 or row["configuration"].get("dimension") != row["dimension"]:
        raise ValueError("This retrieval implementation supports stored 384-dimensional text vectors only.")
    return row


def retrieve_rows(configuration_id, vector, top_k=5, connection=None):
    """Use exact pgvector cosine search and retain one best derived input per source chunk."""
    if type(top_k) is not int or not 1 <= top_k <= 100:
        raise ValueError("top_k must be an integer from 1 to 100.")
    vector = validate_vectors([vector], 1, 384)[0]
    context = open_connection() if connection is None else nullcontext(connection)
    started = time.perf_counter()
    with context as database:
        rows = database.execute(SEARCH_SQL, (json.dumps(vector, allow_nan=False),
                                             json.dumps(vector, allow_nan=False), configuration_id, top_k)).fetchall()
    elapsed = time.perf_counter() - started
    return rows, elapsed


class RetrievalEngine:
    """One loaded query model paired with the exactly matching stored configuration."""

    def __init__(self, configuration_id, *, cache="data/models/hub", offline=True,
                 model_factory=None, connection=None):
        self.connection = connection
        self.stored = load_stored_configuration(configuration_id, connection)
        self.configuration_id = configuration_id
        config = self.stored["configuration"]
        self.spec = {key: config[key] for key in ("name", "model_id", "revision", "dimension", "max_seq_length", "query_prefix")}
        validate_specs([self.spec])
        started = time.perf_counter()
        self.model = (model_factory or load_cpu_model)(self.spec, cache, offline, config["threads"])
        self.model_load_seconds = time.perf_counter() - started
        actual = configuration_for(self.model, self.spec, config["batch_size"], config["threads"], False)
        if actual != config:
            raise ValueError("The loaded query model/tokenizer/runtime does not match the stored vector configuration.")

    def encode_query(self, question):
        """Use the existing checked_encode helper; no second embedding implementation is introduced."""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("A nonempty query is required.")
        encoded = checked_encode(self.model, [{"id": "query", "text": question}], self.spec, "query", self.stored["configuration"]["batch_size"])
        if encoded["rejected"] or len(encoded["vectors"]) != 1:
            raise ValueError("The query is empty or exceeds this model's token limit.")
        return encoded["vectors"][0], {key: encoded[key] for key in ("token_seconds", "encode_seconds", "encode_api_calls", "encoded_text_count", "token_counts")}

    def search(self, question, top_k=5, connection=None):
        """Measure query encoding, SQL retrieval and their combined search time separately."""
        started = time.perf_counter()
        vector, encoding = self.encode_query(question)
        rows, database_seconds = retrieve_rows(self.configuration_id, vector, top_k, connection or self.connection)
        end_to_end_seconds = time.perf_counter() - started
        return {
            "question": question,
            "configuration_id": self.configuration_id,
            "top_k": top_k,
            "results": rows,
            "query_embedding_seconds": encoding["encode_seconds"],
            "query_token_seconds": encoding["token_seconds"],
            "database_retrieval_seconds": database_seconds,
            "end_to_end_seconds": end_to_end_seconds,
            "query_token_count": encoding["token_counts"][0]["tokens"],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configuration-id", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--query")
    source.add_argument("--questions", help="Run all questions from questions.json")
    parser.add_argument("--question-id", default="ad_hoc", help="ID recorded for an ad-hoc --query")
    parser.add_argument("--split", choices=("development", "heldout"), default="development")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--allow-model-download", action="store_true")
    parser.add_argument("--output-dir", default="data/retrieval/runs")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        engine = RetrievalEngine(args.configuration_id, offline=not args.allow_model_download)
        questions = ([{"id": args.question_id, "question": args.query}] if args.query else
                     load_questions(args.questions, args.split))
        queries = []
        for question in questions:
            queries.append({"question_id": question["id"], **engine.search(question["question"], args.top_k)})
        result = {"started_at": datetime.now(timezone.utc).isoformat(),
                  "model_load_seconds": engine.model_load_seconds, "configuration_id": args.configuration_id,
                  "top_k": args.top_k, "queries": queries,
                  "finished_at": datetime.now(timezone.utc).isoformat()}
        output = Path(args.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        path = save_metadata(output, result)
        print(json.dumps({"configuration_id": result["configuration_id"], "top_k": result["top_k"],
                          "query_count": len(queries), "report_path": str(path), "queries": queries},
                         indent=2, default=str))
        return 0
    except (OSError, ValueError, KeyError, TypeError, psycopg.Error) as error:
        parser.exit(1, f"Semantic retrieval failed ({type(error).__name__}). Check the configuration, cached model and local database.\n")


if __name__ == "__main__":
    raise SystemExit(main())
