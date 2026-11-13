"""Persist source-linked text vectors and reuse complete, unchanged SQL records."""

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
from importlib.metadata import distributions
import json
import logging
from pathlib import Path
import time

import psycopg
from psycopg.types.json import Jsonb

from database import open_connection
from download_pdf import save_metadata
from embedding_comparison import checked_encode, fingerprint, load_corpus, load_cpu_model, validate_specs, validate_vectors
from token_inputs import POLICY, prepare_documents

PARENT_SQL = """
SELECT chunk_id AS id, chunk_text AS text, arxiv_id, version,
       source_pdf_sha256 AS pdf_sha256, page_number, start_char, end_char
FROM text_chunks WHERE chunk_id = %s;
"""
CACHED_SQL = """
SELECT input_id AS id, chunk_id AS parent_chunk_id, input_number, start_char,
       end_char, input_text AS text, token_count AS tokens, boundary,
       embedding::text AS vector
FROM text_embeddings WHERE configuration_id = %s AND chunk_id = %s
ORDER BY input_number;
"""
INSERT_SQL = """
INSERT INTO text_embeddings (
    configuration_id, input_id, chunk_id, input_number, start_char, end_char,
    input_text, token_count, boundary, embedding
) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::public.vector);
"""
READ_SQL = """
SELECT e.configuration_id, e.input_id, e.chunk_id, e.input_number,
       e.start_char, e.end_char, e.input_text, e.token_count, e.boundary,
       e.embedding::text AS vector, e.stored_at,
       c.arxiv_id, c.version, c.source_pdf_sha256, c.page_number, c.page_id,
       d.title, d.source_url
FROM text_embeddings AS e
JOIN text_chunks AS c ON c.chunk_id = e.chunk_id
JOIN document_versions AS d ON d.arxiv_id = c.arxiv_id AND d.version = c.version
WHERE e.configuration_id = %s AND (%s::text IS NULL OR e.chunk_id = %s)
ORDER BY c.arxiv_id, c.version, c.page_number, c.chunk_number, e.input_number;
"""


class TrackedEncoder:
    """Count actual encode invocations, including calls that fail before returning."""

    def __init__(self, model, result):
        self.model, self.result, self.tokenizer = model, result, model.tokenizer

    def encode(self, texts, **kwargs):
        self.result["encode_api_calls"] += 1
        self.result["encoding_attempted_inputs"] += len(texts)
        started = time.perf_counter()
        try:
            return self.model.encode(texts, **kwargs)
        finally:
            self.result["encode_seconds"] += time.perf_counter() - started


def configuration_for(model, spec, batch_size, threads, synthetic):
    """Fingerprint the actual tokenizer, runtime, input policy and execution kind."""
    if model.max_seq_length != spec["max_seq_length"] or model.get_embedding_dimension() != spec["dimension"]:
        raise ValueError("Loaded model dimensions/sequence limit differ from the registry.")
    backend = getattr(model.tokenizer, "backend_tokenizer", None)
    if backend is None:
        raise ValueError("A serialized tokenizer fingerprint is required for persistent vectors.")
    tokenizer_sha = hashlib.sha256(backend.to_str().encode()).hexdigest()
    runtime = dict(sorted((d.metadata["Name"], d.version) for d in distributions()))
    return {**spec, "tokenizer_sha256": tokenizer_sha, "runtime": runtime,
            "device": "cpu", "precision": "float32", "normalize_embeddings": True,
            "batch_size": batch_size, "threads": threads, "document_prefix": "",
            "oversize_policy": POLICY,
            "execution_kind": "synthetic_test_encoder" if synthetic else "local_model_inference"}


def missing_inputs(database, configuration_id, parent, children):
    """Check the SQL parent and cached source spans before deciding what to encode."""
    stored = database.execute(PARENT_SQL, (parent["id"],)).fetchone()
    if stored is None or any(stored[key] != parent[key] for key in stored):
        raise ValueError("Import the exact validated parent chunk and its page context first.")
    expected = {row["id"]: row for row in children}
    cached = database.execute(CACHED_SQL, (configuration_id, parent["id"])).fetchall()
    for row in cached:
        child = expected.get(row["id"])
        if child is None or any(row[key] != child[key] for key in row if key != "vector"):
            raise ValueError("Existing embedding input differs from the expected source/configuration.")
        validate_vectors([json.loads(row["vector"])], 1, 384)
    existing = {row["id"] for row in cached}
    return [child for child in children if child["id"] not in existing], len(cached)


def store_embeddings(paths, spec, connection=None, *, chunk_ids=None, offline=True,
                     cache="data/models/hub", batch_size=16, threads=2, model_factory=None):
    """Revalidate source files; commit one parent's missing vectors at a time."""
    validate_specs([spec])
    if spec["dimension"] != 384:
        raise ValueError("This first SQL vector table supports exactly 384 dimensions.")
    if type(batch_size) is not int or batch_size < 1 or type(threads) is not int or threads < 1:
        raise ValueError("Thread and batch counts must be positive integers.")
    corpus = load_corpus(paths)
    parents = corpus["chunks"]
    if chunk_ids is not None:
        selected = set(chunk_ids)
        if not selected or selected - {row["id"] for row in parents}:
            raise ValueError("Select at least one existing validated parent chunk ID.")
        parents = [row for row in parents if row["id"] in selected]
    started = time.perf_counter()
    result = {"started_at": datetime.now(timezone.utc).isoformat(), "corpus_sha256": corpus["sha256"],
              "sources": corpus["sources"], "parent_count": len(parents), "input_count": 0,
              "inserted_count": 0, "reused_count": 0, "new_embeddings": 0,
              "encode_api_calls": 0, "encoding_attempted_inputs": 0, "encode_seconds": 0.0,
              "failed_parent_count": 0, "parents": [], "configuration_id": None,
              "execution_kind": "synthetic_test_encoder" if model_factory else "local_model_inference"}
    try:
        load_started = time.perf_counter()
        model = (model_factory or load_cpu_model)(spec, cache, offline, threads)
        result["load_seconds"] = time.perf_counter() - load_started
        config = configuration_for(model, spec, batch_size, threads, model_factory is not None)
        config_id = fingerprint(config)
        result.update(configuration=config, configuration_id=config_id)
        encoder = TrackedEncoder(model, result)
        identity = {key: config[key] for key in ("model_id", "revision", "tokenizer_sha256")}
        context = open_connection() if connection is None else nullcontext(connection)
        with context as database:
            with database.transaction():
                database.execute("""INSERT INTO embedding_configurations (configuration_id, configuration, dimension)
                                    VALUES (%s, %s, 384) ON CONFLICT (configuration_id) DO NOTHING""",
                                 (config_id, Jsonb(config)))
                stored_config = database.execute("SELECT configuration FROM embedding_configurations WHERE configuration_id = %s",
                                                 (config_id,)).fetchone()
                if stored_config["configuration"] != config:
                    raise ValueError("Existing model configuration differs from its fingerprint.")
            for index, parent in enumerate(parents, 1):
                outcome = {"chunk_id": parent["id"], "page_number": parent["page_number"]}
                try:
                    preparation = prepare_documents([parent], model.tokenizer, spec["max_seq_length"], identity)
                    children = preparation["items"]
                    result["input_count"] += len(children)
                    with database.transaction():
                        # Serialize the cache check and write for the same configuration/parent.
                        # Lock hash collisions only serialize unrelated parents; they do not merge records.
                        database.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                                         (config_id + parent["id"],))
                        pending, reused = missing_inputs(database, config_id, parent, children)
                        encoded = checked_encode(encoder, pending, spec, "document", batch_size) if pending else {
                            "items": [], "vectors": [], "rejected": [],
                        }
                        if encoded["rejected"]:
                            raise ValueError("A prepared input failed its final token check.")
                        result["new_embeddings"] += len(encoded["vectors"])
                        for child, vector in zip(encoded["items"], encoded["vectors"]):
                            database.execute(INSERT_SQL, (
                                config_id, child["id"], parent["id"], child["input_number"],
                                child["start_char"], child["end_char"], child["text"], child["tokens"],
                                child["boundary"], json.dumps(vector, allow_nan=False),
                            ))
                    outcome.update(status="stored", inserted_count=len(pending), reused_count=reused)
                    result["inserted_count"] += len(pending)
                    result["reused_count"] += reused
                    logging.info("Parent %s/%s page=%s inserted=%s reused=%s", index, len(parents),
                                 parent["page_number"], len(pending), reused)
                except Exception as error:
                    # Never copy database connection details, credentials or arbitrary model errors into reports.
                    outcome.update(status="failed", error_type=type(error).__name__,
                                   error=str(error) if isinstance(error, ValueError) else "Parent processing failed; inspect the local setup and retry.")
                    result["failed_parent_count"] += 1
                    logging.warning("Parent %s/%s failed (%s)", index, len(parents), type(error).__name__)
                result["parents"].append(outcome)
            result["configuration_row_count"] = database.execute(
                "SELECT count(*) AS count FROM text_embeddings WHERE configuration_id = %s", (config_id,)
            ).fetchone()["count"]
        successes = len(parents) - result["failed_parent_count"]
        result["status"] = "stored" if not result["failed_parent_count"] else "partial" if successes else "failed"
    except Exception as error:
        result.update(status="failed", error_type=type(error).__name__,
                      error=str(error) if isinstance(error, ValueError) else "Embedding setup/storage failed; check the local runtime, schema and connection.")
        logging.warning("Embedding run failed (%s)", type(error).__name__)
    result.update(finished_at=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.perf_counter() - started)
    return result


def read_embeddings(configuration_id, connection=None, *, chunk_id=None):
    """Read one explicit model space, joining every input to its publication/page."""
    context = open_connection() if connection is None else nullcontext(connection)
    with context as database:
        rows = database.execute(READ_SQL, (configuration_id, chunk_id, chunk_id)).fetchall()
    for row in rows:
        row["vector"] = validate_vectors([json.loads(row["vector"])], 1, 384)[0]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", action="append", required=True)
    parser.add_argument("--models", default="evaluation/models.json")
    parser.add_argument("--model", default="minilm")
    parser.add_argument("--chunk-id", action="append", help="Limit storage to selected parent IDs")
    parser.add_argument("--allow-model-download", action="store_true", help="Default requires cached public weights")
    parser.add_argument("--output-dir", default="data/embedding_storage/runs")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        specs = json.loads(Path(args.models).read_text())
        validate_specs(specs)
        matches = [spec for spec in specs if spec["name"] == args.model]
        if len(matches) != 1:
            parser.error("Select one registered model name.")
        result = store_embeddings(args.chunks, matches[0], chunk_ids=args.chunk_id,
                                  offline=not args.allow_model_download)
        output = Path(args.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        path = save_metadata(output, result)
        print(json.dumps({key: result[key] for key in ("status", "configuration_id", "parent_count", "input_count",
                          "inserted_count", "reused_count", "new_embeddings", "encode_api_calls", "failed_parent_count",
                          "elapsed_seconds")} | {"report_path": str(path)}, indent=2))
        return 0 if result["status"] == "stored" else 1
    except (OSError, ValueError, KeyError, TypeError, psycopg.Error) as error:
        parser.exit(1, f"Embedding import failed ({type(error).__name__}). Check validated source files and local setup.\n")


if __name__ == "__main__":
    raise SystemExit(main())
