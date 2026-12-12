"""Inspect Search4Cure PostgreSQL records, provenance and actual index storage."""

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import json

import psycopg

from database import open_connection


COUNTS_SQL = """
SELECT
    (SELECT count(*) FROM document_versions) AS document_versions,
    (SELECT count(*) FROM page_contexts) AS page_contexts,
    (SELECT count(*) FROM text_chunks) AS text_chunks,
    (SELECT count(*) FROM page_context_chunks) AS page_context_chunk_links,
    (SELECT count(*) FROM embedding_configurations) AS embedding_configurations,
    (SELECT count(*) FROM text_embeddings) AS text_embeddings,
    (SELECT count(DISTINCT chunk_id) FROM text_embeddings) AS embedded_parent_chunks;
"""
DOCUMENTS_SQL = """
SELECT d.arxiv_id, d.version, d.title, d.source_url, d.first_submitted_at,
       d.version_submitted_at, d.metadata_retrieved_at, d.pdf_retrieved_at,
       d.sha256 AS pdf_sha256, count(DISTINCT c.chunk_id) AS chunk_count,
       count(DISTINCT e.input_id) AS embedding_count
FROM document_versions AS d
LEFT JOIN text_chunks AS c ON (c.arxiv_id, c.version) = (d.arxiv_id, d.version)
LEFT JOIN text_embeddings AS e ON e.chunk_id = c.chunk_id
GROUP BY d.arxiv_id, d.version, d.title, d.source_url, d.first_submitted_at,
         d.version_submitted_at, d.metadata_retrieved_at, d.pdf_retrieved_at, d.sha256
ORDER BY d.arxiv_id, d.version;
"""
CONFIGURATIONS_SQL = """
SELECT c.configuration_id, c.dimension, c.configuration ->> 'name' AS model_name,
       c.configuration ->> 'model_id' AS model_id,
       c.configuration ->> 'revision' AS revision,
       c.configuration ->> 'tokenizer_sha256' AS tokenizer_sha256,
       c.configuration ->> 'oversize_policy' AS input_policy,
       count(e.input_id) AS embedding_count, count(DISTINCT e.chunk_id) AS parent_chunk_count
FROM embedding_configurations AS c
LEFT JOIN text_embeddings AS e USING (configuration_id)
GROUP BY c.configuration_id, c.dimension, c.configuration
ORDER BY c.configuration_id;
"""
INDEXES_SQL = """
SELECT table_name, index_name, access_method, index_definition, bytes,
       access_method IN ('hnsw', 'ivfflat') AS is_pgvector_index
FROM (
    SELECT t.relname AS table_name, i.relname AS index_name, am.amname AS access_method,
           pg_get_indexdef(i.oid) AS index_definition, pg_relation_size(i.oid) AS bytes
    FROM pg_index AS x
    JOIN pg_class AS t ON t.oid = x.indrelid
    JOIN pg_class AS i ON i.oid = x.indexrelid
    JOIN pg_namespace AS n ON n.oid = t.relnamespace
    JOIN pg_am AS am ON am.oid = i.relam
    WHERE n.nspname = 'public' AND t.relname IN ('text_embeddings', 'text_chunks')
) AS indexes
ORDER BY table_name, index_name;
"""
ISSUES_SQL = {
    "missing_document_source_url": "SELECT arxiv_id, version FROM document_versions WHERE btrim(source_url) = ''",
    "missing_document_title": "SELECT arxiv_id, version FROM document_versions WHERE btrim(title) = ''",
    "duplicate_document_versions": "SELECT arxiv_id, version, count(*) AS records FROM document_versions GROUP BY arxiv_id, version HAVING count(*) > 1",
    "duplicate_chunk_ids": "SELECT chunk_id, count(*) AS records FROM text_chunks GROUP BY chunk_id HAVING count(*) > 1",
    "duplicate_embedding_inputs": "SELECT configuration_id, input_id, count(*) AS records FROM text_embeddings GROUP BY configuration_id, input_id HAVING count(*) > 1",
    "chunks_without_document": """SELECT c.chunk_id FROM text_chunks AS c
        LEFT JOIN document_versions AS d ON (d.arxiv_id, d.version, d.sha256) = (c.arxiv_id, c.version, c.source_pdf_sha256)
        WHERE d.arxiv_id IS NULL""",
    "embeddings_without_chunk": """SELECT e.configuration_id, e.input_id FROM text_embeddings AS e
        LEFT JOIN text_chunks AS c ON c.chunk_id = e.chunk_id WHERE c.chunk_id IS NULL""",
    "chunks_without_context_link": """SELECT c.chunk_id FROM text_chunks AS c
        LEFT JOIN page_context_chunks AS l ON l.chunk_id = c.chunk_id WHERE l.chunk_id IS NULL""",
    "embedding_dimension_mismatch": """SELECT e.configuration_id, e.input_id FROM text_embeddings AS e
        JOIN embedding_configurations AS c USING (configuration_id)
        WHERE public.vector_dims(e.embedding) <> c.dimension""",
}


def inspect_database(connection=None):
    """Return factual SQL inspection output; no source or database rows are changed."""
    context = open_connection() if connection is None else nullcontext(connection)
    with context as database:
        result = {
            "inspected_at": datetime.now(timezone.utc).isoformat(),
            "counts": database.execute(COUNTS_SQL).fetchone(),
            "documents": database.execute(DOCUMENTS_SQL).fetchall(),
            "embedding_configurations": database.execute(CONFIGURATIONS_SQL).fetchall(),
            "indexes": database.execute(INDEXES_SQL).fetchall(),
            "issues": {name: database.execute(query).fetchall() for name, query in ISSUES_SQL.items()},
        }
    result["issue_counts"] = {name: len(rows) for name, rows in result["issues"].items()}
    result["pgvector_index_count"] = sum(row["is_pgvector_index"] for row in result["indexes"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", help="Optional JSON report path")
    args = parser.parse_args()
    try:
        result = inspect_database()
        rendered = json.dumps(result, indent=2, default=str)
        if args.output:
            from pathlib import Path
            path = Path(args.output)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(rendered + "\n", encoding="utf-8")
            print(f"Inspection report: {path}")
        print(rendered)
        return 0
    except (OSError, ValueError, psycopg.Error) as error:
        parser.exit(1, f"Database inspection failed ({type(error).__name__}). Check the local PostgreSQL setup.\n")


if __name__ == "__main__":
    raise SystemExit(main())
