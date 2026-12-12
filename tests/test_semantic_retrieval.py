"""Synthetic vector fixtures exercise the PostgreSQL retrieval boundary."""

import os
import unittest
import uuid

from psycopg import sql

from database import initialize_schema, open_connection
from embedding_comparison import load_corpus
from semantic_retrieval import load_stored_configuration, retrieve_rows
from store_chunks import store_chunks
from store_document import store_document
from store_embeddings import store_embeddings
from store_pages import store_pages
from test_store_embeddings import SPEC, SyntheticEncoder
from test_store_chunks import ChunkStorageFixture


@unittest.skipUnless(os.environ.get("S4C_TEST_POSTGRES") == "1", "Set S4C_TEST_POSTGRES=1 for real PostgreSQL retrieval tests.")
class SemanticRetrievalIntegrationTests(ChunkStorageFixture):
    def setUp(self):
        super().setUp()
        self.connection = open_connection()
        self.addCleanup(self.connection.close)
        transaction = self.connection.transaction(force_rollback=True)
        transaction.__enter__()
        self.addCleanup(transaction.__exit__, None, None, None)
        schema = "synthetic_retrieval_" + uuid.uuid4().hex
        self.connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        self.connection.execute(sql.SQL("SET LOCAL search_path TO {}").format(sql.Identifier(schema)))
        initialize_schema(self.connection)
        store_document(self.metadata, self.connection)
        store_pages(self.rendered["metadata_path"], self.connection)
        store_chunks(self.chunk_path, self.connection)
        result = store_embeddings([self.chunk_path], SPEC, self.connection,
                                  model_factory=lambda spec, *args: SyntheticEncoder(spec))
        self.assertEqual(result["status"], "stored")
        self.configuration_id = result["configuration_id"]
        self.parent_count = len(load_corpus([self.chunk_path])["chunks"])

    def test_search_returns_distinct_source_chunks_with_metadata_and_scores(self):
        rows, seconds = retrieve_rows(self.configuration_id, [1.0] + [0.0] * 383, top_k=5,
                                      connection=self.connection)
        self.assertEqual(len(rows), 5)
        self.assertEqual(len({row["chunk_id"] for row in rows}), 5)
        self.assertTrue(all(row["title"] == "SYNTHETIC SQL chunk fixture" for row in rows))
        self.assertTrue(all(row["arxiv_id"] == "2401.12345" and row["version"] == 1 for row in rows))
        self.assertTrue(all(row["page_number"] in (1, 2) and row["similarity"] == 1.0 for row in rows))
        self.assertGreaterEqual(seconds, 0.0)

    def test_configuration_and_top_k_boundaries_are_checked(self):
        row = load_stored_configuration(self.configuration_id, self.connection)
        self.assertEqual(row["dimension"], 384)
        with self.assertRaisesRegex(ValueError, "top_k"):
            retrieve_rows(self.configuration_id, [1.0] + [0.0] * 383, top_k=0, connection=self.connection)
        with self.assertRaisesRegex(ValueError, "dimension"):
            retrieve_rows(self.configuration_id, [1.0], connection=self.connection)


if __name__ == "__main__":
    unittest.main()
