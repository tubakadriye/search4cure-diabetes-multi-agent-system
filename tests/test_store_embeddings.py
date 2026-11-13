"""Explicitly synthetic encoders and rolled-back, real PostgreSQL vector checks."""

import json
import os
import unittest
from unittest.mock import patch
import uuid

import psycopg
from psycopg import sql

from database import initialize_schema, open_connection
from chunk_text import chunk_text
from embedding_comparison import load_corpus
from extract_text import extract_text
from render_pages import render_pages
from store_chunks import store_chunks
from store_document import store_document
from store_embeddings import configuration_for, read_embeddings, store_embeddings
from store_pages import store_pages
from test_store_chunks import ChunkStorageFixture

SPEC = {"name": "SYNTHETIC", "model_id": "SYNTHETIC_TEST_ENCODER", "revision": "0" * 40,
        "dimension": 384, "max_seq_length": 4, "query_prefix": ""}


class SyntheticTokenizer:
    """One synthetic token per whitespace-delimited word, plus two specials."""
    backend_tokenizer = None

    def __init__(self):
        self.backend_tokenizer = self

    def to_str(self):
        return "SYNTHETIC_WORD_TOKENIZER_V1"

    def __call__(self, texts, **kwargs):
        return {"input_ids": [list(range(len(text.split()) + 2)) for text in texts]}


class SyntheticEncoder:
    """Unit vectors test persistence and dimensions, never scientific relevance."""

    def __init__(self, spec=SPEC, failure=None):
        self.tokenizer = SyntheticTokenizer()
        self.max_seq_length, self.dimension = spec["max_seq_length"], spec["dimension"]
        self.failure, self.calls = failure, 0

    def get_embedding_dimension(self):
        return self.dimension

    def encode(self, texts, **kwargs):
        self.calls += 1
        if self.failure == "exception":
            raise RuntimeError("SYNTHETIC encoder failure")
        if self.failure == "dimension":
            return [[1.0] for text in texts]
        if self.failure == "nan":
            return [[float("nan")] + [0.0] * 383 for text in texts]
        return [[1.0] + [0.0] * 383 for text in texts]


class EmbeddingStorageUnitTests(ChunkStorageFixture):
    def test_configuration_is_sensitive_to_runtime_policy_and_execution_kind(self):
        model = SyntheticEncoder()
        with patch("store_embeddings.distributions", return_value=[]):
            first = configuration_for(model, SPEC, 16, 2, True)
            self.assertEqual(first, configuration_for(model, SPEC, 16, 2, True))
            self.assertNotEqual(first, configuration_for(model, SPEC, 8, 2, True))
            self.assertNotEqual(first, configuration_for(model, SPEC, 16, 2, False))
        self.assertEqual(first["execution_kind"], "synthetic_test_encoder")
        self.assertEqual(first["oversize_policy"], "source_spans_v1")

    @patch("store_embeddings.open_connection")
    def test_unsupported_dimension_is_rejected_before_model_or_sql(self, connect):
        factory = unittest.mock.Mock()
        with self.assertRaisesRegex(ValueError, "384"):
            store_embeddings([self.chunk_path], {**SPEC, "dimension": 512}, model_factory=factory)
        factory.assert_not_called()
        connect.assert_not_called()

    @patch("store_embeddings.open_connection")
    def test_unknown_parent_selection_or_changed_pdf_is_rejected_before_sql(self, connect):
        with self.assertRaisesRegex(ValueError, "parent chunk"):
            store_embeddings([self.chunk_path], SPEC, chunk_ids=["f" * 64])
        self.pdf.write_bytes(self.pdf.read_bytes() + b"SYNTHETIC change")
        with self.assertRaises(ValueError):
            store_embeddings([self.chunk_path], SPEC)
        connect.assert_not_called()

    @patch("store_embeddings.open_connection")
    def test_failed_setup_does_not_expose_arbitrary_error_details(self, connect):
        result = store_embeddings([self.chunk_path], SPEC,
                                  model_factory=unittest.mock.Mock(side_effect=RuntimeError("SYNTHETIC_PRIVATE_DETAIL")))
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["encode_api_calls"], 0)
        self.assertNotIn("SYNTHETIC_PRIVATE_DETAIL", json.dumps(result))
        connect.assert_not_called()


@unittest.skipUnless(os.environ.get("S4C_TEST_POSTGRES") == "1", "Set S4C_TEST_POSTGRES=1 for actual SQL tests.")
class EmbeddingStorageIntegrationTests(ChunkStorageFixture):
    def setUp(self):
        super().setUp()
        self.connection = open_connection()
        self.addCleanup(self.connection.close)
        transaction = self.connection.transaction(force_rollback=True)
        transaction.__enter__()
        self.addCleanup(transaction.__exit__, None, None, None)
        schema = "synthetic_embeddings_" + uuid.uuid4().hex
        self.connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        self.connection.execute(sql.SQL("SET LOCAL search_path TO {}").format(sql.Identifier(schema)))
        initialize_schema(self.connection)
        store_document(self.metadata, self.connection)
        store_pages(self.rendered["metadata_path"], self.connection)
        store_chunks(self.chunk_path, self.connection)
        self.parents = load_corpus([self.chunk_path])["chunks"]
        self.models = []

    def store(self, spec=None, failure=None, chunk_ids=None):
        def factory(chosen, *args):
            model = SyntheticEncoder(chosen, failure)
            self.models.append(model)
            return model
        return store_embeddings([self.chunk_path], spec or SPEC, self.connection,
                                chunk_ids=chunk_ids, model_factory=factory)

    def test_repeated_import_reads_vectors_without_encoding_or_overwriting(self):
        first = self.store()
        self.assertEqual(first["status"], "stored")
        self.assertGreater(first["inserted_count"], first["parent_count"])
        before = read_embeddings(first["configuration_id"], self.connection)
        second = self.store()
        self.assertEqual(second["status"], "stored")
        self.assertEqual(second["configuration_id"], first["configuration_id"])
        self.assertEqual(second["reused_count"], first["inserted_count"])
        self.assertEqual((second["new_embeddings"], second["encode_api_calls"], second["inserted_count"]), (0, 0, 0))
        self.assertEqual(self.models[-1].calls, 0)
        self.assertEqual(read_embeddings(first["configuration_id"], self.connection), before)
        self.assertEqual(first["configuration_row_count"], second["configuration_row_count"])

    def test_readback_keeps_exact_parent_spans_and_physical_page_sources(self):
        result = self.store()
        rows = read_embeddings(result["configuration_id"], self.connection)
        for parent in self.parents:
            children = [r for r in rows if r["chunk_id"] == parent["id"]]
            self.assertEqual("".join(c["input_text"] for c in children), parent["text"])
            cursor = parent["start_char"]
            for child in children:
                self.assertEqual(child["start_char"], cursor)
                cursor = child["end_char"]
                self.assertEqual(child["arxiv_id"], parent["arxiv_id"])
                self.assertEqual(child["version"], parent["version"])
                self.assertEqual(child["source_pdf_sha256"], parent["pdf_sha256"])
                self.assertEqual(child["page_number"], parent["page_number"])
                self.assertLessEqual(child["token_count"], SPEC["max_seq_length"])
            self.assertEqual(cursor, parent["end_char"])

    def test_model_revision_and_same_dimension_model_are_separate_spaces(self):
        first = self.store()
        for spec in ({**SPEC, "revision": "1" * 40}, {**SPEC, "model_id": "OTHER_SYNTHETIC_384_MODEL"}):
            changed = self.store(spec)
            self.assertEqual(changed["status"], "stored")
            self.assertNotEqual(changed["configuration_id"], first["configuration_id"])
            self.assertEqual(changed["reused_count"], 0)
            self.assertEqual(changed["inserted_count"], first["inserted_count"])
        self.assertEqual(len(read_embeddings(first["configuration_id"], self.connection)), first["inserted_count"])

    def test_new_document_version_gets_separate_inputs_under_the_same_model(self):
        first = self.store()
        self.document.update(version=2, source_url="https://arxiv.org/abs/2401.12345v2")
        self.download["pdf_url"] = "https://arxiv.org/pdf/2401.12345v2"
        self.metadata.write_text(json.dumps(self.download))
        extraction = extract_text(self.metadata)
        chunks = chunk_text(extraction["metadata_path"], max_words=3, overlap_words=1)
        rendered = render_pages(self.metadata, extraction["metadata_path"], chunks["metadata_path"], dpi=72)
        store_document(self.metadata, self.connection)
        store_pages(rendered["metadata_path"], self.connection)
        store_chunks(chunks["metadata_path"], self.connection)
        second = store_embeddings([chunks["metadata_path"]], SPEC, self.connection,
                                  model_factory=lambda spec, *args: SyntheticEncoder(spec))
        self.assertEqual(second["status"], "stored")
        self.assertEqual(second["configuration_id"], first["configuration_id"])
        self.assertEqual(second["reused_count"], 0)
        rows = read_embeddings(first["configuration_id"], self.connection)
        self.assertEqual({row["version"] for row in rows}, {1, 2})
        first_ids = {row["input_id"] for row in rows if row["version"] == 1}
        second_ids = {row["input_id"] for row in rows if row["version"] == 2}
        self.assertTrue(first_ids.isdisjoint(second_ids))

    def test_bad_vectors_or_encoder_failure_leave_no_rows_and_retry_succeeds(self):
        for failure in ("dimension", "nan", "exception"):
            with self.subTest(failure=failure):
                result = self.store(failure=failure)
                self.assertEqual(result["status"], "failed")
                self.assertEqual(result["inserted_count"], 0)
                self.assertEqual(result["configuration_row_count"], 0)
                self.assertEqual(result["failed_parent_count"], len(self.parents))
                self.assertGreater(result["encode_api_calls"], 0)
        recovered = self.store()
        self.assertEqual(recovered["status"], "stored")
        self.assertEqual(recovered["reused_count"], 0)

    def test_one_failed_parent_rolls_back_all_its_inputs_and_retry_reuses_others(self):
        target = self.parents[0]["id"]
        self.connection.execute(sql.SQL("""ALTER TABLE text_embeddings ADD CONSTRAINT synthetic_failure
            CHECK (NOT (chunk_id = {} AND input_number = 2))""").format(sql.Literal(target)))
        first = self.store()
        self.assertEqual((first["status"], first["failed_parent_count"]), ("partial", 1))
        self.assertEqual(read_embeddings(first["configuration_id"], self.connection, chunk_id=target), [])
        self.assertGreater(first["new_embeddings"], first["inserted_count"])
        self.connection.execute("ALTER TABLE text_embeddings DROP CONSTRAINT synthetic_failure")
        retry = self.store()
        self.assertEqual(retry["status"], "stored")
        self.assertEqual(retry["reused_count"], first["inserted_count"])
        self.assertEqual(retry["encode_api_calls"], 1)
        self.assertEqual(self.store()["new_embeddings"], 0)

    def test_missing_parent_blocks_encoding_and_missing_child_can_be_recovered(self):
        target = self.parents[0]["id"]
        self.connection.execute("DELETE FROM page_context_chunks WHERE chunk_id = %s", (target,))
        self.connection.execute("DELETE FROM text_chunks WHERE chunk_id = %s", (target,))
        missing = self.store(chunk_ids=[target])
        self.assertEqual((missing["status"], missing["encode_api_calls"]), ("failed", 0))
        store_chunks(self.chunk_path, self.connection)
        first = self.store(chunk_ids=[target])
        rows = read_embeddings(first["configuration_id"], self.connection, chunk_id=target)
        self.connection.execute("DELETE FROM text_embeddings WHERE configuration_id = %s AND input_id = %s",
                                (first["configuration_id"], rows[0]["input_id"]))
        retry = self.store(chunk_ids=[target])
        self.assertEqual((retry["new_embeddings"], retry["inserted_count"], retry["reused_count"]), (1, 1, len(rows)-1))

    def test_changed_sql_source_or_cached_input_is_rejected_before_encoding(self):
        target = self.parents[0]["id"]
        first = self.store(chunk_ids=[target])
        self.connection.execute("UPDATE text_embeddings SET input_text = repeat('X', char_length(input_text)) WHERE chunk_id = %s", (target,))
        changed = self.store(chunk_ids=[target])
        self.assertEqual((changed["status"], changed["encode_api_calls"]), ("failed", 0))
        self.assertEqual(changed["configuration_id"], first["configuration_id"])
        self.connection.execute("UPDATE text_chunks SET chunk_text = repeat('X', char_length(chunk_text)) WHERE chunk_id = %s", (target,))
        changed = self.store(chunk_ids=[target])
        self.assertIn("exact validated parent", changed["parents"][0]["error"])

    def test_sql_rejects_invalid_vector_dimension_and_norm(self):
        result = self.store(chunk_ids=[self.parents[0]["id"]])
        for vector in ("[1,0]", json.dumps([0.0] * 384)):
            with self.subTest(vector_length=len(vector)), self.assertRaises(psycopg.Error):
                with self.connection.transaction():
                    self.connection.execute("UPDATE text_embeddings SET embedding = %s::public.vector", (vector,))
        self.assertEqual(len(read_embeddings(result["configuration_id"], self.connection)), result["inserted_count"])


if __name__ == "__main__":
    unittest.main()
