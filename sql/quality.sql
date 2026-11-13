-- Expected: no rows; the primary key additionally prevents these duplicates.
SELECT arxiv_id, version, count(*) AS row_count
FROM document_versions
GROUP BY arxiv_id, version
HAVING count(*) > 1;

-- Unknown source submission times remain NULL; report them without inventing dates.
SELECT arxiv_id, version, first_submitted_at, version_submitted_at
FROM document_versions
WHERE first_submitted_at IS NULL OR version_submitted_at IS NULL;

-- Current inventory. This stage records successful downloads, not parser status.
SELECT arxiv_id, version, title, status, pdf_retrieved_at, stored_at
FROM document_versions
ORDER BY arxiv_id, version;

-- Expected: no duplicate semantic context IDs; the primary key enforces this.
SELECT context_id, count(*) AS row_count
FROM page_contexts
GROUP BY context_id
HAVING count(*) > 1;

-- Failed processing snapshots remain visible even if a later snapshot succeeds.
SELECT arxiv_id, version, page_number, context_id, text_status, image_status, status,
       page_record ->> 'text_error' AS text_error,
       page_record ->> 'image_error' AS image_error
FROM page_contexts
WHERE text_status = 'failed' OR image_status = 'failed' OR status = 'failed';

-- Multiple variants are intentional, not duplicate imports: inspect their configuration/status.
SELECT arxiv_id, version, page_number, page_id, count(*) AS context_variants
FROM page_contexts
GROUP BY arxiv_id, version, page_number, page_id
HAVING count(*) > 1;

-- Expected: no orphaned or hash-mismatched page contexts; the foreign key enforces this.
SELECT p.context_id
FROM page_contexts AS p
LEFT JOIN document_versions AS d
  ON d.arxiv_id = p.arxiv_id AND d.version = p.version AND d.sha256 = p.source_pdf_sha256
WHERE d.arxiv_id IS NULL;

-- Expected: no duplicate chunk IDs or duplicate context/chunk links.
SELECT chunk_id, count(*) AS row_count
FROM text_chunks GROUP BY chunk_id HAVING count(*) > 1;

SELECT context_id, chunk_id, count(*) AS row_count
FROM page_context_chunks GROUP BY context_id, chunk_id HAVING count(*) > 1;

-- Expected: no orphan chunks; successful imports require at least one context link.
SELECT c.chunk_id FROM text_chunks AS c
LEFT JOIN page_context_chunks AS l ON l.chunk_id = c.chunk_id
WHERE l.chunk_id IS NULL;

-- Expected: no inconsistent linked page text/configuration or chunk assignments.
-- Python offsets start at zero; SQL substring starts at one. Both count characters.
SELECT c.chunk_id, p.context_id
FROM page_context_chunks AS l
JOIN text_chunks AS c ON c.chunk_id = l.chunk_id
JOIN page_contexts AS p ON p.context_id = l.context_id
WHERE l.page_id IS DISTINCT FROM c.page_id OR l.page_id IS DISTINCT FROM p.page_id
   OR p.text_status <> 'extracted'
   OR substring(p.page_text FROM c.start_char + 1 FOR c.end_char - c.start_char)
      IS DISTINCT FROM c.chunk_text
   OR p.page_record -> 'text_parser' IS DISTINCT FROM c.parser_config
   OR p.page_record -> 'chunking' IS DISTINCT FROM c.chunking_config
   OR NOT (c.chunk_id = ANY(p.chunk_ids));

-- Inventory: multiple policies and context variants can be intentional.
SELECT arxiv_id, version, chunking_config, count(*) AS chunks,
       sum(word_count) AS words_including_overlap
FROM text_chunks GROUP BY arxiv_id, version, chunking_config;

-- Vector inventory: each configuration is a separate space, even at the same dimension.
SELECT e.configuration_id, cfg.configuration ->> 'model_id' AS model_id,
       cfg.configuration ->> 'revision' AS revision,
       count(*) AS vectors, count(DISTINCT e.chunk_id) AS represented_parents
FROM text_embeddings AS e
JOIN embedding_configurations AS cfg USING (configuration_id)
GROUP BY e.configuration_id, cfg.configuration;

-- Expected: no incorrect source slices, token limits, dimensions or normalization.
SELECT e.configuration_id, e.input_id, e.chunk_id
FROM text_embeddings AS e
JOIN text_chunks AS c USING (chunk_id)
JOIN embedding_configurations AS cfg USING (configuration_id)
WHERE e.start_char < c.start_char OR e.end_char > c.end_char
   OR e.input_text IS DISTINCT FROM substring(c.chunk_text FROM e.start_char - c.start_char + 1 FOR e.end_char - e.start_char)
   OR e.token_count > (cfg.configuration ->> 'max_seq_length')::integer
   OR public.vector_dims(e.embedding) <> cfg.dimension
   OR abs(public.vector_norm(e.embedding) - 1.0) > 0.0001;

-- Expected: no gaps, overlaps or missing ends within a represented parent/configuration.
-- This cannot find entirely absent parents: compare a run's selected IDs as well.
WITH spans AS (
    SELECT e.*, c.start_char AS parent_start, c.end_char AS parent_end,
           lag(e.end_char) OVER (PARTITION BY e.configuration_id, e.chunk_id ORDER BY e.input_number) AS previous_end,
           row_number() OVER (PARTITION BY e.configuration_id, e.chunk_id ORDER BY e.input_number DESC) AS reverse_number
    FROM text_embeddings AS e JOIN text_chunks AS c USING (chunk_id)
)
SELECT configuration_id, input_id, chunk_id
FROM spans
WHERE start_char <> coalesce(previous_end, parent_start)
   OR (reverse_number = 1 AND end_char <> parent_end);
