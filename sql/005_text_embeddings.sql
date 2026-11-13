-- This first vector table supports normalized, 384-dimensional text models only.
-- A configuration key separates model spaces even when their dimensions match.
CREATE TABLE IF NOT EXISTS embedding_configurations (
    configuration_id TEXT PRIMARY KEY CHECK (configuration_id ~ '^[0-9a-f]{64}$'),
    configuration JSONB NOT NULL CHECK (jsonb_typeof(configuration) = 'object'),
    dimension INTEGER NOT NULL CHECK (dimension = 384),
    stored_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS text_embeddings (
    configuration_id TEXT NOT NULL REFERENCES embedding_configurations (configuration_id),
    input_id TEXT NOT NULL CHECK (input_id ~ '^[0-9a-f]{64}$'),
    chunk_id TEXT NOT NULL REFERENCES text_chunks (chunk_id),
    input_number INTEGER NOT NULL CHECK (input_number > 0),
    start_char INTEGER NOT NULL CHECK (start_char >= 0),
    end_char INTEGER NOT NULL CHECK (end_char > start_char),
    input_text TEXT NOT NULL CHECK (char_length(input_text) > 0),
    token_count INTEGER NOT NULL CHECK (token_count > 0),
    boundary TEXT NOT NULL CHECK (boundary IN ('whole', 'word', 'character')),
    embedding public.vector(384) NOT NULL,
    stored_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (configuration_id, input_id),
    UNIQUE (configuration_id, chunk_id, input_number),
    CHECK (char_length(input_text) = end_char - start_char),
    CHECK (abs(public.vector_norm(embedding) - 1.0) <= 0.0001)
);

CREATE INDEX IF NOT EXISTS text_embeddings_parent ON text_embeddings (chunk_id);
