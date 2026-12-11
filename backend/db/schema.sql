BEGIN;

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    filename text NOT NULL,
    full_text text NOT NULL,
    pages jsonb NOT NULL CHECK (jsonb_typeof(pages) = 'array'),
    embedding_model text NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    document_id bigint NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    start_offset integer NOT NULL CHECK (start_offset >= 0),
    end_offset integer NOT NULL CHECK (end_offset > start_offset),
    text text NOT NULL CHECK (char_length(text) = end_offset - start_offset),
    embedding vector NOT NULL,
    PRIMARY KEY (document_id, start_offset)
);

COMMIT;
