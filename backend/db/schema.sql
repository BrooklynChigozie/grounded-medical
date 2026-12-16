-- Run this once against your Postgres database to set everything up.
-- Requires the pgvector extension (see README for install instructions).
 
CREATE EXTENSION IF NOT EXISTS vector;
 
CREATE TABLE IF NOT EXISTS documents (
    id SERIAL PRIMARY KEY,
    filename TEXT NOT NULL,
    uploaded_at TIMESTAMP DEFAULT now()
);
 
-- Each row is one chunk of a document, with its exact character offsets
-- in the original extracted text. This offset is what lets the system
-- highlight the precise source span behind every generated claim.
CREATE TABLE IF NOT EXISTS chunks (
    id SERIAL PRIMARY KEY,
    document_id INTEGER REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    start_offset INTEGER NOT NULL,
    end_offset INTEGER NOT NULL,
    embedding VECTOR(384)  -- 384 = output size of BAAI/bge-small-en-v1.5; change if you swap models
);
 
-- Speeds up vector similarity search (cosine distance).
CREATE INDEX IF NOT EXISTS chunks_embedding_idx
    ON chunks USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 100);
 
CREATE INDEX IF NOT EXISTS chunks_document_id_idx ON chunks (document_id);
