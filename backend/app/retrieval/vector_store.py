"""
Handles all Postgres/pgvector reads and writes: storing a document's
chunks + embeddings, and running vector similarity search.
"""
import psycopg2
from pgvector.psycopg2 import register_vector
from app.config import DATABASE_URL
 
 
def get_connection():
    conn = psycopg2.connect(DATABASE_URL)
    register_vector(conn)
    return conn
 
 
def insert_document(filename: str) -> int:
    """Creates a document row, returns its id."""
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO documents (filename) VALUES (%s) RETURNING id",
                (filename,),
            )
            document_id = cur.fetchone()[0]
        conn.commit()
        return document_id
    finally:
        conn.close()
 
 
def insert_chunks(document_id: int, chunks, embeddings: list[list[float]]):
    """
    chunks: list of Chunk objects from chunker.py
    embeddings: list of embedding vectors, same length/order as chunks
    """
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            for chunk, embedding in zip(chunks, embeddings):
                cur.execute(
                    """
                    INSERT INTO chunks
                        (document_id, chunk_index, text, start_offset, end_offset, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    (document_id, chunk.index, chunk.text, chunk.start_offset, chunk.end_offset, embedding),
                )
        conn.commit()
    finally:
        conn.close()
 
 
def vector_search(document_id: int, query_embedding: list[float], top_k: int):
    """
    Returns the top_k chunks for one document, ranked by cosine similarity
    (pgvector's <=> operator is cosine distance — lower is more similar).
    """
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, chunk_index, text, start_offset, end_offset,
                       embedding <=> %s AS distance
                FROM chunks
                WHERE document_id = %s
                ORDER BY distance ASC
                LIMIT %s
                """,
                (query_embedding, document_id, top_k),
            )
            rows = cur.fetchall()
    finally:
        conn.close()
 
    return [
        {
            "id": r[0],
            "chunk_index": r[1],
            "text": r[2],
            "start_offset": r[3],
            "end_offset": r[4],
            "vector_distance": r[5],
        }
        for r in rows
    ]
 
 
def get_all_chunks_for_document(document_id: int):
    """Used by BM25, which needs the full chunk text set to build its index."""
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, chunk_index, text, start_offset, end_offset
                FROM chunks
                WHERE document_id = %s
                ORDER BY chunk_index ASC
                """,
                (document_id,),
            )
            rows = cur.fetchall()
    finally:
        conn.close()
 
    return [
        {"id": r[0], "chunk_index": r[1], "text": r[2], "start_offset": r[3], "end_offset": r[4]}
        for r in rows
    ] 
