"""Read and write the Postgres document and vector index."""

from contextlib import closing, contextmanager
from dataclasses import dataclass
from typing import NotRequired, TypedDict

import numpy as np
import psycopg2
from pgvector.psycopg2 import register_vector
from psycopg2.extras import Json, RealDictCursor, execute_values

from app.chunking.chunker import Chunk
from app.config import DATABASE_URL, EMBEDDING_MODEL
from app.ingestion.pdf_parser import PageRange


class DocumentNotFound(LookupError):
    pass


class SearchChunk(TypedDict):
    text: str
    start_offset: int
    end_offset: int
    rerank_score: NotRequired[float]


@dataclass(frozen=True)
class StoredDocument:
    full_text: str
    embedding_model: str


@contextmanager
def _connection(*, readonly: bool = False, vector: bool = False):
    with closing(
        psycopg2.connect(
            DATABASE_URL, connect_timeout=5, options="-c statement_timeout=10000"
        )
    ) as connection:
        connection.set_session(readonly=readonly)
        with connection:
            if vector:
                register_vector(connection)
            yield connection


def insert_document(
    filename: str,
    text: str,
    pages: list[PageRange],
    chunks: list[Chunk],
    embeddings: np.ndarray,
) -> int:
    with _connection(vector=True) as connection, connection.cursor() as cursor:
        cursor.execute(
            """INSERT INTO documents (filename, full_text, pages, embedding_model)
               VALUES (%s, %s, %s, %s) RETURNING id""",
            (filename, text, Json(pages), EMBEDDING_MODEL),
        )
        document_id = cursor.fetchone()[0]
        execute_values(
            cursor,
            """INSERT INTO chunks (document_id, start_offset, end_offset, text, embedding)
               VALUES %s""",
            [
                (
                    document_id,
                    chunk.start_offset,
                    chunk.end_offset,
                    chunk.text,
                    embedding,
                )
                for chunk, embedding in zip(chunks, embeddings, strict=True)
            ],
        )
    return document_id


def get_document(document_id: int) -> StoredDocument:
    with _connection(readonly=True) as connection, connection.cursor() as cursor:
        cursor.execute(
            "SELECT full_text, embedding_model FROM documents WHERE id = %s",
            (document_id,),
        )
        row = cursor.fetchone()
    if row is None:
        raise DocumentNotFound
    return StoredDocument(*row)


def search_chunks(
    document_id: int, query_embedding: np.ndarray, limit: int
) -> tuple[list[SearchChunk], list[int]]:
    with (
        _connection(readonly=True, vector=True) as connection,
        connection.cursor(cursor_factory=RealDictCursor) as cursor,
    ):
        cursor.execute(
            """SELECT text, start_offset, end_offset
               FROM chunks WHERE document_id = %s ORDER BY start_offset""",
            (document_id,),
        )
        chunks = cursor.fetchall()
        cursor.execute(
            """SELECT start_offset FROM chunks
               WHERE document_id = %s ORDER BY embedding <=> %s, start_offset LIMIT %s""",
            (document_id, query_embedding, limit),
        )
        vector_offsets = [row["start_offset"] for row in cursor.fetchall()]
    return chunks, vector_offsets
