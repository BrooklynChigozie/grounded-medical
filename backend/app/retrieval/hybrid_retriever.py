"""Combine pgvector and BM25 candidates before reranking."""

from app.config import EMBEDDING_MODEL, RETRIEVAL_TOP_K
from app.embeddings.embedder import embed_query
from app.retrieval.bm25_search import bm25_search
from app.retrieval.vector_store import SearchChunk, get_document, search_chunks

RRF_K = 60


class EmbeddingModelMismatch(ValueError):
    pass


def hybrid_retrieve(document_id: int, query: str) -> list[SearchChunk]:
    if get_document(document_id).embedding_model != EMBEDDING_MODEL:
        raise EmbeddingModelMismatch

    chunks, vector_offsets = search_chunks(
        document_id, embed_query(query), RETRIEVAL_TOP_K
    )
    lexical_offsets = [
        chunk["start_offset"] for chunk in bm25_search(chunks, query, RETRIEVAL_TOP_K)
    ]
    scores: dict[int, float] = {}
    for ranking in (lexical_offsets, vector_offsets):
        for rank, offset in enumerate(ranking, start=1):
            scores[offset] = scores.get(offset, 0.0) + 1.0 / (RRF_K + rank)

    by_offset = {chunk["start_offset"]: chunk for chunk in chunks}
    combined = sorted(scores, key=lambda offset: (-scores[offset], offset))
    return [by_offset[offset] for offset in combined[:RETRIEVAL_TOP_K]]
