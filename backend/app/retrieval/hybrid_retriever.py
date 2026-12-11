"""Combine pgvector and BM25 candidates before reranking."""

import re

from rank_bm25 import BM25Okapi

from app.config import EMBEDDING_MODEL, RETRIEVAL_TOP_K
from app.embeddings.embedder import embed_query
from app.retrieval.vector_store import SearchChunk, get_document, search_chunks

_WORDS = re.compile(r"\w+")


class EmbeddingModelMismatch(ValueError):
    pass


def _tokens(text: str) -> list[str]:
    return _WORDS.findall(text.casefold())


def hybrid_retrieve(document_id: int, query: str) -> list[SearchChunk]:
    if get_document(document_id).embedding_model != EMBEDDING_MODEL:
        raise EmbeddingModelMismatch

    chunks, vector_offsets = search_chunks(
        document_id, embed_query(query), RETRIEVAL_TOP_K
    )
    if not chunks:
        return []

    corpus = [_tokens(chunk["text"]) for chunk in chunks]
    query_tokens = _tokens(query)
    terms = set(query_tokens)
    matching = [
        index for index, tokens in enumerate(corpus) if terms.intersection(tokens)
    ]
    scores: dict[int, float] = {}
    if matching:
        bm25 = BM25Okapi(corpus).get_scores(query_tokens)
        top_matches = sorted(matching, key=lambda index: (-bm25[index], index))
        for rank, index in enumerate(top_matches[:RETRIEVAL_TOP_K], start=1):
            scores[chunks[index]["start_offset"]] = 1 / (60 + rank)

    for rank, offset in enumerate(vector_offsets, start=1):
        scores[offset] = scores.get(offset, 0) + 1 / (60 + rank)

    by_offset = {chunk["start_offset"]: chunk for chunk in chunks}
    combined = sorted(scores, key=lambda offset: (-scores[offset], offset))
    return [by_offset[offset] for offset in combined[:RETRIEVAL_TOP_K]]
