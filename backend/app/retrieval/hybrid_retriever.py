"""
Combines vector similarity search and BM25 keyword search into one
ranked list, using simple reciprocal-rank fusion (RRF) — a standard,
easy-to-reason-about way to merge two differently-scaled ranking
systems without needing to tune score weights by hand.
"""
from app.config import RETRIEVAL_TOP_K
from app.embeddings.embedder import embed_query
from app.retrieval.vector_store import vector_search, get_all_chunks_for_document
from app.retrieval.bm25_search import bm25_search
 
RRF_K = 60  # standard constant used in reciprocal rank fusion
 
 
def hybrid_retrieve(document_id: int, query: str, top_k: int = RETRIEVAL_TOP_K):
    query_embedding = embed_query(query)
 
    vector_results = vector_search(document_id, query_embedding, top_k)
    all_chunks = get_all_chunks_for_document(document_id)
    bm25_results = bm25_search(all_chunks, query, top_k)
 
    # Reciprocal rank fusion: score = sum of 1 / (rank + RRF_K) across both lists
    scores: dict[int, float] = {}
    chunk_lookup: dict[int, dict] = {}
 
    for rank, chunk in enumerate(vector_results):
        scores[chunk["id"]] = scores.get(chunk["id"], 0) + 1 / (rank + RRF_K)
        chunk_lookup[chunk["id"]] = chunk
 
    for rank, chunk in enumerate(bm25_results):
        scores[chunk["id"]] = scores.get(chunk["id"], 0) + 1 / (rank + RRF_K)
        chunk_lookup.setdefault(chunk["id"], chunk)
 
    ranked_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)
    fused_results = [chunk_lookup[cid] for cid in ranked_ids[:top_k]]
 
    return fused_results


