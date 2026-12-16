"""
BM25 keyword search — catches exact medical terms (drug names, lab
codes) that semantic/vector search can sometimes miss or blur.
 
Built fresh per-request from the document's chunks. Fine for single
documents at MVP scale; if this becomes a bottleneck later, persist
the index instead of rebuilding it every query.
"""
from rank_bm25 import BM25Okapi
 
 
def _tokenize(text: str) -> list[str]:
    return text.lower().split()
 
 
def bm25_search(chunks: list[dict], query: str, top_k: int):
    """
    chunks: list of dicts from vector_store.get_all_chunks_for_document
    Returns the same dicts, each with a bm25_score added, sorted descending.
    """
    if not chunks:
        return []
 
    tokenized_corpus = [_tokenize(c["text"]) for c in chunks]
    bm25 = BM25Okapi(tokenized_corpus)
 
    tokenized_query = _tokenize(query)
    scores = bm25.get_scores(tokenized_query)
 
    scored_chunks = []
    for chunk, score in zip(chunks, scores):
        scored_chunks.append({**chunk, "bm25_score": float(score)})
 
    scored_chunks.sort(key=lambda c: c["bm25_score"], reverse=True)
    return scored_chunks[:top_k]

