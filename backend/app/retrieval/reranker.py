"""
Cross-encoder reranker — re-scores the fused vector+BM25 candidates by
running the actual query and chunk text through the cross-encoder
together (more accurate than comparing separately-encoded vectors, but
too slow to run over the whole document, hence only on the shortlist).
"""
from sentence_transformers import CrossEncoder
from app.config import RERANKER_MODEL, FINAL_TOP_K
 
_model = None
 
 
def get_model():
    global _model
    if _model is None:
        _model = CrossEncoder(RERANKER_MODEL)
    return _model
 
 
def rerank(query: str, candidates: list[dict], top_k: int = FINAL_TOP_K):
    """
    candidates: list of chunk dicts (from hybrid_retrieve)
    Returns the top_k candidates, each with a rerank_score added, sorted
    descending — this final list is what gets sent to the LLM.
    """
    if not candidates:
        return []
 
    model = get_model()
    pairs = [(query, c["text"]) for c in candidates]
    scores = model.predict(pairs)
 
    for candidate, score in zip(candidates, scores):
        candidate["rerank_score"] = float(score)
 
    candidates.sort(key=lambda c: c["rerank_score"], reverse=True)
    return candidates[:top_k]
