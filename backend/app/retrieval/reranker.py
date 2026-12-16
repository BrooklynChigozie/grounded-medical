"""Rerank candidates with the configured cross-encoder."""

from functools import cache
from threading import Lock

import numpy as np

from app.config import FINAL_TOP_K, RERANKER_MODEL
from app.embeddings.embedder import ModelUnavailable
from app.retrieval.vector_store import SearchChunk

_model_lock = Lock()


@cache
def _reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(RERANKER_MODEL, device="cpu")


def rerank(query: str, candidates: list[SearchChunk]) -> list[SearchChunk]:
    if not candidates:
        return []
    try:
        with _model_lock:
            model = _reranker()
        scores = model.predict(
            [(query, item["text"]) for item in candidates], show_progress_bar=False
        )
    except (OSError, RuntimeError) as exc:
        raise ModelUnavailable("The reranker model is unavailable.") from exc

    if scores.shape != (len(candidates),) or not np.isfinite(scores).all():
        raise ModelUnavailable("The reranker must return one finite score per chunk.")

    ordered = sorted(zip(candidates, scores, strict=True), key=lambda item: -item[1])
    return [
        dict(chunk, rerank_score=float(score)) for chunk, score in ordered[:FINAL_TOP_K]
    ]
