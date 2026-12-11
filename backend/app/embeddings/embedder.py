"""Generate passage and query embeddings locally."""

from functools import cache
from threading import Lock

import numpy as np

from app.config import EMBEDDING_MODEL

_model_lock = Lock()


class ModelUnavailable(RuntimeError):
    pass


@cache
def _embedding_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL, device="cpu")


def embed_texts(texts: list[str]) -> np.ndarray:
    try:
        with _model_lock:
            model = _embedding_model()
        return model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
    except (OSError, RuntimeError) as exc:
        raise ModelUnavailable("The embedding model is unavailable.") from exc


def embed_query(query: str) -> np.ndarray:
    if EMBEDDING_MODEL.lower().startswith("baai/bge-"):
        query = f"Represent this sentence for searching relevant passages: {query}"
    return embed_texts([query])[0]
