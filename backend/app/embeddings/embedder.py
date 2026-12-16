"""
Wraps a Hugging Face sentence-transformer model to turn chunk text into
vectors. Model downloads automatically the first time this runs (needs
internet access once; cached locally after that).
"""
from sentence_transformers import SentenceTransformer
from app.config import EMBEDDING_MODEL
 
_model = None
 
 
def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model
 
 
def embed_texts(texts: list[str]) -> list[list[float]]:
    """Returns one embedding vector (as a plain list of floats) per input text."""
    model = get_model()
    embeddings = model.encode(texts, normalize_embeddings=True)
    return embeddings.tolist()
 
 
def embed_query(text: str) -> list[float]:
    """Same as embed_texts but for a single query string."""
    return embed_texts([text])[0]

