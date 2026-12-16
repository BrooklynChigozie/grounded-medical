"""Rank exact terms within the selected document's chunks."""

import re
import unicodedata

from rank_bm25 import BM25Plus

from app.retrieval.vector_store import SearchChunk

_TOKEN = re.compile(r"\w+(?:[-/]\w+|(?<=\d)\.\d+)*")
_COMPOUND_SEPARATOR = re.compile(r"[-/]")
_DASHES = str.maketrans("‐‑–−", "----")


def _tokens(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold().translate(_DASHES)
    tokens = []
    for token in _TOKEN.findall(normalized):
        tokens.append(token)
        components = _COMPOUND_SEPARATOR.split(token)
        if len(components) > 1:
            tokens.extend(components)
    return tokens


def bm25_search(chunks: list[SearchChunk], query: str, top_k: int) -> list[SearchChunk]:
    terms = list(dict.fromkeys(_tokens(query)))
    if not chunks or not terms:
        return []

    corpus = [_tokens(chunk["text"]) for chunk in chunks]
    query_terms = set(terms)
    matches = [
        index for index, tokens in enumerate(corpus) if query_terms.intersection(tokens)
    ]
    if not matches:
        return []

    # BM25Plus uses positive IDF even when a term appears in every chunk.
    scores = BM25Plus(corpus).get_batch_scores(terms, matches)
    ranked = sorted(
        zip(matches, scores, strict=True),
        key=lambda candidate: (-candidate[1], chunks[candidate[0]]["start_offset"]),
    )
    return [chunks[index] for index, _ in ranked[:top_k]]
