"""General semantic-equivalence metric (Section 4.2): embedding cosine
similarity between two text outputs, using the same local
sentence-transformers model as stage_retriever.py, kept as a separate
module since this is used to compare LLM outputs, not to rank paragraphs.
"""

import functools

from sentence_transformers import SentenceTransformer

_MODEL_NAME = "all-MiniLM-L6-v2"
_model = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(_MODEL_NAME)
    return _model


METRIC_ID = "cosine-distance-all-MiniLM-L6-v2"


# Exact pair as key, so cached values are bit-identical to recomputed ones.
@functools.lru_cache(maxsize=None)
def similarity(text_a: str, text_b: str) -> float:
    model = _get_model()
    emb = model.encode([text_a, text_b], normalize_embeddings=True)
    return float(emb[0] @ emb[1])


def distance(text_a: str, text_b: str) -> float:
    """The metric the protocol actually commits to.

    Section 3.2 defines reproduction as metric(y, y') <= tau, which only holds
    for a distance. Cosine similarity runs the other way, so the committed
    metric is 1 - cos and every threshold comparison in the protocol is <=.

    Rounded to 6 decimals and clamped at 0: float32 embeddings put identical
    texts a few 1e-7 apart in either direction, which would otherwise let
    noise decide a zero-spread stage under the per-execution rule.
    """
    return max(0.0, round(1.0 - similarity(text_a, text_b), 6))
