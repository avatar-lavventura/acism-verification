"""Stage 2: retriever over HotpotQA's distractor-setting candidate
paragraphs (Section 4.2's "ordinary sampling variance ... checked against
a semantic threshold" case).

Cosine-similarity ranking over fixed embeddings is deterministic by
construction: re-running it on the same corpus gives the identical
ranking every time. Rather than claim organic hardware nondeterminism we
don't reliably observe, this stage deliberately injects small Gaussian
jitter into similarity scores before ranking, documented here and in the
paper as an intentional, controllable source of near-tie reordering, not
as naturally occurring variance.
"""

import numpy as np
from sentence_transformers import SentenceTransformer

_MODEL_NAME = "all-MiniLM-L6-v2"
_model = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(_MODEL_NAME)
    return _model


def retrieve(question: str, paragraphs: list[dict], top_k: int = 2, jitter_std: float = 0.0, seed: int = None) -> dict:
    """paragraphs: [{"title": str, "text": str}, ...] (HotpotQA's 10 candidates).

    jitter_std=0.0 reproduces the deterministic top-k ranking; a nonzero
    value injects the controllable near-tie nondeterminism described above.
    Returns {"output": [titles in ranked order], "context": {...}}.
    """
    model = _get_model()
    rng = np.random.default_rng(seed)

    texts = [p["text"] for p in paragraphs]
    q_emb = model.encode(question, normalize_embeddings=True)
    p_embs = model.encode(texts, normalize_embeddings=True)

    scores = p_embs @ q_emb
    if jitter_std > 0:
        scores = scores + rng.normal(0, jitter_std, size=scores.shape)

    ranked_idx = np.argsort(-scores)[:top_k]
    ranked_titles = [paragraphs[i]["title"] for i in ranked_idx]
    raw_scores = (p_embs @ q_emb).tolist()  # unjittered, for the committed context

    return {
        "output": ranked_titles,
        "context": {
            "model": _MODEL_NAME,
            "jitter_std": jitter_std,
            "jitter_seed": seed,
            "raw_similarity_scores": dict(zip([p["title"] for p in paragraphs], raw_scores)),
        },
    }
