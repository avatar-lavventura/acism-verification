"""Secondary metric (PREREGISTRATION.md, Section 7): NLI contradiction.

The distance between texts a and b is the larger of P(contradiction | a, b)
and P(contradiction | b, a) under cross-encoder/nli-deberta-v3-base, rounded
to 6 decimals. An embedding distance asks whether two answers are about the
same thing; this asks whether either one contradicts the other, which is the
failure a confident wrong answer on the right topic produces.
"""

from sentence_transformers import CrossEncoder

MODEL_NAME = "cross-encoder/nli-deberta-v3-base"
METRIC_ID = "max-contradiction-nli-deberta-v3-base"

_model = None
_cache = {}


def _get_model() -> CrossEncoder:
    global _model
    if _model is None:
        _model = CrossEncoder(MODEL_NAME, device="cpu")  # MPS ran out of memory on this Mac
    return _model


def _contradiction_index() -> int:
    """Read from the model's own config rather than assumed."""
    labels = _get_model().model.config.id2label
    for index, label in labels.items():
        if label.lower() == "contradiction":
            return int(index)
    raise RuntimeError(f"no contradiction label in {labels}")


def precompute(pairs: list) -> None:
    """Score many unordered pairs in one batch and cache their distances."""
    todo = sorted({tuple(sorted(p)) for p in pairs} - set(_cache))
    if not todo:
        return
    model = _get_model()
    index = _contradiction_index()
    ordered = [(a, b) for a, b in todo] + [(b, a) for a, b in todo]
    probs = model.predict(ordered, apply_softmax=True, batch_size=32,
                          show_progress_bar=True)
    n = len(todo)
    for i, pair in enumerate(todo):
        _cache[pair] = round(float(max(probs[i][index], probs[n + i][index])), 6)


def distance(text_a: str, text_b: str) -> float:
    pair = tuple(sorted((text_a, text_b)))
    if pair not in _cache:
        precompute([pair])
    return _cache[pair]
