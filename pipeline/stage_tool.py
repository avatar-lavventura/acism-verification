"""Stage 3: world-driven nondeterminism via a random.org API call (Section
4.2's hardest case). The entropy source itself, the drawn integer, is
recorded as part of the committed context c_i, so the stage becomes
deterministic relative to what was recorded: a later re-execution is
checked against the recorded draw, not a freshly drawn one.
"""

import requests

_ENDPOINT = "https://www.random.org/integers/"


def call(min_value: int = 1, max_value: int = 1_000_000) -> dict:
    """Draws one true-random integer from random.org.

    Returns {"output": int, "context": {...}}. The draw itself belongs in
    "context" rather than "output": per the protocol design, world-driven
    entropy is a committed input to the stage, not merely its result.
    """
    params = {
        "num": 1,
        "min": min_value,
        "max": max_value,
        "col": 1,
        "base": 10,
        "format": "plain",
        "rnd": "new",
    }
    response = requests.get(_ENDPOINT, params=params, timeout=30)
    response.raise_for_status()
    draw = int(response.text.strip())

    return {
        "output": draw,
        "context": {
            "source": "random.org",
            "endpoint": _ENDPOINT,
            "params": params,
            "drawn_value": draw,
        },
    }
