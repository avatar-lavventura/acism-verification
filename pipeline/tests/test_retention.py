"""Tests for the retained set (Section 4.5) and the retention interval.

Two things are being pinned. First, the policy is now committed as an
interval, so a deferred anchor cannot inherit an already-expired deadline.
Second, the retained set is four artifacts rather than two: a challenge
needs the input and the policy preimage as much as it needs the output.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import digest


def test_policy_preimage_carries_a_retention_interval_not_a_deadline():
    preimage = digest.policy_preimage("cosine-distance", 0.608, "claude-sonnet-5", 86400)
    assert "retention_interval_s" in preimage
    assert "retention_deadline" not in preimage
    assert preimage["retention_interval_s"] == 86400


def test_policy_preimage_pins_tau_at_fixed_precision():
    preimage = digest.policy_preimage("cosine-distance", 0.608, "claude-sonnet-5", 86400)
    assert preimage["tau"] == "0.608000", "a float would not round-trip across languages"


def test_policy_digest_is_the_digest_of_its_preimage():
    args = ("cosine-distance", 0.608, "claude-sonnet-5", 86400)
    assert digest.policy_digest(*args) == digest.digest(digest.policy_preimage(*args))


def test_policy_digest_separates_different_intervals():
    a = digest.policy_digest("cosine-distance", 0.608, "claude-sonnet-5", 86400)
    b = digest.policy_digest("cosine-distance", 0.608, "claude-sonnet-5", 172800)
    assert a != b


import json

import cas


@pytest.fixture
def stored():
    """Puts the four artifacts of one commitment into the store."""
    payload = {
        "input": "Which town has the larger population?",
        "output": "Ashland, with a population of 5,893.",
        "context": {"resolved_model": "claude-sonnet-5", "seed": None},
        "policy": digest.policy_preimage("cosine-distance", 0.608, "claude-sonnet-5", 604800),
    }
    keys = {name: cas.put(value) for name, value in payload.items()}
    yield payload, keys
    for key in keys.values():
        cas.withhold(key)


def test_every_retained_artifact_is_addressed_by_its_committed_digest(stored):
    payload, keys = stored
    for name, key in keys.items():
        assert key == digest.digest(payload[name])
        assert cas.get(key) == digest.canonical_bytes(payload[name])


def test_a_withheld_input_is_as_unavailable_as_a_withheld_output(stored):
    _, keys = stored
    cas.withhold(keys["input"])
    with pytest.raises(cas.ArtifactUnavailable):
        cas.get(keys["input"])
    cas.get(keys["output"])  # the others are untouched


def test_a_withheld_policy_leaves_the_challenge_unable_to_name_its_predicate(stored):
    _, keys = stored
    cas.withhold(keys["policy"])
    with pytest.raises(cas.ArtifactUnavailable):
        cas.get(keys["policy"])


def test_challenge_reports_which_artifact_was_withheld(monkeypatch, stored):
    import eval_adversarial

    payload, keys = stored
    commitment = {
        "input_digest": keys["input"],
        "output_digest": keys["output"],
        "context_digest": keys["context"],
        "policy_digest": keys["policy"],
    }

    monkeypatch.setattr(
        eval_adversarial.stage_llm, "call",
        lambda *a, **kw: pytest.fail("challenge must not re-execute when an artifact is missing"),
    )

    for target in ("input", "output", "context", "policy"):
        key = keys[target]
        blob = cas.get(key)
        cas.withhold(key)
        result = eval_adversarial.challenge(payload["output"], payload["input"], commitment)
        assert result["artifacts_available"] is False
        assert result["withheld_artifact"] == target
        for verdict in result["verdicts"].values():
            assert verdict["verdict"] == "DIVERGED"
        cas.put(json.loads(blob) if target in ("context", "policy") else blob.decode())
