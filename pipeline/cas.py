"""Content-addressed store for committed artifacts (Section 4.4).

Anchoring the retained set, the input, output, context, and policy digests,
fixes what was claimed but does nothing to keep the claimed bytes reachable,
and a challenge no one can answer is not a challenge. This is the local
stand-in for EDGChain-E's IPFS-backed store: same digest as digest.py, so a
stored artifact is addressed by exactly the value the ledger already holds.

The retention rule it supports lives in the protocol, not here: a recorder
that serves no preimage for a committed digest before its policy's retention
interval elapses, measured from ledger inclusion rather than an absolute
deadline, has a commitment the local diagnostic judges UNAVAILABLE with no
re-execution, which eval_adversarial records under the DIVERGED verdict
string.
"""

import os

import digest

_STORE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "cas")


class ArtifactUnavailable(Exception):
    """Raised when a committed digest has no retrievable preimage."""


def put(value) -> str:
    """Stores an artifact, returning the digest that addresses it."""
    os.makedirs(_STORE_DIR, exist_ok=True)
    key = digest.digest(value)
    with open(os.path.join(_STORE_DIR, key), "wb") as f:
        f.write(digest.canonical_bytes(value))
    return key


def get(key: str) -> bytes:
    """Retrieves an artifact by digest, verifying it hashes to what was asked for.

    The check is not paranoia about the local filesystem: it is the same check
    a challenger runs against bytes served by an untrusted recorder, which is
    the case this store stands in for.
    """
    path = os.path.join(_STORE_DIR, key)
    if not os.path.exists(path):
        raise ArtifactUnavailable(key)
    with open(path, "rb") as f:
        data = f.read()
    if digest.digest(data) != key:
        raise ArtifactUnavailable(key)
    return data


def withhold(key: str) -> bool:
    """Deletes an artifact, simulating a recorder that refuses to serve it.

    Used by the adversarial evaluation to exercise the retention rule.
    """
    path = os.path.join(_STORE_DIR, key)
    if os.path.exists(path):
        os.remove(path)
        return True
    return False
