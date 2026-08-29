"""Content-addressed digests for commitments (Section 4.1 of the paper).

Digests are opaque bytes32 commitments chosen by the off-chain protocol;
AnchorRegistry never recomputes or verifies them, so any collision-resistant
hash is fine. sha256 keeps this independent of Solidity's keccak256.
"""

import hashlib
import json


def canonical_bytes(value) -> bytes:
    """Deterministic byte encoding for hashing.

    dict/list get canonical JSON (sorted keys, no whitespace ambiguity);
    str/bytes are hashed directly, so raw API response bodies can be
    digested without a JSON round-trip.
    """
    if isinstance(value, bytes):
        return value
    if isinstance(value, str):
        return value.encode("utf-8")
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def digest(value) -> str:
    """Returns 0x-prefixed 32-byte hex digest, ready for cast's bytes32 args."""
    return "0x" + hashlib.sha256(canonical_bytes(value)).hexdigest()


def commitment_id(recorder_address: str, local_seq: int) -> str:
    return digest(f"{recorder_address.lower()}:{local_seq}")


def policy_preimage(metric_id: str, tau: float, model_pin: str,
                    retention_interval_s: int) -> dict:
    """The predicate a later challenge must evaluate (Section 4.1).

    Returned as a value rather than hashed in place because a challenger
    needs the policy itself, not only proof that some policy was committed.
    The retained set of Section 4.4 includes this preimage for that reason.

    tau is formatted to a fixed 6 decimal places rather than carried as a
    float, so a verifier recomputing this digest in another language cannot
    land on a different byte string for the same threshold.

    Retention is an interval in seconds, not an absolute deadline. A
    commitment signed before a partition and anchored at the next contact
    window would otherwise carry a deadline that may already have passed by
    the time anyone can see the commitment; the effective deadline is ledger
    inclusion plus this interval.
    """
    return {
        "metric_id": metric_id,
        "tau": f"{tau:.6f}",
        "model_pin": model_pin,
        "retention_interval_s": retention_interval_s,
    }


def policy_digest(metric_id: str, tau: float, model_pin: str,
                  retention_interval_s: int) -> str:
    return digest(policy_preimage(metric_id, tau, model_pin, retention_interval_s))


def exec_id(workflow_id: str, stage_index: int, input_digest: str) -> str:
    """Canonical name for one stage execution (Section 3.4).

    Binds the claim to a position in a specific workflow run and to the input
    that position received, so two commitments about the same execution collide
    on chain instead of being accepted as two ordered claims.
    """
    return digest(f"{workflow_id}:{stage_index}:{input_digest}")
