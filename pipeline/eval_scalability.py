"""Experiment: scalability (plan.md experiment 2). Chains the same stage
pattern to different lengths and measures total overhead vs. length.

Uses the tool stage (near-instant HTTP call, no LLM API latency) rather
than the LLM stage: Section 6.1 already showed anchor cost dominates
regardless of stage type, so this isolates the anchoring mechanism's own
scaling behavior from LLM latency variance, and keeps the sweep affordable
on both gas and wall-clock time.
"""

import json
import time

import digest
import stage_tool
from anchor import anchor, _next_local_seq
from config import DEPLOYER_ADDRESS

LENGTHS = [3, 10, 30]


def run_chain(length: int, with_anchor: bool) -> float:
    t0 = time.monotonic()
    for _ in range(length):
        r = stage_tool.call()
        if with_anchor:
            input_digest = digest.digest({"min": 1, "max": 1_000_000})
            output_digest = digest.digest(r["output"])
            context_digest = digest.digest(r["context"])
            local_seq = _next_local_seq()
            commitment_id = digest.commitment_id(DEPLOYER_ADDRESS, local_seq)
            anchor(commitment_id, input_digest, output_digest, context_digest, local_seq)
    return time.monotonic() - t0


if __name__ == "__main__":
    results = {}
    for length in LENGTHS:
        print(f"Chain length {length}, no_verification...")
        no_verif = run_chain(length, with_anchor=False)
        print(f"Chain length {length}, optimistic_protocol...")
        optimistic = run_chain(length, with_anchor=True)
        results[length] = {
            "no_verification_total_s": no_verif,
            "optimistic_total_s": optimistic,
            "optimistic_per_stage_s": optimistic / length,
        }
        print(results[length])

    with open("data/eval_scalability.json", "w") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2))
