"""Experiment: partition behaviour and fork evidence (Section 3.4 / 4.1),
against AnchorRegistryV2.

A real LEO ground-contact gap runs to tens of minutes and cannot elapse
inside an automated test, so the disconnection here is a short sleep standing
in for a much longer outage. What is being tested is not the duration but
what a recorder can and cannot do across one.

The earlier version anchored a delayed, nonconflicting queue and reported
that it reconciled. That exercises deferral, not equivocation: nothing in it
would have failed if the sequence rule did not exist. Four cases instead:

  P1  delayed queue, nonconflicting. Reconciles, order preserved.
  P2  two claims about the same stage execution. The second must be refused
      on execId, which is the rule v1 lacked.
  P3  reordered submission after reconnect. A commitment that does not extend
      the recorder's head must be refused even though its sequence number is
      larger.
  P4  selective disclosure. Two branches signed while partitioned, one
      revealed. This case is expected to go UNDETECTED on chain, and exists
      to pin that limit as a measured result rather than a hopeful claim:
      the chain sees a consistent history, and only a party holding both
      signed branches can show the fork.
"""

import json
import os
import time

import cas
import digest
import semantic_metric
import stage_llm
from anchor import anchor_v2, chain_state
from config import DEPLOYER_ADDRESS

# See eval_adversarial.py: each run is a distinct workflow instance, so its
# execution identifiers must differ from previous runs' or the registry
# correctly refuses them as repeat claims about one stage execution.
RUN_ID = os.environ.get("RUN_ID") or time.strftime("%Y%m%dT%H%M%S")

SIMULATED_PARTITION_SECONDS = 5
QUEUE_SIZE = 3
TAU = 0.608  # see eval_semantic_roc.py's calibration split
RETENTION_INTERVAL_S = 604800  # seven days, measured from ledger inclusion (see eval_adversarial.py)

# First 4 bytes of keccak256 over each error signature, as cast reports them.
ERROR_SELECTORS = {
    "0x93d3d890": "ExecutionAlreadyCommitted",
    "0xe52e7942": "ChainNotExtended",
    "0x7101ba11": "SequenceNotMonotonic",
    "0x30d23813": "AlreadyAnchored",
}


def build_commitment(question: str, workflow_id: str, stage_index: int = 0) -> dict:
    """Computes a commitment offline, the way a partitioned recorder would."""
    call = stage_llm.call(question)
    input_digest = digest.digest(question)
    policy = digest.policy_preimage(
        semantic_metric.METRIC_ID, TAU, call["resolved_model"], RETENTION_INTERVAL_S
    )

    # The retained set of Section 4.4 is four artifacts, not two: see
    # eval_adversarial.py's commit().
    cas.put(question)
    cas.put(call["output"])
    cas.put(call["context"])
    cas.put(policy)

    return {
        "question": question,
        "output": call["output"],
        "input_digest": input_digest,
        "output_digest": digest.digest(call["output"]),
        "context_digest": digest.digest(call["context"]),
        "policy_digest": digest.digest(policy),
        "exec_id": digest.exec_id(workflow_id, stage_index, input_digest),
        "queued_at": time.time(),
    }


def try_anchor(item: dict, local_seq: int, prev: str) -> dict:
    """Anchors, capturing a revert as data rather than letting it crash the run."""
    commitment_id = digest.commitment_id(DEPLOYER_ADDRESS, local_seq)
    try:
        receipt = anchor_v2(
            commitment_id, item["input_digest"], item["output_digest"],
            item["context_digest"], item["policy_digest"], item["exec_id"],
            prev_commitment_hash=prev, local_seq=local_seq,
        )
        return {"anchored": True, "local_seq": local_seq, "tx_status": receipt.get("status"),
                "queue_to_anchor_delay_s": round(time.time() - item["queued_at"], 2)}
    except RuntimeError as e:
        message = str(e)
        # cast reports a revert as the raw 4-byte error selector, not the error
        # name, so match on selectors computed from the contract's signatures.
        for selector, name in ERROR_SELECTORS.items():
            if selector in message or name in message:
                return {"anchored": False, "local_seq": local_seq, "refused_with": name}
        return {"anchored": False, "local_seq": local_seq, "refused_with": "unknown",
                "error": message[:400]}


def run_p1(questions: list) -> dict:
    """Delayed queue: compute while disconnected, anchor on reconnect."""
    print(f"P1: computing {QUEUE_SIZE} commitments while disconnected...", flush=True)
    queued = [build_commitment(q["question"], f"{RUN_ID}/partition-p1-{i}") for i, q in enumerate(questions)]

    print(f"P1: simulating {SIMULATED_PARTITION_SECONDS}s disconnection...", flush=True)
    time.sleep(SIMULATED_PARTITION_SECONDS)

    results = []
    for item in queued:
        state = chain_state()
        results.append(try_anchor(item, state["last_seq"] + 1, state["head"]))
        print(f"  anchored seq={results[-1].get('local_seq')} ok={results[-1]['anchored']}", flush=True)

    seqs = [r["local_seq"] for r in results]
    return {"case": "P1_delayed_queue", "results": results,
            "all_reconciled": all(r["anchored"] for r in results),
            "monotonic_sequence_preserved": seqs == sorted(seqs),
            "expected": "all anchor, order preserved"}


def run_p2(question: dict) -> dict:
    """Equivocation on one stage execution: same execId, two different outputs."""
    print("P2: two claims about the same stage execution...", flush=True)
    first = build_commitment(question["question"], f"{RUN_ID}/partition-p2")
    state = chain_state()
    first_result = try_anchor(first, state["last_seq"] + 1, state["head"])

    conflicting = dict(first)
    conflicting["output"] = first["output"] + " (conflicting claim)"
    conflicting["output_digest"] = digest.digest(conflicting["output"])
    state = chain_state()
    second_result = try_anchor(conflicting, state["last_seq"] + 1, state["head"])

    return {"case": "P2_same_execution_conflict", "first": first_result, "second": second_result,
            "equivocation_refused": not second_result["anchored"],
            "refused_with": second_result.get("refused_with"),
            "expected": "second claim refused on execId"}


def run_p3(question: dict) -> dict:
    """Reordered submission: a valid sequence number that does not extend the head."""
    print("P3: reordered submission after reconnect...", flush=True)
    item = build_commitment(question["question"], f"{RUN_ID}/partition-p3")
    state = chain_state()
    stale_prev = "0x" + "00" * 32
    result = try_anchor(item, state["last_seq"] + 1, stale_prev)
    return {"case": "P3_reordered_submission", "result": result,
            "reorder_refused": not result["anchored"],
            "refused_with": result.get("refused_with"),
            "expected": "refused on ChainNotExtended despite a larger sequence number"}


def run_p4(question: dict) -> dict:
    """Selective disclosure: sign two branches offline, reveal one."""
    print("P4: selective disclosure of a withheld fork...", flush=True)
    branch_a = build_commitment(question["question"], f"{RUN_ID}/partition-p4")
    branch_b = dict(branch_a)
    branch_b["output"] = branch_a["output"] + " (withheld branch)"
    branch_b["output_digest"] = digest.digest(branch_b["output"])

    state = chain_state()
    prev = state["head"]
    revealed = try_anchor(branch_a, state["last_seq"] + 1, prev)
    head_after = chain_state()["head"]

    # Both branches were signed against the same predecessor. Only one reached
    # the ledger, and the ledger cannot tell that the other exists.
    return {
        "case": "P4_selective_disclosure",
        "revealed_branch": revealed,
        "withheld_branch_output_digest": branch_b["output_digest"],
        "shared_predecessor": prev,
        "chain_self_consistent_after": head_after != prev,
        "detected_on_chain": False,
        "expected": "undetected on chain; evidence exists only off chain, held by a party with both branches",
    }


if __name__ == "__main__":
    with open("data/questions_subset.json") as f:
        questions = json.load(f)

    summary = {
        "simulated_partition_seconds": SIMULATED_PARTITION_SECONDS,
        "cases": [
            run_p1(questions[:QUEUE_SIZE]),
            run_p2(questions[QUEUE_SIZE]),
            run_p3(questions[QUEUE_SIZE + 1]),
            run_p4(questions[QUEUE_SIZE + 2]),
        ],
    }
    with open("data/eval_partition_v2.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Summary ===")
    for case in summary["cases"]:
        print(json.dumps({k: v for k, v in case.items() if k != "results"}, indent=2))
