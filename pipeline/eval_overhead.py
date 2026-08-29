"""Experiment 1: overhead, redefined against this protocol's actual design
choice rather than a generic no-verify/logging/full split (see plan.md).

Three variants per stage call:
  (a) no_verification    -- raw stage execution only
  (b) optimistic_protocol -- stage + digest + anchor (this paper's design:
                              semantic check deferred to challenge-time)
  (c) eager_verification  -- (b) + immediately re-executing the stage and
                              semantic-comparing at commit time, simulating
                              what a non-optimistic design would cost

(b) vs (c) isolates exactly the cost Section 4.3's optimistic verification
claims to avoid; (a) vs (b) is the base commit-and-anchor overhead.

Small N by design: each (b)/(c) run anchors on-chain, and gas budget is
still limited pending a second faucet request (see plan.md).
"""

import json
import os
import time

import digest
import semantic_metric
import stage_llm
import stage_retriever
import stage_tool
from anchor import anchor_v2, chain_state
from config import DEPLOYER_ADDRESS

# Measured against AnchorRegistryV2, the contract Section 5.1 describes. The
# first version of this experiment ran against the three-digest registry,
# which timed a commit the paper no longer specifies: v2 writes two further
# fields and checks two further bindings per anchor.
RUN_ID = os.environ.get("RUN_ID") or time.strftime("%Y%m%dT%H%M%S")
TAU = 0.608
RETENTION_INTERVAL_S = 604800  # seven days, measured from ledger inclusion (see eval_adversarial.py)


def _commit_and_anchor(input_value, output_value, context_value, workflow_id,
                       model_pin="local") -> tuple[dict, float]:
    t0 = time.monotonic()
    input_digest = digest.digest(input_value)
    output_digest = digest.digest(output_value)
    context_digest = digest.digest(context_value)
    policy_digest = digest.policy_digest(
        semantic_metric.METRIC_ID, TAU, model_pin, RETENTION_INTERVAL_S
    )
    exec_id = digest.exec_id(f"{RUN_ID}/{workflow_id}", 0, input_digest)
    local_seq = chain_state()["last_seq"] + 1
    commitment_id = digest.commitment_id(DEPLOYER_ADDRESS, local_seq)
    receipt = anchor_v2(commitment_id, input_digest, output_digest, context_digest,
                        policy_digest, exec_id, local_seq=local_seq)
    elapsed = time.monotonic() - t0
    return receipt, elapsed


def run_llm_stage(question: str, i: int) -> dict:
    results = {}

    t0 = time.monotonic()
    r = stage_llm.call(question)
    results["no_verification"] = {"elapsed_s": time.monotonic() - t0}

    t0 = time.monotonic()
    r = stage_llm.call(question)
    _, anchor_elapsed = _commit_and_anchor(question, r["output"], r["context"],
                                           f"llm-opt-{i}", r.get("resolved_model", "unknown"))
    results["optimistic_protocol"] = {"elapsed_s": time.monotonic() - t0, "anchor_elapsed_s": anchor_elapsed}

    t0 = time.monotonic()
    r = stage_llm.call(question)
    _, anchor_elapsed = _commit_and_anchor(question, r["output"], r["context"],
                                           f"llm-eager-{i}", r.get("resolved_model", "unknown"))
    r2 = stage_llm.call(question)  # eager re-execution for semantic comparison
    results["eager_verification"] = {"elapsed_s": time.monotonic() - t0, "anchor_elapsed_s": anchor_elapsed}

    return results


def run_retriever_stage(question_record: dict, i: int) -> dict:
    """Same 3-variant structure as run_llm_stage. Retriever has a
    meaningful eager_verification variant: re-run + semantic-compare the
    retrieved title sets, unlike the tool stage below."""
    question = question_record["question"]
    paragraphs = question_record["paragraphs"]
    results = {}

    t0 = time.monotonic()
    r = stage_retriever.retrieve(question, paragraphs, top_k=2)
    results["no_verification"] = {"elapsed_s": time.monotonic() - t0}

    t0 = time.monotonic()
    r = stage_retriever.retrieve(question, paragraphs, top_k=2)
    _, anchor_elapsed = _commit_and_anchor(question, r["output"], r["context"], f"ret-opt-{i}")
    results["optimistic_protocol"] = {"elapsed_s": time.monotonic() - t0, "anchor_elapsed_s": anchor_elapsed}

    t0 = time.monotonic()
    r = stage_retriever.retrieve(question, paragraphs, top_k=2)
    _, anchor_elapsed = _commit_and_anchor(question, r["output"], r["context"], f"ret-eager-{i}")
    r2 = stage_retriever.retrieve(question, paragraphs, top_k=2)  # eager re-execution
    semantic_metric.similarity(" ".join(r["output"]), " ".join(r2["output"]))  # the comparison itself
    results["eager_verification"] = {"elapsed_s": time.monotonic() - t0, "anchor_elapsed_s": anchor_elapsed}

    return results


def run_tool_stage(i: int) -> dict:
    """Only 2 variants: no_verification and optimistic_protocol.
    eager_verification is not meaningful for a world-driven stage, a fresh
    random.org call draws new entropy, it cannot reproduce a prior draw to
    compare against, so there is nothing for an eager re-execution to
    check. Section 4.2's design verifies this stage type by checking the
    recorded entropy, not by re-execution comparison."""
    results = {}

    t0 = time.monotonic()
    stage_tool.call()
    results["no_verification"] = {"elapsed_s": time.monotonic() - t0}

    t0 = time.monotonic()
    r = stage_tool.call()
    _, anchor_elapsed = _commit_and_anchor({"min": 1, "max": 1_000_000}, r["output"],
                                           r["context"], f"tool-opt-{i}")
    results["optimistic_protocol"] = {"elapsed_s": time.monotonic() - t0, "anchor_elapsed_s": anchor_elapsed}

    return results


N = 15

if __name__ == "__main__":
    with open("data/questions_subset.json") as f:
        questions = json.load(f)[:N]

    llm_results, retriever_results, tool_results = {}, {}, {}
    failures = []
    for i, q in enumerate(questions):
        print(f"[{i + 1}/{N}] LLM: {q['question'][:55]}...", flush=True)
        try:
            llm_results[q["id"]] = run_llm_stage(q["question"], i)
        except Exception as e:
            print(f"    FAILED: {str(e)[:160]}", flush=True)
            failures.append({"stage": "LLM", "question": q["id"], "error": str(e)[:300]})
        print(f"[{i + 1}/{N}] Retriever: {q['question'][:55]}...", flush=True)
        try:
            retriever_results[q["id"]] = run_retriever_stage(q, i)
        except Exception as e:
            print(f"    FAILED: {str(e)[:160]}", flush=True)
            failures.append({"stage": "Retriever", "question": q["id"], "error": str(e)[:300]})

    for i in range(N):
        print(f"Tool stage call {i + 1}/{N}...", flush=True)
        try:
            tool_results[f"call_{i}"] = run_tool_stage(i)
        except Exception as e:
            print(f"    FAILED: {str(e)[:160]}", flush=True)
            failures.append({"stage": "Tool", "call": i, "error": str(e)[:300]})

    if failures:
        print(f"\n{len(failures)} stage run(s) failed and are excluded.")
        with open("data/eval_overhead_failures.json", "w") as f:
            json.dump(failures, f, indent=2)

    with open("data/eval_overhead_llm.json", "w") as f:
        json.dump(llm_results, f, indent=2)
    with open("data/eval_overhead_retriever.json", "w") as f:
        json.dump(retriever_results, f, indent=2)
    with open("data/eval_overhead_tool.json", "w") as f:
        json.dump(tool_results, f, indent=2)

    print("=== LLM ===")
    print(json.dumps(llm_results, indent=2))
    print("=== Retriever ===")
    print(json.dumps(retriever_results, indent=2))
    print("=== Tool ===")
    print(json.dumps(tool_results, indent=2))
