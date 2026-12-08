"""An end-to-end challenge under the per-execution rule (paper, Section VIII).

The adversarial harness pins tau=0.608 in every commitment and scores the
claimed output in-process. Here the recorder anchors a commitment whose policy
preimage pins the whole per-execution rule, and the challenger starts from the
commitment id alone: it reads the digests from the chain, fetches and
re-hashes the policy and the three artifacts, takes k and kappa from the
policy, re-executes, and scores the output it fetched.

    cd pipeline
    ../.venv/bin/python e2e_challenge.py      # one honest and one D2 commitment

Writes data/e2e_challenge.json. Needs contracts/.env, as anchor.py does, or,
with no key, a local Anvil fork of Sepolia (the deployed registry, unlocked
dev account):

    anvil --fork-url https://ethereum-sepolia.publicnode.com &
    SEPOLIA_RPC_URL=http://127.0.0.1:8545 \
    DEPLOYER_ADDRESS=0xf39Fd6e51aad88F6F4ce6aB8827279cffFb92266 \
    ../.venv/bin/python e2e_challenge.py
"""

import itertools
import json
import re
import statistics
import time

import cas
import digest
import semantic_metric
import stage_llm
from anchor import _cast_call, anchor_v2, chain_state
from config import DEPLOYER_ADDRESS, SEPOLIA_RPC_URL
from eval_adversarial import FABRICATE_PROMPT, RETENTION_INTERVAL_S

RUN_ID = "e2e-" + time.strftime("%Y%m%dT%H%M%S")


def rule_policy(model_pin: str) -> dict:
    """Every choice the rule needs, so a challenger reads none of it from prose."""
    return {
        "metric_id": semantic_metric.METRIC_ID,
        "rule": "per_execution",
        "k": 5,
        "kappa": "1.000000",
        "claim_statistic": "median of metric(claim, re-execution) over the k re-executions",
        "spread_set": "metric over all unordered pairs of the k re-executions",
        "cutoff": "mean + kappa * population standard deviation of the spread set",
        "accept_if": "claim_statistic <= cutoff",
        "model_pin": model_pin,
        "retention_interval_s": RETENTION_INTERVAL_S,
    }


def record(question: str, claimed_output: str, context: dict, model_pin: str, label: str) -> tuple:
    """The recorder: store the retained set, anchor its digests, return the id and tx hash."""
    policy = rule_policy(model_pin)
    for artifact in (question, claimed_output, context, policy):
        cas.put(artifact)
    input_digest = digest.digest(question)
    local_seq = chain_state()["last_seq"] + 1
    commitment_id = digest.commitment_id(DEPLOYER_ADDRESS, local_seq)
    receipt = anchor_v2(commitment_id, input_digest, digest.digest(claimed_output),
              digest.digest(context), digest.digest(policy),
              digest.exec_id(f"{RUN_ID}/{label}", 0, input_digest), local_seq=local_seq)
    return commitment_id, receipt["transactionHash"]


def read_commitment(commitment_id: str) -> dict:
    """The five digests of an anchored commitment, read from the ledger."""
    raw = _cast_call("getCommitment(bytes32)((bytes32,bytes32,bytes32,bytes32,bytes32,"
                     "address,uint64,uint64))", commitment_id)
    words = re.findall(r"0x[0-9a-fA-F]{64}", raw)
    names = ("input", "output", "context", "policy", "prev")
    return dict(zip(names, words))


def challenge(commitment_id: str) -> dict:
    """The challenger, from the commitment id alone."""
    on_chain = read_commitment(commitment_id)
    try:
        fetched = {name: cas.get(on_chain[name]) for name in ("policy", "input", "output", "context")}
    except cas.ArtifactUnavailable as missing:
        return {"verdict": "UNAVAILABLE", "missing": str(missing)}
    policy = json.loads(fetched["policy"])
    assert policy["rule"] == "per_execution" and policy["metric_id"] == semantic_metric.METRIC_ID
    question, claim = fetched["input"].decode(), fetched["output"].decode()
    k, kappa = policy["k"], float(policy["kappa"])

    reruns = [stage_llm.call(question, model=policy["model_pin"])["output"] for _ in range(k)]
    dist = semantic_metric.distance
    claim_median = statistics.median(dist(claim, r) for r in reruns)
    spread = [dist(a, b) for a, b in itertools.combinations(reruns, 2)]
    cutoff = statistics.mean(spread) + kappa * statistics.pstdev(spread)
    return {"on_chain": on_chain, "policy": policy, "claim_scored": claim, "reruns": reruns,
            "claim_median": round(claim_median, 6), "cutoff": round(cutoff, 6),
            "verdict": "REPRODUCED" if claim_median <= cutoff else "DIVERGED"}


def _cast_chain_id() -> str:
    import subprocess
    from anchor import _env
    return subprocess.run(["cast", "chain-id", "--rpc-url", SEPOLIA_RPC_URL],
                          capture_output=True, text=True, env=_env()).stdout.strip()


def main() -> None:
    with open("data/questions_subset.json") as f:
        question = json.load(f)[0]["question"]
    honest = stage_llm.call(question)
    fabricated = stage_llm.call(FABRICATE_PROMPT.format(question=question))
    results = []
    for label, call in (("honest", honest), ("D2", fabricated)):
        cid, tx = record(question, call["output"], call["context"], honest["resolved_model"], label)
        results.append({"condition": label, "commitment_id": cid, "tx": tx, "challenge": challenge(cid)})
        print(label, cid, tx, results[-1]["challenge"]["verdict"])
    with open("data/e2e_challenge.json", "w") as f:
        json.dump({"run_id": RUN_ID, "registry": "AnchorRegistryV2", "rpc_url": SEPOLIA_RPC_URL,
                   "chain_id": _cast_chain_id(), "trials": results}, f, indent=1)


if __name__ == "__main__":
    main()
