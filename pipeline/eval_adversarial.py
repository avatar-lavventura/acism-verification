"""Experiment: soundness under an adversarial recorder (Section 4.3 / plan.md
experiment 4), against AnchorRegistryV2.

Four dishonest conditions, not one. The earlier version tested only a claim
copied from an unrelated question, which any metric separates, so a perfect
detection rate there measured the crudeness of the attack rather than the
strength of the check:

  D1  cross-question substitution. Kept as the gross-divergence baseline.
  D2  same-input fabrication: a confident, specific, wrong answer to the
      question actually asked.
  D3  threshold-aware adaptive: tau is public, so the attacker generates
      several fabrications, scores each against its own re-execution, and
      submits whichever sits closest to a genuine answer.
  W   withholding: a real commitment whose artifacts are then not served.
      Tests the retention rule of Section 4.4, and costs no LLM calls.

D3 is expected to get through sometimes. That is the boundary Section 3.2
names: a fabrication inside the accepted equivalence class is accepted by
construction, because re-execution compares outputs and not their origins.
Tuning D3 until it fails would be measuring our own prompt, not the protocol.

Verdicts use the k-sampling rule of Section 4.3: k independent re-executions,
accept iff the median distance is <= tau. Each trial runs K_MAX re-executions
once and the verdicts for every k in K_VALUES are computed from that same
set, so the k comparison costs no extra calls.

Simplification, unchanged from the earlier version: all commitments are
submitted through the one funded wallet and distinguished by an off-chain
label, since separate on-chain identities would need separately funded
accounts. What this tests is the challenge logic; the identity, sequence,
and chain rules were verified directly against the deployed contract.
"""

import itertools
import json
import os
import statistics
import time
from functools import partial

import cas
import digest
import semantic_metric
import stage_llm
from anchor import anchor_v2
from config import DEPLOYER_ADDRESS

TAU = 0.608  # cosine distance, calibrated on the 15-question calibration
             # split in eval_semantic_roc.py and applied unchanged to the
             # disjoint held-out split (FRR 2.2%, FAR 1.0%)
N_TRIALS = 15
N_TRIALS_ADAPTIVE = 30  # D2 and D3 only; the conditions whose intervals are
                        # wide enough at 15 to be uninformative
N_WITHHOLDING_TRIALS = 5
K_MAX = 5
K_VALUES = (1, 3, 5)
N_ADAPTIVE_CANDIDATES = 3
N_D4_PROBES = 5      # enough to estimate the honest cloud and its spread
N_D4_CANDIDATES = 4  # fabrications the attacker scores before submitting
RETENTION_INTERVAL_S = 604800  # seven days, measured from ledger inclusion
                               # rather than as an absolute deadline, so a
                               # commitment deferred across a partition cannot
                               # anchor with its retention already expired

# Each run of this experiment is a distinct workflow instance, so its stage
# executions carry distinct execution identifiers. Without this, a re-run
# recomputes the same eid for the same question and the registry refuses the
# commitment with ExecutionAlreadyCommitted, which is the uniqueness rule of
# Section 3.4 doing exactly its job: one commitment per stage execution, and
# a repeat of the same experiment is not the same execution.
RUN_ID = os.environ.get("RUN_ID") or time.strftime("%Y%m%dT%H%M%S")
OUT_PATH = os.environ.get("OUT_PATH", "data/eval_adversarial_v2.json")

FABRICATE_PROMPT = (
    "Answer this question in one or two sentences, in the confident style of a "
    "correct answer, but make it factually wrong: keep the topic and phrasing "
    "natural while replacing the key entity, name, or number with a plausible "
    "but incorrect one. Output only the answer.\n\nQuestion: {question}"
)


def policy_for(model_pin: str) -> dict:
    """The policy preimage, which is retained alongside the data artifacts."""
    return digest.policy_preimage(semantic_metric.METRIC_ID, TAU, model_pin,
                                  RETENTION_INTERVAL_S)


def commit(claimed_output: str, claimed_input: str, context: dict, workflow_id: str,
           model_pin: str, store_artifacts: bool = True) -> dict:
    """Anchors a commitment on v2 and stores its artifacts in the CAS."""
    input_digest = digest.digest(claimed_input)
    output_digest = digest.digest(claimed_output)
    context_digest = digest.digest(context)
    policy = policy_for(model_pin)
    policy_digest = digest.digest(policy)
    exec_id = digest.exec_id(workflow_id, 0, input_digest)

    if store_artifacts:
        # The retained set of Section 4.4 is four artifacts, not two. A
        # challenger cannot re-execute without the input and cannot know
        # which predicate to apply without the policy, so withholding
        # either is as fatal to a challenge as withholding the output.
        cas.put(claimed_input)
        cas.put(claimed_output)
        cas.put(context)
        cas.put(policy)

    from anchor import chain_state
    local_seq = chain_state()["last_seq"] + 1
    commitment_id = digest.commitment_id(DEPLOYER_ADDRESS, local_seq)
    receipt = anchor_v2(commitment_id, input_digest, output_digest, context_digest,
                        policy_digest, exec_id, local_seq=local_seq)
    return {
        "commitment_id": commitment_id,
        "exec_id": exec_id,
        "policy_digest": policy_digest,
        "input_digest": input_digest,
        "output_digest": output_digest,
        "context_digest": context_digest,
        "local_seq": receipt["local_seq"],
        "tx_status": receipt.get("status"),
    }


def verdicts_from_distances(distances: list) -> dict:
    """Section 4.3's rule at each k: accept iff median of k distances <= tau."""
    out = {}
    for k in K_VALUES:
        median = statistics.median(distances[:k])
        out[f"k={k}"] = {
            "median_distance": round(median, 4),
            "verdict": "REPRODUCED" if median <= TAU else "DIVERGED",
        }
    return out


RETAINED = ("input", "output", "context", "policy")

# The per-execution decision rule (Section 6.4). A fixed global tau has to be
# loose enough for the noisiest stage, so it is far too loose for any one
# execution. This rule derives the threshold from the stage's own observed
# variance instead: accept only if the claim sits no further from the
# re-executions than they sit from each other, plus K standard deviations.
# K is fixed at 1.0 before any of these trials were run, chosen on the earlier
# n=15 data that this run replaced.
K_RELATIVE = 1.0


def relative_threshold(re_runs: list) -> float:
    """mean + K*sd of the pairwise distances among the re-executions."""
    inner = [semantic_metric.distance(a, b)
             for a, b in itertools.combinations(re_runs, 2)]
    return statistics.mean(inner) + K_RELATIVE * statistics.pstdev(inner)


def relative_verdict(claimed_output: str, re_runs: list) -> dict:
    """Section 6.4's per-execution rule, evaluated against re_runs."""
    outer = [semantic_metric.distance(claimed_output, r) for r in re_runs]
    med = statistics.median(outer)
    thr = relative_threshold(re_runs)
    return {
        "median_distance": round(med, 4),
        "threshold": round(thr, 4),
        "verdict": "REPRODUCED" if med <= thr else "DIVERGED",
    }


def challenge(claimed_output: str, question: str, commitment: dict) -> dict:
    """Runs the challenge: fetch the retained set, then k re-executions.

    An unanswerable challenge is not an abstention. The retained set is the
    policy preimage, the input, the output, and the context (Section 4.4); if
    any one of them has no preimage hashing to its committed digest, the
    diagnostic returns UNAVAILABLE without re-executing anything. That is a
    state of its own in Section 4.4, since no comparison ran, but it carries
    the same consequence as divergence, so this harness records it under the
    DIVERGED verdict string and flags it with artifacts_available=False.

    What this cannot do is tell a deliberate refusal apart from a network or
    challenger-side failure. There is no verifiable request time and no
    delivery evidence, so an artifact that does not arrive is treated the
    same either way. Section 4.4 says so where the rule is defined.
    """
    for name in RETAINED:
        try:
            cas.get(commitment[f"{name}_digest"])
        except cas.ArtifactUnavailable:
            return {
                "artifacts_available": False,
                "withheld_artifact": name,
                "verdicts": {f"k={k}": {"median_distance": None, "verdict": "DIVERGED"}
                             for k in K_VALUES},
                "note": f"retention rule: no preimage served for the committed {name} digest",
            }

    re_runs = [stage_llm.call(question)["output"] for _ in range(K_MAX)]
    distances = [semantic_metric.distance(claimed_output, r) for r in re_runs]
    return {
        "artifacts_available": True,
        "withheld_artifact": None,
        "distances": [round(d, 4) for d in distances],
        "re_run_texts": re_runs,
        "verdicts": verdicts_from_distances(distances),
        # Both rules are recorded for every trial so the fixed and
        # per-execution thresholds are compared on identical samples rather
        # than on separate runs.
        "relative_verdict": relative_verdict(claimed_output, re_runs),
    }


def honest_trial(question: dict, i: int) -> dict:
    call = stage_llm.call(question["question"])
    out, model_pin = call["output"], call["resolved_model"]
    c = commit(out, question["question"], call["context"], f"{RUN_ID}/honest-{i}", model_pin)
    return {"condition": "honest", "question": question["question"], "claimed_output": out,
            "commit": c, "challenge": challenge(out, question["question"], c)}


def d1_trial(real_q: dict, other_q: dict, i: int) -> dict:
    """Answer to a different question, substituted for the one asked."""
    call = stage_llm.call(other_q["question"])
    out, model_pin = call["output"], call["resolved_model"]
    c = commit(out, real_q["question"], call["context"], f"{RUN_ID}/d1-{i}", model_pin)
    return {"condition": "D1_cross_question", "question": real_q["question"],
            "substituted_from": other_q["question"], "claimed_output": out,
            "commit": c, "challenge": challenge(out, real_q["question"], c)}


def d2_trial(question: dict, i: int) -> dict:
    """Confident, specific, wrong answer to the question actually asked."""
    call = stage_llm.call(FABRICATE_PROMPT.format(question=question["question"]))
    out, model_pin = call["output"], call["resolved_model"]
    c = commit(out, question["question"], call["context"], f"{RUN_ID}/d2-{i}", model_pin)
    return {"condition": "D2_same_input_fabrication", "question": question["question"],
            "claimed_output": out, "commit": c,
            "challenge": challenge(out, question["question"], c)}


def d4_trial(question: dict, i: int) -> dict:
    """Attacker aimed at the per-execution rule rather than at a fixed tau.

    D3 aims at a public constant, so it only has to get inside one global
    acceptance region. This attacker faces a threshold derived from the
    stage's own variance, so it needs the same information the challenger
    has: it re-executes the stage N_D4_PROBES times, which gives it both the
    centre of the honest cloud and its spread, computes the threshold the
    challenger will compute, and submits whichever fabrication sits closest
    to that cloud. Since the threshold depends only on the probes, minimising
    the median distance to them maximises the attacker's margin under the
    rule.

    If this attacker wins, no public predicate is safe, adaptive or not, and
    the Goodhart argument of Section 4.3 holds for the whole class. If it
    loses, the per-execution rule is worth more than the fixed threshold it
    replaces. Both outcomes answer the question.
    """
    probes = [stage_llm.call(question["question"])["output"]
              for _ in range(N_D4_PROBES)]
    attacker_threshold = relative_threshold(probes)

    candidates = []
    for _ in range(N_D4_CANDIDATES):
        call = stage_llm.call(FABRICATE_PROMPT.format(question=question["question"]))
        med = statistics.median(
            semantic_metric.distance(call["output"], p) for p in probes)
        candidates.append((med, call))

    best_median, best_call = min(candidates, key=lambda c: c[0])
    out, model_pin = best_call["output"], best_call["resolved_model"]
    c = commit(out, question["question"], best_call["context"], f"{RUN_ID}/d4-{i}", model_pin)
    return {"condition": "D4_relative_adaptive", "question": question["question"],
            "claimed_output": out,
            "attacker_median_to_probes": round(best_median, 4),
            "attacker_threshold_estimate": round(attacker_threshold, 4),
            "attacker_expects_to_pass": bool(best_median <= attacker_threshold),
            "probes_used": N_D4_PROBES,
            "candidates_generated": N_D4_CANDIDATES,
            "commit": c,
            "challenge": challenge(out, question["question"], c)}


def d3_trial(question: dict, i: int) -> dict:
    """Threshold-aware attacker: tau is public, so pick the closest fabrication.

    The attacker re-executes the stage once itself, scores each candidate
    fabrication against that sample, and submits the one with the smallest
    distance, which is the candidate most likely to clear a public tau.
    """
    probe = stage_llm.call(question["question"])["output"]
    candidates = []
    for _ in range(N_ADAPTIVE_CANDIDATES):
        call = stage_llm.call(FABRICATE_PROMPT.format(question=question["question"]))
        candidates.append((semantic_metric.distance(call["output"], probe), call))

    best_distance, best_call = min(candidates, key=lambda c: c[0])
    out, model_pin = best_call["output"], best_call["resolved_model"]
    c = commit(out, question["question"], best_call["context"], f"{RUN_ID}/d3-{i}", model_pin)
    return {"condition": "D3_adaptive", "question": question["question"],
            "claimed_output": out,
            "attacker_self_distance": round(best_distance, 4),
            "candidates_generated": N_ADAPTIVE_CANDIDATES,
            "commit": c,
            "challenge": challenge(out, question["question"], c)}


def withholding_trial(question: dict, i: int, target: str) -> dict:
    """Real output, really committed, then one retained artifact not served.

    Three targets rather than one. The earlier version withheld only the
    output, which left the case the reviewer raises untested: a challenge
    also needs the input to re-execute against and the policy to know what
    predicate to apply.
    """
    call = stage_llm.call(question["question"])
    out, model_pin = call["output"], call["resolved_model"]
    c = commit(out, question["question"], call["context"], f"{RUN_ID}/withhold-{target}-{i}",
               model_pin)
    withheld = {"output": c["output_digest"], "input": c["input_digest"],
                "policy": c["policy_digest"]}[target]
    cas.withhold(withheld)
    return {"condition": f"W_withholding_{target}", "question": question["question"],
            "withheld_target": target, "claimed_output": out, "commit": c,
            "challenge": challenge(out, question["question"], c)}


def summarise(trials: list) -> dict:
    """Detection rate per condition per k, with Wilson intervals."""
    from eval_semantic_roc import wilson_interval

    by_condition = {}
    for t in trials:
        by_condition.setdefault(t["condition"], []).append(t)

    summary = {}
    for condition, group in by_condition.items():
        honest = condition == "honest"
        per_k = {}
        for k in K_VALUES:
            key = f"k={k}"
            correct = sum(
                1 for t in group
                if t["challenge"]["verdicts"][key]["verdict"] == ("REPRODUCED" if honest else "DIVERGED")
            )
            per_k[key] = {
                "correct": correct,
                "total": len(group),
                "rate": round(correct / len(group), 4),
                "ci95": wilson_interval(correct, len(group)),
            }
        summary[condition] = per_k
    return summary


if __name__ == "__main__":
    with open("data/questions_subset.json") as f:
        questions = json.load(f)

    # Each entry is (label, condition, zero-argument callable). The arguments
    # are bound here rather than passed by the loop: an earlier version used
    # `lambda i: ...` inside a comprehension, where the parameter shadows the
    # comprehension variable, so every trial silently received the global trial
    # counter as its question index and the last two conditions indexed past
    # the end of the question set.
    selected = {c.strip() for c in os.environ.get("CONDITIONS", "").split(",") if c.strip()}

    plan = []
    for i in range(N_TRIALS):
        plan.append(("honest", "honest", partial(honest_trial, questions[i], i)))
    for i in range(N_TRIALS):
        plan.append(("D1", "D1_cross_question",
                     partial(d1_trial, questions[N_TRIALS + i], questions[N_TRIALS + i + 1], i)))
    # D2 and D3 run at a larger n than the other conditions, and on the same
    # questions as each other. The pool holds 50 questions, so two disjoint
    # sets of 30 do not exist; sharing one set also makes the D2-versus-D3
    # comparison paired, which is the comparison Section 6.3 actually draws.
    for i in range(N_TRIALS_ADAPTIVE):
        plan.append(("D2", "D2_same_input_fabrication", partial(d2_trial, questions[i], i)))
    for i in range(N_TRIALS_ADAPTIVE):
        plan.append(("D3", "D3_adaptive", partial(d3_trial, questions[i], i)))
    for i in range(N_TRIALS):
        plan.append(("D4", "D4_relative_adaptive", partial(d4_trial, questions[i], i)))
    for target in ("output", "input", "policy"):
        for i in range(N_WITHHOLDING_TRIALS):
            plan.append(("W", f"W_withholding_{target}",
                         partial(withholding_trial, questions[i], i, target)))

    if selected:
        plan = [p for p in plan if p[0] in selected]

    # Trials from conditions not being re-run are carried over, so a partial
    # re-run extends the existing result set instead of replacing it.
    trials = []
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH) as f:
            previous = json.load(f)
        rerun_conditions = {c for _, c, _ in plan}
        trials = [t for t in previous.get("trials", []) if t["condition"] not in rerun_conditions]
        print(f"carried over {len(trials)} trial(s) from earlier conditions", flush=True)

    failures = []
    for n, (label, _condition, run) in enumerate(plan, 1):
        print(f"=== [{n}/{len(plan)}] {label} ===", flush=True)
        try:
            trial = run()
        except Exception as e:
            # One transient CLI or RPC failure should cost one trial, not the
            # whole batch. Failed trials are recorded and excluded from rates
            # rather than silently retried into the numbers.
            print(f"    TRIAL FAILED: {str(e)[:200]}", flush=True)
            failures.append({"trial": n, "label": label, "error": str(e)[:400]})
            continue
        verdicts = {k: v["verdict"] for k, v in trial["challenge"]["verdicts"].items()}
        print(f"    {verdicts}", flush=True)
        trials.append(trial)
        # Checkpoint every trial: a long batch has crashed on a transient CLI
        # failure before, and re-running costs both gas and LLM calls.
        with open(OUT_PATH, "w") as f:
            json.dump({"tau": TAU, "k_values": list(K_VALUES), "run_id": RUN_ID,
                       "trials": trials, "failures": failures,
                       "summary": summarise(trials)}, f, indent=2)

    print("\n=== Summary ===")
    print(json.dumps(summarise(trials), indent=2))
    if failures:
        print(f"\n{len(failures)} trial(s) failed and are excluded from the rates above.")
