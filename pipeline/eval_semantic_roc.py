"""Experiment: semantic-threshold calibration and held-out validation
(Section 4.2 / plan.md experiment 3). No on-chain anchoring: this calibrates
the metric itself.

Repeated real Claude calls on one question give "same" pairs (genuine
reproduction); answers to different questions give "divergent" pairs
(standing in for a wrong or tampered response). Every pair is scored with the
committed metric, the cosine *distance* of semantic_metric.distance, so the
decision rule is metric <= tau exactly as Section 3.2 states it.

Threshold selection and threshold evaluation use disjoint question sets. The
earlier version of this experiment swept tau over the same pairs it then
reported accuracy on, which measures how well a threshold fits data it was
chosen from and says nothing about the next question. Questions are split
first; cross-question pairs are built inside each split, never across it, so
no held-out response is compared against a calibration response.

Outputs are cached in data/roc_outputs.json. Re-running does not re-call the
LLM for questions already collected.
"""

import itertools
import json
import math
import os

import semantic_metric
import stage_llm

N_CALIBRATION = 15
N_HELD_OUT = 15
REPEATS_PER_QUESTION = 3

_CACHE_PATH = "data/roc_outputs.json"


def wilson_interval(successes: int, total: int, z: float = 1.96) -> list:
    """95% Wilson score interval.

    At N=15 a result of 15/15 is not evidence of a zero error rate, and the
    normal approximation puts a zero-width interval there. Wilson does not.
    """
    if total == 0:
        return [0.0, 1.0]
    p = successes / total
    denom = 1 + z**2 / total
    centre = (p + z**2 / (2 * total)) / denom
    margin = z * math.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denom
    return [round(max(0.0, centre - margin), 4), round(min(1.0, centre + margin), 4)]


def _load_cache() -> dict:
    """Cached outputs from runs under the current pinned stage configuration.

    Responses collected before stage_llm pinned its system prompt are not
    reused. They were produced under whatever configuration the invoking
    machine happened to carry, and several of them are dominated by CLI
    commentary rather than by an answer, so pooling them with pinned-prompt
    responses would measure a mix of two different stages.
    """
    if os.path.exists(_CACHE_PATH):
        with open(_CACHE_PATH) as f:
            return json.load(f)
    return {}


def collect_outputs(questions: list[dict], cache: dict) -> dict:
    for q in questions:
        have = cache.get(q["id"], [])
        if len(have) >= REPEATS_PER_QUESTION:
            continue
        print(f"Calling LLM {REPEATS_PER_QUESTION - len(have)}x for: {q['question'][:60]}...")
        while len(have) < REPEATS_PER_QUESTION:
            have.append(stage_llm.call(q["question"])["output"])
        cache[q["id"]] = have
        with open(_CACHE_PATH, "w") as f:
            json.dump(cache, f, indent=2)
    return cache


def build_pairs(outputs: dict, qids: list[str], split: str) -> list[dict]:
    pairs = []
    for qid in qids:
        for a, b in itertools.combinations(outputs[qid][:REPEATS_PER_QUESTION], 2):
            pairs.append({"label": "same", "split": split, "question_id": qid,
                          "text_a": a, "text_b": b})

    for qid_a, qid_b in itertools.combinations(qids, 2):
        pairs.append({"label": "divergent", "split": split,
                      "question_id": f"{qid_a}/{qid_b}",
                      "text_a": outputs[qid_a][0], "text_b": outputs[qid_b][0]})
    return pairs


def score_pairs(pairs: list[dict]) -> list[dict]:
    for p in pairs:
        p["distance"] = semantic_metric.distance(p["text_a"], p["text_b"])
    return pairs


def calibrate(pairs: list[dict]) -> dict:
    """Sweeps tau on calibration pairs only. Accepts iff distance <= tau."""
    same = [p["distance"] for p in pairs if p["label"] == "same"]
    divergent = [p["distance"] for p in pairs if p["label"] == "divergent"]

    best = {"tau": None, "accuracy": -1}
    for tau in sorted(set(round(d, 3) for d in same + divergent)):
        accepted_same = sum(1 for d in same if d <= tau)
        accepted_divergent = sum(1 for d in divergent if d <= tau)
        accuracy = (accepted_same + (len(divergent) - accepted_divergent)) / (len(same) + len(divergent))
        if accuracy > best["accuracy"]:
            best = {"tau": tau, "accuracy": round(accuracy, 4)}

    return {
        "tau": best["tau"],
        "calibration_accuracy": best["accuracy"],
        "same_n": len(same),
        "divergent_n": len(divergent),
        "same_range": [round(min(same), 4), round(max(same), 4)],
        "divergent_range": [round(min(divergent), 4), round(max(divergent), 4)],
    }


def evaluate(pairs: list[dict], tau: float) -> dict:
    """Applies the calibrated tau to held-out pairs it was not fitted on."""
    same = [p["distance"] for p in pairs if p["label"] == "same"]
    divergent = [p["distance"] for p in pairs if p["label"] == "divergent"]

    false_rejections = sum(1 for d in same if d > tau)
    false_acceptances = sum(1 for d in divergent if d <= tau)

    return {
        "tau": tau,
        "same_n": len(same),
        "divergent_n": len(divergent),
        "same_range": [round(min(same), 4), round(max(same), 4)],
        "divergent_range": [round(min(divergent), 4), round(max(divergent), 4)],
        "false_rejections": false_rejections,
        "false_rejection_rate": round(false_rejections / len(same), 4),
        "false_rejection_ci95": wilson_interval(false_rejections, len(same)),
        "false_acceptances": false_acceptances,
        "false_acceptance_rate": round(false_acceptances / len(divergent), 4),
        "false_acceptance_ci95": wilson_interval(false_acceptances, len(divergent)),
        "accuracy": round(
            ((len(same) - false_rejections) + (len(divergent) - false_acceptances))
            / (len(same) + len(divergent)), 4
        ),
    }


if __name__ == "__main__":
    with open("data/questions_subset.json") as f:
        questions = json.load(f)[: N_CALIBRATION + N_HELD_OUT]

    cache = collect_outputs(questions, _load_cache())

    usable = [q["id"] for q in questions if len(cache.get(q["id"], [])) >= REPEATS_PER_QUESTION]
    calibration_qids = usable[:N_CALIBRATION]
    held_out_qids = usable[N_CALIBRATION:N_CALIBRATION + N_HELD_OUT]
    assert not set(calibration_qids) & set(held_out_qids), "splits overlap"

    calibration_pairs = score_pairs(build_pairs(cache, calibration_qids, "calibration"))
    held_out_pairs = score_pairs(build_pairs(cache, held_out_qids, "held_out"))

    calibration = calibrate(calibration_pairs)
    held_out = evaluate(held_out_pairs, calibration["tau"])

    summary = {
        "metric_id": semantic_metric.METRIC_ID,
        "decision_rule": "accept iff distance <= tau",
        "calibration_questions": len(calibration_qids),
        "held_out_questions": len(held_out_qids),
        "calibration": calibration,
        "held_out": held_out,
        "pairs": calibration_pairs + held_out_pairs,
    }
    with open("data/eval_semantic_roc_split.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps({k: v for k, v in summary.items() if k != "pairs"}, indent=2))
