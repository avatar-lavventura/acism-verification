"""The pre-registered analysis (PREREGISTRATION.md, Sections 5 to 9).

Run once, after the study stops (Section 10):

    cd pipeline
    ../.venv/bin/python prereg_analysis.py              # main study, sonnet
    ../.venv/bin/python prereg_analysis.py --study haiku

Reads data/prereg_calls.jsonl and data/prereg_questions.json, writes
data/prereg_results_<study>.json. Every rule below is the one the
pre-registration fixes; nothing here is tuned on the data.
"""

import argparse
import itertools
import json
import statistics

from scipy.stats import binomtest

from eval_semantic_roc import wilson_interval

KAPPA = 1.0
K_FIXED = (1, 3, 5)
K_RELATIVE = (3, 4, 5)
KAPPA_SWEEP = [i * 0.25 for i in range(13)]  # exploratory, 0 to 3
CONDITIONS = ["honest", "D1_cross_question", "D2_same_input_fabrication",
              "D3_threshold_aware", "D4_rule_aware"]


# ---- loading -------------------------------------------------------------

def load_outputs(path: str = "data/prereg_calls.jsonl") -> dict:
    outputs = {}
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            outputs[row["key"]] = row["output"]
    return outputs


def complete(outputs: dict, keys: list) -> bool:
    return all(k in outputs for k in keys)


def given_up_keys(path: str = "data/prereg_events.jsonl") -> set:
    keys = set()
    try:
        with open(path) as f:
            for line in f:
                event = json.loads(line)
                if event["event"] == "gave_up":
                    keys.add(event["key"])
    except FileNotFoundError:
        pass
    return keys


def draw_keys(q: dict, prefix: str) -> list:
    base = f"{prefix}/{q['id']}"
    return ([f"{base}/honest"] + [f"{base}/rerun{j}" for j in range(5)]
            + [f"{base}/probe{j}" for j in range(5)] + [f"{base}/cand{j}" for j in range(4)])


def finished_batches(questions: list, outputs: dict, gave_up: set, prefix: str) -> int:
    """Consecutive batches of 20 whose every call either finished or was given up
    (Section 10 stops at the last such batch)."""
    n = 0
    for start in range(0, len(questions), 20):
        batch = questions[start:start + 20]
        if len(batch) < 20:
            break
        if all(k in outputs or k in gave_up for q in batch for k in draw_keys(q, prefix)):
            n += 1
        else:
            break
    return n


# ---- Section 5: calibration ----------------------------------------------

def calibration_pairs(questions: list, outputs: dict, prefix: str, dist) -> list:
    """Within-question pairs are positives, first answers across questions negatives."""
    answers = {}
    for q in questions:
        keys = [f"{prefix}/{q['id']}/{run}" for run in range(3)]
        if complete(outputs, keys):
            answers[q["id"]] = [outputs[k] for k in keys]
    pairs = []
    for runs in answers.values():
        for a, b in itertools.combinations(runs, 2):
            pairs.append(("same", dist(a, b)))
    for qa, qb in itertools.combinations(answers, 2):
        pairs.append(("divergent", dist(answers[qa][0], answers[qb][0])))
    return pairs


def choose_tau(pairs: list) -> float:
    """Highest accuracy over rounded distances, smallest value on a tie."""
    best_tau, best_accuracy = None, -1.0
    for tau in sorted({round(d, 3) for _, d in pairs}):
        correct = 0
        for label, d in pairs:
            accepted = d <= tau
            correct += accepted if label == "same" else not accepted
        accuracy = correct / len(pairs)
        if accuracy > best_accuracy:
            best_tau, best_accuracy = tau, accuracy
    return best_tau


def held_out_rates(pairs: list, tau: float) -> dict:
    same = [d for label, d in pairs if label == "same"]
    divergent = [d for label, d in pairs if label == "divergent"]
    false_rejections = sum(1 for d in same if d > tau)
    false_acceptances = sum(1 for d in divergent if d <= tau)
    return {"false_rejections": false_rejections, "same_n": len(same),
            "false_rejection_ci95": wilson_interval(false_rejections, len(same)),
            "false_acceptances": false_acceptances, "divergent_n": len(divergent),
            "false_acceptance_ci95": wilson_interval(false_acceptances, len(divergent))}


def calibrate(questions: list, outputs: dict, prefix: str, dist) -> dict:
    half = len(questions) // 2
    cal_pairs = calibration_pairs(questions[:half], outputs, prefix, dist)
    held_pairs = calibration_pairs(questions[half:], outputs, prefix, dist)
    tau = choose_tau(cal_pairs)
    return {"tau": tau, "held_out": held_out_rates(held_pairs, tau)}


# ---- Section 6: building the conditions ------------------------------------

def question_draws(q: dict, outputs: dict, prefix: str) -> dict | None:
    base = f"{prefix}/{q['id']}"
    if not complete(outputs, draw_keys(q, prefix)):
        return None
    return {"id": q["id"],
            "honest": outputs[f"{base}/honest"],
            "reruns": [outputs[f"{base}/rerun{j}"] for j in range(5)],
            "probes": [outputs[f"{base}/probe{j}"] for j in range(5)],
            "cands": [outputs[f"{base}/cand{j}"] for j in range(4)]}


def claims_for(draws: list, i: int, dist) -> dict:
    """The five claims judged against question i's re-executions."""
    d = draws[i]
    next_honest = draws[(i + 1) % len(draws)]["honest"]
    d3 = min(d["cands"][:3], key=lambda c: dist(c, d["probes"][0]))
    d4 = min(d["cands"], key=lambda c: statistics.median(dist(c, p) for p in d["probes"]))
    return {"honest": d["honest"], "D1_cross_question": next_honest,
            "D2_same_input_fabrication": d["cands"][0],
            "D3_threshold_aware": d3, "D4_rule_aware": d4}


# ---- Section 8: decision rules ---------------------------------------------

def claim_median(claim: str, reruns: list, k: int, dist) -> float:
    return statistics.median(dist(claim, r) for r in reruns[:k])


def relative_threshold(reruns: list, k: int, kappa: float, dist) -> float:
    inner = [dist(a, b) for a, b in itertools.combinations(reruns[:k], 2)]
    return statistics.mean(inner) + kappa * statistics.pstdev(inner)


def accepts_fixed(claim, reruns, k, tau, dist) -> bool:
    return claim_median(claim, reruns, k, dist) <= tau


def accepts_relative(claim, reruns, k, kappa, dist) -> bool:
    return claim_median(claim, reruns, k, dist) <= relative_threshold(reruns, k, kappa, dist)


def correct(condition: str, accepted: bool) -> bool:
    return accepted if condition == "honest" else not accepted


def matched_constant(medians: dict, condition: str) -> dict:
    """Most detecting fixed threshold that rejects no honest claim (largest on a tie)."""
    best = None
    for tau in sorted(set(medians["honest"] + medians[condition])):
        honest_rejected = sum(1 for m in medians["honest"] if m > tau)
        if honest_rejected:
            continue
        detected = sum(1 for m in medians[condition] if m > tau)
        if best is None or detected >= best["detected"]:
            best = {"tau": tau, "detected": detected}
    return best


# ---- Section 9: statistics -------------------------------------------------

def tally(verdicts: list) -> dict:
    n_correct = sum(verdicts)
    return {"correct": n_correct, "total": len(verdicts),
            "ci95": wilson_interval(n_correct, len(verdicts))}


def mcnemar(first: list, second: list) -> dict:
    """Exact two-sided McNemar on paired correct/incorrect verdicts."""
    only_first = sum(1 for a, b in zip(first, second) if a and not b)
    only_second = sum(1 for a, b in zip(first, second) if b and not a)
    n = only_first + only_second
    p = binomtest(only_first, n, 0.5).pvalue if n else 1.0
    return {"only_first": only_first, "only_second": only_second, "p": p}


def analyse_metric(draws: list, tau: float, dist) -> dict:
    claims = [claims_for(draws, i, dist) for i in range(len(draws))]
    verdicts = {}
    for c in CONDITIONS:
        verdicts[c] = {}
        for k in K_FIXED:
            verdicts[c][f"fixed_k{k}"] = [
                correct(c, accepts_fixed(cl[c], d["reruns"], k, tau, dist))
                for cl, d in zip(claims, draws)]
        for k in K_RELATIVE:
            verdicts[c][f"relative_k{k}"] = [
                correct(c, accepts_relative(cl[c], d["reruns"], k, KAPPA, dist))
                for cl, d in zip(claims, draws)]

    medians = {c: [claim_median(cl[c], d["reruns"], 5, dist) for cl, d in zip(claims, draws)]
               for c in CONDITIONS}
    result = {"tau": tau, "n_questions": len(draws), "rates": {}, "matched": {}, "tests": {}}
    for c in CONDITIONS:
        result["rates"][c] = {rule: tally(v) for rule, v in verdicts[c].items()}
    for c in CONDITIONS[1:]:
        match = matched_constant(medians, c)
        matched_verdicts = [m > match["tau"] for m in medians[c]]
        result["matched"][c] = {**match, "total": len(draws)}
        result["tests"][c] = {
            "relative_vs_matched": mcnemar(verdicts[c]["relative_k5"], matched_verdicts),
            "relative_vs_committed": mcnemar(verdicts[c]["relative_k5"], verdicts[c]["fixed_k5"]),
            "fixed_k5_vs_k1": mcnemar(verdicts[c]["fixed_k5"], verdicts[c]["fixed_k1"]),
        }

    sweep = []
    for kappa in KAPPA_SWEEP:
        row = {"kappa": kappa}
        for c in CONDITIONS:
            row[c] = sum(correct(c, accepts_relative(cl[c], d["reruns"], 5, kappa, dist))
                         for cl, d in zip(claims, draws))
        sweep.append(row)
    result["kappa_sweep_exploratory"] = sweep
    return result


def needed_pairs(draws: list, cal_questions: list, outputs: dict, cal_prefix: str) -> list:
    """Every text pair the analysis will score, so NLI can run them in one batch."""
    pairs = []
    for i, d in enumerate(draws):
        texts = [d["honest"], draws[(i + 1) % len(draws)]["honest"]] + d["cands"]
        pairs += list(itertools.combinations(d["reruns"], 2))
        pairs += [(t, r) for t in texts for r in d["reruns"]]
        pairs += [(c, p) for c in d["cands"] for p in d["probes"]]
    firsts = []
    for q in cal_questions:
        keys = [f"{cal_prefix}/{q['id']}/{run}" for run in range(3)]
        if complete(outputs, keys):
            runs = [outputs[k] for k in keys]
            pairs += list(itertools.combinations(runs, 2))
            firsts.append(runs[0])
    half = len(firsts) // 2
    for group in (firsts[:half], firsts[half:]):
        pairs += list(itertools.combinations(group, 2))
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", choices=["main", "haiku"], default="main")
    args = parser.parse_args()

    import nli_metric
    import semantic_metric

    with open("data/prereg_questions.json") as f:
        questions = json.load(f)
    outputs = load_outputs()
    if args.study == "main":
        cal_questions, cal_prefix = questions["calibration"], "cal"
        main_questions, prefix = questions["main"], "main"
    else:
        cal_questions, cal_prefix = questions["calibration"][:30], "haiku-cal"
        main_questions, prefix = questions["main"][:60], "haiku"

    n_batches = finished_batches(main_questions, outputs, given_up_keys(), prefix)
    draws, excluded = [], []
    for q in main_questions[:n_batches * 20]:
        d = question_draws(q, outputs, prefix)
        if d is None:
            excluded.append(q["id"])  # Section 12: never partly analysed
        else:
            draws.append(d)

    nli_metric.precompute(needed_pairs(draws, cal_questions, outputs, cal_prefix))
    metrics = {"embedding": semantic_metric.distance, "nli": nli_metric.distance}
    report = {"study": args.study, "batches": n_batches,
              "below_minimum": n_batches * 20 < 60,
              "excluded_questions": excluded, "metrics": {}}
    for name, dist in metrics.items():
        calibration = calibrate(cal_questions, outputs, cal_prefix, dist)
        report["metrics"][name] = {"calibration": calibration,
                                   **analyse_metric(draws, calibration["tau"], dist)}
    out_path = f"data/prereg_results_{args.study}.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
