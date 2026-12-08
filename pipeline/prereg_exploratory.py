"""Exploratory analysis of the pre-registered study, run after it (not in
PREREGISTRATION.md, so nothing here is a confirmatory test).

Embedding metric only. It asks the question the pre-registered matched
constant leaves open: what a fixed threshold detects when it may reject as
many honest claims as the per-execution rule does. It also writes the data
for the paper's figures.

    cd pipeline
    ../.venv/bin/python prereg_exploratory.py

Before writing anything it reproduces the pre-registered embedding counts in
data/prereg_results_main.json, so the two scripts cannot disagree silently.
"""

import functools
import json
import statistics

import prereg_analysis as pa
import semantic_metric


@functools.cache
def embed(text: str):
    return semantic_metric._get_model().encode([text], normalize_embeddings=True)[0]


def dist(text_a: str, text_b: str) -> float:
    """semantic_metric.distance with each text's embedding computed once."""
    return max(0.0, round(1.0 - float(embed(text_a) @ embed(text_b)), 6))


def fixed_curve(medians: dict) -> list:
    """Every operating point a fixed constant can occupy on these medians."""
    points = []
    for tau in sorted(set(m for ms in medians.values() for m in ms)):
        row = {"tau": tau, "honest_rejected": sum(m > tau for m in medians["honest"])}
        for c in pa.CONDITIONS[1:]:
            row[c] = sum(m > tau for m in medians[c])
        points.append(row)
    return points


def mechanism_split(claims: list, draws: list, tau_equal: float) -> dict:
    """Separates the two things a per-execution threshold changes.

    A: one global constant (tau_equal, the honest-rejection-matched one).
    B: a per-input threshold the claimant can know in advance, computed from
       its own probes, the same way and from the same number of draws.
    C: the pre-registered rule, a per-input threshold from the challenger's
       fresh re-executions.
    B minus A is the gain from moving the cutoff per input; C minus B is the
    gain from the claimant not knowing the realised cutoff.
    """
    # B rejects more honest claims at kappa=1 (its cutoff shares no draws with
    # the claim's median), so it is also read at the kappa matching C's honest rate.
    target = sum(pa.accepts_relative(cl["honest"], d["reruns"], 5, 1.0, dist)
                 for cl, d in zip(claims, draws))
    kappa_b = next(i / 20 for i in range(201) if sum(
        pa.claim_median(cl["honest"], d["reruns"], 5, dist)
        <= pa.relative_threshold(d["probes"], 5, i / 20, dist)
        for cl, d in zip(claims, draws)) >= target)
    rows = {"kappa_B_matched": kappa_b}
    for c in pa.CONDITIONS:
        counts = {"A_global": 0, "B_per_input_known": 0, "B_matched": 0,
                  "C_per_input_fresh": 0}
        for cl, d in zip(claims, draws):
            m = pa.claim_median(cl[c], d["reruns"], 5, dist)
            counts["A_global"] += pa.correct(c, m <= tau_equal)
            counts["B_per_input_known"] += pa.correct(
                c, m <= pa.relative_threshold(d["probes"], 5, 1.0, dist))
            counts["B_matched"] += pa.correct(
                c, m <= pa.relative_threshold(d["probes"], 5, kappa_b, dist))
            counts["C_per_input_fresh"] += pa.correct(
                c, m <= pa.relative_threshold(d["reruns"], 5, 1.0, dist))
        rows[c] = counts
    return rows


def abstaining_d4(claims: list, draws: list) -> dict:
    """D4 free to abstain, deciding from its probes alone: it submits only when
    its claim's median distance to the probes clears the threshold the probes give."""
    submitted = detected = 0
    for cl, d in zip(claims, draws):
        claim = cl["D4_rule_aware"]
        expected = statistics.median(dist(claim, p) for p in d["probes"])
        if expected > pa.relative_threshold(d["probes"], 5, 1.0, dist):
            continue
        submitted += 1
        detected += not pa.accepts_relative(claim, d["reruns"], 5, 1.0, dist)
    return {"submitted": submitted, "detected": detected}


def k_sweep_flips(claims: list, draws: list) -> dict:
    """Honest claims accepted at k=5 but rejected at k=3: did the shorter
    sample tighten the cutoff, raise the claim's median, or need both?"""
    causes = {"cutoff_alone": 0, "median_alone": 0, "either_alone": 0, "only_both": 0}
    for cl, d in zip(claims, draws):
        claim = cl["honest"]
        m3, m5 = (pa.claim_median(claim, d["reruns"], k, dist) for k in (3, 5))
        t3, t5 = (pa.relative_threshold(d["reruns"], k, 1.0, dist) for k in (3, 5))
        if not (m5 <= t5 and m3 > t3):
            continue
        by_cutoff, by_median = m5 > t3, m3 > t5
        if by_cutoff and by_median:
            causes["either_alone"] += 1
        elif by_cutoff:
            causes["cutoff_alone"] += 1
        elif by_median:
            causes["median_alone"] += 1
        else:
            causes["only_both"] += 1
    return causes


def two_fold(claims: list, draws: list, medians: dict, relative_k5: dict) -> dict:
    """The honest-rejection-matched constant chosen on one half of the questions
    and scored on the other, both ways round, so no constant is judged on the
    honest claims that chose it."""
    n = len(draws)
    halves = [list(range(0, n // 2)), list(range(n // 2, n))]
    folds = []
    for fit, test in (halves, halves[::-1]):
        accepted = sum(relative_k5["honest"][i] for i in fit)
        tau = sorted(medians["honest"][i] for i in fit)[accepted - 1]
        fold = {"tau": tau, "honest_accepted": {
            "fixed": sum(medians["honest"][i] <= tau for i in test),
            "relative": sum(relative_k5["honest"][i] for i in test)}, "n": len(test)}
        for c in pa.CONDITIONS[2:]:
            fold[c] = {"fixed": sum(medians[c][i] > tau for i in test),
                       "relative": sum(relative_k5[c][i] for i in test)}
        folds.append(fold)
    return folds


def main() -> None:
    with open("data/prereg_questions.json") as f:
        questions = json.load(f)
    with open("data/prereg_results_main.json") as f:
        registered = json.load(f)["metrics"]["embedding"]
    outputs = pa.load_outputs()
    draws = [pa.question_draws(q, outputs, "main") for q in questions["main"]]
    claims = [pa.claims_for(draws, i, dist) for i in range(len(draws))]

    medians = {c: [pa.claim_median(cl[c], d["reruns"], 5, dist)
                   for cl, d in zip(claims, draws)] for c in pa.CONDITIONS}
    relative = {}
    for k in pa.K_RELATIVE:
        relative[k] = {c: [pa.correct(c, pa.accepts_relative(cl[c], d["reruns"], k, 1.0, dist))
                           for cl, d in zip(claims, draws)] for c in pa.CONDITIONS}
        for c in pa.CONDITIONS:
            assert sum(relative[k][c]) == registered["rates"][c][f"relative_k{k}"]["correct"], (k, c)
    for c in pa.CONDITIONS[1:]:
        assert pa.matched_constant(medians, c)["detected"] == registered["matched"][c]["detected"], c

    # The fixed constant that accepts exactly as many honest claims as the rule at k=5.
    honest_accepted = sum(relative[5]["honest"])
    tau_equal = sorted(medians["honest"])[honest_accepted - 1]
    equal = {"tau": tau_equal, "honest_accepted": honest_accepted, "conditions": {}}
    for c in pa.CONDITIONS[1:]:
        fixed = [m > tau_equal for m in medians[c]]
        equal["conditions"][c] = {"fixed_detected": sum(fixed),
                                  "relative_detected": sum(relative[5][c]),
                                  "mcnemar": pa.mcnemar(relative[5][c], fixed)}

    report_feedback = {
        "mechanism": mechanism_split(claims, draws, tau_equal),
        "abstaining_d4": abstaining_d4(claims, draws),
        "k_sweep_flips": k_sweep_flips(claims, draws),
        "two_fold_equal_rejection": two_fold(claims, draws, medians, relative[5]),
    }
    print(json.dumps(report_feedback, indent=1))

    half = len(questions["calibration"]) // 2
    held = pa.calibration_pairs(questions["calibration"][half:], outputs, "cal", dist)
    report = {
        "equal_honest_rejection": equal,
        "fixed_curve": fixed_curve(medians),
        "relative_points": {k: {c: sum(v) for c, v in relative[k].items()} for k in relative},
        "kappa_sweep": registered["kappa_sweep_exploratory"],
        "median_of_medians": {c: statistics.median(ms) for c, ms in medians.items()},
        "held_out_pairs": held,
        **report_feedback,
        "tau": registered["tau"],
        "n": len(draws),
    }
    with open("data/prereg_exploratory_main.json", "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(equal, indent=1))
    print(report["median_of_medians"])


if __name__ == "__main__":
    main()
