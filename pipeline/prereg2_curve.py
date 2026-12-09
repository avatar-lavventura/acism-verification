"""Exploratory, not in PREREGISTRATION_2.md: the whole detection against
honest-rejection trade-off of the confirmatory study, for both metrics.

For every condition it stores each question's claim median (k = 5) and the
per-execution rule's verdict, so make_figures.py can sweep every fixed
threshold the trials admit and place the rule on the same axes.

    cd pipeline
    ../.venv/bin/python prereg2_curve.py

Writes data/prereg2_curve.json.
"""

import json

import prereg_analysis as pa
import prereg_qa_agreement as qa
import semantic_metric

K = 5
KAPPA = 1.0


def medians_and_rule(draws: list, dists: list) -> dict:
    claims = [pa.claims_for(draws, i, dists[i]) for i in range(len(draws))]
    out = {}
    for c in pa.CONDITIONS:
        medians, rule = [], []
        for cl, d, dist in zip(claims, draws, dists):
            m = pa.claim_median(cl[c], d["reruns"], K, dist)
            medians.append(m)
            rule.append(m <= pa.relative_threshold(d["reruns"], K, KAPPA, dist))
        out[c] = {"medians": medians, "rule_accepts": rule}
    return out


def main() -> None:
    with open("data/prereg2_questions.json") as f:
        questions = json.load(f)["confirm"]
    outputs = pa.load_outputs()
    draws = [pa.question_draws(q, outputs, "confirm") for q in questions]
    assert all(d is not None for d in draws)

    report = {"n": len(draws), "k": K, "kappa": KAPPA}
    report["embedding"] = medians_and_rule(draws, [semantic_metric.distance] * len(draws))
    qa.nli_metric.precompute(qa.text_pairs(questions, draws, [], outputs))
    report["qa_agreement"] = medians_and_rule(draws, [qa.distance_for(q["question"]) for q in questions])

    # Must agree with the registered analysis on every rule verdict count.
    with open("data/prereg2_results.json") as f:
        registered = json.load(f)
    for metric in ("embedding", "qa_agreement"):
        for c, v in report[metric].items():
            correct = sum(pa.correct(c, a) for a in v["rule_accepts"])
            assert correct == registered[metric][c]["rates"]["relative"]["correct"], (metric, c)

    with open("data/prereg2_curve.json", "w") as f:
        json.dump(report, f, indent=1)
    print("matches prereg2_results.json; wrote data/prereg2_curve.json")


if __name__ == "__main__":
    main()
