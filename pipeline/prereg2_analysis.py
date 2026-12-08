"""The confirmatory analysis (PREREGISTRATION_2.md, Section 5).

Run once, after the confirmatory study stops:

    cd pipeline
    ../.venv/bin/python prereg2_analysis.py --check   # first study: must give 84, 61, 73
    ../.venv/bin/python prereg2_analysis.py

Every threshold below was fixed from the first study's data before any
confirmatory call was made; nothing here is chosen on the fresh questions.
Writes data/prereg2_results.json.
"""

import argparse
import json

import prereg_analysis as pa
import prereg_qa_agreement as qa
import semantic_metric

K = 5
KAPPA = 1.0
# Embedding metric, from data/prereg_results_main.json and
# data/prereg_exploratory_main.json.
TAU_COMMITTED = 0.606
TAU_TARGET = 0.188397   # fixed constant at the rule's honest rejection, 14 of 100
KAPPA_KNOWN = 2.25      # per-input cutoff from the claimant's probes, same target
# Question-conditioned agreement: tau and tau_equal of the tagged
# prereg_qa_agreement.py run on the first study's data, read from its output.
QA_RESULTS = "data/prereg_qa_agreement_main.json"


def verdicts(draws: list, dists: list, tau_committed: float, tau_target: float) -> dict:
    """Per condition, the paired correct/incorrect verdicts of every registered rule."""
    claims = [pa.claims_for(draws, i, dists[i]) for i in range(len(draws))]
    out = {}
    for c in pa.CONDITIONS:
        rows = {"fixed_committed_k1": [], "fixed_committed_k5": [], "fixed_target": [],
                "relative": [], "known_cutoff": []}
        for cl, d, dist in zip(claims, draws, dists):
            m = pa.claim_median(cl[c], d["reruns"], K, dist)
            rows["fixed_committed_k1"].append(pa.correct(c, pa.accepts_fixed(cl[c], d["reruns"], 1, tau_committed, dist)))
            rows["fixed_committed_k5"].append(pa.correct(c, m <= tau_committed))
            rows["fixed_target"].append(pa.correct(c, m <= tau_target))
            rows["relative"].append(pa.correct(c, m <= pa.relative_threshold(d["reruns"], K, KAPPA, dist)))
            rows["known_cutoff"].append(pa.correct(c, m <= pa.relative_threshold(d["probes"], K, KAPPA_KNOWN, dist)))
        out[c] = rows
    return out


def summarise(v: dict) -> dict:
    result = {}
    for c, rows in v.items():
        result[c] = {
            "rates": {rule: pa.tally(r) for rule, r in rows.items()},
            "relative_vs_target": pa.mcnemar(rows["relative"], rows["fixed_target"]),
            "relative_vs_known_cutoff": pa.mcnemar(rows["relative"], rows["known_cutoff"]),
            "known_cutoff_vs_target": pa.mcnemar(rows["known_cutoff"], rows["fixed_target"]),
            "committed_k5_vs_k1": pa.mcnemar(rows["fixed_committed_k5"], rows["fixed_committed_k1"]),
        }
    honest = v["honest"]
    rejected_rule = len(honest["relative"]) - sum(honest["relative"])
    rejected_target = len(honest["fixed_target"]) - sum(honest["fixed_target"])
    # Section 5: the D2 advantage counts as one at a common operating point only if
    # the rule rejects at most 5 more honest commitments than the constant.
    result["common_operating_point"] = rejected_rule - rejected_target <= 5
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true",
                        help="run the embedding rules on the first study instead")
    args = parser.parse_args()
    if args.check:
        with open("data/prereg_questions.json") as f:
            questions = json.load(f)["main"]
        prefix = "main"
    else:
        with open("data/prereg2_questions.json") as f:
            questions = json.load(f)["confirm"]
        prefix = "confirm"
    outputs = pa.load_outputs()
    draws = [pa.question_draws(q, outputs, prefix) for q in questions]
    excluded = [q["id"] for q, d in zip(questions, draws) if d is None]
    kept = [(q, d) for q, d in zip(questions, draws) if d is not None]
    questions, draws = [q for q, _ in kept], [d for _, d in kept]
    assert len(draws) >= 60, f"only {len(draws)} complete questions: incomplete (Section 4)"

    report = {"n": len(draws), "excluded": excluded}
    report["embedding"] = summarise(verdicts(
        draws, [semantic_metric.distance] * len(draws), TAU_COMMITTED, TAU_TARGET))
    if args.check:
        d2 = report["embedding"]["D2_same_input_fabrication"]["rates"]
        got = [d2[r]["correct"] for r in ("relative", "fixed_target", "known_cutoff")]
        assert got == [84, 61, 73], got
        print("check passed:", got)
        return
    with open(QA_RESULTS) as f:
        qa_frozen = json.load(f)

    qa.nli_metric.precompute(qa.text_pairs(questions, draws, [], outputs))
    report["qa_agreement"] = summarise(verdicts(
        draws, [qa.distance_for(q["question"]) for q in questions], qa_frozen["tau"], qa_frozen["tau_equal"]))

    with open("data/prereg2_results.json", "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps({m: {c: {r: x["correct"] for r, x in report[m][c]["rates"].items()}
                          for c in pa.CONDITIONS} for m in ("embedding", "qa_agreement")}, indent=1))


if __name__ == "__main__":
    main()
