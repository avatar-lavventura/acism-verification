"""Exploratory: a question-conditioned answer-agreement metric on the stored
texts of the pre-registered study (not in PREREGISTRATION.md).

The distance between answers a and b to question q is the NLI contradiction
distance of nli_metric between "Question: q / Answer: a" and the same with b.
Unlike the registered NLI metric, an answer is read as an answer to the
question actually asked, so an on-topic answer to another question is judged
against the right one. Same calibration, rules and conditions as
prereg_analysis.py; the comparison constant accepts as many honest claims as
the per-execution rule, as in prereg_exploratory.py.

    cd pipeline
    ../.venv/bin/python prereg_qa_agreement.py
"""

import itertools
import json

import nli_metric
import prereg_analysis as pa

METRIC_ID = "question-conditioned-max-contradiction-nli-deberta-v3-base"


def conditioned(question: str, answer: str) -> str:
    return f"Question: {question}\nAnswer: {answer}"


def distance_for(question: str):
    """The metric with the question fixed, in the dist(a, b) form pa expects."""
    def dist(text_a: str, text_b: str) -> float:
        return nli_metric.distance(conditioned(question, text_a),
                                   conditioned(question, text_b))
    return dist


def calibration_pairs(questions: list, outputs: dict, prefix: str) -> list:
    """Section 5's pairs; a negative is conditioned on the first question's text,
    as a cross-question claim is judged against the question challenged."""
    answers = {}
    for q in questions:
        keys = [f"{prefix}/{q['id']}/{run}" for run in range(3)]
        if pa.complete(outputs, keys):
            answers[q["id"]] = (q["question"], [outputs[k] for k in keys])
    pairs = []
    for question, runs in answers.values():
        for a, b in itertools.combinations(runs, 2):
            pairs.append(("same", distance_for(question)(a, b)))
    for qa, qb in itertools.combinations(answers, 2):
        question = answers[qa][0]
        pairs.append(("divergent", distance_for(question)(answers[qa][1][0], answers[qb][1][0])))
    return pairs


def text_pairs(questions: list, draws: list, cal_questions: list, outputs: dict) -> list:
    """Every conditioned pair the analysis scores, so NLI runs them in one batch."""
    pairs = []
    for i, (q, d) in enumerate(zip(questions, draws)):
        texts = [d["honest"], draws[(i + 1) % len(draws)]["honest"]] + d["cands"]
        own = (list(itertools.combinations(d["reruns"], 2))
               + [(t, r) for t in texts for r in d["reruns"]]
               + [(c, p) for c in d["cands"] for p in d["probes"]])
        pairs += [(conditioned(q["question"], a), conditioned(q["question"], b)) for a, b in own]
    answers = []
    for q in cal_questions:
        keys = [f"cal/{q['id']}/{run}" for run in range(3)]
        if pa.complete(outputs, keys):
            runs = [outputs[k] for k in keys]
            pairs += [(conditioned(q["question"], a), conditioned(q["question"], b))
                      for a, b in itertools.combinations(runs, 2)]
            answers.append((q["question"], runs[0]))
    half = len(answers) // 2
    for group in (answers[:half], answers[half:]):
        for (qa, a), (_, b) in itertools.combinations(group, 2):
            pairs.append((conditioned(qa, a), conditioned(qa, b)))
    return pairs


def main() -> None:
    with open("data/prereg_questions.json") as f:
        questions = json.load(f)
    outputs = pa.load_outputs()
    cal, main_q = questions["calibration"], questions["main"]
    draws = [pa.question_draws(q, outputs, "main") for q in main_q]

    nli_metric.precompute(text_pairs(main_q, draws, cal, outputs))

    half = len(cal) // 2
    tau = pa.choose_tau(calibration_pairs(cal[:half], outputs, "cal"))
    held = pa.held_out_rates(calibration_pairs(cal[half:], outputs, "cal"), tau)

    dists = [distance_for(q["question"]) for q in main_q]
    claims = [pa.claims_for(draws, i, dists[i]) for i in range(len(draws))]
    medians = {c: [pa.claim_median(cl[c], d["reruns"], 5, dist)
                   for cl, d, dist in zip(claims, draws, dists)] for c in pa.CONDITIONS}
    verdicts = {}
    for c in pa.CONDITIONS:
        verdicts[c] = {
            "fixed_k1": [pa.correct(c, pa.accepts_fixed(cl[c], d["reruns"], 1, tau, dist))
                         for cl, d, dist in zip(claims, draws, dists)],
            "fixed_k5": [pa.correct(c, m <= tau) for m in medians[c]],
            "relative_k5": [pa.correct(c, pa.accepts_relative(cl[c], d["reruns"], 5, pa.KAPPA, dist))
                            for cl, d, dist in zip(claims, draws, dists)],
        }

    honest_accepted = sum(verdicts["honest"]["relative_k5"])
    tau_equal = sorted(medians["honest"])[honest_accepted - 1]
    report = {"metric": METRIC_ID, "tau": tau, "held_out": held, "tau_equal": tau_equal,
              "n": len(draws), "conditions": {}}
    for c in pa.CONDITIONS:
        equal = [pa.correct(c, m <= tau_equal) for m in medians[c]]
        report["conditions"][c] = {
            **{rule: sum(v) for rule, v in verdicts[c].items()},
            "equal": sum(equal),
            "relative_vs_equal": pa.mcnemar(verdicts[c]["relative_k5"], equal),
            "relative_vs_committed": pa.mcnemar(verdicts[c]["relative_k5"], verdicts[c]["fixed_k5"]),
        }
    with open("data/prereg_qa_agreement_main.json", "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
