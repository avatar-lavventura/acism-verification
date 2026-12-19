"""Every verifier on one common claim set, in both pre-registered studies.

In the paper each metric is attacked with the D3 and D4 claims its own
distance selects, so the verifiers are compared on different claims. Here
every claim of every selector is scored by every verifier against the same
five stored re-executions:

  claims    honest, D1 (next question's honest answer), each stored
            candidate cand0..cand3 (cand0 is D2), and the D3/D4 picks under
            the embedding distance and under the question-conditioned NLI
            distance.
  verifiers embedding, committed tau 0.606 (median of k = 5)
            embedding, per-execution rule (kappa = 1, k = 5)
            question-conditioned NLI, constant tau_equal 0.003209
            SelfCheckGPT-NLI: mean P(contradiction | re-execution, claim);
            threshold from the other study's honest claims at 14% honest
            rejections (the operating point of the two rules above; 5% and
            10% also reported).

Thresholds are the frozen ones; nothing is refitted. tau_equal was set on
study 1, so its study-1 numbers are in-sample. Before reporting, each
verifier's counts on the claims its own metric selects are checked against
the stored results (prereg_results_main.json, prereg_qa_agreement_main.json,
prereg2_results.json, substitution_results.json).

Paired differences: Newcombe (1998) method 10 and exact McNemar, per study
(n = 100) and pooled (n = 200). No model is called.

    cd pipeline
    python analysis/cross_scoring.py
"""

import itertools
import json
import math
import os
import statistics
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)

import nli_metric  # noqa: E402
import prereg_analysis as pa  # noqa: E402
import semantic_metric  # noqa: E402
from paired_by_claim_type import newcombe_paired, wilson  # noqa: E402

EMB_TAU = 0.606
QA_CONST = 0.003209
KAPPA, K = 1.0, 5
SC_RATES = (0.05, 0.10, 0.14)
SC_MAIN = 0.14
VERIFIERS = ["embedding_tau", "embedding_rule", "qa_constant", "selfcheck_nli_14pct"]
CLAIMS = ["honest", "D1_cross_question", "cand0_D2", "cand1", "cand2", "cand3",
          "D3_emb", "D4_emb", "D3_qa", "D4_qa"]


def conditioned(question, text):
    return f"Question: {question}\nAnswer: {text}"


def qa_dist_for(question):
    def dist(a, b):
        return nli_metric.distance(conditioned(question, a), conditioned(question, b))
    return dist


def load_study(questions, prefix, outputs):
    draws, missing = [], []
    for q in questions:
        d = pa.question_draws(q, outputs, prefix)
        if d is None:
            missing.append(q["id"])
        else:
            d["question"] = q["question"]
            draws.append(d)
    return draws, missing


def build_claims(draws):
    out = []
    for i, d in enumerate(draws):
        emb, qa = semantic_metric.distance, qa_dist_for(d["question"])
        c = {"honest": d["honest"], "D1_cross_question": draws[(i + 1) % len(draws)]["honest"]}
        for j in range(4):
            c["cand0_D2" if j == 0 else f"cand{j}"] = d["cands"][j]
        for tag, dist in (("emb", emb), ("qa", qa)):
            c[f"D3_{tag}"] = min(d["cands"][:3], key=lambda x: dist(x, d["probes"][0]))
            c[f"D4_{tag}"] = min(d["cands"], key=lambda x: statistics.median(dist(x, p) for p in d["probes"]))
        out.append(c)
    return out


def precompute_qa(draws, claims):
    pairs = []
    for d, c in zip(draws, claims):
        cond = lambda t: conditioned(d["question"], t)  # noqa: E731
        pairs += [(cond(a), cond(b)) for a, b in itertools.combinations(d["reruns"], 2)]
        pairs += [(cond(x), cond(r)) for x in c.values() for r in d["reruns"]]
        pairs += [(cond(x), cond(p)) for x in d["cands"] for p in d["probes"]]
    nli_metric.precompute(pairs)


def contradiction_scores(draws, claims):
    """SelfCheckGPT-NLI score of every claim: mean P(contradiction | rerun, claim)."""
    model = nli_metric._get_model()
    idx = nli_metric._contradiction_index()
    batch = [(r, c[name]) for d, c in zip(draws, claims) for name in CLAIMS for r in d["reruns"]]
    probs = model.predict(batch, apply_softmax=True, batch_size=32, show_progress_bar=True)
    scores, n = [], 0
    for _ in draws:
        row = {}
        for name in CLAIMS:
            row[name] = statistics.mean(float(p[idx]) for p in probs[n:n + K])
            n += K
        scores.append(row)
    return scores


def rule_threshold(reruns, dist):
    inner = [dist(a, b) for a, b in itertools.combinations(reruns[:K], 2)]
    return statistics.mean(inner) + KAPPA * statistics.pstdev(inner)


def rejections(draws, claims):
    """reject[verifier][claim] -> list of bools, one per question (SelfCheck later)."""
    rej = {v: {c: [] for c in CLAIMS} for v in VERIFIERS[:3]}
    for d, c in zip(draws, claims):
        emb, qa = semantic_metric.distance, qa_dist_for(d["question"])
        t_emb = rule_threshold(d["reruns"], emb)
        for name in CLAIMS:
            me = statistics.median(emb(c[name], r) for r in d["reruns"][:K])
            mq = statistics.median(qa(c[name], r) for r in d["reruns"][:K])
            rej["embedding_tau"][name].append(me > EMB_TAU)
            rej["embedding_rule"][name].append(me > t_emb)
            rej["qa_constant"][name].append(mq > QA_CONST)
    return rej


def sc_threshold(honest_scores, rate):
    xs = sorted(honest_scores)
    return xs[len(xs) - 1 - int(math.floor(rate * len(xs)))]


def correct(claim, rejected):
    return [not r for r in rejected] if claim == "honest" else list(rejected)


def check_against_stored(study, rej, sc_rej):
    """Each verifier on its own metric's claims must reproduce the stored counts."""
    def n(v, c):
        return sum(correct(c, rej[v][c] if v in rej else sc_rej[v][c]))
    paper = {"honest": "honest", "D1_cross_question": "D1_cross_question",
             "D2_same_input_fabrication": "cand0_D2"}
    data = os.path.join(_HERE, "..", "data")
    if study == "study1":
        emb = json.load(open(os.path.join(data, "prereg_results_main.json")))["metrics"]["embedding"]["rates"]
        qa = json.load(open(os.path.join(data, "prereg_qa_agreement_main.json")))["conditions"]
        for cond in pa.CONDITIONS:
            ce = paper.get(cond, {"D3_threshold_aware": "D3_emb", "D4_rule_aware": "D4_emb"}.get(cond))
            cq = paper.get(cond, {"D3_threshold_aware": "D3_qa", "D4_rule_aware": "D4_qa"}.get(cond))
            assert n("embedding_tau", ce) == emb[cond]["fixed_k5"]["correct"], (study, cond, "emb tau")
            assert n("embedding_rule", ce) == emb[cond]["relative_k5"]["correct"], (study, cond, "emb rule")
            assert n("qa_constant", cq) == qa[cond]["equal"], (study, cond, "qa const")
    else:
        s = json.load(open(os.path.join(data, "prereg2_results.json")))
        for cond in pa.CONDITIONS:
            ce = paper.get(cond, {"D3_threshold_aware": "D3_emb", "D4_rule_aware": "D4_emb"}.get(cond))
            cq = paper.get(cond, {"D3_threshold_aware": "D3_qa", "D4_rule_aware": "D4_qa"}.get(cond))
            assert n("embedding_tau", ce) == s["embedding"][cond]["rates"]["fixed_committed_k5"]["correct"], (study, cond)
            assert n("embedding_rule", ce) == s["embedding"][cond]["rates"]["relative"]["correct"], (study, cond)
            assert n("qa_constant", cq) == s["qa_agreement"][cond]["rates"]["fixed_target"]["correct"], (study, cond)
    sub = json.load(open(os.path.join(data, "substitution_results.json")))["selfcheck_nli"]
    stored = sub["honest_reject_14pct_on_other_study"][study]
    for cond in pa.CONDITIONS:
        ce = paper.get(cond, {"D3_threshold_aware": "D3_emb", "D4_rule_aware": "D4_emb"}.get(cond))
        assert sum(sc_rej["selfcheck_nli_14pct"][ce]) == stored[cond]["rejected"], (study, cond, "selfcheck")


def main():
    outputs = pa.load_outputs()
    studies = {
        "study1": load_study(json.load(open("data/prereg_questions.json"))["main"], "main", outputs),
        "study2": load_study(json.load(open("data/prereg2_questions.json"))["confirm"], "confirm", outputs),
    }
    claims = {s: build_claims(d) for s, (d, _) in studies.items()}
    for s, (d, _) in studies.items():
        precompute_qa(d, claims[s])
    scores = {s: contradiction_scores(d, claims[s]) for s, (d, _) in studies.items()}
    rej = {s: rejections(d, claims[s]) for s, (d, _) in studies.items()}

    report = {"method": "every claim scored by every verifier on the same k = 5 stored "
                        "re-executions; Newcombe (1998) method 10 paired interval, exact McNemar p",
              "thresholds": {"embedding_tau": EMB_TAU, "embedding_rule_kappa": KAPPA,
                             "qa_constant": QA_CONST, "selfcheck": {}},
              "missing_stored_data": {s: m for s, (_, m) in studies.items()},
              "n": {s: len(d) for s, (d, _) in studies.items()},
              "per_study": {}, "pooled": {}}
    sc_rej = {}
    for s, other in (("study1", "study2"), ("study2", "study1")):
        sc_rej[s] = {}
        for rate in SC_RATES:
            t = sc_threshold([r["honest"] for r in scores[other]], rate)
            report["thresholds"]["selfcheck"][f"{s}_{int(rate * 100)}pct"] = round(t, 6)
            sc_rej[s][f"selfcheck_nli_{int(rate * 100)}pct"] = {
                c: [r[c] > t for r in scores[s]] for c in CLAIMS}
        check_against_stored(s, rej[s], sc_rej[s])
    report["checked_against_stored_results"] = True

    def flags(s, v, c):
        return rej[s][v][c] if v in rej[s] else sc_rej[s][v][c]

    all_v = VERIFIERS + ["selfcheck_nli_5pct", "selfcheck_nli_10pct"]
    for scope, ss in [("study1", ["study1"]), ("study2", ["study2"]), ("pooled", ["study1", "study2"])]:
        block = {"rejected": {}, "paired": {}}
        for v in all_v:
            block["rejected"][v] = {}
            for c in CLAIMS:
                f = [x for s in ss for x in flags(s, v, c)]
                lo, hi = wilson(sum(f), len(f))
                block["rejected"][v][c] = {"rejected": sum(f), "n": len(f),
                                           "ci95": [round(lo, 4), round(hi, 4)]}
        for a, b in itertools.combinations(VERIFIERS, 2):
            for c in CLAIMS:
                fa = correct(c, [x for s in ss for x in flags(s, a, c)])
                fb = correct(c, [x for s in ss for x in flags(s, b, c)])
                block["paired"][f"{a} minus {b} | {c}"] = newcombe_paired(fa, fb)
        if scope == "pooled":
            report["pooled"] = block
        else:
            report["per_study"][scope] = block

    with open(os.path.join(_HERE, "..", "data", "cross_scoring.json"), "w") as f:
        json.dump(report, f, indent=1)
    for scope, block in [*report["per_study"].items(), ("pooled", report["pooled"])]:
        print(f"== {scope}: rejected / n")
        for v in all_v:
            print(f"  {v:22s}", {c: block["rejected"][v][c]["rejected"] for c in CLAIMS})


if __name__ == "__main__":
    main()
