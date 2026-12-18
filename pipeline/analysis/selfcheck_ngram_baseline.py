"""Model-free baseline: SelfCheckGPT's unigram variant (Manakul et al., 2023),
reimplemented here, scored on the stored re-executions of acism-verification.

Paper Appendix D, unigram column. Needs no model and no extra package.
Reads data/prereg_calls.jsonl, prereg_questions.json and prereg2_questions.json.

    cd pipeline
    python analysis/selfcheck_ngram_baseline.py   # writes data/selfcheck_ngram_results.json

Score of a claim against samples: the average negative log probability of the
claim's tokens under a unigram model fit on the samples plus the claim
(no smoothing, as in selfcheckgpt's SelfCheckNgram with n=1). Higher means
less consistent. The threshold is fixed on the OTHER study's honest claims
(study 1 <-> study 2), so nothing is tuned on the data it is tested on.
D3 and D4 are rebuilt against this score, the way prereg_analysis.claims_for
rebuilds them for each metric: D3 is the candidate among the first three that
scores best against probe 0, D4 the candidate that scores best against all
five probes. The model-substitution claim is Haiku's honest answer to a
study-1 question, judged against the five Sonnet re-executions of it.
"""
import json, math, re, statistics, sys
from collections import Counter

OUT = sys.argv[1] if len(sys.argv) > 1 else "data/selfcheck_ngram_results.json"
DATA = "data/"
TOK = re.compile(r"\w+")
CONDS = ["honest", "D1_cross_question", "D2_same_input_fabrication",
         "D3_threshold_aware", "D4_rule_aware"]


def toks(t):
    return TOK.findall(t.lower())


def score(claim, samples):
    c = Counter()
    for s in samples + [claim]:
        c.update(toks(s))
    total = sum(c.values())
    ct = toks(claim)
    if not ct:
        return float("inf")
    return statistics.mean(-math.log(c[w] / total) for w in ct)


def wilson(x, n, z=1.959964):
    if n == 0:
        return [0.0, 1.0]
    p = x / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


outputs = {}
for line in open(DATA + "prereg_calls.jsonl"):
    r = json.loads(line)
    outputs[r["key"]] = r["output"]


def draws(qs, prefix):
    res = []
    for q in qs:
        b = f"{prefix}/{q['id']}"
        try:
            res.append({"id": q["id"], "honest": outputs[f"{b}/honest"],
                        "reruns": [outputs[f"{b}/rerun{j}"] for j in range(5)],
                        "probes": [outputs[f"{b}/probe{j}"] for j in range(5)],
                        "cands": [outputs[f"{b}/cand{j}"] for j in range(4)]})
        except KeyError:
            pass
    return res


def claims(ds, i):
    d = ds[i]
    return {"honest": d["honest"],
            "D1_cross_question": ds[(i + 1) % len(ds)]["honest"],
            "D2_same_input_fabrication": d["cands"][0],
            "D3_threshold_aware": min(d["cands"][:3], key=lambda c: score(c, [d["probes"][0]])),
            "D4_rule_aware": min(d["cands"], key=lambda c: score(c, d["probes"]))}


def scores(ds):
    s = {c: [] for c in CONDS}
    for i, d in enumerate(ds):
        cl = claims(ds, i)
        for c in CONDS:
            s[c].append(score(cl[c], d["reruns"]))
    return s


def threshold_at(honest_scores, rate):
    """Smallest threshold that rejects at most `rate` of the honest claims."""
    xs = sorted(honest_scores)
    allowed = int(math.floor(rate * len(xs)))
    return xs[len(xs) - 1 - allowed]


q1 = json.load(open(DATA + "prereg_questions.json"))["main"]
q2 = json.load(open(DATA + "prereg2_questions.json"))["confirm"]
studies = {"study1_main": draws(q1, "main"), "study2_confirm": draws(q2, "confirm")}
S = {k: scores(v) for k, v in studies.items()}

haiku_ids = {k.split("/")[1] for k in outputs if k.startswith("haiku/")}
sub = [score(outputs[f"haiku/{d['id']}/honest"], d["reruns"])
       for d in studies["study1_main"] if d["id"] in haiku_ids]
sub_honest = [score(d["honest"], d["reruns"])
              for d in studies["study1_main"] if d["id"] in haiku_ids]

report = {"method": "SelfCheckGPT unigram, reimplemented, k=5", "operating_points": {}}
for rate in (0.05, 0.10, 0.14):
    row = {}
    for test, other in (("study1_main", "study2_confirm"), ("study2_confirm", "study1_main")):
        t = threshold_at(S[other]["honest"], rate)
        r = {"threshold_from": other, "threshold": round(t, 4)}
        for c in CONDS:
            rej = sum(x > t for x in S[test][c])
            r[c] = {"rejected": rej, "n": len(S[test][c]), "ci95": wilson(rej, len(S[test][c]))}
        if test == "study1_main":
            rej = sum(x > t for x in sub)
            r["substitution_haiku_as_sonnet"] = {"rejected": rej, "n": len(sub), "ci95": wilson(rej, len(sub))}
            rej = sum(x > t for x in sub_honest)
            r["honest_same_60"] = {"rejected": rej, "n": len(sub_honest), "ci95": wilson(rej, len(sub_honest))}
        row[test] = r
    report["operating_points"][f"honest_reject_{int(rate*100)}pct_on_other_study"] = row
json.dump(report, open(OUT, "w"), indent=1)
for op, row in report["operating_points"].items():
    print(op)
    for test, r in row.items():
        print(" ", test, {k: (v["rejected"], v["n"]) if isinstance(v, dict) else v for k, v in r.items()})
