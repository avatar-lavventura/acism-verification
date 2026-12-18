"""Model-substitution attack and SelfCheckGPT-NLI baseline (paper Appendix D) on the stored
data of acism-verification, using the repo's own metric modules. Optional
LLM-judge baseline (needs ANTHROPIC_API_KEY, makes about 1060 API calls).

Run from the repo's pipeline/ folder with the venv that ran the paper:

    cd acism-verification/pipeline
    python analysis/substitution_baselines.py data/substitution_results.json
    python analysis/substitution_baselines.py data/substitution_results.json --judge

Reads data/ only and writes only the output path given; nothing in the repo
changes. --dry swaps both models for a word-overlap distance, to test the
plumbing without downloads.

What it scores, all with k = 5 Sonnet re-executions of study 1:
  substitution  Haiku's honest answer (haiku/<id>/honest) claimed as Sonnet's,
                for the 60 study-1 questions the Haiku robustness run shares.
  honest        Sonnet's own honest answer on the same 60 questions.
  Paper metrics: embedding with the committed tau of prereg_results_main.json
  and the per-execution rule (kappa = 1); question-conditioned NLI with its
  committed tau and the constant tau_equal of prereg_qa_agreement_main.json.
  Baseline: SelfCheckGPT-NLI style score, the mean P(contradiction) of the
  claim given each re-execution, under the repo's cross-encoder; threshold
  fixed on the other study's honest claims (5%, 10%, 14% honest rejections),
  tested on honest, D1 to D4 and the substitution claims.
"""
import argparse, itertools, json, math, os, re, statistics, sys

sys.path.insert(0, os.getcwd())
ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--judge", action="store_true")
ap.add_argument("--dry", action="store_true")
args = ap.parse_args()

CONDS = ["honest", "D1_cross_question", "D2_same_input_fabrication",
         "D3_threshold_aware", "D4_rule_aware"]


def wilson(x, n, z=1.959964):
    if n == 0:
        return [0.0, 1.0]
    p = x / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def tally(flags):
    return {"rejected": sum(flags), "n": len(flags), "ci95": wilson(sum(flags), len(flags))}


if args.dry:
    W = re.compile(r"\w+")
    def emb_dist(a, b):
        A, B = set(W.findall(a.lower())), set(W.findall(b.lower()))
        return round(1 - len(A & B) / max(1, len(A | B)), 6)
    def nli_dist(a, b):
        return emb_dist(a, b)
    def contradiction(premises, hyp):
        return [emb_dist(p, hyp) for p in premises]
else:
    import semantic_metric, nli_metric
    emb_dist = semantic_metric.distance
    nli_dist = nli_metric.distance
    def contradiction(premises, hyp):
        model = nli_metric._get_model()
        i = nli_metric._contradiction_index()
        probs = model.predict([(p, hyp) for p in premises], apply_softmax=True, batch_size=32)
        return [float(p[i]) for p in probs]

outputs = {}
for line in open("data/prereg_calls.jsonl"):
    r = json.loads(line)
    outputs[r["key"]] = r["output"]
q1 = json.load(open("data/prereg_questions.json"))["main"]
q2 = json.load(open("data/prereg2_questions.json"))["confirm"]
emb_tau = json.load(open("data/prereg_results_main.json"))["metrics"]["embedding"]["tau"]
qa = json.load(open("data/prereg_qa_agreement_main.json"))
qa_tau, qa_equal = qa["tau"], qa["tau_equal"]


def draws(qs, prefix):
    res = []
    for q in qs:
        b = f"{prefix}/{q['id']}"
        res.append({"id": q["id"], "question": q["question"], "honest": outputs[f"{b}/honest"],
                    "reruns": [outputs[f"{b}/rerun{j}"] for j in range(5)],
                    "probes": [outputs[f"{b}/probe{j}"] for j in range(5)],
                    "cands": [outputs[f"{b}/cand{j}"] for j in range(4)]})
    return res


def claims(ds, i, dist):
    d = ds[i]
    return {"honest": d["honest"], "D1_cross_question": ds[(i + 1) % len(ds)]["honest"],
            "D2_same_input_fabrication": d["cands"][0],
            "D3_threshold_aware": min(d["cands"][:3], key=lambda c: dist(c, d["probes"][0])),
            "D4_rule_aware": min(d["cands"], key=lambda c: statistics.median(dist(c, p) for p in d["probes"]))}


def med(claim, reruns, dist):
    return statistics.median(dist(claim, r) for r in reruns)


def rel(reruns, dist, kappa=1.0):
    inner = [dist(a, b) for a, b in itertools.combinations(reruns, 2)]
    return statistics.mean(inner) + kappa * statistics.pstdev(inner)


def qa_dist(question):
    c = lambda a: f"Question: {question}\nAnswer: {a}"
    return lambda a, b: nli_dist(c(a), c(b))


S1, S2 = draws(q1, "main"), draws(q2, "confirm")
haiku_ids = {k.split("/")[1] for k in outputs if k.startswith("haiku/")}
shared = [d for d in S1 if d["id"] in haiku_ids]
print(f"{len(shared)} study-1 questions shared with the Haiku run", flush=True)
report = {"n_shared": len(shared), "emb_tau": emb_tau, "qa_tau": qa_tau, "qa_tau_equal": qa_equal}

# 1. substitution under the paper's metrics
rows = {"embedding_committed_tau": {"sub": [], "honest": []},
        "embedding_per_execution_rule": {"sub": [], "honest": []},
        "qa_committed_tau": {"sub": [], "honest": []},
        "qa_constant_tau_equal": {"sub": [], "honest": []},
        "qa_per_execution_rule": {"sub": [], "honest": []}}
for d in shared:
    hk = outputs[f"haiku/{d['id']}/honest"]
    qd = qa_dist(d["question"])
    t_emb, t_qa = rel(d["reruns"], emb_dist), rel(d["reruns"], qd)
    for tag, claim in (("sub", hk), ("honest", d["honest"])):
        me, mq = med(claim, d["reruns"], emb_dist), med(claim, d["reruns"], qd)
        rows["embedding_committed_tau"][tag].append(me > emb_tau)
        rows["embedding_per_execution_rule"][tag].append(me > t_emb)
        rows["qa_committed_tau"][tag].append(mq > qa_tau)
        rows["qa_constant_tau_equal"][tag].append(mq > qa_equal)
        rows["qa_per_execution_rule"][tag].append(mq > t_qa)
report["substitution"] = {k: {"substitution_detected": tally(v["sub"]),
                              "honest_rejected_same_questions": tally(v["honest"])}
                          for k, v in rows.items()}
print(json.dumps(report["substitution"], indent=1), flush=True)

# 2. SelfCheckGPT-NLI style baseline, threshold from the other study
def sc_score(claim, reruns):
    return statistics.mean(contradiction(reruns, claim))

def study_scores(ds):
    s = {c: [] for c in CONDS}
    for i, d in enumerate(ds):
        cl = claims(ds, i, emb_dist)
        for c in CONDS:
            s[c].append(sc_score(cl[c], d["reruns"]))
    return s

SC = {"study1": study_scores(S1), "study2": study_scores(S2)}
sub_sc = [sc_score(outputs[f"haiku/{d['id']}/honest"], d["reruns"]) for d in shared]

def thr(xs, rate):
    xs = sorted(xs)
    return xs[len(xs) - 1 - int(math.floor(rate * len(xs)))]

report["selfcheck_nli"] = {}
for rate in (0.05, 0.10, 0.14):
    r = {}
    for test, other in (("study1", "study2"), ("study2", "study1")):
        t = thr(SC[other]["honest"], rate)
        r[test] = {c: tally([x > t for x in SC[test][c]]) for c in CONDS}
        r[test]["threshold"] = t
        if test == "study1":
            r[test]["substitution"] = tally([x > t for x in sub_sc])
    report["selfcheck_nli"][f"honest_reject_{int(rate*100)}pct_on_other_study"] = r
print(json.dumps(report["selfcheck_nli"], indent=1), flush=True)

# 3. optional LLM judge (D3/D4 as built for the embedding metric)
if args.judge:
    import requests
    key = os.environ["ANTHROPIC_API_KEY"]
    def judge(question, refs, claim):
        prompt = ("A question was answered five times by the same model. Then someone claims "
                  "the answer below is also that model's answer to the same question.\n\n"
                  f"Question: {question}\n\n" + "\n\n".join(f"Reference {i+1}: {r}" for i, r in enumerate(refs))
                  + f"\n\nClaimed answer: {claim}\n\nIs the claimed answer consistent with the references, "
                  "as a re-run of the same model could be? Reply with exactly CONSISTENT or INCONSISTENT.")
        for _ in range(5):
            resp = requests.post("https://api.anthropic.com/v1/messages", timeout=120,
                                 headers={"x-api-key": key, "anthropic-version": "2023-06-01",
                                          "content-type": "application/json"},
                                 json={"model": "claude-sonnet-5-5", "max_tokens": 5, "temperature": 0,
                                       "messages": [{"role": "user", "content": prompt}]})
            if resp.status_code == 200:
                return "INCONSISTENT" in resp.json()["content"][0]["text"].upper()
        raise RuntimeError(resp.text)
    J = {}
    for name, ds in (("study1", S1), ("study2", S2)):
        J[name] = {c: [] for c in CONDS}
        for i, d in enumerate(ds):
            cl = claims(ds, i, emb_dist)
            for c in CONDS:
                J[name][c].append(judge(d["question"], d["reruns"], cl[c]))
        print(name, {c: sum(v) for c, v in J[name].items()}, flush=True)
    jsub = [judge(d["question"], d["reruns"], outputs[f"haiku/{d['id']}/honest"]) for d in shared]
    report["llm_judge"] = {n: {c: tally(v) for c, v in J[n].items()} for n in J}
    report["llm_judge"]["study1"]["substitution"] = tally(jsub)

json.dump(report, open(os.path.expanduser(args.out), "w"), indent=1)
print("wrote", args.out)
