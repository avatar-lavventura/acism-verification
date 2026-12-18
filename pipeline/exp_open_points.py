"""Exploratory experiments for three points the reviewers left open (not
pre-registered, no LLM calls, no anchoring):

  E1  attacks on the retriever and tool stages, not only on the model stage;
  E2  a recorder that fakes the execution context c_i that a challenger
      replays (retriever jitter seed, tool draw, model id);
  E3  is not run here: it needs fresh claude-sonnet-5-5 calls and a funded
      Sepolia key (see README_open_points.md).

Retriever. stage_retriever.py ranks HotpotQA's 10 candidate paragraphs by
cosine similarity and optionally adds Gaussian jitter (jitter_std) with a seed
that is recorded in c_i. --scorer minilm uses the paper's all-MiniLM-L6-v2;
--scorer tfidf is a stand-in for machines where those weights cannot be
downloaded. The challenger either replays the committed seed ("replay") or
draws fresh seeds for k=5 re-executions ("fresh"). Distance between two
retrieved title sets is the Jaccard distance.

Tool. stage_tool.py stores the random.org draw in c_i and the challenger
replays it. The draws here come from numpy, since a uniform draw is all the
argument needs; random.org is not called.

Model. The Haiku-as-Sonnet numbers are read from the stored results of the
robustness check (prereg_results_haiku.json, substitution_results.json).

    cd pipeline
    python exp_open_points.py --scorer tfidf      # or --scorer minilm
"""

import argparse
import itertools
import json
import statistics

import numpy as np
import pandas as pd

K = 5
KAPPA = 1.0
TOP_K = 2
SIGMAS = (0.0, 0.005, 0.01, 0.02, 0.05)
GRIND_BUDGET = 1000


def load_questions() -> list:
    ids = [q["id"] for q in json.load(open("data/questions_subset.json"))]
    p1 = json.load(open("data/prereg_questions.json"))
    ids += [q["id"] for q in p1["calibration"] + p1["main"]]
    ids += [q["id"] for q in json.load(open("data/prereg2_questions.json"))["confirm"]]
    df = pd.read_parquet("data/hotpot_dev_distractor.parquet").set_index("id")
    out = []
    for qid in dict.fromkeys(ids):
        r = df.loc[qid]
        titles = list(r["context"]["title"])
        texts = [" ".join(s) for s in r["context"]["sentences"]]
        out.append({"id": qid, "question": r["question"], "titles": titles,
                    "texts": texts, "gold": set(r["supporting_facts"]["title"])})
    return out


def score_fn(name: str, questions: list):
    if name == "minilm":
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer("all-MiniLM-L6-v2")

        def scores(q):
            qe = m.encode(q["question"], normalize_embeddings=True)
            pe = m.encode(q["texts"], normalize_embeddings=True)
            return pe @ qe
        return scores
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    vec.fit([t for q in questions for t in q["texts"]] + [q["question"] for q in questions])

    def scores(q):
        pe = vec.transform(q["texts"])
        qe = vec.transform([q["question"]])
        return (pe @ qe.T).toarray().ravel()
    return scores


def ranked(raw, sigma, seed):
    s = raw if sigma == 0 else raw + np.random.default_rng(seed).normal(0, sigma, raw.shape)
    return frozenset(np.argsort(-s)[:TOP_K].tolist())


def jacc(a, b):
    return 1 - len(a & b) / len(a | b)


def verdicts(claim, reruns):
    """Accept/reject under the fixed and per-execution rules on fresh reruns."""
    d = [jacc(claim, r) for r in reruns]
    med = statistics.median(d)
    pair = [jacc(a, b) for a, b in itertools.combinations(reruns, 2)]
    cutoff = statistics.mean(pair) + KAPPA * statistics.pstdev(pair)
    return {"fixed_tau0": med <= 0, "fixed_tau_one_overlap": med <= 2 / 3 + 1e-9,
            "per_execution": med <= cutoff + 1e-12}


def retriever(questions, scores):
    rng = np.random.default_rng(20261218)
    res = {}
    raws = [scores(q) for q in questions]
    for sigma in SIGMAS:
        tally = {}

        def add(cond, rule, accepted):
            t = tally.setdefault(cond, {}).setdefault(rule, [0, 0])
            t[0] += int(accepted)
            t[1] += 1

        grind_ok, grind_n, harm_acc, harm_n = 0, 0, 0, 0
        unstable = 0
        for qi, (q, raw) in enumerate(zip(questions, raws)):
            order = np.argsort(-raw).tolist()
            seed = int(rng.integers(2**32))
            honest = ranked(raw, sigma, seed)
            reruns = [ranked(raw, sigma, int(rng.integers(2**32))) for _ in range(K)]
            unstable += int(any(r != honest for r in reruns))
            # cross-question: titles of another question are not candidates here
            d1 = frozenset({-1, -2})
            near = frozenset(order[:1] + [order[2]])           # rank 3 swapped in
            far_i = order[int(rng.integers(2, len(order)))]
            far = frozenset([order[0], far_i])                  # random rank 3..10
            claims = {"honest": honest, "D1_cross_question": d1,
                      "R_swap_near_tie": near, "R_swap_random": far}
            for cond, c in claims.items():
                for rule, ok in verdicts(c, reruns).items():
                    add(cond, rule, ok)
                add(cond, "replay_committed_seed", c == honest)
            # seed grinding: commit a seed whose jittered ranking holds rank 3
            target = order[2]
            g = None
            if sigma > 0:
                for _ in range(GRIND_BUDGET):
                    s = int(rng.integers(2**32))
                    if target in ranked(raw, sigma, s):
                        g = ranked(raw, sigma, s)
                        break
            grind_n += 1
            if g is not None:
                grind_ok += 1
                for rule, ok in verdicts(g, reruns).items():
                    add("R_seed_grinding", rule, ok)
                add("R_seed_grinding", "replay_committed_seed", True)
                gold_idx = {i for i, t in enumerate(q["titles"]) if t in q["gold"]}
                if len(gold_idx & honest) > len(gold_idx & g):
                    harm_n += 1
            else:
                add("R_seed_grinding", "replay_committed_seed", False)
        res[str(sigma)] = {
            "honest_unstable_questions": [unstable, len(questions)],
            "grinding_success": [grind_ok, grind_n],
            "grinding_drops_gold_paragraph": harm_n,
            "accepted": tally,
        }
    return res


def tool(n=10000, lo=1, hi=1_000_000):
    rng = np.random.default_rng(7)
    honest = rng.integers(lo, hi + 1, n)
    fake = rng.integers(lo, hi + 1, n)
    rerun = rng.integers(lo, hi + 1, (n, K))
    dist = lambda y: np.median(np.abs(rerun - y[:, None]) / (hi - lo), axis=1)
    dh, df_ = dist(honest), dist(fake)
    auc = float((df_[:, None] > dh[None, :]).mean())
    grid = [0.05, 0.1, 0.2, 0.3, 0.5]
    return {
        "replay_c_i_consistent_fake": {"fabrications_accepted": [n, n], "honest_accepted": [n, n]},
        "replay_output_changed_c_i_kept": {"fabrications_accepted": [int((fake == honest).sum()), n]},
        "fresh_reexecution": {
            "auc_fabricated_vs_honest": round(auc, 4),
            "by_tau": {str(t): {"honest_accepted": int((dh <= t).sum()),
                                 "fabrications_accepted": int((df_ <= t).sum()), "n": n}
                       for t in grid},
        },
    }


def model_stage():
    h = json.load(open("data/prereg_results_haiku.json"))["metrics"]["embedding"]["rates"]["honest"]
    s = json.load(open("data/substitution_results.json"))["substitution"]
    return {
        "challenger_uses_policy_model": {
            "per_execution_detected": s["embedding_per_execution_rule"]["substitution_detected"],
            "committed_tau_detected": s["embedding_committed_tau"]["substitution_detected"]},
        "challenger_uses_c_i_model_haiku": {
            "per_execution_accepted": h["relative_k5"],
            "fixed_tau_haiku_calibrated_accepted": h["fixed_k5"]},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scorer", choices=["tfidf", "minilm"], default="tfidf")
    a = ap.parse_args()
    qs = load_questions()
    out = {"scorer": a.scorer, "n_questions": len(qs), "k": K, "kappa": KAPPA,
           "top_k": TOP_K, "grind_budget": GRIND_BUDGET,
           "retriever": retriever(qs, score_fn(a.scorer, qs)),
           "tool": tool(), "model_stage_c_i": model_stage()}
    path = f"data/exp_open_points_{a.scorer}.json"
    json.dump(out, open(path, "w"), indent=1, default=list)
    print(json.dumps(out, indent=1, default=list))


if __name__ == "__main__":
    main()
