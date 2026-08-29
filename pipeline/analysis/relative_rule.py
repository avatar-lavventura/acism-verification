"""The per-execution decision rule of Section 6.4, recomputed from stored texts.

Trials run before this rule existed carry no `relative_verdict` in their
challenge record, so the comparison in Table 1 cannot be read off the data
file alone. Every trial does store `claimed_output` and the `re_run_texts`
the challenger drew, which is everything the rule needs, so this module
recomputes it uniformly for every condition and writes the result beside the
other generated numbers. A reader checking the paper's per-execution column
runs this rather than trusting a figure that appears nowhere in the data.

The rule: a fixed threshold has to be loose enough for the noisiest execution
the protocol will ever judge, so it is far too loose for any particular one.
Derive it per execution instead. Take the pairwise distances among the k
re-executions, and accept only if the claim's median distance to them falls
within K standard deviations of how far they sit from each other.

K is fixed at 1.0. It was chosen on an earlier and smaller sample that the
current D2 trials replaced, so D2 here is a held-out test of a predeclared
rule rather than a fit. Do not tune it against this data; doing so would
reproduce exactly the defect the fixed threshold has.

Both sides of the predicate move with k: more re-executions sharpen the
claim's median distance and the spread it is judged against at once, so the
rule's behaviour under k is not read off the fixed threshold's sweep. The
report therefore recomputes every condition at each k in K_VALUES, taking the
first k stored re-executions exactly as eval_adversarial.py does for the fixed
threshold, so the two sweeps are read off the same samples. k < 3 is out of
scope: two re-executions give one pairwise distance and a zero spread.
"""

import functools
import itertools
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import semantic_metric  # noqa: E402

K_RELATIVE = 1.0
K_VALUES = (3, 4, 5)

_HERE = os.path.dirname(os.path.abspath(__file__))
_DATA = os.path.join(_HERE, "..", "data")
ADVERSARIAL_PATH = os.path.join(_DATA, "eval_adversarial_v2.json")
OUT_PATH = os.path.join(_DATA, "relative_rule.json")

# Withholding returns DIVERGED before any re-execution runs, so there are no
# samples to derive a threshold from and no verdict to recompute.
SKIP_PREFIXES = ("W_withholding",)


@functools.lru_cache(maxsize=None)
def _distance(text_a: str, text_b: str) -> float:
    """semantic_metric.distance, memoised.

    The k sweep re-reads the same pairs at every k, since the samples at k=3
    are a prefix of those at k=5, so without this the report embeds each pair
    once per k.
    """
    return semantic_metric.distance(text_a, text_b)


def threshold(re_runs: list) -> float:
    """mean + K*sd of the pairwise distances among the re-executions."""
    inner = [_distance(a, b)
             for a, b in itertools.combinations(re_runs, 2)]
    return statistics.mean(inner) + K_RELATIVE * statistics.pstdev(inner)


def verdict(claimed_output: str, re_runs: list) -> dict:
    """Accept iff the claim sits inside the spread the re-executions show."""
    outer = [_distance(claimed_output, r) for r in re_runs]
    med = statistics.median(outer)
    thr = threshold(re_runs)
    return {
        "median_distance": round(med, 4),
        "threshold": round(thr, 4),
        "verdict": "REPRODUCED" if med <= thr else "DIVERGED",
    }


def tally(trials: list, honest: bool, k: int | None = None) -> dict:
    """Correct verdicts over the trials, on the first k re-executions of each."""
    correct = total = 0
    for t in trials:
        re_runs = (t["challenge"].get("re_run_texts") or [])[:k]
        if len(re_runs) < 3:
            continue
        v = verdict(t["claimed_output"], re_runs)["verdict"]
        total += 1
        correct += (v == "REPRODUCED") if honest else (v == "DIVERGED")
    return {"correct": correct, "total": total,
            "rate": round(correct / total, 4) if total else None}


def main() -> dict:
    with open(ADVERSARIAL_PATH) as f:
        adv = json.load(f)

    by_condition = {}
    for t in adv["trials"]:
        if t["condition"].startswith(SKIP_PREFIXES):
            continue
        by_condition.setdefault(t["condition"], []).append(t)

    report = {"k_relative": K_RELATIVE, "k_values": list(K_VALUES),
              "conditions": {}, "k_sweep": {}}
    for condition, trials in sorted(by_condition.items()):
        report["conditions"][condition] = tally(trials, condition == "honest")
        for k in K_VALUES:
            report["k_sweep"].setdefault(f"k={k}", {})[condition] = tally(
                trials, condition == "honest", k)

    with open(OUT_PATH, "w") as f:
        json.dump(report, f, indent=2)
    return report


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
