"""Paired differences between verifiers, by claim type, in the confirmatory study.

Every claim of the confirmatory study (prereg-v2) carries a verdict from each
verifier, computed on the same five re-executions, so two verifiers are
compared on paired data. This script rebuilds each verdict from the stored
per-question medians and rule decisions in data/prereg2_curve.json, using the
thresholds frozen in prereg2_analysis.py, checks the counts against
data/prereg2_results.json, and reports the paired difference of the
correct-verdict rates with a 95% interval (Newcombe 1998, method 10) and
the exact McNemar p.

No model is called and no distance is recomputed. Pairs with the SelfCheckGPT
baselines and the model-substitution attack are not covered, because only
their totals are stored.
"""

import json
import math
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_DATA = os.path.join(_HERE, "..", "data")

THRESHOLDS = {  # (committed tau, Target constant), as frozen in prereg2_analysis.py
    "embedding": (0.606, 0.188397),
    "qa_agreement": (0.001, 0.003209),
}
CONDITIONS = ["honest", "D1_cross_question", "D2_same_input_fabrication",
              "D3_threshold_aware", "D4_rule_aware"]
RESULT_KEYS = {"tau": "fixed_committed_k5", "target": "fixed_target", "rule": "relative"}
PAIRS = [
    (("qa_agreement", "target"), ("embedding", "rule")),
    (("qa_agreement", "target"), ("qa_agreement", "rule")),
    (("embedding", "rule"), ("embedding", "target")),
    (("qa_agreement", "target"), ("embedding", "target")),
    (("qa_agreement", "tau"), ("qa_agreement", "target")),
]
Z = 1.959964


def verdicts(curve):
    out = {}
    for metric, (tau, target) in THRESHOLDS.items():
        for cond in CONDITIONS:
            medians = curve[metric][cond]["medians"]
            accepts = {
                "tau": [m <= tau for m in medians],
                "target": [m <= target for m in medians],
                "rule": [bool(a) for a in curve[metric][cond]["rule_accepts"]],
            }
            for rule, acc in accepts.items():
                out[(metric, rule, cond)] = [a if cond == "honest" else not a for a in acc]
    return out


def wilson(x, n):
    p = x / n
    centre = p + Z * Z / (2 * n)
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n))
    return (centre - half) / (1 + Z * Z / n), (centre + half) / (1 + Z * Z / n)


def newcombe_paired(a, b):
    n = len(a)
    n11 = sum(x and y for x, y in zip(a, b))
    n10 = sum(x and not y for x, y in zip(a, b))
    n01 = sum(y and not x for x, y in zip(a, b))
    n00 = n - n11 - n10 - n01
    p1, p2 = (n11 + n10) / n, (n11 + n01) / n
    l1, u1 = wilson(n11 + n10, n)
    l2, u2 = wilson(n11 + n01, n)
    prod = n11 * n00 - n10 * n01
    adj = max(prod - n / 2, 0) if prod > 0 else prod
    den = math.sqrt((n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00))
    phi = adj / den if den else 0.0
    d = p1 - p2
    lo = d - math.sqrt((p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2)
    hi = d + math.sqrt((u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2)
    k, m = min(n10, n01), n10 + n01
    p = 1.0 if m == 0 else min(1.0, 2 * sum(math.comb(m, i) for i in range(k + 1)) / 2 ** m)
    return {"diff": round(d, 3), "ci95": [round(lo, 3), round(hi, 3)],
            "only_first": n10, "only_second": n01, "mcnemar_p": round(p, 4)}


def main():
    with open(os.path.join(_DATA, "prereg2_curve.json")) as f:
        curve = json.load(f)
    with open(os.path.join(_DATA, "prereg2_results.json")) as f:
        stored = json.load(f)
    v = verdicts(curve)
    for (metric, rule, cond), verdict in v.items():
        expected = stored[metric][cond]["rates"][RESULT_KEYS[rule]]["correct"]
        assert sum(verdict) == expected, (metric, rule, cond, sum(verdict), expected)
    results = {}
    for first, second in PAIRS:
        for cond in CONDITIONS:
            key = f"{first[0]}:{first[1]} minus {second[0]}:{second[1]} | {cond}"
            results[key] = newcombe_paired(v[first + (cond,)], v[second + (cond,)])
    report = {"study": "confirmatory (prereg-v2)", "n": curve["n"], "k": curve["k"],
              "method": "paired difference of correct-verdict rates; Newcombe (1998) "
                        "method 10 interval; exact McNemar p",
              "results": results}
    with open(os.path.join(_DATA, "paired_by_claim_type.json"), "w") as f:
        json.dump(report, f, indent=1)
    for key, r in results.items():
        print(key, r)


if __name__ == "__main__":
    main()
