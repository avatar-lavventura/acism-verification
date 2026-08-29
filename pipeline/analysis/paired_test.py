"""Paired significance test for the committed threshold vs. the per-execution
rule of Section 6.4, both evaluated on the identical k=5 re-execution samples.

Table 1 reports the two rules as separate proportions with separate Wilson
intervals. That understates the comparison: every trial carries both a
committed-threshold (tau=0.608) verdict and a per-execution verdict computed
from the same five re-executions, so the two columns are paired, not
independent samples. McNemar's exact test on the discordant pairs is the
right tool for "did changing the rule change the verdict on the same trial",
which is exactly the paper's claim in Section 7 ("changing only what the
claim is compared against moved detection where no k did").
"""

import itertools
import json
import os
import statistics
import sys

from scipy.stats import binomtest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import semantic_metric  # noqa: E402

K_RELATIVE = 1.0
TAU = 0.608

_HERE = os.path.dirname(os.path.abspath(__file__))
_DATA = os.path.join(_HERE, "..", "data")
ADVERSARIAL_PATH = os.path.join(_DATA, "eval_adversarial_v2.json")
OUT_PATH = os.path.join(_DATA, "paired_test.json")

CONDITIONS = ("D2_same_input_fabrication", "D3_adaptive", "D4_relative_adaptive")


def per_exec_verdict(claimed_output: str, re_runs: list) -> str:
    inner = [semantic_metric.distance(a, b) for a, b in itertools.combinations(re_runs, 2)]
    thr = statistics.mean(inner) + K_RELATIVE * statistics.pstdev(inner)
    outer = [semantic_metric.distance(claimed_output, r) for r in re_runs]
    return "REPRODUCED" if statistics.median(outer) <= thr else "DIVERGED"


def main() -> dict:
    with open(ADVERSARIAL_PATH) as f:
        adv = json.load(f)

    report = {}
    for condition in CONDITIONS:
        trials = [t for t in adv["trials"] if t["condition"] == condition]
        # both_correct/only_committed/only_per_exec/both_wrong count trials by
        # whether each rule reached the correct (DIVERGED, since these are
        # dishonest conditions) verdict.
        both_correct = only_committed = only_per_exec = both_wrong = 0
        for t in trials:
            re_runs = t["challenge"].get("re_run_texts") or []
            if len(re_runs) < 3:
                continue
            committed_correct = t["challenge"]["verdicts"]["k=5"]["verdict"] == "DIVERGED"
            per_exec_correct = per_exec_verdict(t["claimed_output"], re_runs) == "DIVERGED"
            if committed_correct and per_exec_correct:
                both_correct += 1
            elif committed_correct and not per_exec_correct:
                only_committed += 1
            elif not committed_correct and per_exec_correct:
                only_per_exec += 1
            else:
                both_wrong += 1

        # McNemar's exact test on the discordant pairs: does the per-execution
        # rule detect trials the committed threshold misses more often than
        # the reverse?
        n_discordant = only_committed + only_per_exec
        if n_discordant:
            p_value = binomtest(only_per_exec, n_discordant, 0.5).pvalue
        else:
            p_value = None

        report[condition] = {
            "both_correct": both_correct,
            "only_per_exec_correct": only_per_exec,
            "only_committed_correct": only_committed,
            "both_wrong": both_wrong,
            "mcnemar_exact_p": round(p_value, 6) if p_value is not None else None,
        }

    with open(OUT_PATH, "w") as f:
        json.dump(report, f, indent=2)
    return report


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
