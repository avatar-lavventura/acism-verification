"""Tests for the per-execution decision rule of Section 6.3.

These pin the two properties the paper's claim rests on, not the code's
plumbing. First, the rule is derived from the challenger's own samples, so a
claim sitting inside the spread of the re-executions is accepted and one
sitting outside it is rejected, whatever the absolute distances happen to be.
Second, the generated report reproduces the per-execution column of Table 2,
so a reader can check the paper against shipped code rather than a number
that appears only in the prose.

Loading the embedding model is slow, so the report is generated once for the
whole module.
"""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from analysis import relative_rule as rr

DATA = os.path.join(os.path.dirname(__file__), "..", "data")


def test_threshold_is_zero_when_the_re_executions_are_identical():
    """A deterministic stage collapses the rule to exact match.

    This is why the rule catches fabrications the fixed threshold misses on
    low-variance executions, and the attacker cannot predict which inputs
    those are.
    """
    assert rr.threshold(["same text", "same text", "same text"]) == 0.0


def test_a_claim_inside_the_spread_is_accepted_and_one_outside_is_rejected():
    re_runs = [
        "The Battle of Second Bull Run was fought first, in August 1862.",
        "Second Bull Run came first: August 1862.",
        "Second Bull Run (Aug 1862) preceded Cold Harbor (Jun 1864).",
    ]
    honest = "Second Bull Run was first, fought in August 1862."
    inverted = "Cold Harbor was fought first in 1862; Second Bull Run followed in 1864."

    assert rr.verdict(honest, re_runs)["verdict"] == "REPRODUCED"
    assert rr.verdict(inverted, re_runs)["verdict"] == "DIVERGED"


@pytest.fixture(scope="module")
def report():
    return rr.main()


def test_report_covers_every_re_executed_condition(report):
    conds = set(report["conditions"])
    assert {"honest", "D1_cross_question", "D2_same_input_fabrication",
            "D3_adaptive", "D4_relative_adaptive"} <= conds
    assert not any(c.startswith("W_withholding") for c in conds), \
        "withholding returns DIVERGED before any re-execution, so it has no threshold"


def test_report_reproduces_the_paper_per_execution_column(report):
    """Table 2's Per-exec. column must come from shipped code, not prose."""
    c = report["conditions"]
    assert (c["honest"]["correct"], c["honest"]["total"]) == (15, 15)
    assert (c["D1_cross_question"]["correct"], c["D1_cross_question"]["total"]) == (13, 14)
    assert (c["D2_same_input_fabrication"]["correct"],
            c["D2_same_input_fabrication"]["total"]) == (19, 29)
    assert (c["D3_adaptive"]["correct"], c["D3_adaptive"]["total"]) == (8, 15)
    assert (c["D4_relative_adaptive"]["correct"],
            c["D4_relative_adaptive"]["total"]) == (11, 15)


def test_the_k_sweep_at_full_k_is_the_column_the_paper_reports(report):
    """The sweep and the headline column must be the same computation.

    Every trial stored exactly five re-executions, so the k=5 slice of the
    sweep takes all of them and has to agree with the report's own conditions
    block. If it ever drifts, one of the two is reading different samples.
    """
    assert report["k_values"] == [3, 4, 5]
    top = report["k_sweep"]["k=5"]
    for condition, full in report["conditions"].items():
        assert (top[condition]["correct"], top[condition]["total"]) == \
            (full["correct"], full["total"]), condition


def test_the_sweep_covers_every_condition_at_every_k(report):
    """A condition missing at some k would silently shrink a denominator."""
    conds = set(report["conditions"])
    for k in report["k_values"]:
        assert set(report["k_sweep"][f"k={k}"]) == conds
        assert all(v["total"] == report["conditions"][c]["total"]
                   for c, v in report["k_sweep"][f"k={k}"].items())


def test_d4_stored_verdicts_agree_with_the_recomputation(report):
    """D4 ran with the rule live, so stored and recomputed verdicts must match.

    This is what makes the recomputation trustworthy for the earlier
    conditions, which have no stored verdict to compare against.
    """
    with open(os.path.join(DATA, "eval_adversarial_v2.json")) as f:
        adv = json.load(f)
    d4 = [t for t in adv["trials"] if t["condition"] == "D4_relative_adaptive"]
    assert d4, "D4 trials must be present"
    for t in d4:
        stored = t["challenge"]["relative_verdict"]["verdict"]
        recomputed = rr.verdict(t["claimed_output"], t["challenge"]["re_run_texts"])["verdict"]
        assert stored == recomputed
