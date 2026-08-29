"""Tests for the matched-operating-point comparison of Section 6.4.

Comparing the fixed threshold's 2 of 29 against the per-execution rule's 19
of 29 is only a comparison of rules if both are read at the same
false-rejection rate; otherwise the gap could be nothing more than one rule
sitting at a tighter point than the other. These tests pin the two things a
reader cannot verify from the prose alone: that the swept threshold still
agrees with the committed rule's own stored verdicts (so the sweep is reading
the same data, not a different one), and that the matched point and the D4
attacker's accounting are what the paper reports rather than numbers that
appear only there.
"""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from analysis import matched_operating_point as mop

DATA = os.path.join(os.path.dirname(__file__), "..", "data")


@pytest.fixture(scope="module")
def report():
    return mop.main()


def test_sweep_agrees_with_the_committed_thresholds_own_verdicts(report):
    """The swept curve must reproduce Table 2's k=5 column at tau=0.608.

    If the sweep read a different set of distances than eval_adversarial.py
    did, this is the check that would catch it before the matched point is
    trusted at all.
    """
    tau = report["committed_tau"]
    at_tau = max((p for p in report["sweep"] if p["tau"] <= tau),
                 key=lambda p: p["tau"])
    with open(os.path.join(DATA, "eval_adversarial_v2.json")) as f:
        adv = json.load(f)
    stored = {}
    for trial in adv["trials"]:
        if trial["condition"].startswith("W_withholding"):
            continue
        verdict = trial["challenge"]["verdicts"]["k=5"]["verdict"]
        stored[trial["condition"]] = stored.get(trial["condition"], 0) + (
            verdict == "DIVERGED")
    assert at_tau["honest_rejected"] == stored["honest"]
    for condition, detected in stored.items():
        if condition == "honest":
            continue
        assert at_tau[condition]["detected"] == detected, condition


def test_matched_point_at_zero_honest_rejections_is_what_the_paper_reports(report):
    """Section 6.4: tau=0.437 detects 9 of 29 on D2, 3 of 15 on D3, 2 of 15 on D4."""
    m = report["matched"]["0"]
    assert round(m["tau"], 3) == 0.437
    assert m["honest_rejected"] == 0
    assert (m["D2_same_input_fabrication"]["detected"],
            m["D2_same_input_fabrication"]["total"]) == (9, 29)
    assert (m["D3_adaptive"]["detected"], m["D3_adaptive"]["total"]) == (3, 15)
    assert (m["D4_relative_adaptive"]["detected"],
            m["D4_relative_adaptive"]["total"]) == (2, 15)


def test_matched_point_allowing_two_false_rejections_reaches_13_of_29(report):
    """Section 6.4: allowed 2 false rejections in 15, the constant reaches 13 of 29."""
    m = report["matched"]["2"]
    assert m["honest_rejected"] <= 2
    assert m["D2_same_input_fabrication"]["detected"] == 13


def test_d4_accounting_matches_the_papers_reconciliation(report):
    """Section 6.4's D4 paragraph, numeral for numeral.

    8 of 11 detections are too tight to have been avoidable by exact
    knowledge of the threshold; the other 3 turn on the attacker's own
    threshold estimate, unbiased in aggregate (median error 0.000) but wrong
    trial by trial (mean +0.027, sd 0.072); it expected to clear in 7 of 15
    and 3 of those did, so a fourth clear was one it expected to lose; and an
    attacker free to abstain on its tightly-pinned predicted losses reaches
    6 of 10, or 4 of 7 abstaining on every predicted loss regardless of how
    loosely pinned.
    """
    d = report["d4_accounting"]
    assert d["trials"] == 15
    assert d["detected"] == 11
    assert d["detections_too_tight_to_clear"] == 8
    assert d["detections_from_missed_aim"] == 3
    assert d["threshold_error_median"] == 0.0
    assert round(d["threshold_error_mean"], 3) == 0.027
    assert round(d["threshold_error_sd"], 3) == 0.072
    assert d["threshold_error_signs"] == {"over": 7, "under": 5, "exact": 3}
    assert d["expected_to_pass"] == 7
    assert d["expected_to_pass_and_cleared"] == 3
    assert d["expected_to_lose_and_cleared"] == 1
    assert d["abstained"] == 5
    assert d["abstained_all_detected"] is True
    assert (d["selective_detected"], d["selective_total"]) == (6, 10)
    assert d["abstain_on_every_predicted_loss"] == {"detected": 4, "total": 7}
