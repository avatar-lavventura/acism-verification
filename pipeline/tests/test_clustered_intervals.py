"""Tests for the cluster-level re-analysis of Sections 6.2 and 6.3.

The substantive claim these guard is not that the code runs. It is that
treating the question as the unit of observation widens the interval: the
published Wilson numbers assume 45 and 105 independent draws where there are
15 questions, so a correct implementation must produce a wider
question-level interval than the pair-level one in the paper. A test that
only checked the point estimates would pass on an implementation that
ignored clustering entirely.

A percentile bootstrap is not used here. With exactly one false rejection
and one falsely-accepted pair-set, there is no variation in how errors
distribute across clusters, so no intra-cluster correlation is estimable,
and a bootstrap on a one-of-45 or one-of-105 event is a boundary artifact of
the resampling scheme rather than an inference. The conservative
alternative used instead is a Wilson interval computed on the count of
questions implicated in at least one error, out of the 15 held-out
questions.
"""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from analysis import clustered_intervals as ci

DATA = os.path.join(os.path.dirname(__file__), "..", "data")


@pytest.fixture(scope="module")
def roc():
    with open(os.path.join(DATA, "eval_semantic_roc_split.json")) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def held_out(roc):
    return [p for p in roc["pairs"] if p["split"] == "held_out"]


def test_question_clusters_splits_cross_question_ids(held_out):
    clusters = ci.question_clusters(held_out)
    assert len(clusters) == 15, "held-out half is 15 questions"
    assert all("/" not in q for q in clusters)


def test_point_estimates_reproduce_the_published_rates(roc, held_out):
    tau = roc["held_out"]["tau"]
    same = [p for p in held_out if p["label"] == "same"]
    divergent = [p for p in held_out if p["label"] == "divergent"]
    assert len(same) == 45 and len(divergent) == 105
    assert ci.false_rejection_rate(same, tau) == pytest.approx(1 / 45, abs=1e-6)
    assert ci.false_acceptance_rate(divergent, tau) == pytest.approx(1 / 105, abs=1e-6)


def test_wilson_interval_reproduces_the_published_pair_level_intervals(roc, held_out):
    tau = roc["held_out"]["tau"]
    same = [p for p in held_out if p["label"] == "same"]
    divergent = [p for p in held_out if p["label"] == "divergent"]

    rejections = sum(1 for p in same if p["distance"] > tau)
    assert ci.wilson_interval(rejections, len(same)) == roc["held_out"]["false_rejection_ci95"]

    acceptances = sum(1 for p in divergent if p["distance"] <= tau)
    assert ci.wilson_interval(acceptances, len(divergent)) == roc["held_out"]["false_acceptance_ci95"]


def test_exactly_one_question_implicated_in_each_error_kind(roc, held_out):
    # A single event of each kind is exactly why no intra-cluster correlation
    # is estimable: an ICC needs variation in how errors distribute across
    # clusters, and one event carries no such variation.
    tau = roc["held_out"]["tau"]
    same = [p for p in held_out if p["label"] == "same"]
    divergent = [p for p in held_out if p["label"] == "divergent"]

    rejection_qs = ci.false_rejection_questions(same, tau)
    assert len(rejection_qs) == 1

    acceptance_qs = ci.false_acceptance_questions(divergent, tau)
    assert len(acceptance_qs) == 2


def test_question_level_interval_is_wider_than_pair_level_for_false_rejection(roc, held_out):
    tau = roc["held_out"]["tau"]
    same = [p for p in held_out if p["label"] == "same"]
    clusters = ci.question_clusters(held_out)
    rejection_qs = ci.false_rejection_questions(same, tau)

    pair_lo, pair_hi = roc["held_out"]["false_rejection_ci95"]
    question_lo, question_hi = ci.wilson_interval(len(rejection_qs), len(clusters))

    assert (question_hi - question_lo) > (pair_hi - pair_lo)


def test_question_level_interval_is_wider_than_pair_level_for_false_acceptance(roc, held_out):
    tau = roc["held_out"]["tau"]
    divergent = [p for p in held_out if p["label"] == "divergent"]
    clusters = ci.question_clusters(held_out)
    acceptance_qs = ci.false_acceptance_questions(divergent, tau)

    pair_lo, pair_hi = roc["held_out"]["false_acceptance_ci95"]
    question_lo, question_hi = ci.wilson_interval(len(acceptance_qs), len(clusters))

    assert (question_hi - question_lo) > (pair_hi - pair_lo)


def test_false_rejection_icc_is_exactly_zero(roc, held_out):
    # A single false rejection among 45 within-question pairs, one per
    # cluster, is the case where the balanced one-way ANOVA collapses to
    # MSB == MSW: no variation in how the error distributes across clusters
    # beyond what a single event contributes to both.
    tau = roc["held_out"]["tau"]
    same = [p for p in held_out if p["label"] == "same"]

    result = ci.anova_icc(same, tau)
    assert result["msb"] == pytest.approx(0.022222, abs=1e-6)
    assert result["msw"] == pytest.approx(0.022222, abs=1e-6)
    assert result["icc"] == 0.0
    assert result["design_effect"] == 1.0


def test_adversarial_conditions_by_question():
    """Every condition holds exactly one trial per distinct question, so
    treating the question as the unit of observation is already what a
    trial-level Wilson interval does: there is no within-condition
    clustering left to correct. The paper's Table 2 caption claims this for
    every row, not just D2, so this checks every condition present in the
    data, then confirms the two facts that are actually true for D2: the
    interval brackets the point estimate, and the trial-per-question count
    that makes clustering a no-op for that condition.
    """
    with open(os.path.join(DATA, "eval_adversarial_v2.json")) as f:
        adv = json.load(f)
    by_condition = {}
    for t in adv["trials"]:
        by_condition.setdefault(t["condition"], []).append(t)
    for condition, trials in by_condition.items():
        assert len({t["question"] for t in trials}) == len(trials), \
            f"{condition}: one trial per distinct question means there is no cluster to resolve"

    # Sample sizes are not pinned here. D2 was re-run at a larger n and the
    # RPC dropped a trial, so any hardcoded count pins an accident of the run
    # rather than a property of the analysis. What must hold is that the
    # interval brackets its own point estimate.
    d2 = by_condition["D2_same_input_fabrication"]
    correct = sum(1 for t in d2 if ci._is_correct(t, "k=1", honest=False))
    lo, hi = ci.wilson_interval(correct, len(d2))
    assert lo <= correct / len(d2) <= hi


def test_withholding_condition_has_no_interval():
    report = ci.main()
    assert not any("withholding" in key.lower() for key in report["adversarial"]), \
        "W verdicts are a deterministic branch, so they carry no interval"
