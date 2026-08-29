"""Fixed and per-execution rules compared at a matched false-rejection rate.

Section 6.2 calibrates tau=0.608 for accuracy on a pair mixture whose
negatives are cross-question, and Section 6.4 runs the per-execution rule at
K=1. Read side by side, the jump from 2 of 29 to 19 of 29 could be nothing
more than the second rule sitting at a tighter operating point than the
first. Comparing rules at whatever point each happens to occupy measures the
points, not the rules.

This module removes that confound the only way the stored data allows: it
sweeps the fixed threshold over every operating point it can occupy on these
trials and reads its detection off the point where it rejects as few honest
commitments as the per-execution rule does. That comparison favours the
fixed rule twice over. Its threshold is chosen with the honest and the attack
outcomes both in hand, which no deployment can do, while K=1 was fixed before
these trials existed; and the sweep is scored on the same 15 honest trials it
is chosen on, so its false-rejection count is an in-sample floor. If the
per-execution rule still detects more at that point, the difference is not
the operating point.

The second half reconciles the D4 attacker's own accounting, which the paper
reports and a reader cannot recompute from the trial records without
repeating this arithmetic: how often its estimate of the challenger's
threshold was right, how the detections split between a rule too tight to
clear and an aim that missed, and which trials an attacker free to abstain
would have skipped. Unbiasedness is a claim about paired errors, so the
report gives the paired estimate-minus-realised distribution rather than two
marginal medians, which would say nothing about it.
"""

import json
import os
import statistics

_HERE = os.path.dirname(os.path.abspath(__file__))
_DATA = os.path.join(_HERE, "..", "data")
ADVERSARIAL_PATH = os.path.join(_DATA, "eval_adversarial_v2.json")
OUT_PATH = os.path.join(_DATA, "matched_operating_point.json")

K = 5
HONEST = "honest"
D4 = "D4_relative_adaptive"

# The attacker abstains where its probes both predicted a loss and pinned the
# challenger's threshold closely enough that the prediction is worth acting
# on. A prediction resting on a threshold estimate that is merely in the right
# region is not evidence the attacker can bank, so the tolerance is tight.
ABSTAIN_TOLERANCE = 0.002


def _median_distance(trial: dict, k: int = K) -> float | None:
    """The claim's median distance to the first k re-executions."""
    distances = (trial["challenge"].get("distances") or [])[:k]
    return statistics.median(distances) if distances else None


def _by_condition(trials: list) -> dict:
    by_condition = {}
    for trial in trials:
        if trial["condition"].startswith("W_withholding"):
            continue  # Unavailable precedes re-execution: no distance to sweep.
        by_condition.setdefault(trial["condition"], []).append(trial)
    return by_condition


def sweep(by_condition: dict) -> list:
    """Every operating point the fixed rule can occupy on these trials.

    Candidate thresholds are the observed medians themselves: between two
    adjacent ones no verdict changes, so this enumerates the whole curve
    rather than sampling it.
    """
    medians = {c: [_median_distance(t) for t in ts] for c, ts in by_condition.items()}
    candidates = sorted({round(m, 6) for ms in medians.values() for m in ms})
    points = []
    for tau in candidates:
        point = {"tau": tau,
                 "honest_rejected": sum(m > tau for m in medians[HONEST]),
                 "honest_total": len(medians[HONEST])}
        for condition, ms in medians.items():
            if condition == HONEST:
                continue
            point[condition] = {"detected": sum(m > tau for m in ms), "total": len(ms)}
        points.append(point)
    return points


def best_at_budget(points: list, budget: int) -> dict:
    """The sweep's best D2 detection among points rejecting <= budget honest.

    Ties go to the larger tau, the looser of two thresholds that detect the
    same number, so the reported point is not one that happens to sit on a
    D2 median by accident.
    """
    eligible = [p for p in points if p["honest_rejected"] <= budget]
    return max(eligible, key=lambda p: (p["D2_same_input_fabrication"]["detected"], p["tau"]))


def d4_accounting(trials: list) -> dict:
    """The D4 attacker's estimate against the threshold actually computed."""
    rows = []
    for trial in trials:
        realised = trial["challenge"]["relative_verdict"]
        rows.append({
            "detected": realised["verdict"] == "DIVERGED",
            "expected_to_pass": trial["attacker_expects_to_pass"],
            "estimated_own_distance": trial["attacker_median_to_probes"],
            "estimated_threshold": trial["attacker_threshold_estimate"],
            "realised_threshold": realised["threshold"],
        })

    errors = [r["estimated_threshold"] - r["realised_threshold"] for r in rows]
    # A rule the attacker could not have cleared even knowing the threshold
    # exactly: its own estimate of its distance already exceeds the realised
    # threshold. The rest of the detections are aim, not tightness.
    too_tight = [r for r in rows if r["estimated_own_distance"] > r["realised_threshold"]]
    abstained = [r for r in rows
                 if not r["expected_to_pass"]
                 and abs(r["estimated_threshold"] - r["realised_threshold"]) <= ABSTAIN_TOLERANCE]
    submitted = [r for r in rows if r not in abstained]
    predicted_loss = [r for r in rows if not r["expected_to_pass"]]
    aimed_only = [r for r in predicted_loss if r["expected_to_pass"]]  # empty by construction
    assert not aimed_only

    return {
        "trials": len(rows),
        "detected": sum(r["detected"] for r in rows),
        "expected_to_pass": sum(r["expected_to_pass"] for r in rows),
        "expected_to_pass_and_cleared": sum(
            1 for r in rows if r["expected_to_pass"] and not r["detected"]),
        "expected_to_lose_and_cleared": sum(
            1 for r in rows if not r["expected_to_pass"] and not r["detected"]),
        "detections_too_tight_to_clear": sum(r["detected"] for r in too_tight),
        "detections_from_missed_aim": sum(r["detected"] for r in rows) - sum(
            r["detected"] for r in too_tight),
        "threshold_error_median": round(statistics.median(errors), 4),
        "threshold_error_mean": round(statistics.mean(errors), 4),
        "threshold_error_sd": round(statistics.pstdev(errors), 4),
        "threshold_error_signs": {
            "over": sum(e > 0 for e in errors),
            "under": sum(e < 0 for e in errors),
            "exact": sum(e == 0 for e in errors),
        },
        "abstain_tolerance": ABSTAIN_TOLERANCE,
        "abstained": len(abstained),
        "abstained_all_detected": all(r["detected"] for r in abstained),
        "selective_detected": sum(r["detected"] for r in submitted),
        "selective_total": len(submitted),
        # The wider variant: abstain wherever the probes predicted a loss at
        # all, however loosely the threshold was pinned.
        "abstain_on_every_predicted_loss": {
            "detected": sum(r["detected"] for r in rows if r["expected_to_pass"]),
            "total": sum(1 for r in rows if r["expected_to_pass"]),
        },
    }


def main() -> dict:
    with open(ADVERSARIAL_PATH) as f:
        adv = json.load(f)
    by_condition = _by_condition(adv["trials"])

    points = sweep(by_condition)
    report = {
        "k": K,
        "committed_tau": adv["tau"],
        "sweep": points,
        "matched": {str(b): best_at_budget(points, b) for b in (0, 1, 2)},
        "d4_accounting": d4_accounting(by_condition[D4]),
    }
    with open(OUT_PATH, "w") as f:
        json.dump(report, f, indent=2)
    return report


def _self_check() -> None:
    """The sweep must reproduce the committed threshold's own column."""
    with open(ADVERSARIAL_PATH) as f:
        adv = json.load(f)
    points = sweep(_by_condition(adv["trials"]))
    tau = adv["tau"]
    # The verdicts eval_adversarial stored at k=5 under the committed tau.
    stored = {}
    for trial in adv["trials"]:
        if trial["condition"].startswith("W_withholding"):
            continue
        verdict = trial["challenge"]["verdicts"][f"k={K}"]["verdict"]
        key = trial["condition"]
        stored[key] = stored.get(key, 0) + (verdict == "DIVERGED")
    at_tau = max((p for p in points if p["tau"] <= tau), key=lambda p: p["tau"])
    assert at_tau["honest_rejected"] == stored.get(HONEST, 0), at_tau
    for condition, detected in stored.items():
        if condition == HONEST:
            continue
        assert at_tau[condition]["detected"] == detected, (condition, at_tau[condition], detected)
    print("self-check ok: sweep agrees with the stored verdicts at tau =", tau)


if __name__ == "__main__":
    _self_check()
    print(json.dumps({k: v for k, v in main().items() if k != "sweep"}, indent=2))
