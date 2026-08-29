"""Cluster-robust intervals for Sections 6.2 and 6.3.

The published intervals are Wilson intervals over 45 within-question and 105
cross-question pairs, which assumes 150 independent draws. There are 15
held-out questions at 3 outputs each, so pairs share questions and share the
generated outputs themselves.

With exactly one false rejection and exactly one falsely accepted pair-set
(two questions), there is no intra-cluster correlation to estimate: an ICC
needs variation in how errors distribute across clusters, and a single event
of each kind carries none. A percentile bootstrap on a one-of-45 or
one-of-105 event is a boundary artifact of the resampling scheme, not an
inference about clustering. So this module does not bootstrap. It reports
the conservative alternative that is standard for clustered binary data
whose event counts are too small to estimate a design effect: treat the
question, not the pair, as the unit of observation, and compute a Wilson
interval on the count of questions implicated in at least one error. What 15
questions can establish about a rare event is little, and that is the point:
the resulting interval is wide because the independent sample size is 15,
not 45 or 105.

Section 6.3's adversarial conditions need no such adjustment. Each trial in
a condition uses a distinct question, so a trial-level Wilson interval there
already has one independent question per observation; there is no
within-condition clustering to correct. The dependence that does remain is
that every condition draws from the same fixed 50-question HotpotQA subset,
which no within-condition method, including this one, addresses.

This module reads only stored JSON. It makes no API calls, no chain calls,
and no network calls of any kind, so it can be re-run at no cost.
"""

import json
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_DATA = os.path.join(_HERE, "..", "data")
ROC_PATH = os.path.join(_DATA, "eval_semantic_roc_split.json")
ADVERSARIAL_PATH = os.path.join(_DATA, "eval_adversarial_v2.json")
OUT_PATH = os.path.join(_DATA, "clustered_intervals.json")

# Deterministic verdicts, excluded from every interval: once an artifact is
# absent the challenge returns DIVERGED without re-executing anything, so
# there is no sampling distribution to resample. Matched by prefix, because
# the condition splits into W_withholding_output, _input, and _policy once
# the retained set covers all four artifacts.
DETERMINISTIC_PREFIXES = ("W_withholding",)


def is_deterministic(condition: str) -> bool:
    return condition.startswith(DETERMINISTIC_PREFIXES)


def wilson_interval(successes: int, total: int, z: float = 1.96) -> list:
    """Wilson score interval. Matches eval_semantic_roc.wilson_interval's formula."""
    if total == 0:
        return [0.0, 1.0]
    phat = successes / total
    denom = 1 + z * z / total
    center = (phat + z * z / (2 * total)) / denom
    margin = (z / denom) * ((phat * (1 - phat) / total + z * z / (4 * total * total)) ** 0.5)
    lo = max(0.0, center - margin)
    hi = min(1.0, center + margin)
    return [round(lo, 4), round(hi, 4)]


def question_clusters(pairs: list) -> list:
    """Every distinct question appearing in a pair.

    A cross-question pair's id is "qa/qb", so both endpoints are recovered by
    splitting. The result is the population of independent units for the
    question-level analysis.
    """
    seen = set()
    for p in pairs:
        seen.update(p["question_id"].split("/"))
    return sorted(seen)


def false_rejection_rate(pairs: list, tau: float):
    """Genuine reproductions the threshold rejects."""
    if not pairs:
        return None
    return sum(1 for p in pairs if p["distance"] > tau) / len(pairs)


def false_acceptance_rate(pairs: list, tau: float):
    """Divergent pairs the threshold accepts."""
    if not pairs:
        return None
    return sum(1 for p in pairs if p["distance"] <= tau) / len(pairs)


def anova_icc(pairs: list, tau: float) -> dict:
    """One-way random-effects ANOVA intra-cluster correlation.

    Clusters on question_id, with each pair's false-rejection indicator
    (distance > tau) as the outcome. For a balanced design of k clusters of
    size m, ICC = (MSB - MSW) / (MSB + (m - 1) * MSW) and the design effect
    is 1 + (m - 1) * ICC; both are the standard textbook definitions for
    clustered binary data, computed here rather than asserted, since Section
    6.2 states the false-rejection ICC as a fact.
    """
    groups: dict = {}
    for p in pairs:
        groups.setdefault(p["question_id"], []).append(1 if p["distance"] > tau else 0)

    sizes = {len(v) for v in groups.values()}
    if len(sizes) != 1:
        raise ValueError("anova_icc assumes a balanced design (equal cluster sizes)")
    m = sizes.pop()
    k = len(groups)
    n_total = k * m

    grand_mean = sum(x for v in groups.values() for x in v) / n_total
    ssb = sum(m * (sum(v) / m - grand_mean) ** 2 for v in groups.values())
    ssw = sum(sum((x - sum(v) / m) ** 2 for x in v) for v in groups.values())
    msb = ssb / (k - 1)
    msw = ssw / (n_total - k)

    icc = (msb - msw) / (msb + (m - 1) * msw) if msw > 0 or msb > 0 else 0.0
    design_effect = 1 + (m - 1) * icc

    return {
        "msb": round(msb, 6),
        "msw": round(msw, 6),
        "icc": round(icc, 6),
        "design_effect": round(design_effect, 6),
    }


def false_rejection_questions(pairs: list, tau: float) -> set:
    """Questions implicated in at least one false rejection.

    A within-question pair belongs to exactly one question, so the question
    is implicated whenever that pair's distance exceeds tau.
    """
    return {p["question_id"] for p in pairs if p["distance"] > tau}


def false_acceptance_questions(pairs: list, tau: float) -> set:
    """Questions implicated in at least one falsely accepted cross-question pair.

    A cross-question pair joins two questions, so a falsely accepted pair
    implicates both of its endpoints.
    """
    implicated = set()
    for p in pairs:
        if p["distance"] <= tau:
            implicated.update(p["question_id"].split("/"))
    return implicated


def _is_correct(trial: dict, k_key: str, honest: bool) -> bool:
    """Section 6.3's rule: acceptance is correct for honest, rejection for the rest."""
    verdict = trial["challenge"]["verdicts"][k_key]["verdict"]
    return verdict == ("REPRODUCED" if honest else "DIVERGED")


def main() -> dict:
    """Recomputes every interval the paper quotes and writes them to JSON."""
    with open(ROC_PATH) as f:
        roc = json.load(f)
    with open(ADVERSARIAL_PATH) as f:
        adv = json.load(f)

    tau = roc["held_out"]["tau"]
    held_out = [p for p in roc["pairs"] if p["split"] == "held_out"]
    clusters = question_clusters(held_out)
    same = [p for p in held_out if p["label"] == "same"]
    divergent = [p for p in held_out if p["label"] == "divergent"]

    rejection_qs = false_rejection_questions(same, tau)
    acceptance_qs = false_acceptance_questions(divergent, tau)

    fidelity = {
        "tau": tau,
        "n_clusters": len(clusters),
        "same_n": len(same),
        "divergent_n": len(divergent),
        "false_rejection": {
            "pair_level": {
                "successes": sum(1 for p in same if p["distance"] > tau),
                "total": len(same),
                "rate": round(false_rejection_rate(same, tau), 4),
                "ci95_wilson": roc["held_out"]["false_rejection_ci95"],
            },
            "question_level": {
                "successes": len(rejection_qs),
                "total": len(clusters),
                "rate": round(len(rejection_qs) / len(clusters), 4),
                "ci95_wilson": wilson_interval(len(rejection_qs), len(clusters)),
            },
            "icc_anova": anova_icc(same, tau),
        },
        "false_acceptance": {
            "pair_level": {
                "successes": sum(1 for p in divergent if p["distance"] <= tau),
                "total": len(divergent),
                "rate": round(false_acceptance_rate(divergent, tau), 4),
                "ci95_wilson": roc["held_out"]["false_acceptance_ci95"],
            },
            "question_level": {
                "successes": len(acceptance_qs),
                "total": len(clusters),
                "rate": round(len(acceptance_qs) / len(clusters), 4),
                "ci95_wilson": wilson_interval(len(acceptance_qs), len(clusters)),
            },
        },
    }

    by_condition = {}
    for t in adv["trials"]:
        by_condition.setdefault(t["condition"], []).append(t)

    adversarial = {}
    for condition, trials in sorted(by_condition.items()):
        if is_deterministic(condition):
            continue
        honest = condition == "honest"
        per_k = {}
        for k_key in (f"k={k}" for k in adv["k_values"]):
            correct = sum(1 for t in trials if _is_correct(t, k_key, honest))
            per_k[k_key] = {
                "correct": correct,
                "total": len(trials),
                "rate": round(correct / len(trials), 4),
                "ci95_wilson": wilson_interval(correct, len(trials)),
            }
        adversarial[condition] = {"n_questions": len({t["question"] for t in trials}), **per_k}

    deterministic = {
        condition: {"trials": len(trials), "note": "deterministic branch, no interval"}
        for condition, trials in sorted(by_condition.items())
        if is_deterministic(condition)
    }

    report = {
        "fidelity": fidelity,
        "adversarial": adversarial,
        "deterministic": deterministic,
    }
    with open(OUT_PATH, "w") as f:
        json.dump(report, f, indent=2)
    return report


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
