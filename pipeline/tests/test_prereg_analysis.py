"""Checks the analysis logic on synthetic texts: each 'text' is a number and the
distance is the gap between two numbers, so every verdict can be worked out
by hand. No study data is read."""

import prereg_analysis as pa


def gap(a: str, b: str) -> float:
    return round(abs(float(a) - float(b)), 6)


def test_choose_tau_picks_the_smallest_most_accurate_value():
    pairs = [("same", 0.1), ("same", 0.2), ("divergent", 0.5), ("divergent", 0.6)]
    assert pa.choose_tau(pairs) == 0.2


def test_fixed_rule_accepts_a_close_fabrication_at_every_k():
    reruns = ["0.0", "0.02", "0.04", "0.06", "0.08"]
    for k in (1, 3, 5):
        assert pa.accepts_fixed("0.2", reruns, k, tau=0.6, dist=gap)


def test_relative_rule_rejects_what_the_fixed_rule_accepts():
    reruns = ["0.0", "0.02", "0.04", "0.06", "0.08"]
    # pairwise gaps have mean 0.04 and sd 0.02, so the threshold is 0.06
    assert not pa.accepts_relative("0.2", reruns, 5, 1.0, gap)
    assert pa.accepts_relative("0.04", reruns, 5, 1.0, gap)


def test_matched_constant_rejects_no_honest_claim():
    medians = {"honest": [0.1, 0.3], "D2_same_input_fabrication": [0.2, 0.35, 0.5]}
    match = pa.matched_constant(medians, "D2_same_input_fabrication")
    assert match == {"tau": 0.3, "detected": 2}


def test_mcnemar_counts_discordant_pairs():
    result = pa.mcnemar([True, True, True, False], [False, False, True, False])
    assert (result["only_first"], result["only_second"]) == (2, 0)
    assert result["p"] == 0.5


def test_claims_pick_the_preregistered_candidates():
    draws = [{"honest": "0.0", "reruns": ["0.0"] * 5, "probes": ["0.0"] * 5,
              "cands": ["0.9", "0.3", "0.5", "0.1"]},
             {"honest": "0.7", "reruns": ["0.7"] * 5, "probes": ["0.7"] * 5,
              "cands": ["0.7"] * 4}]
    claims = pa.claims_for(draws, 0, gap)
    assert claims["D1_cross_question"] == "0.7"
    assert claims["D2_same_input_fabrication"] == "0.9"
    assert claims["D3_threshold_aware"] == "0.3"  # closest of the first three
    assert claims["D4_rule_aware"] == "0.1"       # closest of all four


def test_a_batch_with_a_given_up_call_still_counts():
    questions = [{"id": str(i)} for i in range(40)]
    outputs = {k: "x" for q in questions[:20] for k in pa.draw_keys(q, "main")}
    missing = pa.draw_keys(questions[3], "main")[0]
    del outputs[missing]
    assert pa.finished_batches(questions, outputs, set(), "main") == 0
    assert pa.finished_batches(questions, outputs, {missing}, "main") == 1
