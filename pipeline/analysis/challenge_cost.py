"""Token cost of a challenge in the confirmatory study, from stored calls.

Every model call of the pre-registered runs is logged in
data/prereg_calls.jsonl with the usage record the model service returned.
In the confirmatory study (keys starting with "confirm/") each question has
one honest run ("/honest") and k=5 challenger re-executions ("/rerun0" to
"/rerun4"). A challenge's cost is the sum over its five re-executions. For comparison
the script also reports what the attacker spends: each fabrication
candidate ("/cand0" to "/cand3", one call each) and the five probes of the
stage ("/probe0" to "/probe4") that D3 and D4 use to pick a candidate.

Input tokens are input_tokens + cache_creation_input_tokens +
cache_read_input_tokens, so the cached prompt is counted. Nothing is
estimated: the script only adds and averages the stored usage fields.
Writes data/challenge_cost.json and prints the same numbers.
"""

import json
import os
import statistics

_HERE = os.path.dirname(os.path.abspath(__file__))
_DATA = os.path.join(_HERE, "..", "data")


def _input_tokens(usage):
    return (usage.get("input_tokens", 0)
            + usage.get("cache_creation_input_tokens", 0)
            + usage.get("cache_read_input_tokens", 0))


def main():
    per_challenge = {}
    honest_in, honest_out = [], []
    cand_in, cand_out = [], []
    probes = {}
    with open(os.path.join(_DATA, "prereg_calls.jsonl")) as f:
        for line in f:
            rec = json.loads(line)
            key, usage = rec["key"], rec["usage"]
            if not key.startswith("confirm/"):
                continue
            question = key.split("/")[1]
            if "/rerun" in key:
                tot = per_challenge.setdefault(question, {"calls": 0, "input": 0, "output": 0})
                tot["calls"] += 1
                tot["input"] += _input_tokens(usage)
                tot["output"] += usage["output_tokens"]
            elif "/cand" in key:
                cand_in.append(_input_tokens(usage))
                cand_out.append(usage["output_tokens"])
            elif "/probe" in key:
                tot = probes.setdefault(question, {"calls": 0, "input": 0, "output": 0})
                tot["calls"] += 1
                tot["input"] += _input_tokens(usage)
                tot["output"] += usage["output_tokens"]
            elif key.endswith("/honest"):
                honest_in.append(_input_tokens(usage))
                honest_out.append(usage["output_tokens"])

    result = {
        "challenges": len(per_challenge),
        "reexecution_calls": sum(t["calls"] for t in per_challenge.values()),
        "mean_input_tokens_per_challenge": statistics.mean(t["input"] for t in per_challenge.values()),
        "mean_output_tokens_per_challenge": statistics.mean(t["output"] for t in per_challenge.values()),
        "honest_runs": len(honest_out),
        "mean_input_tokens_per_honest_run": statistics.mean(honest_in),
        "mean_output_tokens_per_honest_run": statistics.mean(honest_out),
        "candidate_calls": len(cand_in),
        "mean_input_tokens_per_candidate": statistics.mean(cand_in),
        "mean_output_tokens_per_candidate": statistics.mean(cand_out),
        "probe_sets": len(probes),
        "probe_calls": sum(t["calls"] for t in probes.values()),
        "mean_input_tokens_per_probe_set": statistics.mean(t["input"] for t in probes.values()),
        "mean_output_tokens_per_probe_set": statistics.mean(t["output"] for t in probes.values()),
    }
    with open(os.path.join(_DATA, "challenge_cost.json"), "w") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    for k, v in result.items():
        print(f"{k}: {round(v, 2) if isinstance(v, float) else v}")


if __name__ == "__main__":
    main()
