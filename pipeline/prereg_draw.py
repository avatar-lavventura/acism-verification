"""Draws the pre-registered question sets (PREREGISTRATION.md, Section 4).

Seeded shuffle of the HotpotQA dev distractor questions, pilot questions
excluded: the first 60 are the calibration study, the next 100 the main
study. Writes data/prereg_questions.json. Run from pipeline/.
"""

import json
import random

import pandas as pd

SEED = 20261207
N_CALIBRATION = 60
N_MAIN = 100


def main() -> dict:
    df = pd.read_parquet("data/hotpot_dev_distractor.parquet")
    with open("data/questions_subset.json") as f:
        pilot_ids = {q["id"] for q in json.load(f)}

    ids = sorted(i for i in df["id"] if i not in pilot_ids)
    random.Random(SEED).shuffle(ids)
    by_id = df.set_index("id")

    def entry(qid: str) -> dict:
        return {"id": qid, "question": by_id.loc[qid, "question"],
                "answer": by_id.loc[qid, "answer"]}

    drawn = {
        "seed": SEED,
        "pool_size": len(ids),
        "pilot_excluded": len(pilot_ids),
        "calibration": [entry(q) for q in ids[:N_CALIBRATION]],
        "main": [entry(q) for q in ids[N_CALIBRATION:N_CALIBRATION + N_MAIN]],
    }
    assert len(set(q["id"] for q in drawn["calibration"] + drawn["main"])) == N_CALIBRATION + N_MAIN
    assert not pilot_ids & {q["id"] for q in drawn["calibration"] + drawn["main"]}
    with open("data/prereg_questions.json", "w") as f:
        json.dump(drawn, f, indent=2, ensure_ascii=False)
    return drawn


if __name__ == "__main__":
    d = main()
    print(d["pool_size"], len(d["calibration"]), len(d["main"]))
    print(d["main"][0]["question"])
