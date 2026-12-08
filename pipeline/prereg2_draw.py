"""Draws the confirmatory question set (PREREGISTRATION_2.md, Section 3).

The same seeded shuffle as prereg_draw.py, continued: positions 160 to 259,
after the 60 calibration and 100 main-study questions, so none of them was
seen by the pilot or the first study. Writes data/prereg2_questions.json.
"""

import json
import random

import pandas as pd

from prereg_draw import N_CALIBRATION, N_MAIN, SEED

N_CONFIRM = 100


def main() -> dict:
    df = pd.read_parquet("data/hotpot_dev_distractor.parquet")
    with open("data/questions_subset.json") as f:
        pilot_ids = {q["id"] for q in json.load(f)}
    with open("data/prereg_questions.json") as f:
        first = json.load(f)
    used = {q["id"] for q in first["calibration"] + first["main"]}

    ids = sorted(i for i in df["id"] if i not in pilot_ids)
    random.Random(SEED).shuffle(ids)
    start = N_CALIBRATION + N_MAIN
    assert [q["id"] for q in first["calibration"] + first["main"]] == ids[:start]
    by_id = df.set_index("id")
    confirm = [{"id": q, "question": by_id.loc[q, "question"], "answer": by_id.loc[q, "answer"]}
               for q in ids[start:start + N_CONFIRM]]
    assert not ({q["id"] for q in confirm} & (used | pilot_ids))
    drawn = {"seed": SEED, "positions": [start, start + N_CONFIRM], "confirm": confirm}
    with open("data/prereg2_questions.json", "w") as f:
        json.dump(drawn, f, indent=2, ensure_ascii=False)
    return drawn


if __name__ == "__main__":
    d = main()
    print(len(d["confirm"]), d["confirm"][0]["question"])
