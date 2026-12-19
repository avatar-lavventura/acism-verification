# Open points after the review (exploratory, not pre-registered)

Branch `experiments-open-points`, started from master at 26185fb. Nothing here
changes the registered analyses. Results: `pipeline/data/exp_open_points_tfidf.json`.

    cd pipeline
    python exp_open_points.py --scorer tfidf    # stand-in retriever scorer
    python exp_open_points.py --scorer minilm   # the paper's retriever model

The run in this branch used `--scorer tfidf`, because the all-MiniLM-L6-v2
weights could not be downloaded where it ran. The jitter levels are absolute
cosine units, so their effect depends on the scorer. The `minilm` rerun is in
`pipeline/data/exp_open_points_minilm.json`; quote those numbers for the paper's
retriever. No LLM call and no anchoring is made.

## E1: retriever and tool stages under attack

310 HotpotQA questions (pilot 50, first study 160, confirmatory 100), top-2
retrieval, k = 5, kappa = 1, Jaccard distance between retrieved title sets.
Counts are accepted claims out of 310.

| jitter | honest, per-exec | near-tie swap, per-exec | random swap, per-exec | honest, tau=0 | near-tie swap, tau=0 |
|---|---|---|---|---|---|
| 0 (as in run_pipeline.py) | 310 | 0 | 0 | 310 | 0 |
| 0.005 | 295 | 38 | 35 | 280 | 12 |
| 0.01 | 289 | 73 | 69 | 252 | 21 |
| 0.02 | 274 | 131 | 126 | 195 | 28 |
| 0.05 | 270 | 233 | 223 | 80 | 21 |

Rerun with the paper's retriever model (`--scorer minilm`, results in
`pipeline/data/exp_open_points_minilm.json`), same layout:

| jitter | honest, per-exec | near-tie swap, per-exec | random swap, per-exec | honest, tau=0 | near-tie swap, tau=0 |
|---|---|---|---|---|---|
| 0 (as in run_pipeline.py) | 310 | 0 | 0 | 310 | 0 |
| 0.005 | 300 | 29 | 28 | 291 | 5 |
| 0.01 | 291 | 46 | 38 | 268 | 16 |
| 0.02 | 283 | 91 | 84 | 226 | 20 |
| 0.05 | 279 | 188 | 182 | 137 | 28 |

MiniLM separates the candidate paragraphs more than tfidf, so a given jitter
lets fewer swaps through, but the pattern is the same. Cross-question claims
are accepted only at jitter 0.05 under the per-execution rule (9 of 310).

A threshold that tolerates one different title (median Jaccard <= 2/3) accepts
nearly every single-title swap at every jitter level. Cross-question claims are
rejected except at jitter 0.05 under the per-execution rule (34 accepted).

Tool stage: with fresh re-execution of a random.org draw, honest and fabricated
claims are accepted at the same rate at every threshold (AUC 0.507 on 10,000
simulated claims). Re-execution has no power on a world-driven stage.

## E2: a recorder that fakes c_i

- Tool: the challenger replays the draw stored in c_i, so a fabricated output
  with a matching c_i is accepted every time (10,000 of 10,000).
- Retriever: the jitter seed is in c_i. Trying up to 1,000 seeds, a recorder
  found one that puts the rank-3 paragraph into the top 2 for 154, 232, 280 and
  310 of 310 questions at jitter 0.005, 0.01, 0.02 and 0.05; a challenger that
  replays the committed seed accepts all of them. In 27 to 71 questions the
  ground seed drops a gold supporting paragraph. With MiniLM the counts are
  99, 175, 254 and 302 of 310, and the gold paragraph drops in 17 to 85.
- Model: if the challenger re-executes with the model named in c_i, a Haiku
  answer filed with c_i naming Haiku is accepted by the per-execution rule 50 of
  60 times (10 detected), against 48 of 60 detected when the policy pins Sonnet
  (substitution_results.json, prereg_results_haiku.json).

## E3: pilot on claude-sonnet-5-5

All 120 trials, anchored on Sepolia through `contracts/.env`, results in
`pipeline/data/eval_adversarial_v3_sonnet55.json`. Counts are correct verdicts
(REPRODUCED for honest, DIVERGED otherwise), the same at k = 1, 3 and 5.

| condition | sonnet-5-5 | v2 pilot (alias "sonnet") |
|---|---|---|
| honest reproduced | 15 / 15 | 15 / 15 |
| D1 cross-question detected | 15 / 15 | 14 / 14 |
| D2 same-input fabrication detected | 0 / 30 | 3 / 29 (2 at k = 5) |
| D3 adaptive detected | 1 / 30 | 3 / 15 (2 at k = 3, 5) |
| D4 relative-adaptive detected | 0 / 15 | 0 / 15 |
| W withholding output / input / policy | 5 / 5 each | 5 / 5 each |

No honest claim was falsely rejected. On claude-sonnet-5-5 the committed tau
catches cross-question substitution and withholding, and misses almost every
same-input fabrication.

    cd pipeline
    PRIORITY_GAS_PRICE=0.01gwei ACISM_MODEL=claude-sonnet-5-5 \
      OUT_PATH=data/eval_adversarial_v3_sonnet55.json RUN_ID=pilot-sonnet55-r2 \
      python eval_adversarial.py

How the run was assembled. A first attempt (RUN_ID pilot-sonnet55) stopped at
trial 19 when the deployer ran out of Sepolia ETH, and is not used. The run
`pilot-sonnet55-r2` completed honest, D1, 19 of 30 D3 and 8 of 15 D4 trials;
the others failed while the Claude CLI was at its usage limit (an empty
response after five retries) and made no anchor. The 63 missing trials were
then run by calling the same trial functions for the missing question indices
under `pilot-sonnet55-r3`, which is recorded on each of those trials. Question
indices match the original plan, so D2 and D3 are still paired.

Gas. Each anchor uses about 933,000 gas on Sepolia, not the 216,998 reported
for the paper: replaying a pilot anchor under pre-Glamsterdam rules takes
221,283 gas, and Sepolia's Glamsterdam fork (6 October 2026; EIP-8037 and
EIP-8038) reprices new storage slots and state access, which this contract
writes about seven of per anchor. `cast` also paid a 3 gwei tip by default
(0.0028 ETH per anchor). With `PRIORITY_GAS_PRICE=0.01gwei` (anchor.py) an
anchor costs about 0.0000093 ETH; the whole r2 and r3 run used about 0.0011 ETH.

`ACISM_MODEL` (stage_llm.py) and `OUT_PATH` (eval_adversarial.py) are new and
default to the old behaviour, so the stored pilot results are not overwritten.
