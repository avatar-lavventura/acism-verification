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

## E3: pilot on claude-sonnet-5-5 (not run)

Needs the Claude Code CLI signed in and either `contracts/.env` with a funded
Sepolia key or a local Anvil fork. About 850 model calls (estimate from the
trial plan in eval_adversarial.py).

    cd pipeline
    ACISM_MODEL=claude-sonnet-5-5 OUT_PATH=data/eval_adversarial_v3_sonnet55.json \
      RUN_ID=pilot-sonnet55 python eval_adversarial.py

A first attempt (RUN_ID pilot-sonnet55, anchored on Sepolia via
`contracts/.env`) stopped at trial 19 of 120: the deployer account ran out of
Sepolia ETH (0.044 at start, 0.0021 when stopped), and trials 16 to 18 failed
to anchor. Its 15 honest trials were all reproduced at k = 1, 3 and 5; no
attack condition was reached, so there is no detection number yet. Fund the
deployer or use an Anvil fork and rerun from the start.

`ACISM_MODEL` (stage_llm.py) and `OUT_PATH` (eval_adversarial.py) are new and
default to the old behaviour, so the stored pilot results are not overwritten.
