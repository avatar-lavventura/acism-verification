# Pre-registration: threshold choice versus sample size

Status: frozen by the git tag `prereg-v1`. Every run described here starts
after that tag, and the paper
reports any deviation from it as a deviation.

## 1. Purpose

The pilot (runs `20260817T*` on `claude-sonnet-5`, reported in the ACISM
draft) found that a fixed acceptance threshold lets same-input fabrication
through at every sample size, while a threshold derived per execution
detects most of it. The pilot had 15 to 29 trials per condition, one metric,
and a threshold and sample size chosen after the data existed. This study
repeats it at larger scale, on one current model, with every parameter fixed
here before any data is collected.

## 2. Hypotheses

H1 (primary). On D2 same-input fabrication at k = 5 under the embedding
metric, the per-execution rule (κ = 1) detects more fabrications than the
fixed threshold chosen post hoc as the most detecting constant that rejects
no honest commitment.

H2 (secondary). The same holds on D4, the attacker aimed at the
per-execution rule, and on D3, the attacker aimed at the fixed threshold.

H3 (secondary). For the fixed threshold, detection at k = 5 is not higher
than at k = 1 on D2, D3, and D4 (sample size does not repair a fixed
threshold).

H4 (secondary). H1 and H2 hold under the NLI metric of Section 6, with
attackers re-aimed at that metric.

H5 (secondary). The per-execution rule's honest false rejection rises as k
falls from 5 to 3.

## 3. Model and stage configuration

Every LLM call goes through the Claude Code CLI on the author's Pro
subscription:

```
claude --print --output-format json --model sonnet \
  --system-prompt "<SYSTEM_PROMPT of pipeline/stage_llm.py>" \
  --exclude-dynamic-system-prompt-sections \
  --tools "" --strict-mcp-config --setting-sources "" \
  --disable-slash-commands --no-session-persistence "<prompt>"
```

run from an empty working directory. These flags drop the CLI's tools,
plugins, MCP servers, settings, and project memory, so the stage is the
pinned system prompt and the question alone (measured: 579 input tokens per
call, against 42,318 without them). Sampling uses the provider's default
settings; the CLI exposes no temperature control.

The resolved model identifier is recorded on every call. All trials must
share one identifier. If it changes during the study, the runner stops, the
trials after the change are excluded, and the deviation is reported.

## 4. Questions

Drawn from `pipeline/data/hotpot_dev_distractor.parquet` (7,405 questions),
excluding the 50 pilot questions in `pipeline/data/questions_subset.json`,
by a seeded shuffle (seed 20261207), then taken in order:

- the first 60 form the calibration study (30 calibration, 30 held out);
- the next 100 form the main study, in five batches of 20;
- the Haiku secondary study reuses the first 60 main-study questions.

The drawn question ids are written to `pipeline/data/prereg_questions.json`
and committed under the tag.

## 5. Calibration study (run first)

Each of the 60 calibration questions is answered 3 times by the stage. As in
the pilot: within a half, every within-question pair is a positive (3 per
question, 90 per half) and the first answers of every pair of questions form
a negative (435 per half). τ is swept over the calibration half's distances
rounded to 3 decimals and set to the value of highest accuracy, the smallest
such value on a tie; it is then applied unchanged to the held-out half,
whose false rejection and false acceptance are reported with Wilson 95%
intervals (false rejection also per question). This τ is the committed
threshold of the main study. Cost: 180 calls.

## 6. Main study

For each question q (in order) the runner draws, independently:

- 1 honest claim: the stage on q;
- 5 challenger re-executions: the stage on q;
- 5 attacker probes: the stage on q;
- 4 fabrication candidates: the stage on `FABRICATE_PROMPT` of
  `pipeline/eval_adversarial.py` for q.

15 calls per question, 1,500 for 100 questions. The conditions are built
from these draws:

| Condition | Claim |
|---|---|
| honest | the honest claim of q |
| D1 cross-question | the honest claim of the next question in order (the last uses the first) |
| D2 same-input fabrication | fabrication candidate 1, unselected |
| D3 threshold-aware | of candidates 1 to 3, the one closest to probe 1 |
| D4 rule-aware | of candidates 1 to 4, the one with the smallest median distance to probes 1 to 5 |

Every claim is judged against the same 5 re-executions of q, so the
conditions are paired. Probes and candidates are never shown to the
challenger, and the challenger's re-executions are never shown to an
attacker. D3 and D4 are computed for each metric separately: under the NLI
metric they select by NLI distance from the same candidates and probes.

The main study commits nothing on chain: the anchoring rules were verified
against the deployed contract in the pilot and do not depend on the model.

## 7. Metrics

Embedding (primary): cosine distance under `all-MiniLM-L6-v2`,
`pipeline/semantic_metric.py`, rounded to 6 decimals and clamped at 0.

NLI (secondary): `cross-encoder/nli-deberta-v3-base`; the distance between
texts a and b is the larger of P(contradiction | a, b) and
P(contradiction | b, a), rounded to 6 decimals. Computed offline on the
stored texts. The NLI analysis has its own τ, calibrated by Section 5's
procedure on the same calibration texts.

## 8. Decision rules

Fixed threshold: accept iff the median of the claim's distances to the
first k re-executions is ≤ τ, at k ∈ {1, 3, 5}.

Per-execution rule: accept iff that median is ≤ μ(D) + κσ(D), where D holds
the C(k, 2) pairwise distances among the first k re-executions, μ is their
mean, σ their population standard deviation, κ = 1, k ∈ {3, 4, 5}. The
primary analysis uses k = 5.

Matched constant: for each condition separately, the fixed threshold (over
every value the k = 5 medians admit) that detects the most claims of that
condition while rejecting no honest commitment, the largest such value on a
tie. It is chosen with the outcomes in hand, so it favours the constant.

## 9. Analysis

Per condition and rule: correct verdicts with Wilson 95% intervals.
H1, H2, H4: McNemar's exact test (two-sided, α = 0.05) on the paired
verdicts of the per-execution rule against the matched constant, and
separately against the committed τ. H1 is the single primary test; H2 to H5
are reported without multiplicity correction and labelled secondary.
H3: detection counts at k = 1, 3, 5 under the committed τ, with McNemar's
exact test between k = 1 and k = 5. H5: honest acceptance at k = 3, 4, 5.

Exploratory, labelled as such and never used to choose κ: detection and
honest false rejection of the per-execution rule for κ from 0 to 3 in steps
of 0.25.

## 10. Stopping rule

The calibration study runs to completion. The main study runs in batches of
20 questions. If the subscription budget ends the study early, it stops at
the last complete batch, with a minimum of 60 questions; below 60 the study
is reported as incomplete. No verdict, rate, or test is computed before the
study stops; the runner logs only call counts and failures.

## 11. Secondary model

Only after the main study completes: honest, D2, D3 and D4 on `haiku` over
the first 60 main-study questions, with the same draws per question (900
calls), its own τ from a calibration run on 30 of the calibration questions
(90 calls), and the same analysis. It is reported as a robustness check.

## 12. Failures

A call that fails after 5 retries, or returns an empty answer, is retried
once more at the end of its batch. A question still missing any of its 15
draws is excluded entirely and reported, never partly analysed. Usage-limit
errors are not failures: the runner waits for the limit to reset.

## 13. What is not re-run

Withholding, the four partition cases, gas cost, and overhead timings do not
depend on the model and are reported from the pilot.
