# Pre-registration 2: the per-execution rule at a common operating point

Status: frozen by the git tag `prereg-v2`. Every confirmatory call is made
after that tag, and the paper reports any deviation from it as a deviation.

## 1. Purpose

The first study (PREREGISTRATION.md, tag `prereg-v1`) found that the
per-execution rule (kappa = 1, k = 5) rejects 14 of 100 honest commitments,
so its registered comparison against a constant that rejects none was not
at a common operating point. Its comparison at a common operating point, a
fixed threshold that accepts as many honest commitments as the rule, was
chosen after the data and scored on the questions that chose it. This study
fixes that constant, and every other threshold, from the first study's data,
and estimates both the detection difference and the honest rejection rates
on 100 questions neither study has seen.

## 2. What is fixed, and where it comes from

All from the first study (`data/prereg_calls.jsonl`, `main/` and `cal/` keys);
none from the questions below.

| Quantity | Value | Source |
|---|---|---|
| replay count k | 5 | PREREGISTRATION.md |
| kappa of the rule | 1 | PREREGISTRATION.md |
| committed tau, embedding | 0.606 | first study's calibration |
| honest-rejection target | 14 in 100 | the rule's honest rejection in the first study |
| tau_target, embedding | 0.188397 | the fixed threshold at that target, first study (`data/prereg_exploratory_main.json`) |
| kappa_known | 2.25 | the per-input cutoff from the claimant's own probes at that target, first study (same file) |
| committed tau and tau_target, question-conditioned metric | as written by `pipeline/prereg_qa_agreement.py` at this tag | the same two procedures, run on the first study's texts only |

The question-conditioned thresholds are fixed as a procedure on data that
already exists: the tagged script, run on the first study's texts, writes
`data/prereg_qa_agreement_main.json`, which is committed before any
confirmatory verdict is computed. Re-running the tagged script reproduces it.

## 3. Questions and draws

The seeded shuffle of PREREGISTRATION.md, Section 4, continued: positions 160
to 259 (`pipeline/prereg2_draw.py`, written to `data/prereg2_questions.json`
and committed under the tag). Per question, the draws of PREREGISTRATION.md,
Section 6, unchanged: 1 honest claim, 5 challenger re-executions, 5 attacker
probes, 4 fabrication candidates, 1,500 calls, through the same CLI
invocation (`pipeline/prereg_run.py --study confirm`, keys `confirm/`). The
conditions honest, D1, D2, D3, D4 are built from these draws exactly as
there, D3 and D4 selecting by the metric being analysed.

The model is pinned to the first study's resolved identifier,
`claude-sonnet-5-5`. If any call resolves to another, the runner stops and
the trials after the change are excluded and reported.

## 4. Stopping and failures

As PREREGISTRATION.md, Sections 10 and 12: batches of 20, a minimum of 60
complete questions, a question missing any draw excluded whole. No verdict
or rate is computed before the run stops.

## 5. Hypotheses and analysis

Metric: embedding cosine distance (`all-MiniLM-L6-v2`), primary.

C1 (primary). On D2, the rule detects more fabrications than the fixed
threshold tau_target. McNemar's exact test, two-sided, alpha = 0.05, on the
paired verdicts.

C2 (primary, read with C1). The honest rejection rate of the rule and of
tau_target, each with a Wilson 95% interval, and McNemar's exact test on
their paired honest verdicts. The D2 advantage of C1 is called one at a
common operating point only if C1 holds and the rule rejects at most 5 more
honest commitments than tau_target on these questions; otherwise the paper
reports the two rules at different operating points.

C3 (secondary). C1 on D3 and on D4.

C4 (secondary, mechanism). On D2, D3 and D4, the per-input cutoff computed
from the claimant's probes at kappa_known against tau_target (the gain from
placing the cutoff per input) and the rule against that cutoff (the gain from
drawing the cutoff's value after commitment), each by McNemar's exact test,
with its honest rejection reported.

C5 (secondary, fact-sensitivity). C1 to C3 under the question-conditioned
agreement metric, with its own committed tau and tau_target.

C6 (secondary). Under the committed tau, detection on D2, D3 and D4 is not
higher at k = 5 than at k = 1 (McNemar's exact test).

C2 to C6 are reported without multiplicity correction and labelled
secondary. `pipeline/prereg2_analysis.py` computes every number above; before
the confirmatory analysis, `--check` must reproduce the first study's D2
counts for the rule (84), tau_target (61) and the known cutoff (73).

## 6. What is not re-run

Calibration, withholding, partition, gas and overhead, and the NLI metric of
PREREGISTRATION.md.
