# acism-verification

Artifact for "Threshold Choice, Not Sample Size, Bounds Trustless
Verification of Nondeterministic Compound AI Workflows" (ACISM 2026
submission).

## Layout

- `contracts/` - `AnchorRegistryV2`, the Solidity anchor contract (Foundry
  project), deployed on Sepolia at
  `0x10F4eB784Ef6441f7Cc3707859a63ceE7DE458b7`.
- `pipeline/` - the synthetic HotpotQA pipeline, the semantic-equivalence
  metric, the challenge procedure, and the analysis scripts behind every
  number in the paper's Evaluation section.

## Setup

Contracts (Foundry):

```
cd contracts
forge install foundry-rs/forge-std --no-commit
forge build
forge test
```

Pipeline:

```
pip install -r requirements.txt
cd pipeline
python -m pytest tests/
python analysis/relative_rule.py       # recomputes the per-execution column
python analysis/clustered_intervals.py # recomputes every interval in Sec. 6
python analysis/matched_operating_point.py  # both rules at one false-rejection rate
python analysis/selfcheck_ngram_baseline.py # Appendix D, unigram SelfCheckGPT, no model needed
python analysis/substitution_baselines.py data/substitution_results.json  # Appendix D, Haiku-as-Sonnet + NLI SelfCheckGPT
python analysis/challenge_cost.py      # Sec. 8, tokens per challenge from data/prereg_calls.jsonl
```

`pipeline/data/` holds the raw evaluation runs (`eval_*.json`) the paper's
tables are computed from.

## Not included

Deployer keys, RPC endpoints, and Foundry build/broadcast artifacts are
excluded (`.env`, `cache/`, `out/`, `broadcast/`); rebuild locally.
