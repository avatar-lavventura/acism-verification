"""End-to-end smoke test: real Claude call -> digest -> on-chain anchor.

Not the full pipeline (stages 2/3 and the HotpotQA question set aren't
wired in yet); this only proves stage 1's path works before building on it.
"""

import digest
import stage_llm
from anchor import anchor, _next_local_seq
from config import DEPLOYER_ADDRESS

PROMPT = "In one sentence, name the capital of France."

result = stage_llm.call(PROMPT)
print("LLM output:", result["output"])
print("LLM context:", result["context"])

input_digest = digest.digest(PROMPT)
output_digest = digest.digest(result["output"])
context_digest = digest.digest(result["context"])

local_seq = _next_local_seq()
commitment_id = digest.commitment_id(DEPLOYER_ADDRESS, local_seq)

print(f"\ncommitmentId={commitment_id}")
print(f"input_digest={input_digest}")
print(f"output_digest={output_digest}")
print(f"context_digest={context_digest}")
print(f"local_seq={local_seq}")

receipt = anchor(commitment_id, input_digest, output_digest, context_digest, local_seq)
print("\nanchor() tx status:", receipt.get("status"))
print("tx hash:", receipt.get("transactionHash"))
