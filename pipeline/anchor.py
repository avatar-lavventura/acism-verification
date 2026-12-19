"""Wraps `cast send` to call AnchorRegistry.anchor() (Section 4.1/5.1).

Shells out to the already-verified Foundry toolchain instead of adding a
web3.py dependency for a single contract call.
"""

import json
import os
import subprocess

from config import (
    DEPLOYER_ADDRESS,
    DEPLOYER_PRIVATE_KEY,
    FOUNDRY_BIN,
    REGISTRY_ADDRESS,
    REGISTRY_V2_ADDRESS,
    SEPOLIA_RPC_URL,
)

ZERO32 = "0x" + "00" * 32

_SEQ_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "local_seq.json")


def _env():
    e = dict(os.environ)
    e["PATH"] = f"{FOUNDRY_BIN}:{e.get('PATH', '')}"
    return e


def _signer() -> list:
    if DEPLOYER_PRIVATE_KEY:
        return ["--private-key", DEPLOYER_PRIVATE_KEY]
    return ["--unlocked", "--from", DEPLOYER_ADDRESS]


def _next_local_seq() -> int:
    """Persisted per-recorder counter. Seeded past 1 since seq=1 was used
    by the manual on-chain smoke test during contract verification."""
    if os.path.exists(_SEQ_FILE):
        with open(_SEQ_FILE) as f:
            state = json.load(f)
    else:
        state = {DEPLOYER_ADDRESS: 1}
    seq = state.get(DEPLOYER_ADDRESS, 1) + 1
    state[DEPLOYER_ADDRESS] = seq
    with open(_SEQ_FILE, "w") as f:
        json.dump(state, f)
    return seq


def anchor(commitment_id: str, input_digest: str, output_digest: str, context_digest: str, local_seq: int = None) -> dict:
    """Calls AnchorRegistry.anchor(). Returns the parsed `cast send` JSON receipt."""
    if local_seq is None:
        local_seq = _next_local_seq()

    cmd = [
        "cast", "send", REGISTRY_ADDRESS,
        "anchor(bytes32,bytes32,bytes32,bytes32,uint64)",
        commitment_id, input_digest, output_digest, context_digest, str(local_seq),
        "--rpc-url", SEPOLIA_RPC_URL,
        "--private-key", DEPLOYER_PRIVATE_KEY,
        "--json",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, env=_env(), timeout=120)
    if result.returncode != 0:
        raise RuntimeError(f"anchor() call failed: {result.stderr}")
    return json.loads(result.stdout)


def _cast_call(signature: str, *args) -> str:
    cmd = [
        "cast", "call", REGISTRY_V2_ADDRESS, signature, *args,
        "--rpc-url", SEPOLIA_RPC_URL,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, env=_env(), timeout=60)
    if result.returncode != 0:
        raise RuntimeError(f"{signature} read failed: {result.stderr}")
    return result.stdout.strip()


def chain_state() -> dict:
    """Reads this recorder's head and last sequence number from v2 on chain.

    Read from the ledger rather than a local file: after a reverted anchor the
    two disagree, and the chain is the side that decides whether the next
    commitment is accepted.
    """
    head = _cast_call("head(address)(bytes32)", DEPLOYER_ADDRESS)
    last_seq = _cast_call("lastSeq(address)(uint64)", DEPLOYER_ADDRESS)
    return {"head": head, "last_seq": int(last_seq.split()[0])}


def anchor_v2(
    commitment_id: str,
    input_digest: str,
    output_digest: str,
    context_digest: str,
    policy_digest: str,
    exec_id: str,
    prev_commitment_hash: str = None,
    local_seq: int = None,
) -> dict:
    """Calls AnchorRegistryV2.anchor() (Section 4.1).

    prev_commitment_hash and local_seq default to whatever extends this
    recorder's on-chain chain. Both are overridable so the partition
    experiment can build a queue offline, and so the conflicting and
    reordered cases can submit values the contract is expected to reject.
    """
    if prev_commitment_hash is None or local_seq is None:
        state = chain_state()
        if prev_commitment_hash is None:
            prev_commitment_hash = state["head"]
        if local_seq is None:
            local_seq = state["last_seq"] + 1

    cmd = [
        "cast", "send", REGISTRY_V2_ADDRESS,
        "anchor(bytes32,bytes32,bytes32,bytes32,bytes32,bytes32,bytes32,uint64)",
        commitment_id, input_digest, output_digest, context_digest,
        policy_digest, exec_id, prev_commitment_hash, str(local_seq),
        "--rpc-url", SEPOLIA_RPC_URL,
        *_signer(),
        # PRIORITY_GAS_PRICE (e.g. 0.01gwei) sets the tip. Unset, cast picks
        # its own, 3 gwei on Sepolia, far above the base fee.
        *(["--priority-gas-price", os.environ["PRIORITY_GAS_PRICE"]]
          if os.environ.get("PRIORITY_GAS_PRICE") else []),
        "--json",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, env=_env(), timeout=120)
    if result.returncode != 0:
        raise RuntimeError(f"anchor_v2() call failed: {result.stderr}")
    receipt = json.loads(result.stdout)
    receipt["local_seq"] = local_seq
    receipt["prev_commitment_hash"] = prev_commitment_hash
    return receipt
