"""Loads contracts/.env (RPC URL, deployer key/address) without a new dependency."""

import os

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_ENV_PATH = os.path.join(_ROOT, "contracts", ".env")

REGISTRY_ADDRESS = "0xFC9D5e1fBCdA0eB4c3cDf9dd9A83FFa87F2009AA"
# v2 adds the policy digest, execId uniqueness, and the per-recorder hash
# chain (Section 4.1). Kept alongside v1 rather than replacing it, since
# the overhead numbers in Section 6.1 were measured against v1 and are
# reported with the measured v1-to-v2 gas delta instead of being re-run.
REGISTRY_V2_ADDRESS = "0x10F4eB784Ef6441f7Cc3707859a63ceE7DE458b7"
FOUNDRY_BIN = os.path.expanduser("~/.foundry/bin")


def _load_env(path: str) -> dict:
    env = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            env[key.strip()] = value.strip()
    return env


# Without contracts/.env, read the environment: a local Anvil fork of Sepolia
# needs no key, since its dev accounts are unlocked (anchor.py sends --unlocked).
_env = _load_env(_ENV_PATH) if os.path.exists(_ENV_PATH) else os.environ
SEPOLIA_RPC_URL = _env["SEPOLIA_RPC_URL"]
DEPLOYER_PRIVATE_KEY = _env.get("DEPLOYER_PRIVATE_KEY", "")
DEPLOYER_ADDRESS = _env["DEPLOYER_ADDRESS"]
