"""Stage 1: real Claude call via the Claude Code CLI (existing subscription,
not a separate metered API key). Section 4.2's "ordinary sampling variance"
case; execution context records model + turn metadata as committed input
context, per Section 4.1.
"""

import json
import os
import subprocess
import time

MAX_RETRIES = 5
RETRY_DELAY_S = 5  # doubled per attempt: 5, 10, 20, 40s. A long batch run
                   # issues hundreds of calls and hits transient failures with
                   # empty stderr, which a short fixed backoff does not clear.

# The CLI otherwise inherits whatever configuration the invoking machine has:
# project instructions, installed skills, permission prompts, output-style
# preferences. An early run of eval_semantic_roc.py showed the cost of that
# directly. Two genuine reproductions of one question scored 0.95 apart, not
# because the answers differed but because one response opened with a note
# about skill selection and the other with a permission request. That is the
# host's configuration being measured, not the stage's sampling variance.
#
# Pinning the system prompt and dropping the environment-dependent sections
# makes the stage what the paper says it is, a question-answering stage, and
# makes it reproducible on a reviewer's machine rather than on ours.
SYSTEM_PROMPT = (
    "You answer factual questions. Reply with the answer only, in one or two "
    "sentences. Do not mention tools, skills, permissions, files, or your own "
    "reasoning process."
)


# ACISM_MODEL pins the model for a whole run, e.g. claude-sonnet-5-5 to rerun
# the pilot on the model of the pre-registered studies. Unset, the alias
# "sonnet" is used as before.
DEFAULT_MODEL = os.environ.get("ACISM_MODEL", "sonnet")


def call(prompt: str, model: str = None) -> dict:
    """Runs one non-interactive Claude call. Returns {"output": str, "context": dict}.

    Retries on transient CLI/network failures (empty stderr, non-zero exit)
    rather than crashing a long batch run over a single blip.
    """
    model = model or DEFAULT_MODEL
    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        cmd = [
            "claude", "--print", "--output-format", "json", "--model", model,
            "--system-prompt", SYSTEM_PROMPT,
            "--exclude-dynamic-system-prompt-sections",
            prompt,
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        except subprocess.TimeoutExpired:
            # A slow call is a transient condition like any other; without this
            # the timeout escapes the retry loop and kills the trial.
            last_error = f"claude CLI timed out (attempt {attempt}/{MAX_RETRIES})"
            time.sleep(RETRY_DELAY_S * 2 ** (attempt - 1))
            continue
        if result.returncode != 0:
            last_error = (f"claude CLI call failed (attempt {attempt}/{MAX_RETRIES}), "
                          f"rc={result.returncode}: {result.stderr.strip() or result.stdout[:200]!r}")
            time.sleep(RETRY_DELAY_S * 2 ** (attempt - 1))
            continue

        raw = json.loads(result.stdout)
        if raw.get("is_error"):
            last_error = f"claude CLI returned an error (attempt {attempt}/{MAX_RETRIES}): {raw.get('result')}"
            time.sleep(RETRY_DELAY_S * 2 ** (attempt - 1))
            continue

        # `model` is a mutable alias ("sonnet"), so the alias alone lets the
        # execution environment drift between a commitment and a challenge
        # without either party noticing. modelUsage names the model the call
        # actually resolved to; that string is what goes into the committed
        # policy. It is still not a weights build identifier, so silent
        # in-place changes behind one model id remain undetectable here.
        model_usage = raw.get("modelUsage", {})
        resolved_model = next(iter(model_usage), None)

        context = {
            "model": model,
            "resolved_model": resolved_model,
            "system_prompt": SYSTEM_PROMPT,
            "session_id": raw.get("session_id"),
            "usage": raw.get("usage", {}),
            "stop_reason": raw.get("stop_reason"),
        }
        return {"output": raw["result"], "context": context, "resolved_model": resolved_model}

    raise RuntimeError(last_error)
