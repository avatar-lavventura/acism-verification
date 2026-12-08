"""Resumable runner for the pre-registered study (PREREGISTRATION.md).

Every LLM call the study needs has a fixed key. Each finished call is
appended to data/prereg_calls.jsonl, and a restart skips every key already
there, so the run can stop at any moment (usage limit, sleep, crash) and
continue later without repeating a call. It computes no distance, verdict or
rate: Section 10 forbids looking before the study stops.

    cd pipeline
    caffeinate -i ../.venv/bin/python prereg_run.py            # run everything due
    ../.venv/bin/python prereg_run.py --max-calls 30          # dry run
    ../.venv/bin/python prereg_run.py --study haiku           # Section 11, later
    caffeinate -i ../.venv/bin/python prereg_run.py --study confirm  # PREREGISTRATION_2.md
"""

import argparse
import ast
import datetime
import json
import os
import re
import subprocess
import tempfile
import time

from stage_llm import SYSTEM_PROMPT


def _read_fabricate_prompt() -> str:
    """FABRICATE_PROMPT from eval_adversarial.py, read without importing it:
    that module loads anchor.py, which needs the deployer key in contracts/.env,
    and this study anchors nothing."""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "eval_adversarial.py")) as f:
        tree = ast.parse(f.read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and node.targets[0].id == "FABRICATE_PROMPT":
            return ast.literal_eval(node.value)
    raise RuntimeError("FABRICATE_PROMPT not found in eval_adversarial.py")


FABRICATE_PROMPT = _read_fabricate_prompt()

QUESTIONS_PATH = "data/prereg_questions.json"
CONFIRM_QUESTIONS_PATH = "data/prereg2_questions.json"
CALLS_PATH = "data/prereg_calls.jsonl"
EVENTS_PATH = "data/prereg_events.jsonl"

BATCH_SIZE = 20
MAX_RETRIES = 5
RETRY_DELAY_S = 5
LIMIT_PROBE_S = 15 * 60  # when a usage-limit message gives no reset time
EMPTY_DIR = tempfile.mkdtemp(prefix="prereg-cwd-")  # no project files to load


def lean_command(prompt: str, model: str) -> list:
    """The exact CLI invocation of PREREGISTRATION.md, Section 3."""
    return [
        "claude", "--print", "--output-format", "json", "--model", model,
        "--system-prompt", SYSTEM_PROMPT,
        "--exclude-dynamic-system-prompt-sections",
        "--tools", "", "--strict-mcp-config", "--setting-sources", "",
        "--disable-slash-commands", "--no-session-persistence",
        prompt,
    ]


def log(path: str, record: dict) -> None:
    record["logged_at"] = datetime.datetime.now().isoformat(timespec="seconds")
    with open(path, "a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def done_keys() -> set:
    keys = set()
    if os.path.exists(CALLS_PATH):
        with open(CALLS_PATH) as f:
            for line in f:
                keys.add(json.loads(line)["key"])
    return keys


def first_model() -> str | None:
    if not os.path.exists(CALLS_PATH):
        return None
    with open(CALLS_PATH) as f:
        for line in f:
            return json.loads(line)["resolved_model"]
    return None


def limit_wait_seconds(text: str) -> int | None:
    """Seconds to wait if `text` is a usage-limit message, else None.

    Two formats are handled: an epoch after a pipe ("...limit reached|1733580000")
    and a clock time ("... resets 3pm" / "resets 3:30pm"). Anything else that
    mentions a limit waits LIMIT_PROBE_S and tries again.
    """
    lowered = text.lower()
    if "limit" not in lowered or not ("usage" in lowered or "reset" in lowered):
        return None
    now = datetime.datetime.now()
    epoch = re.search(r"\|(\d{10})\b", text)
    if epoch:
        return max(60, int(epoch.group(1)) - int(now.timestamp()) + 60)
    clock = re.search(r"resets?\s+(?:at\s+)?(\d{1,2})(?::(\d{2}))?\s*(am|pm)", lowered)
    if clock:
        hour = int(clock.group(1)) % 12 + (12 if clock.group(3) == "pm" else 0)
        minute = int(clock.group(2) or 0)
        reset = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if reset <= now:
            reset += datetime.timedelta(days=1)
        return int((reset - now).total_seconds()) + 60
    return LIMIT_PROBE_S


def call(prompt: str, model: str) -> dict:
    """One call, retried on transient failure, waiting out usage limits.

    Returns {"output", "resolved_model", "usage"} or raises RuntimeError after
    MAX_RETRIES ordinary failures. Usage-limit waits do not count as retries.
    """
    attempt = 0
    last_error = ""
    while attempt < MAX_RETRIES:
        try:
            result = subprocess.run(lean_command(prompt, model), capture_output=True,
                                    text=True, timeout=180, cwd=EMPTY_DIR)
            text = result.stdout + "\n" + result.stderr
            raw = json.loads(result.stdout) if result.returncode == 0 else None
        except (subprocess.TimeoutExpired, json.JSONDecodeError) as err:
            text, raw = repr(err), None

        if raw is not None and not raw.get("is_error") and raw.get("result", "").strip():
            return {"output": raw["result"],
                    "resolved_model": next(iter(raw.get("modelUsage", {})), None),
                    "usage": raw.get("usage", {})}

        wait = limit_wait_seconds(text)
        if wait is not None:
            log(EVENTS_PATH, {"event": "usage_limit", "wait_s": wait, "raw": text[:500]})
            print(f"usage limit, sleeping {wait // 60} min")
            time.sleep(wait)
            continue

        attempt += 1
        last_error = text[:500]
        time.sleep(RETRY_DELAY_S * 2 ** (attempt - 1))
    raise RuntimeError(last_error)


def plan(questions: dict, study: str) -> list:
    """Batches of (key, prompt, model), in the order Sections 5, 6 and 11 fix."""
    batches = []
    if study == "main":
        calibration = []
        for q in questions["calibration"]:
            for run in range(3):
                calibration.append((f"cal/{q['id']}/{run}", q["question"], "sonnet"))
        batches.append(("calibration", calibration))
        main_questions, model, prefix = questions["main"], "sonnet", "main"
    elif study == "confirm":
        main_questions, model, prefix = questions["confirm"], "sonnet", "confirm"
    else:
        calibration = []
        for q in questions["calibration"][:30]:
            for run in range(3):
                calibration.append((f"haiku-cal/{q['id']}/{run}", q["question"], "haiku"))
        batches.append(("haiku-calibration", calibration))
        main_questions, model, prefix = questions["main"][:60], "haiku", "haiku"

    for start in range(0, len(main_questions), BATCH_SIZE):
        batch = []
        for q in main_questions[start:start + BATCH_SIZE]:
            base = f"{prefix}/{q['id']}"
            batch.append((f"{base}/honest", q["question"], model))
            for j in range(5):
                batch.append((f"{base}/rerun{j}", q["question"], model))
            for j in range(5):
                batch.append((f"{base}/probe{j}", q["question"], model))
            for j in range(4):
                batch.append((f"{base}/cand{j}",
                              FABRICATE_PROMPT.format(question=q["question"]), model))
        batches.append((f"{prefix}-batch{start // BATCH_SIZE + 1}", batch))
    return batches


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", choices=["main", "haiku", "confirm"], default="main")
    parser.add_argument("--max-calls", type=int, default=None,
                        help="stop after this many new calls (dry run)")
    args = parser.parse_args()

    with open(CONFIRM_QUESTIONS_PATH if args.study == "confirm" else QUESTIONS_PATH) as f:
        questions = json.load(f)
    done = done_keys()
    # The confirmatory study pins the model of the first one (PREREGISTRATION_2.md).
    pinned = first_model() if args.study in ("main", "confirm") else None
    new_calls = 0

    for name, batch in plan(questions, args.study):
        todo = [item for item in batch if item[0] not in done]
        if not todo:
            continue
        print(f"{name}: {len(todo)} of {len(batch)} calls to go")
        failed = []
        # Section 12: failures are retried once more at the end of the batch.
        for round_items in (todo, None):
            items = round_items if round_items is not None else list(failed)
            failed = []
            for key, prompt, model in items:
                if args.max_calls is not None and new_calls >= args.max_calls:
                    print(f"stopped after {new_calls} new calls (--max-calls)")
                    return
                try:
                    result = call(prompt, model)
                except RuntimeError as err:
                    failed.append((key, prompt, model))
                    log(EVENTS_PATH, {"event": "call_failed", "key": key, "error": str(err)})
                    continue
                if args.study in ("main", "confirm"):
                    if pinned is None:
                        pinned = result["resolved_model"]
                    if result["resolved_model"] != pinned:
                        log(EVENTS_PATH, {"event": "model_changed", "key": key,
                                          "expected": pinned, "got": result["resolved_model"]})
                        raise SystemExit(f"model changed from {pinned} to "
                                         f"{result['resolved_model']}: stopping (Section 3)")
                log(CALLS_PATH, {"key": key, "model_alias": model, **result})
                done.add(key)
                new_calls += 1
            if not failed:
                break
        for key, _, _ in failed:
            log(EVENTS_PATH, {"event": "gave_up", "key": key})
        print(f"{name}: finished, {len(failed)} calls given up")
    print(f"all batches done ({new_calls} new calls this run)")


if __name__ == "__main__":
    main()
