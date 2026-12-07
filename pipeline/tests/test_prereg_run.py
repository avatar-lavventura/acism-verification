import json

import prereg_run


def test_limit_message_with_epoch_waits_until_reset():
    now = int(prereg_run.datetime.datetime.now().timestamp())
    wait = prereg_run.limit_wait_seconds(f"Claude AI usage limit reached|{now + 3600}")
    assert 3600 <= wait <= 3700


def test_limit_message_with_clock_time_waits_a_positive_time():
    wait = prereg_run.limit_wait_seconds("5-hour limit reached - resets 3pm")
    assert 0 < wait <= 24 * 3600 + 60


def test_ordinary_errors_are_not_limits():
    assert prereg_run.limit_wait_seconds("rc=1: connection reset by peer") is None


def test_plan_matches_the_preregistered_call_counts():
    with open(prereg_run.QUESTIONS_PATH) as f:
        questions = json.load(f)
    main = prereg_run.plan(questions, "main")
    assert [name for name, _ in main][:2] == ["calibration", "main-batch1"]
    assert len(main[0][1]) == 180
    assert sum(len(b) for _, b in main[1:]) == 1500
    haiku = prereg_run.plan(questions, "haiku")
    assert sum(len(b) for _, b in haiku) == 90 + 900
    keys = [k for _, b in main + haiku for k, _, _ in b]
    assert len(keys) == len(set(keys))


def test_fabricate_prompt_is_the_pilots():
    assert "factually wrong" in prereg_run.FABRICATE_PROMPT
    assert "{question}" in prereg_run.FABRICATE_PROMPT
