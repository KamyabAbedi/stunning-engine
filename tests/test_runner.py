import json
import math
from pathlib import Path

import polars as pl
import pytest

from presup_maptask.runner import (
    Task,
    done_keys,
    limit_tasks,
    payload,
    pilot_items,
    probe_probabilities,
    run,
)

EXTRA = {"chat_template_kwargs": {"enable_thinking": False}}


@pytest.fixture
def image(tmp_path: Path) -> Path:
    path = tmp_path / "map0f.png"
    path.write_bytes(b"\x89PNG fake")
    return path


def task(key: str, image: Path, kind: str = "reply") -> Task:
    return Task(key=key, kind=kind, text="hi", image=image, meta={"item_id": key})


def fake_response(text: str = "I don't have a mill.") -> dict:
    return {"choices": [{"message": {"content": text}, "finish_reason": "stop"}], "usage": {}}


def test_reply_payload_is_greedy_and_thinking_off(image: Path) -> None:
    body = payload(task("a", image), "Qwen/Qwen3.5-9B", EXTRA)
    assert (body["temperature"], body["max_tokens"]) == (0, 100)
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "logprobs" not in body


def test_probe_payload_asks_one_token_with_logprobs(image: Path) -> None:
    body = payload(task("p", image, kind="probe"), "m", {})
    assert (body["max_tokens"], body["logprobs"], body["top_logprobs"]) == (1, True, 20)


def test_probe_probabilities_sum_token_variants() -> None:
    choice = {
        "logprobs": {
            "content": [
                {
                    "top_logprobs": [
                        {"token": "No", "logprob": math.log(0.6)},
                        {"token": " no", "logprob": math.log(0.1)},
                        {"token": "Yes", "logprob": math.log(0.25)},
                        {"token": "Maybe", "logprob": math.log(0.05)},
                    ]
                }
            ]
        }
    }
    probs = probe_probabilities(choice)
    assert probs["p_no"] == pytest.approx(0.7)
    assert probs["p_yes"] == pytest.approx(0.25)


def test_done_keys_ignores_errors_and_truncated_line(tmp_path: Path) -> None:
    out = tmp_path / "out.jsonl"
    out.write_text(
        json.dumps({"key": "a", "text": "ok"})
        + "\n"
        + json.dumps({"key": "b", "error": "Timeout"})
        + "\n"
        + '{"key": "c", "te'  # job killed mid-write
    )
    assert done_keys(out) == {"a"}


def test_run_resumes_and_retries_only_failures(tmp_path: Path, image: Path) -> None:
    out = tmp_path / "out.jsonl"
    tasks = [task(k, image) for k in ("a", "b", "c")]
    calls: list[str] = []

    def flaky(t: Task) -> dict:
        calls.append(t.key)
        if t.key == "b" and calls.count("b") == 1:
            raise TimeoutError("server busy")
        return fake_response()

    assert run(tasks, flaky, out, "m", workers=2) == {"skipped": 0, "ok": 2, "error": 1}
    assert run(tasks, flaky, out, "m", workers=2) == {"skipped": 2, "ok": 1, "error": 0}
    assert done_keys(out) == {"a", "b", "c"}
    assert sorted(calls) == ["a", "b", "b", "c"]


def test_record_carries_provenance(tmp_path: Path, image: Path) -> None:
    out = tmp_path / "out.jsonl"
    run([task("a", image)], lambda t: fake_response(), out, "qwen3_5_9b")
    record = json.loads(out.read_text())
    assert record | {"seconds": 0} == {
        "key": "a",
        "kind": "reply",
        "model": "qwen3_5_9b",
        "prompt_version": "v1",
        "item_id": "a",
        "text": "I don't have a mill.",
        "finish_reason": "stop",
        "usage": {},
        "seconds": 0,
    }


def test_pilot_takes_at_most_four_per_cell() -> None:
    items = pl.DataFrame(
        {
            "item_id": [f"i{n}" for n in range(12)],
            "condition": ["missing"] * 10 + ["renamed"] * 2,
            "overtness": ["asked"] * 10 + ["asserted"] * 2,
        }
    )
    pilot = pilot_items(items)
    counts = dict(pilot.group_by("condition").len().iter_rows())
    assert counts == {"missing": 4, "renamed": 2}
    assert pilot.equals(pilot_items(items))  # same seed, same sample


def test_limit_tasks_takes_n_of_each_kind(image: Path) -> None:
    tasks = [task(f"r{n}", image) for n in range(5)] + [
        task(f"p{n}", image, kind="probe") for n in range(5)
    ]
    assert [t.key for t in limit_tasks(tasks, 2)] == ["r0", "r1", "p0", "p1"]
