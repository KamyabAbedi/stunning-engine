import json

from presup_maptask.coding_run import done_keys, final_text, sample_input


def test_final_text_takes_final_channel():
    raw = (
        "<|channel|>analysis<|message|>CODE: FLAG maybe<|end|>"
        "<|start|>assistant<|channel|>final<|message|>REASON: yes\nCODE: CONFIRM<|return|>"
    )
    assert final_text(raw) == "REASON: yes\nCODE: CONFIRM"


def test_final_text_without_marker():
    assert final_text("CODE: IGNORE<|return|>") == "CODE: IGNORE"


def test_sample_input(tmp_path):
    p = tmp_path / "sample1_v2.csv"
    p.write_text("row;landmark;giver_turn;reply;code\n1;old mill;go past it;;FLAG\n")
    df = sample_input(p)
    assert df.columns == ["key", "landmark", "giver_turn", "reply"]
    assert df.row(0) == ("sample1_v2:1", "old mill", "go past it", "")


def test_done_keys_skips_errors_and_garbage(tmp_path):
    p = tmp_path / "out.jsonl"
    p.write_text(
        json.dumps({"key": "a", "code": "FLAG"})
        + "\n"
        + json.dumps({"key": "b", "error": "boom"})
        + "\n"
        + '{"key": "c", "co'
    )
    assert done_keys(p) == {"a"}


def test_done_keys_retries_rows_without_code(tmp_path):
    p = tmp_path / "out.jsonl"
    p.write_text(json.dumps({"key": "a", "code": None}) + "\n")
    assert done_keys(p) == set()


def test_pin_date_replaces_template_date():
    from presup_maptask.coding_run import pin_date

    text = "Knowledge cutoff: 2024-06\nCurrent date: 2027-03-01\n\nReasoning: low"
    assert "Current date: 2026-12-08\n" in pin_date(text, "2026-12-08")
    assert pin_date(text, None) == text
