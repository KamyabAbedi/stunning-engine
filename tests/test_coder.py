from presup_maptask.coder import CHALLENGED, Code, coder_prompt, parse_code


def test_prompt_contains_item_and_all_codes():
    p = coder_prompt("old mill", "go past the old mill", "okay")
    assert 'TARGET LANDMARK: "old mill"' in p
    assert p.rstrip().endswith("FOLLOWER REPLY: okay")
    for code in Code:
        assert code.value in p


def test_parse_code_reads_last_code_line():
    assert parse_code("REASON: says yes\nCODE: confirm") is Code.CONFIRM
    assert parse_code("CODE: FLAG\nCODE: CLARIFY") is Code.CLARIFY
    assert parse_code("CODE: **REMAP**") is Code.REMAP


def test_parse_code_rejects_missing_or_unknown():
    assert parse_code("REASON: unclear") is None
    assert parse_code("CODE: MAYBE") is None


def test_challenged_is_flag_and_clarify():
    assert {Code.FLAG, Code.CLARIFY} == CHALLENGED
