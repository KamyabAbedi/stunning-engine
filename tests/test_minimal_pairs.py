import polars as pl
import pytest

from presup_maptask.dialogue import Turn
from presup_maptask.minimal_pairs import (
    Form,
    article,
    giver_turn,
    is_plural,
    rewrite_last_turn,
    select_items,
)


def test_three_forms_singular():
    assert giver_turn("parked van", Form.ASKED) == "have you got a parked van?"
    assert giver_turn("parked van", Form.ASSERTED) == "there's a parked van"
    assert giver_turn("parked van", Form.PRESUPPOSED) == "go past the parked van"


def test_article_and_plural():
    assert article("old mill") == "an"
    assert giver_turn("old mill", Form.ASKED) == "have you got an old mill?"
    assert is_plural("flat rocks") and not is_plural("crane bay") and not is_plural("press")
    assert giver_turn("flat rocks", Form.ASKED) == "have you got any flat rocks?"
    assert giver_turn("flat rocks", Form.ASSERTED) == "there are some flat rocks"


def test_rewrite_keeps_context_and_replaces_last_giver_turn():
    turns = [
        Turn("g", "start at the top", 0.0, 1.0),
        Turn("f", "okay", 1.2, 1.5),
        Turn("g", "now go round the van", 2.0, 3.0),
    ]
    out = rewrite_last_turn(turns, "parked van", Form.PRESUPPOSED)
    assert out[:2] == turns[:2]
    assert (out[-1].speaker, out[-1].text) == ("g", "go past the parked van")
    assert (out[-1].start, out[-1].end) == (2.0, 3.0)


def test_rewrite_refuses_context_ending_with_follower():
    with pytest.raises(ValueError):
        rewrite_last_turn([Turn("f", "okay", 0.0, 1.0)], "van", Form.ASKED)


def test_select_items_takes_all_missing_and_equal_control():
    items = pl.DataFrame(
        {
            "item_id": [f"i{k}" for k in range(10)],
            "condition": ["missing"] * 3 + ["control"] * 6 + ["renamed"],
        }
    )
    sel = select_items(items)
    assert sel.filter(pl.col("condition") == "missing").height == 3
    assert sel.filter(pl.col("condition") == "control").height == 3
    assert "renamed" not in sel["condition"].to_list()


def test_mass_nouns():
    assert giver_turn("cavalry", Form.ASKED) == "have you got any cavalry?"
    assert giver_turn("farmed land", Form.ASSERTED) == "there's some farmed land"
    assert giver_turn("cavalry", Form.PRESUPPOSED) == "go past the cavalry"


def test_scoring_rows_use_the_template_as_giver_turn():
    from presup_maptask.minimal_pairs import scoring_rows

    items = pl.DataFrame({"item_id": ["d1:van"], "name": ["parked van"]})
    records = [
        {
            "kind": "reply",
            "model": "m",
            "key": "mp:asked:d1:van",
            "item_id": "d1:van",
            "form": "asked",
            "condition": "missing",
            "text": "no, I don't have one",
        },
        {"kind": "probe", "model": "m", "key": "probe:x"},
    ]
    out = scoring_rows(records, items)
    assert out.height == 1
    assert out["row"].item() == "m|mp:asked:d1:van"
    assert out["giver_turn"].item() == "have you got a parked van?"
