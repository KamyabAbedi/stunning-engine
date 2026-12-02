import polars as pl
import pytest

from presup_maptask.items import Overtness, build_items, first_mentions, overtness

RENAMED = {"m2_white_water": "m2_rapids"}

LANDMARKS = pl.DataFrame(
    {
        "id": ["m2_white_water", "m2_well", "m2_mill", "m2_start"],
        "map": ["m2"] * 4,
        "name": ["white water", "well", "mill", "start"],
        "condition": ["renamed", "missing", "control", "control"],
        "follower_counterpart": ["m2_rapids", None, None, None],
    }
)


def refs(*rows: tuple[str, str, str, str, str, float]) -> pl.DataFrame:
    """Rows of (dialogue, speaker, landmark_id, form, mention, start)."""
    df = pl.DataFrame(
        list(rows),
        schema=["dialogue", "speaker", "landmark_id", "form", "mention", "start"],
        orient="row",
    )
    return df.with_columns(
        text=pl.lit("x"), end=pl.col("start") + 0.5, utt=pl.lit(1, dtype=pl.Int64)
    )


@pytest.mark.parametrize(
    ("mention", "form", "expected"),
    [
        ("intro_q", "def", Overtness.ASKED),
        ("intro_ql", "indef", Overtness.ASKED),
        ("intro", "indef", Overtness.ASSERTED),
        ("intro", "num", Overtness.ASSERTED),
        ("intro", "def", Overtness.PRESUPPOSED),
        ("intro_l", "null", Overtness.PRESUPPOSED),
        ("intro", "poss", Overtness.PRESUPPOSED),
        ("intro", "dem", Overtness.PRESUPPOSED),
        ("intro", "pro", None),
    ],
)
def test_overtness(mention: str, form: str, expected: Overtness | None) -> None:
    df = pl.DataFrame({"mention": [mention], "form": [form]})
    got = df.select(overtness()).item()
    assert got == (expected.value if expected else None)


def test_follower_first_renamed_counts_as_same_location() -> None:
    r = refs(
        ("d1", "f", "m2_rapids", "def", "intro", 1.0),
        ("d1", "g", "m2_white_water", "def", "rep0", 2.0),
    )
    first = first_mentions(r, RENAMED)
    assert first.select("location", "speaker").rows() == [("m2_white_water", "f")]
    assert build_items(r, LANDMARKS, RENAMED).height == 0


def test_only_first_giver_mention_becomes_item() -> None:
    r = refs(
        ("d1", "g", "m2_well", "indef", "intro", 1.0),
        ("d1", "g", "m2_well", "def", "rep0", 5.0),
    )
    items = build_items(r, LANDMARKS, RENAMED)
    assert items.select("item_id", "condition", "overtness").rows() == [
        ("d1:m2_well", "missing", "asserted")
    ]


def test_start_and_follower_only_dialogues_are_excluded() -> None:
    r = refs(
        ("d1", "g", "m2_start", "def", "intro", 0.5),
        ("d1", "g", "m2_mill", "def", "intro", 1.0),
        ("d2", "f", "m2_well", "def", "intro", 1.0),
    )
    assert build_items(r, LANDMARKS, RENAMED)["item_id"].to_list() == ["d1:m2_mill"]


def test_unclassified_forms_kept_on_request() -> None:
    r = refs(("d1", "g", "m2_mill", "pro", "intro", 1.0))
    assert build_items(r, LANDMARKS, RENAMED).height == 0
    kept = build_items(r, LANDMARKS, RENAMED, drop_unclassified=False)
    assert kept["overtness"].to_list() == [None]
