import polars as pl
import pytest

from presup_maptask.landmarks import Condition, classify_landmarks

COLUMNS = ["id", "giver_map_appears", "follower_map_appears"]
RENAMED = {"m2_white_water": "m2_rapids"}


def make(*rows: tuple[str, int, int]) -> pl.DataFrame:
    return pl.DataFrame(list(rows), schema=COLUMNS, orient="row")


@pytest.mark.parametrize(
    ("landmark_id", "giver", "follower", "expected"),
    [
        ("m0_camera_shop", 1, 1, Condition.CONTROL),
        ("m5_gorillas", 1, 0, Condition.MISSING),
        ("m2_white_water", 1, 0, Condition.RENAMED),
        ("m0_parked_van", 2, 1, Condition.HIDDEN_MISMATCH),
    ],
)
def test_condition(landmark_id: str, giver: int, follower: int, expected: Condition) -> None:
    out = classify_landmarks(make((landmark_id, giver, follower)), RENAMED)
    assert out["condition"].to_list() == [expected.value]


def test_follower_only_landmarks_are_dropped() -> None:
    out = classify_landmarks(make(("m2_rapids", 0, 1)), RENAMED)
    assert out.height == 0


def test_renamed_gets_follower_counterpart() -> None:
    out = classify_landmarks(make(("m2_white_water", 1, 0)), RENAMED)
    assert out["follower_counterpart"].to_list() == ["m2_rapids"]


def test_unknown_combination_raises() -> None:
    with pytest.raises(ValueError, match="m9_ghost"):
        classify_landmarks(make(("m9_ghost", 1, 2)), RENAMED)
