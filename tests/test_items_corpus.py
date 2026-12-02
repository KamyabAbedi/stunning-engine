from pathlib import Path

import polars as pl
import pytest

from presup_maptask.hcrc import load_references
from presup_maptask.items import build_items
from presup_maptask.landmarks import classify_landmarks, load_landmarks, load_renamed_pairs

ROOT = Path(__file__).parents[1]
HCRC = ROOT / "data/raw/hcrc/maptaskv2-2/Data"
GMMT = ROOT / "data/raw/gmmt/annotations/assets"

pytestmark = pytest.mark.skipif(
    not (HCRC.exists() and GMMT.exists()), reason="HCRC/GMMT data not downloaded"
)

EXPECTED_CELLS = {
    ("control", "asked"): 411,
    ("control", "asserted"): 55,
    ("control", "presupposed"): 191,
    ("hidden_mismatch", "asked"): 73,
    ("hidden_mismatch", "asserted"): 14,
    ("hidden_mismatch", "presupposed"): 22,
    ("missing", "asked"): 154,
    ("missing", "asserted"): 34,
    ("missing", "presupposed"): 54,
    ("renamed", "asked"): 34,
    ("renamed", "asserted"): 5,
    ("renamed", "presupposed"): 14,
}


@pytest.fixture(scope="module")
def items() -> pl.DataFrame:
    renamed = load_renamed_pairs(GMMT / "lexical_variant_landmark_info.json")
    landmarks = classify_landmarks(load_landmarks(GMMT / "landmarks_configuration.csv"), renamed)
    with pytest.warns(UserWarning, match=r"q2ec7\.g"):
        refs = load_references(HCRC)
    return build_items(refs, landmarks, renamed)


def test_condition_by_overtness_counts(items: pl.DataFrame) -> None:
    got = {(c, o): n for c, o, n in items.group_by("condition", "overtness").len().iter_rows()}
    assert got == EXPECTED_CELLS


def test_items_use_their_dialogue_map(items: pl.DataFrame) -> None:
    dmap = pl.read_csv(GMMT / "dialogue_map_images.csv")
    joined = items.join(dmap, left_on="dialogue", right_on="dialogue_id")
    assert joined.height == items.height
    assert (joined["map"] == joined["map_id"]).all()


def test_item_ids_are_unique(items: pl.DataFrame) -> None:
    assert items["item_id"].is_unique().all()
