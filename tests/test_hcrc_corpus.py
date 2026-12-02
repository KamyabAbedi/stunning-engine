from pathlib import Path

import polars as pl
import pytest

from presup_maptask.hcrc import load_references, parse_timed_units

ROOT = Path(__file__).parents[1]
DATA = ROOT / "data/raw/hcrc/maptaskv2-2/Data"
LANDMARKS = ROOT / "data/raw/gmmt/annotations/assets/landmarks_configuration.csv"

pytestmark = pytest.mark.skipif(not DATA.exists(), reason="HCRC corpus not downloaded")


@pytest.fixture(scope="module")
def refs() -> pl.DataFrame:
    with pytest.warns(UserWarning, match=r"q2ec7\.g") as record:
        refs = load_references(DATA)
    assert len(record) == 1, [str(w.message) for w in record]  # only the known bad file
    return refs


def test_giver_reference_count(refs: pl.DataFrame) -> None:
    assert refs.filter(pl.col("speaker") == "g").height == 8736 - 57  # q2ec7.g skipped


def test_q2ec7_has_follower_refs_only(refs: pl.DataFrame) -> None:
    assert set(refs.filter(pl.col("dialogue") == "q2ec7")["speaker"]) == {"f"}


def test_every_reference_resolves(refs: pl.DataFrame) -> None:
    unresolved = refs.filter(pl.col("text").is_null() | pl.col("landmark_id").is_null())
    assert unresolved.height == 0, unresolved.head(10)


def test_landmarks_join_with_gmmt(refs: pl.DataFrame) -> None:
    known = set(pl.read_csv(LANDMARKS)["id"])
    assert set(refs["landmark_id"]) <= known


def test_missing_utt_count_matches_gmmt() -> None:
    words = [
        w
        for path in sorted((DATA / "timed-units").glob("*.timed-units.xml"))
        for w in parse_timed_units(path)
    ]
    assert sum(w.utt is None for w in words) == 7222
