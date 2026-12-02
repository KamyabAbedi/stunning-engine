from pathlib import Path

import polars as pl
import pytest

from presup_maptask.prompts import follower_map_path, probe_targets

ROOT = Path(__file__).parents[1]
GMMT = ROOT / "data/raw/gmmt/annotations/assets"
ITEMS = ROOT / "data/processed/items.parquet"
MAPS = ROOT / "data/interim/maps"

pytestmark = pytest.mark.skipif(
    not (GMMT.exists() and ITEMS.exists()), reason="data or built items missing"
)


@pytest.fixture(scope="module")
def probes() -> pl.DataFrame:
    return probe_targets(pl.read_csv(GMMT / "landmarks_configuration.csv"))


def test_every_item_has_its_probes(probes: pl.DataFrame) -> None:
    items = pl.read_parquet(ITEMS)
    ids = set(probes["landmark_id"])
    needed = set(items["location"]) | set(items["follower_counterpart"].drop_nulls())
    assert needed - ids == set()
    print(f"\nprobes: {probes.height} ({probes['expected'].value_counts().rows()})")


@pytest.mark.skipif(not MAPS.exists(), reason="maps not rendered")
def test_every_follower_map_exists(probes: pl.DataFrame) -> None:
    missing = [m for m in probes["map"].unique() if not follower_map_path(MAPS, m).exists()]
    assert missing == []
