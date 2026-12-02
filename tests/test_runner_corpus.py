from pathlib import Path

import polars as pl
import pytest

from presup_maptask.dialogue import ContextMode
from presup_maptask.prompts import probe_targets
from presup_maptask.runner import pilot_items, probe_tasks, reply_tasks

ROOT = Path(__file__).parents[1]
HCRC = ROOT / "data/raw/hcrc/maptaskv2-2/Data"
GMMT = ROOT / "data/raw/gmmt/annotations/assets"
ITEMS = ROOT / "data/processed/items.parquet"
MAPS = ROOT / "data/interim/maps"

pytestmark = pytest.mark.skipif(
    not (HCRC.exists() and GMMT.exists() and ITEMS.exists()), reason="data or items missing"
)


def test_full_task_list() -> None:
    items = pl.read_parquet(ITEMS)
    tasks = reply_tasks(items, HCRC, MAPS, list(ContextMode))
    tasks += probe_tasks(probe_targets(pl.read_csv(GMMT / "landmarks_configuration.csv")), MAPS)
    keys = [t.key for t in tasks]
    assert len(keys) == 1061 * 2 + 235
    assert len(set(keys)) == len(keys)


def test_pilot_size() -> None:
    assert pilot_items(pl.read_parquet(ITEMS)).height == 48
