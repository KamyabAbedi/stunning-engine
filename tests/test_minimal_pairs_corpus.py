from pathlib import Path

import polars as pl
import pytest

from presup_maptask.minimal_pairs import Form, giver_turn, minimal_pair_tasks, select_items

ITEMS = Path("data/processed/items.parquet")
HCRC = Path("data/raw/hcrc/maptaskv2-2/Data")
MAPS = Path("data/interim/maps")

pytestmark = pytest.mark.skipif(not (ITEMS.exists() and HCRC.exists()), reason="corpus not present")


@pytest.fixture(scope="module")
def tasks():
    return minimal_pair_tasks(select_items(pl.read_parquet(ITEMS)), HCRC, MAPS)


def test_counts_and_unique_keys(tasks):
    assert len(tasks) == 242 * 2 * 3
    assert len({t.key for t in tasks}) == len(tasks)


def test_each_prompt_ends_with_the_template(tasks):
    for t in tasks[:300]:
        name = pl.read_parquet(ITEMS).filter(pl.col("item_id") == t.meta["item_id"])["name"].item()
        assert t.text.endswith(f"GIVER: {giver_turn(name, Form(t.meta['form']))}\nYOU:")


def test_three_forms_differ_only_in_the_last_giver_line(tasks):
    by_item: dict[str, list[str]] = {}
    for t in tasks:
        by_item.setdefault(t.meta["item_id"], []).append(t.text)
    for texts in list(by_item.values())[:50]:
        heads = {txt.rsplit("\nGIVER: ", 1)[0] for txt in texts}
        assert len(texts) == 3 and len(heads) == 1
