from pathlib import Path

import polars as pl
import pytest

from presup_maptask.dialogue import build_context, heard_words, load_dialogue_words
from presup_maptask.hcrc import load_references
from presup_maptask.items import build_items
from presup_maptask.landmarks import classify_landmarks, load_landmarks, load_renamed_pairs

ROOT = Path(__file__).parents[1]
HCRC = ROOT / "data/raw/hcrc/maptaskv2-2/Data"
GMMT = ROOT / "data/raw/gmmt/annotations/assets"

pytestmark = pytest.mark.skipif(
    not (HCRC.exists() and GMMT.exists()), reason="HCRC/GMMT data not downloaded"
)


@pytest.fixture(scope="module")
def items_with_words() -> list[tuple[dict, dict]]:
    renamed = load_renamed_pairs(GMMT / "lexical_variant_landmark_info.json")
    landmarks = classify_landmarks(load_landmarks(GMMT / "landmarks_configuration.csv"), renamed)
    with pytest.warns(UserWarning, match=r"q2ec7\.g"):
        items = build_items(load_references(HCRC), landmarks, renamed)
    words = {d: load_dialogue_words(HCRC, d) for d in items["dialogue"].unique()}
    return [(item, words[item["dialogue"]]) for item in items.iter_rows(named=True)]


def test_target_turn_contains_the_mention(items_with_words: list) -> None:
    missing = [
        item["item_id"]
        for item, words in items_with_words
        if item["text"] not in build_context(words, item["start"], item["end"])[-1].text
    ]
    assert len(items_with_words) == 1061
    assert missing == [], missing[:10]


def test_no_follower_word_at_or_after_the_mention(items_with_words: list) -> None:
    leaks = [
        item["item_id"]
        for item, words in items_with_words
        for speaker, word in heard_words(words, item["start"], item["end"])
        if speaker == "f" and word.start >= item["start"]
    ]
    assert leaks == [], leaks[:10]


def test_context_sizes(items_with_words: list) -> None:
    n_turns = pl.Series([len(build_context(w, i["start"], i["end"])) for i, w in items_with_words])
    print(f"\nturns per full context: median {n_turns.median()}, max {n_turns.max()}")
    assert n_turns.median() > 1
