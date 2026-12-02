from pathlib import Path

import pytest

from presup_maptask.landmarks import classify_landmarks, load_landmarks, load_renamed_pairs

ASSETS = Path(__file__).parents[1] / "data/raw/gmmt/annotations/assets"

pytestmark = pytest.mark.skipif(not ASSETS.exists(), reason="GMMT data not downloaded")


def test_condition_counts_match_corpus() -> None:
    df = classify_landmarks(
        load_landmarks(ASSETS / "landmarks_configuration.csv"),
        load_renamed_pairs(ASSETS / "lexical_variant_landmark_info.json"),
    )
    counts = dict(df["condition"].value_counts().iter_rows())
    assert counts == {"control": 132, "missing": 49, "renamed": 10, "hidden_mismatch": 16}
