"""Load GMMT landmark metadata and assign presupposition conditions.

Conditions are defined from the FOLLOWER's point of view: the VLM plays the
follower and sees only the follower map, while the giver refers to landmarks
drawn on the giver map.
"""

import json
from enum import StrEnum
from pathlib import Path

import polars as pl


class Condition(StrEnum):
    CONTROL = "control"  # one on each map: presupposition holds
    MISSING = "missing"  # on giver map, absent from follower map: existence fails
    RENAMED = "renamed"  # same place, different name on follower map
    HIDDEN_MISMATCH = "hidden_mismatch"  # giver 2, follower 1: holds for follower


def load_landmarks(path: Path) -> pl.DataFrame:
    """Read landmarks_configuration.csv (one row per landmark id)."""
    return pl.read_csv(path)


def load_renamed_pairs(path: Path) -> dict[str, str]:
    """Map giver-side landmark id -> follower-side landmark id."""
    data = json.loads(Path(path).read_text())
    pairs = [pair for group in data["landmarks"] for pair in group]
    return {p["landmark_giver_map"]: p["landmark_follower_map"] for p in pairs}


def classify_landmarks(landmarks: pl.DataFrame, renamed: dict[str, str]) -> pl.DataFrame:
    """Keep landmarks the giver can mention and label each with a Condition.

    Follower-only landmarks (giver count 0) are dropped: the giver cannot refer
    to them, so they never carry a giver presupposition. Any count combination
    not covered by the rules raises, so new data cannot be silently mislabelled.
    """
    giver = pl.col("giver_map_appears")
    follower = pl.col("follower_map_appears")
    condition = (
        pl.when(pl.col("id").is_in(list(renamed)))
        .then(pl.lit(Condition.RENAMED.value))
        .when((giver == 1) & (follower == 1))
        .then(pl.lit(Condition.CONTROL.value))
        .when((giver >= 1) & (follower == 0))
        .then(pl.lit(Condition.MISSING.value))
        .when((giver == 2) & (follower == 1))
        .then(pl.lit(Condition.HIDDEN_MISMATCH.value))
        .otherwise(None)
    )
    out = landmarks.filter(giver >= 1).with_columns(
        condition=condition,
        follower_counterpart=pl.col("id").replace_strict(
            renamed, default=None, return_dtype=pl.String
        ),
    )
    unknown = out.filter(pl.col("condition").is_null())
    if unknown.height > 0:
        raise ValueError(f"Unclassified landmarks: {unknown['id'].to_list()}")
    return out
