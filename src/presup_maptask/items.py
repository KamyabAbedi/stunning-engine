"""Build real-corpus items: the giver's first mention of each landmark in a dialogue.

An item is one (dialogue, landmark location) pair whose first mention, by either
speaker, comes from the giver. Each item is coded for how overtly the giver puts
the landmark's existence on the table:

- asked:        introduced in a question       ("have you got a well?")
- asserted:     introduced with an indefinite  ("you go past a well")
- presupposed:  definite, bare, possessive or demonstrative
                ("go round the well", "chapel", "your well")

`form` and `mention` are kept, so the strict presupposition subset
(overtness == "presupposed") and any finer split remain available.
"""

import argparse
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path

import polars as pl

from presup_maptask.hcrc import load_references
from presup_maptask.landmarks import classify_landmarks, load_landmarks, load_renamed_pairs


class Overtness(StrEnum):
    ASKED = "asked"
    ASSERTED = "asserted"
    PRESUPPOSED = "presupposed"


ASKED_MENTIONS = ["intro_q", "intro_ql"]
ASSERTED_FORMS = ["indef", "num"]
PRESUPPOSED_FORMS = ["def", "null", "poss", "dem"]
EXCLUDED_NAMES = ["start", "finish"]

ITEM_COLUMNS = [
    "item_id",
    "dialogue",
    "map",
    "location",
    "landmark_id",
    "name",
    "condition",
    "follower_counterpart",
    "form",
    "mention",
    "overtness",
    "text",
    "start",
    "end",
    "utt",
]


def overtness() -> pl.Expr:
    """Overtness from HCRC `mention` and `form`; null for forms that fit no level.

    A question outranks form: "have you got the parked van?" is asked, not
    presupposed, because the giver invites the follower to check.
    """
    mention, form = pl.col("mention"), pl.col("form")
    return (
        pl.when(mention.is_in(ASKED_MENTIONS))
        .then(pl.lit(Overtness.ASKED.value))
        .when(form.is_in(PRESUPPOSED_FORMS))
        .then(pl.lit(Overtness.PRESUPPOSED.value))
        .when(form.is_in(ASSERTED_FORMS))
        .then(pl.lit(Overtness.ASSERTED.value))
        .otherwise(None)
    )


def first_mentions(refs: pl.DataFrame, renamed: dict[str, str]) -> pl.DataFrame:
    """First reference to each landmark location per dialogue, by either speaker.

    Renamed landmarks have one id per map; the follower-side id is mapped to the
    giver-side id (`location`) so both speakers' mentions count for one place.
    Dialogues without any giver references are dropped.
    """
    to_giver_id = {follower: giver for giver, follower in renamed.items()}
    with_giver = refs.filter(pl.col("speaker") == "g")["dialogue"].unique().implode()
    return (
        refs.filter(pl.col("dialogue").is_in(with_giver))
        .with_columns(location=pl.col("landmark_id").replace(to_giver_id))
        .sort("start")
        .group_by("dialogue", "location", maintain_order=True)
        .first()
    )


def build_items(
    refs: pl.DataFrame,
    landmarks: pl.DataFrame,
    renamed: dict[str, str],
    drop_unclassified: bool = True,
) -> pl.DataFrame:
    """Giver-first items with condition and overtness, one row per (dialogue, location).

    `landmarks` is the output of classify_landmarks. Follower-first mentions,
    start/finish and (unless drop_unclassified=False) forms with no overtness
    level are excluded.
    """
    lm = landmarks.select(
        pl.col("id").alias("location"), "map", "name", "condition", "follower_counterpart"
    )
    items = (
        first_mentions(refs, renamed)
        .join(lm, on="location", how="inner")
        .filter(pl.col("speaker") == "g", ~pl.col("name").is_in(EXCLUDED_NAMES))
        .with_columns(
            overtness=overtness(),
            item_id=pl.concat_str("dialogue", "location", separator=":"),
        )
    )
    if drop_unclassified:
        items = items.filter(pl.col("overtness").is_not_null())
    return items.select(ITEM_COLUMNS).sort("dialogue", "start")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build real-corpus items as parquet.")
    parser.add_argument("--hcrc", type=Path, default=Path("data/raw/hcrc/maptaskv2-2/Data"))
    parser.add_argument("--gmmt", type=Path, default=Path("data/raw/gmmt/annotations/assets"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/items.parquet"))
    args = parser.parse_args(argv)

    renamed = load_renamed_pairs(args.gmmt / "lexical_variant_landmark_info.json")
    landmarks = classify_landmarks(
        load_landmarks(args.gmmt / "landmarks_configuration.csv"), renamed
    )
    items = build_items(load_references(args.hcrc), landmarks, renamed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    items.write_parquet(args.out)
    print(f"Wrote {items.height} items to {args.out}")
