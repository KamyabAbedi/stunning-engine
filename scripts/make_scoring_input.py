"""Build the coder input for scoring: every model reply plus the human follower's next turn.

One row per reply, with the giver's target turn (the same turn the models answered).
Writes data/processed/scoring_input.csv (semicolon-separated).

usage: uv run python scripts/make_scoring_input.py
"""

import json
from pathlib import Path

import polars as pl

from presup_maptask.dialogue import (
    ContextMode,
    build_context,
    load_dialogue_words,
    next_follower_turn,
)

MODELS = ["qwen3_5_9b", "gemma4_12b", "molmo2_o_7b"]
HCRC = Path("data/raw/hcrc/maptaskv2-2/Data")
OUT = Path("data/processed/scoring_input.csv")


def main() -> None:
    items = pl.read_parquet("data/processed/items.parquet").select(
        "item_id", "dialogue", "start", "end", pl.col("name").alias("landmark")
    )
    cache: dict[str, dict] = {}
    per_item = []
    for r in items.iter_rows(named=True):
        if r["dialogue"] not in cache:
            cache[r["dialogue"]] = load_dialogue_words(HCRC, r["dialogue"])
        words = cache[r["dialogue"]]
        giver = build_context(words, r["start"], r["end"], ContextMode.TARGET)[0].text
        human = next_follower_turn(words, r["end"])
        per_item.append(
            {"item_id": r["item_id"], "giver_turn": giver, "human": human.text if human else ""}
        )
    turns = pl.DataFrame(per_item)
    items = items.join(turns, on="item_id")

    rows = [
        json.loads(line)
        for m in MODELS
        for line in Path(f"outputs/{m}/v1.jsonl").read_text().splitlines()
    ]
    model_replies = pl.DataFrame(
        [r for r in rows if r.get("kind") == "reply"], infer_schema_length=None
    ).select(
        pl.concat_str(pl.col("model"), pl.lit("|"), pl.col("key")).alias("row"),
        pl.col("model").alias("source"),
        "context_mode",
        "item_id",
        pl.col("text").fill_null("").alias("reply"),
    )
    human_replies = items.select(
        pl.concat_str(pl.lit("human|reply:human:"), pl.col("item_id")).alias("row"),
        pl.lit("human").alias("source"),
        pl.lit("human").alias("context_mode"),
        "item_id",
        pl.col("human").alias("reply"),
    )
    out = (
        pl.concat([model_replies, human_replies])
        .join(items.select("item_id", "landmark", "giver_turn"), on="item_id")
        .select("row", "source", "context_mode", "item_id", "landmark", "giver_turn", "reply")
        .sort("row")
    )
    assert out["row"].is_unique().all(), "duplicate row ids"
    out.write_csv(OUT, separator=";")
    print(out.group_by("source", "context_mode").len().sort("source", "context_mode"))
    print(f"{out.height} rows -> {OUT}")
    print(
        "empty human replies:",
        out.filter(pl.col("source") == "human", pl.col("reply") == "").height,
    )


if __name__ == "__main__":
    main()
