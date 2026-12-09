"""Inputs for two robustness checks on the human baseline.

1. data/processed/scoring_input_human2.csv: the human follower's SECOND turn after each
   reference, with the giver's words just before it, for the coder (two-turn window).
2. data/interim/coding/sample_human_to_code.csv (+ _key.csv): 30 human first turns, to be
   coded blind by hand, to check the coder on human speech.

usage: uv run python scripts/make_human_checks.py
"""

from pathlib import Path

import polars as pl

from presup_maptask.dialogue import follower_turns_after, load_dialogue_words

HCRC = Path("data/raw/hcrc/maptaskv2-2/Data")
ITEMS = Path("data/processed/items.parquet")
CODING = Path("data/interim/coding")
PER_CONDITION = {"missing": 12, "control": 6, "hidden_mismatch": 6, "renamed": 6}


def main() -> None:
    items = pl.read_parquet(ITEMS)

    cache: dict[str, dict] = {}
    rows = []
    for r in items.iter_rows(named=True):
        if r["dialogue"] not in cache:
            cache[r["dialogue"]] = load_dialogue_words(HCRC, r["dialogue"])
        turns = follower_turns_after(cache[r["dialogue"]], r["end"], n=2)
        if len(turns) == 2:
            between, second = turns[1]
            rows.append(
                {
                    "row": f"human2|reply:human2:{r['item_id']}",
                    "source": "human2",
                    "context_mode": "human2",
                    "item_id": r["item_id"],
                    "landmark": r["name"],
                    "giver_turn": between,
                    "reply": second.text,
                }
            )
    h2 = pl.DataFrame(rows)
    h2.write_csv("data/processed/scoring_input_human2.csv", separator=";")
    print(f"{h2.height} of {items.height} items have a second follower turn")

    inp = pl.read_csv("data/processed/scoring_input.csv", separator=";", infer_schema_length=0)
    human = inp.filter(pl.col("source") == "human").join(
        items.select("item_id", "condition"), on="item_id"
    )
    sample = (
        pl.concat(
            [
                human.filter(pl.col("condition") == c).sample(n=n, seed=3)
                for c, n in PER_CONDITION.items()
            ]
        )
        .sample(fraction=1.0, shuffle=True, seed=3)
        .with_row_index("n", offset=1)
    )
    CODING.mkdir(parents=True, exist_ok=True)
    sample.select(pl.col("n").alias("row"), pl.col("row").alias("key"), "condition").write_csv(
        CODING / "sample_human_key.csv"
    )
    sample.select(
        pl.col("n").alias("row"),
        "landmark",
        "giver_turn",
        "reply",
        code=pl.lit(""),
        note=pl.lit(""),
    ).write_csv(CODING / "sample_human_to_code.csv", separator=";")
    print(f"{sample.height} human turns -> {CODING / 'sample_human_to_code.csv'}")


if __name__ == "__main__":
    main()
