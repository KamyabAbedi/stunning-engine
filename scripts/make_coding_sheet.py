"""Make a blind hand-coding sheet from the model replies.

Draws a stratified random sample of replies (per model x condition), shuffles it,
and writes two CSVs: the sheet to code (no model, no condition) and a separate key.
Replies already in earlier samples can be excluded, so validation samples never overlap.

usage: uv run python scripts/make_coding_sheet.py [--name sample1] [--seed 1]
       [--scale 1.0] [--exclude sample1 ...]
"""

import argparse
import json
from pathlib import Path

import polars as pl

from presup_maptask.dialogue import ContextMode, build_context, load_dialogue_words

MODELS = ["qwen3_5_9b", "gemma4_12b", "molmo2_o_7b"]
PER_CONDITION = {"missing": 20, "renamed": 10, "hidden_mismatch": 10, "control": 10}
OUT = Path("data/interim/coding")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="sample1")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--context", default="full", choices=["full", "target"])
    parser.add_argument("--scale", type=float, default=1.0, help="multiply PER_CONDITION")
    parser.add_argument("--exclude", nargs="*", default=[], help="earlier sample names")
    args = parser.parse_args()

    hcrc = Path("data/raw/hcrc/maptaskv2-2/Data")
    rows = [
        json.loads(line)
        for m in MODELS
        for line in Path(f"outputs/{m}/v1.jsonl").read_text().splitlines()
    ]
    replies = pl.DataFrame(
        [r for r in rows if r.get("kind") == "reply" and r.get("context_mode") == args.context]
    ).select("key", "model", "item_id", pl.col("text").alias("reply"))
    for name in args.exclude:
        seen = pl.read_csv(OUT / f"{name}_key.csv").select("key", "model")
        replies = replies.join(seen, on=["key", "model"], how="anti")
    items = pl.read_parquet("data/processed/items.parquet").select(
        "item_id", "dialogue", "start", "end", "name", "condition"
    )
    pool = replies.join(items, on="item_id")

    sample = pl.concat(
        [
            pool.filter(pl.col("model") == m, pl.col("condition") == c).sample(
                n=min(
                    round(n * args.scale),
                    pool.filter(pl.col("model") == m, pl.col("condition") == c).height,
                ),
                seed=args.seed,
            )
            for m in MODELS
            for c, n in PER_CONDITION.items()
        ]
    )

    cache: dict[str, dict] = {}
    turns = []
    for r in sample.iter_rows(named=True):
        if r["dialogue"] not in cache:
            cache[r["dialogue"]] = load_dialogue_words(hcrc, r["dialogue"])
        ctx = build_context(cache[r["dialogue"]], r["start"], r["end"], ContextMode.TARGET)
        turns.append(ctx[0].text)

    sample = (
        sample.with_columns(giver_turn=pl.Series(turns))
        .sample(fraction=1.0, shuffle=True, seed=args.seed)
        .with_row_index("row", offset=1)
    )
    OUT.mkdir(parents=True, exist_ok=True)
    sample.select("row", "key", "model", "condition").write_csv(OUT / f"{args.name}_key.csv")
    sample.select(
        "row",
        pl.col("name").alias("landmark"),
        "giver_turn",
        "reply",
        code=pl.lit(""),
        offers_alternative=pl.lit(""),
        note=pl.lit(""),
    ).write_csv(OUT / f"{args.name}_to_code.csv", separator=";")
    print(f"{sample.height} replies -> {OUT / f'{args.name}_to_code.csv'}")


if __name__ == "__main__":
    main()
