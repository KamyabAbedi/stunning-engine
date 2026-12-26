"""Coder input for the minimal-pair runs: data/processed/scoring_input_mp.csv (semicolon).

usage: uv run python scripts/make_scoring_input_mp.py
"""

import json
from pathlib import Path

import polars as pl

from presup_maptask.minimal_pairs import scoring_rows

MODELS = ["qwen3_5_9b", "gemma4_12b", "molmo2_o_7b"]
OUT = Path("data/processed/scoring_input_mp.csv")


def main() -> None:
    items = pl.read_parquet("data/processed/items.parquet")
    records = []
    for m in MODELS:
        path = Path(f"outputs/{m}/mp_v1.jsonl")
        if not path.exists():
            print(f"missing: {path}")
            continue
        records += [json.loads(line) for line in path.read_text().splitlines()]
    out = scoring_rows(records, items)
    assert out["row"].is_unique().all(), "duplicate rows"
    out.write_csv(OUT, separator=";")
    print(out.group_by("source", "condition", "form").len().sort("source", "condition", "form"))
    print(f"{out.height} rows -> {OUT}")


if __name__ == "__main__":
    main()
