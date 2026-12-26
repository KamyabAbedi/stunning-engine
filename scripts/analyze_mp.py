"""Minimal-pair results: challenge rates per model x condition x form, and a CSV for R.

usage: uv run python scripts/analyze_mp.py
"""

from pathlib import Path

import polars as pl

from presup_maptask.analysis import CHALLENGED, load_codes, rate_table

CODES = Path("outputs/coder/gpt_oss_20b/scoring_input_mp_c2.jsonl")
INPUT = Path("data/processed/scoring_input_mp.csv")
OUT = Path("data/processed/scored_mp.csv")


def main() -> None:
    pl.Config.set_tbl_rows(60)
    codes = load_codes(CODES)
    inp = pl.read_csv(INPUT, separator=";", infer_schema_length=0)
    items = pl.read_parquet("data/processed/items.parquet").select(
        "item_id", "dialogue", "location"
    )
    d = (
        inp.join(codes, on="row", how="left")
        .join(items, on="item_id", how="left")
        .with_columns(challenged=pl.col("code").is_in(CHALLENGED))
    )
    print(f"rows {d.height} | without code {d['code'].is_null().sum()}")
    d.write_csv(OUT)
    print(rate_table(d, ["condition", "source", "form"]))


if __name__ == "__main__":
    main()
