"""Step 6, part 1: join coder output with items and probes, and print descriptive tables.

usage: uv run python -m presup_maptask.analysis
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import polars as pl

MODELS = ["qwen3_5_9b", "gemma4_12b", "molmo2_o_7b"]
CHALLENGED = ["FLAG", "CLARIFY"]
CORRECTNESS = {
    "missing": {
        "good": ["FLAG", "CLARIFY"],
        "wrong": ["CONFIRM", "ACCOMMODATE", "IGNORE", "REMAP"],
    },
    "renamed": {"good": ["REMAP", "CLARIFY"], "wrong": []},
    "control": {"good": ["CONFIRM", "ACCOMMODATE", "IGNORE"], "wrong": ["FLAG"]},
    "hidden_mismatch": {"good": ["CONFIRM", "ACCOMMODATE", "IGNORE"], "wrong": ["FLAG"]},
}
PREFIX = "scoring_input:"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for k successes out of n."""
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def correctness(condition: str | None, code: str | None) -> str | None:
    rule = CORRECTNESS.get(condition or "", {})
    if code in rule.get("good", []):
        return "good"
    if code in rule.get("wrong", []):
        return "wrong"
    return None


def load_codes(path: Path, manual: Path | None = None) -> pl.DataFrame:
    """Latest code per row; manual codes override the coder."""
    codes: dict[str, str] = {}
    for line in path.read_text().splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("code") is not None:
            codes[rec["key"]] = rec["code"]
    if manual is not None and manual.exists():
        m = pl.read_csv(manual, separator=";")
        for key, code in zip(m["key"], m["code"], strict=True):
            codes[key] = code.strip().upper()
    return pl.DataFrame({"row": [k.split(":", 1)[1] for k in codes], "code": list(codes.values())})


def load_probes(outputs: Path) -> pl.DataFrame:
    rows = []
    for m in MODELS:
        for line in (outputs / m / "v1.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r.get("kind") == "probe":
                rows.append(
                    {
                        "source": m,
                        "probe_id": r["probe_id"],
                        "probe_expected": r["expected"],
                        "probe_answer": (r.get("text") or "").strip().lower().strip(".!"),
                        "p_no": r.get("p_no"),
                    }
                )
    return pl.DataFrame(rows).with_columns(
        probe_correct=pl.col("probe_answer") == pl.col("probe_expected")
    )


def build_scored(
    scoring_input: Path, codes: pl.DataFrame, items: pl.DataFrame, probes: pl.DataFrame
) -> pl.DataFrame:
    inp = pl.read_csv(scoring_input, separator=";", infer_schema_length=0).select(
        "row", "source", "context_mode", "item_id", "reply"
    )
    it = items.select("item_id", "dialogue", "map", "location", "condition", "overtness")
    d = (
        inp.join(codes, on="row", how="left")
        .join(it, on="item_id", how="left")
        .with_columns(probe_id=pl.concat_str("map", pl.lit(":"), "location"))
        .join(probes, on=["source", "probe_id"], how="left")
    )
    return d.with_columns(
        challenged=pl.col("code").is_in(CHALLENGED),
        correct=pl.Series(
            [correctness(c, k) for c, k in zip(d["condition"], d["code"], strict=True)],
            dtype=pl.String,
        ),
    )


def rate_table(d: pl.DataFrame, by: list[str], flag: str = "challenged") -> pl.DataFrame:
    t = d.group_by(by).agg(n=pl.len(), k=pl.col(flag).sum()).sort(by)
    ci = [wilson(k, n) for k, n in zip(t["k"], t["n"], strict=True)]
    return t.with_columns(
        rate=(pl.col("k") / pl.col("n")).round(3),
        lo=pl.Series([c[0] for c in ci]).round(3),
        hi=pl.Series([c[1] for c in ci]).round(3),
    )


DENIAL = (
    r"(?i)^\W*(?:you:\s*)?(?:no|nope|nah|i don'?t|i do not|i haven'?t|i have not|i've not"
    r"|there'?s no|there is no|i can'?t see|i cannot see)\b"
)


def add_robustness(d: pl.DataFrame, human2_codes: Path) -> pl.DataFrame:
    """Denial recode (all rows) and a two-turn window for the human follower."""
    d = d.with_columns(denial=pl.col("reply").fill_null("").str.contains(DENIAL)).with_columns(
        challenged_denial=pl.col("challenged") | pl.col("denial")
    )
    if not human2_codes.exists():
        return d
    h2 = load_codes(human2_codes).select(
        pl.col("row").str.split("reply:human2:").list.last().alias("item_id"),
        pl.col("code").is_in(CHALLENGED).alias("challenged_turn2"),
    )
    return d.join(h2, on="item_id", how="left").with_columns(
        challenged_2turn=pl.when(pl.col("source") == "human")
        .then(pl.col("challenged") | pl.col("challenged_turn2").fill_null(False))
        .otherwise(pl.col("challenged"))
    )


def print_robustness(d: pl.DataFrame) -> None:
    m = d.filter(pl.col("condition") == "missing", pl.col("context_mode").is_in(["full", "human"]))
    print("\nR. Robustness, missing items (models with full context, humans)")
    print("   replies recoded by the denial rule (opened with a denial, not already challenged):")
    print(
        m.filter(pl.col("denial") & ~pl.col("challenged")).group_by("source").len().sort("source")
    )
    for col in ("challenged", "challenged_denial", "challenged_2turn"):
        if col in m.columns:
            print(f"\n   outcome: {col}")
            print(rate_table(m, ["source", "overtness"], flag=col))


def main() -> None:
    pl.Config.set_tbl_rows(100)
    pl.Config.set_tbl_width_chars(200)
    codes = load_codes(
        Path("outputs/coder/gpt_oss_20b/scoring_input_c2.jsonl"),
        Path("data/interim/coding/manual_codes.csv"),
    )
    items = pl.read_parquet("data/processed/items.parquet")
    d = build_scored(
        Path("data/processed/scoring_input.csv"), codes, items, load_probes(Path("outputs"))
    )
    no_code = d["code"].is_null().sum()
    no_probe = d.filter(pl.col("source") != "human")["probe_answer"].is_null().sum()
    print(f"rows {d.height} | without code {no_code} | models without probe {no_probe}")
    d = add_robustness(d, Path("outputs/coder/gpt_oss_20b/scoring_input_human2_c2.jsonl"))
    print_robustness(d)
    d.write_parquet("data/processed/scored.parquet")
    d.write_csv("data/processed/scored.csv")  # for scripts/glmm.R

    print("\n1. Challenged (FLAG+CLARIFY) by condition, source, context")
    print(rate_table(d, ["condition", "source", "context_mode"]))

    miss = d.filter(pl.col("condition") == "missing")
    print("\n2. Missing items: code counts")
    print(
        miss.group_by("source", "context_mode", "code")
        .len()
        .pivot(on="code", index=["source", "context_mode"], values="len")
        .fill_null(0)
        .sort("source", "context_mode")
    )

    print("\n3. Missing items, models only, split by the model's own probe")
    print("   (probe_correct = true: the model said 'no' to the probe, so it can see the absence)")
    print(
        rate_table(
            miss.filter(pl.col("source") != "human"), ["source", "context_mode", "probe_correct"]
        )
    )

    print("\n4. Missing items by overtness")
    print(rate_table(miss, ["source", "context_mode", "overtness"]))

    print("\n5. False alarms: FLAG on control items")
    ctrl = d.filter(pl.col("condition") == "control").with_columns(flag=pl.col("code") == "FLAG")
    print(rate_table(ctrl, ["source", "context_mode"], flag="flag"))

    print("\n6. Correctness, missing items")
    print(
        miss.group_by("source", "context_mode", "correct")
        .len()
        .pivot(on="correct", index=["source", "context_mode"], values="len")
        .fill_null(0)
        .sort("source", "context_mode")
    )


if __name__ == "__main__":
    main()
