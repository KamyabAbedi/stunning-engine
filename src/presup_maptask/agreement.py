"""Agreement between two codings of the same items."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import polars as pl


def _check(a: Sequence[str], b: Sequence[str]) -> None:
    if len(a) != len(b):
        raise ValueError(f"length mismatch: {len(a)} vs {len(b)}")
    if not a:
        raise ValueError("no items")


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float:
    _check(a, b)
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[k] * cb[k] for k in ca.keys() | cb.keys()) / n**2
    if expected == 1:
        return 1.0
    return (observed - expected) / (1 - expected)


def confusion(a: Sequence[str], b: Sequence[str], names=("human", "coder")) -> pl.DataFrame:
    """Counts of (a, b) label pairs, rows = a, columns = b."""
    _check(a, b)
    df = pl.DataFrame({names[0]: list(a), names[1]: list(b)})
    return (
        df.group_by(names)
        .len()
        .pivot(on=names[1], index=names[0], values="len")
        .fill_null(0)
        .sort(names[0])
    )
