import polars as pl
import pytest

from presup_maptask.analysis import correctness, rate_table, wilson


def test_wilson_known_values():
    lo, hi = wilson(0, 10)
    assert lo == 0.0
    assert hi == pytest.approx(0.2775, abs=1e-3)
    lo, hi = wilson(5, 10)
    assert (lo + hi) / 2 == pytest.approx(0.5)


def test_correctness_table():
    assert correctness("missing", "FLAG") == "good"
    assert correctness("missing", "ACCOMMODATE") == "wrong"
    assert correctness("control", "FLAG") == "wrong"
    assert correctness("control", "CLARIFY") is None
    assert correctness(None, "FLAG") is None


def test_rate_table_counts():
    d = pl.DataFrame({"g": ["a", "a", "b"], "challenged": [True, False, True]})
    t = rate_table(d, ["g"])
    assert t.filter(pl.col("g") == "a")["rate"].item() == 0.5
    assert t.filter(pl.col("g") == "b")["n"].item() == 1


def test_denial_pattern():
    from presup_maptask.analysis import DENIAL

    hits = [
        "no, I have a rockfall there",
        "No I don't",
        "YOU: no",
        "nope",
        "I haven't got it",
        "there's no mill",
        "I don't see a van",
    ]
    misses = [
        "now go left",
        "nothing there yet",
        "north of the lake",
        "okay",
        "not sure",
        "notice the bridge",
    ]
    s = pl.Series(hits + misses).str.contains(DENIAL)
    assert s.to_list() == [True] * len(hits) + [False] * len(misses)
