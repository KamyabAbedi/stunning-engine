import pytest

from presup_maptask.agreement import cohen_kappa, confusion


def test_kappa_known_value():
    assert cohen_kappa(list("AABB"), list("ABBB")) == pytest.approx(0.5)


def test_kappa_perfect_and_constant():
    assert cohen_kappa(list("ABC"), list("ABC")) == 1.0
    assert cohen_kappa(list("AAA"), list("AAA")) == 1.0


def test_kappa_rejects_bad_input():
    with pytest.raises(ValueError):
        cohen_kappa(["A"], ["A", "B"])
    with pytest.raises(ValueError):
        cohen_kappa([], [])


def test_confusion_counts():
    c = confusion(list("AAB"), list("ABB"))
    assert c.columns[0] == "human"
    assert c.filter(c["human"] == "A")["B"].item() == 1
