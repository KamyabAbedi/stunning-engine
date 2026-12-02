from pathlib import Path

import pytest

from presup_maptask.hcrc import (
    ForeignReferenceError,
    load_references,
    parse_landmark_refs,
    parse_timed_units,
    parse_utt,
)

TIMED_UNITS = """<?xml version="1.0" encoding="UTF-8"?>
<nite:root xmlns:nite="http://nite.sourceforge.net/" id="tu.q1ec1.g">
<tu id="q1ec1g.1" start="0.0" end="0.5" utt="1">go</tu>
<tu id="q1ec1g.2" start="0.5" end="0.7" utt="1">to</tu>
<tu id="q1ec1g.3" start="0.7" end="0.9" utt="1">the</tu>
<sil id="q1ec1g.4" start="0.9" end="1.2"/>
<tu id="q1ec1g.5" start="1.2" end="1.8" utt="1">monument</tu>
<tu id="q1ec1g.6" start="2.0" end="2.3" utt="2">it</tu>
</nite:root>
"""

LANDMARK_REFS = """<nite:root xmlns:nite="http://nite.sourceforge.net/" id="landmark-refs.q1ec1.g">
<landmark_reference id="q1ec1.g.ref.1" def="def" men="intro">
  <nite:child href="q1ec1.g.timed-units.xml#id(q1ec1g.3)..id(q1ec1g.5)"/>
  <nite:pointer role="landmark" href="maptask-landmarks.xml#id(m12_monument)"/>
</landmark_reference>
<landmark_reference id="q1ec1.g.ref.2" def="pro" men="rep0">
  <nite:child href="q1ec1.g.timed-units.xml#id(q1ec1g.6)"/>
  <nite:pointer role="landmark" href="maptask-landmarks.xml#id(m12_monument)"/>
</landmark_reference>
</nite:root>
"""


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    (tmp_path / "timed-units").mkdir()
    (tmp_path / "landmark-refs").mkdir()
    (tmp_path / "timed-units/q1ec1.g.timed-units.xml").write_text(TIMED_UNITS)
    (tmp_path / "landmark-refs/q1ec1.g.landmark-refs.xml").write_text(LANDMARK_REFS)
    return tmp_path


def test_timed_units_drop_silences(data_dir: Path) -> None:
    words = parse_timed_units(data_dir / "timed-units/q1ec1.g.timed-units.xml")
    assert [w.text for w in words] == ["go", "to", "the", "monument", "it"]


def test_reference_range_resolves_across_silence(data_dir: Path) -> None:
    first = load_references(data_dir).row(0, named=True)
    assert first["text"] == "the monument"
    assert (first["start"], first["end"]) == (0.7, 1.8)
    assert first["landmark_id"] == "m12_monument"
    assert (first["form"], first["mention"]) == ("def", "intro")


def test_single_word_reference_and_metadata(data_dir: Path) -> None:
    second = load_references(data_dir).row(1, named=True)
    assert second["text"] == "it"
    assert (second["dialogue"], second["speaker"], second["utt"]) == ("q1ec1", "g", 2)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("7", 7), ("7're", 7), ("223r", 223), (None, None), ("", None)],
)
def test_parse_utt(raw: str | None, expected: int | None) -> None:
    assert parse_utt(raw) == expected


def test_parse_utt_rejects_garbage() -> None:
    with pytest.raises(ValueError, match="abc"):
        parse_utt("abc")


def test_foreign_reference_raises(data_dir: Path) -> None:
    foreign = data_dir / "landmark-refs/q1ec2.g.landmark-refs.xml"
    foreign.write_text(LANDMARK_REFS)  # q1ec1 content under a q1ec2 name
    with pytest.raises(ForeignReferenceError, match=r"q1ec1\.g\.timed-units\.xml"):
        parse_landmark_refs(foreign, [])


def test_load_references_skips_foreign_file(data_dir: Path) -> None:
    (data_dir / "landmark-refs/q1ec2.g.landmark-refs.xml").write_text(LANDMARK_REFS)
    (data_dir / "timed-units/q1ec2.g.timed-units.xml").write_text(TIMED_UNITS)
    with pytest.warns(UserWarning, match=r"q1ec2\.g\.landmark-refs\.xml"):
        refs = load_references(data_dir)
    assert set(refs["dialogue"]) == {"q1ec1"}
