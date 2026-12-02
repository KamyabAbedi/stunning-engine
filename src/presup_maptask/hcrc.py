"""Parse HCRC Map Task NXT XML: timed units (words) and landmark references."""

import re
import warnings
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import polars as pl

NITE = "{http://nite.sourceforge.net/}"
_ID = re.compile(r"id\(([^)]+)\)")
_LEADING_INT = re.compile(r"^\d+")


class ForeignReferenceError(ValueError):
    """A landmark-refs file points into another dialogue's transcript."""


def parse_utt(value: str | None) -> int | None:
    """Utterance number from a <tu utt="..."> value.

    Two corpus values carry transcription typos ("7're" in q7ec5.g, "223r" in
    q7ec6.g); their leading integer matches the neighbouring words, so it is
    kept. A missing value gives None (7,222 words in the corpus have none).
    """
    if not value:
        return None
    match = _LEADING_INT.match(value)
    if match is None:
        raise ValueError(f"Malformed utt value: {value!r}")
    return int(match.group())


REFERENCE_SCHEMA = {
    "dialogue": pl.String,
    "speaker": pl.String,  # "g" = giver, "f" = follower
    "ref_id": pl.String,
    "landmark_id": pl.String,
    "form": pl.String,  # HCRC `def`: def, indef, pro, null, poss, dem, ...
    "mention": pl.String,  # HCRC `men`: intro, intro_l, intro_q, intro_ql, rep0
    "start": pl.Float64,
    "end": pl.Float64,
    "utt": pl.Int64,
    "text": pl.String,
}


@dataclass(frozen=True, slots=True)
class Word:
    id: str
    text: str
    start: float
    end: float
    utt: int | None


def parse_timed_units(path: Path) -> list[Word]:
    """Read one <dialogue>.<speaker>.timed-units.xml, keeping words in file order.

    Only <tu> elements are words; <sil> and other elements are dropped.
    """
    root = ET.parse(path).getroot()
    return [
        Word(
            id=el.get("id", ""),
            text=el.text or "",
            start=float(el.get("start", "nan")),
            end=float(el.get("end", "nan")),
            utt=parse_utt(el.get("utt")),
        )
        for el in root
        if el.tag == "tu"
    ]


def parse_landmark_refs(path: Path, words: list[Word]) -> list[dict]:
    """Read one <dialogue>.<speaker>.landmark-refs.xml into rows of REFERENCE_SCHEMA.

    A reference points at a word range "id(a)..id(b)" (or a single id); its text
    is every word from a to b inclusive. Unresolvable ranges get text = None so
    that callers can count them instead of losing them silently.
    """
    dialogue, speaker = path.name.split(".")[:2]
    expected = f"{dialogue}.{speaker}.timed-units.xml"
    index = {w.id: i for i, w in enumerate(words)}
    rows = []
    for ref in ET.parse(path).getroot().iter("landmark_reference"):
        child = ref.find(f"{NITE}child")
        pointer = ref.find(f"{NITE}pointer")
        href = child.get("href", "") if child is not None else ""
        target = href.split("#", 1)[0]
        if target and target != expected:
            raise ForeignReferenceError(
                f"{ref.get('id')} points into {target}, expected {expected}"
            )
        ids = _ID.findall(href)
        span = [index[i] for i in ids if i in index]
        landmark = _ID.search(pointer.get("href", "")) if pointer is not None else None
        first, last = (words[min(span)], words[max(span)]) if span else (None, None)
        rows.append(
            {
                "dialogue": dialogue,
                "speaker": speaker,
                "ref_id": ref.get("id"),
                "landmark_id": landmark.group(1) if landmark else None,
                "form": ref.get("def"),
                "mention": ref.get("men"),
                "start": first.start if first else None,
                "end": last.end if last else None,
                "utt": first.utt if first else None,
                "text": " ".join(w.text for w in words[min(span) : max(span) + 1])
                if span
                else None,
            }
        )
    return rows


def load_references(data_dir: Path) -> pl.DataFrame:
    """Load every landmark reference (both speakers, all dialogues) from an NXT Data dir.

    A refs file that points into another dialogue's transcript is skipped with a
    warning (in HCRC v2.2, q2ec7.g is a verbatim copy of q2ec6.g).
    """
    rows = []
    for ref_path in sorted((data_dir / "landmark-refs").glob("*.landmark-refs.xml")):
        dialogue, speaker = ref_path.name.split(".")[:2]
        tu_path = data_dir / "timed-units" / f"{dialogue}.{speaker}.timed-units.xml"
        try:
            rows.extend(parse_landmark_refs(ref_path, parse_timed_units(tu_path)))
        except ForeignReferenceError as err:
            warnings.warn(f"Skipping {ref_path.name}: {err}", stacklevel=2)
    return pl.DataFrame(rows, schema=REFERENCE_SCHEMA).sort("dialogue", "start")
