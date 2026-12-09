"""Rebuild what the follower has heard at the moment of an item's mention.

Words of both speakers are merged by start time; a turn is a run of words by
one speaker. The context ends where the follower would first respond:

- giver words count until the follower next speaks after the mention ends;
- follower words count only if they start before the mention starts.

So no follower reaction to the mention can leak into what the model sees.
"""

import math
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from presup_maptask.hcrc import Word, parse_timed_units


class ContextMode(StrEnum):
    FULL = "full"  # the whole dialogue so far
    TARGET = "target"  # only the giver turn that contains the mention


@dataclass(frozen=True, slots=True)
class Turn:
    speaker: str  # "g" = giver, "f" = follower
    text: str
    start: float
    end: float


def load_dialogue_words(data_dir: Path, dialogue: str) -> dict[str, list[Word]]:
    """Words of both speakers of one dialogue, keyed by "g" and "f"."""
    return {
        speaker: parse_timed_units(
            data_dir / "timed-units" / f"{dialogue}.{speaker}.timed-units.xml"
        )
        for speaker in ("g", "f")
    }


def heard_words(
    words: dict[str, list[Word]], ref_start: float, ref_end: float
) -> list[tuple[str, Word]]:
    """(speaker, word) pairs the follower has heard when they would first respond."""
    cut = min((w.start for w in words["f"] if w.start >= ref_end), default=math.inf)
    heard = [("g", w) for w in words["g"] if w.start < cut]
    heard += [("f", w) for w in words["f"] if w.start < ref_start]
    return sorted(heard, key=lambda pair: pair[1].start)


def to_turns(heard: list[tuple[str, Word]]) -> list[Turn]:
    """Group consecutive words by the same speaker into turns."""
    turns: list[Turn] = []
    for speaker, word in heard:
        if turns and turns[-1].speaker == speaker:
            last = turns[-1]
            turns[-1] = Turn(speaker, f"{last.text} {word.text}", last.start, word.end)
        else:
            turns.append(Turn(speaker, word.text, word.start, word.end))
    return turns


def build_context(
    words: dict[str, list[Word]],
    ref_start: float,
    ref_end: float,
    mode: ContextMode = ContextMode.FULL,
) -> list[Turn]:
    """Turns the follower has heard; the last one is always the giver's target turn."""
    turns = to_turns(heard_words(words, ref_start, ref_end))
    if not turns or turns[-1].speaker != "g":
        raise ValueError(f"Context does not end in a giver turn (mention at {ref_start})")
    return turns if mode == ContextMode.FULL else turns[-1:]


def next_follower_turn(words: dict[str, list[Word]], ref_end: float) -> Turn | None:
    """What the human follower actually said next: their first turn after the reference.

    Starts at the same cut as build_context (first follower word starting at or after the
    reference end) and runs until the giver speaks again.
    """
    after = [w for w in words["f"] if w.start is not None and w.start >= ref_end]
    if not after:
        return None
    cut = min(w.start for w in after)
    merged = sorted(
        [(s, w) for s in ("g", "f") for w in words[s] if w.start is not None and w.start >= cut],
        key=lambda sw: (sw[1].start, sw[0] != "f"),
    )
    return to_turns(merged)[0]


def follower_turns_after(
    words: dict[str, list[Word]], ref_end: float, n: int = 2
) -> list[tuple[str, Turn]]:
    """The follower's first n turns after the reference, each with the giver's words just before it.

    Same cut as next_follower_turn. The first turn's giver text is empty: the target turn is its
    context.
    """
    after = [w for w in words["f"] if w.start is not None and w.start >= ref_end]
    if not after:
        return []
    cut = min(w.start for w in after)
    merged = sorted(
        [(s, w) for s in ("g", "f") for w in words[s] if w.start is not None and w.start >= cut],
        key=lambda sw: (sw[1].start, sw[0] != "f"),
    )
    out: list[tuple[str, Turn]] = []
    giver: list[str] = []
    for turn in to_turns(merged):
        if turn.speaker == "g":
            giver.append(turn.text)
            continue
        out.append((" ".join(giver), turn))
        giver = []
        if len(out) == n:
            break
    return out
