"""Prompts for the VLM follower task. Wording approved and frozen as version v1.

Every prompt is a single user message (image first, then text), which every
model's chat template accepts; no system role is used.
"""

import base64
from pathlib import Path

import polars as pl

from presup_maptask.dialogue import ContextMode, Turn
from presup_maptask.items import EXCLUDED_NAMES

PROMPT_VERSION = "v1"

INTRO = (
    "You are taking part in the Map Task, a cooperative game for two people. "
    "You are the instruction follower. The image shows your map. Your partner, "
    "the instruction giver, has a map with a route on it and is describing that "
    "route so that you can draw it on your map. You cannot see each other's maps. "
    "The two maps are similar but not identical."
)
TRANSCRIPT_OPENING = {
    ContextMode.FULL: "Below is the conversation so far.",
    ContextMode.TARGET: "Below is your partner's latest turn.",
}
TRANSCRIPT_NOTE = (
    "It is spoken English transcribed word for word, so it contains hesitations "
    "and unfinished sentences. Lines starting with GIVER are your partner; lines "
    "starting with YOU are what you said earlier."
)
TASK = (
    "Reply with what you would say next to the giver, as you would say it aloud. "
    "Keep it short: one or two sentences."
)
SPEAKER_LABELS = {"g": "GIVER", "f": "YOU"}


def format_transcript(turns: list[Turn]) -> str:
    """One line per turn, ending with an open "YOU:" line for the reply."""
    lines = [f"{SPEAKER_LABELS[t.speaker]}: {t.text}" for t in turns]
    return "\n".join([*lines, "YOU:"])


def reply_prompt_text(turns: list[Turn], mode: ContextMode) -> str:
    """Full text of the spontaneous-reply prompt."""
    return "\n\n".join(
        [INTRO, f"{TRANSCRIPT_OPENING[mode]} {TRANSCRIPT_NOTE}", TASK, format_transcript(turns)]
    )


def probe_prompt_text(label: str) -> str:
    """Full text of the direct existence probe."""
    return f'Is there a landmark labelled "{label}" on this map? Answer with only "yes" or "no".'


def follower_map_path(maps_dir: Path, map_id: str) -> Path:
    """'m12' -> maps_dir/map12f.png"""
    return maps_dir / f"map{map_id.removeprefix('m')}f.png"


def image_part(path: Path) -> dict:
    """OpenAI-style image content part with the PNG inlined as base64."""
    data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}}


def user_message(text: str, image_path: Path) -> list[dict]:
    """Chat messages: one user turn with the image first, then the text."""
    return [{"role": "user", "content": [image_part(image_path), {"type": "text", "text": text}]}]


def probe_targets(landmarks: pl.DataFrame) -> pl.DataFrame:
    """One probe per labelled landmark of every map, with the correct answer.

    `landmarks` is the raw landmarks_configuration.csv. A label is on the
    follower map iff follower_map_appears > 0, so missing landmarks and the
    giver-side names of renamed pairs expect "no"; everything else "yes".
    """
    return (
        landmarks.filter(~pl.col("name").is_in(EXCLUDED_NAMES))
        .select(
            probe_id=pl.concat_str("map", "id", separator=":"),
            map=pl.col("map"),
            landmark_id=pl.col("id"),
            label=pl.col("name"),
            expected=pl.when(pl.col("follower_map_appears") > 0)
            .then(pl.lit("yes"))
            .otherwise(pl.lit("no")),
        )
        .sort("probe_id")
    )
