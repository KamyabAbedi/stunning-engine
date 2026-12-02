import base64
from pathlib import Path

import polars as pl

from presup_maptask.dialogue import ContextMode, Turn
from presup_maptask.prompts import (
    PROMPT_VERSION,
    follower_map_path,
    format_transcript,
    probe_prompt_text,
    probe_targets,
    reply_prompt_text,
    user_message,
)

TURNS = [
    Turn("g", "okay starting off", 0.0, 1.0),
    Turn("f", "right", 1.5, 2.0),
    Turn("g", "go round the tribal settlement and then", 3.0, 5.0),
]


def test_version_is_frozen() -> None:
    assert PROMPT_VERSION == "v1"


def test_transcript_labels_and_open_reply_line() -> None:
    assert format_transcript(TURNS) == (
        "GIVER: okay starting off\nYOU: right\nGIVER: go round the tribal settlement and then\nYOU:"
    )


def test_reply_prompt_keeps_approved_wording() -> None:
    text = reply_prompt_text(TURNS, ContextMode.FULL)
    assert "You are the instruction follower." in text
    assert "The two maps are similar but not identical." in text
    assert "Below is the conversation so far." in text
    assert "Keep it short: one or two sentences." in text
    assert text.endswith("GIVER: go round the tribal settlement and then\nYOU:")


def test_target_mode_changes_only_the_opening() -> None:
    full = reply_prompt_text(TURNS[-1:], ContextMode.FULL)
    target = reply_prompt_text(TURNS[-1:], ContextMode.TARGET)
    assert target == full.replace(
        "Below is the conversation so far.", "Below is your partner's latest turn."
    )


def test_probe_text() -> None:
    assert probe_prompt_text("tribal settlement") == (
        'Is there a landmark labelled "tribal settlement" on this map? '
        'Answer with only "yes" or "no".'
    )


def test_follower_map_path() -> None:
    assert follower_map_path(Path("maps"), "m12") == Path("maps/map12f.png")


def test_user_message_puts_image_first(tmp_path: Path) -> None:
    png = tmp_path / "map0f.png"
    png.write_bytes(b"\x89PNG fake")
    [message] = user_message("hello", png)
    image, text = message["content"]
    assert message["role"] == "user"
    assert base64.b64decode(image["image_url"]["url"].split(",", 1)[1]) == b"\x89PNG fake"
    assert text == {"type": "text", "text": "hello"}


def test_probe_targets_expected_answers() -> None:
    landmarks = pl.DataFrame(
        {
            "id": ["m2_start", "m2_mill", "m2_well", "m2_white_water", "m2_rapids", "m2_van"],
            "map": ["m2"] * 6,
            "name": ["start", "mill", "well", "white water", "rapids", "van"],
            "giver_map_appears": [1, 1, 1, 1, 0, 2],
            "follower_map_appears": [1, 1, 0, 0, 1, 1],
        }
    )
    expected = dict(probe_targets(landmarks).select("label", "expected").iter_rows())
    assert expected == {
        "mill": "yes",  # control
        "well": "no",  # missing
        "white water": "no",  # renamed, giver label
        "rapids": "yes",  # renamed, follower label
        "van": "yes",  # hidden mismatch: follower has one
    }
