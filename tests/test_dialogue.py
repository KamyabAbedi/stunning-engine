from presup_maptask.dialogue import ContextMode, build_context
from presup_maptask.hcrc import Word


def w(text: str, start: float) -> Word:
    return Word(id=f"w{start}", text=text, start=start, end=start + 0.4, utt=None)


# Giver: "okay go up ... go round the mill and then left"
# Follower: "right" (before the mention), "mmhm" overlapping the mention,
#           "I don't have a mill" after it.
WORDS = {
    "g": [
        w("okay", 0.0),
        w("go", 0.5),
        w("up", 1.0),
        w("go", 3.0),
        w("round", 3.5),
        w("the", 4.0),
        w("mill", 4.5),
        w("and", 5.0),
        w("then", 5.5),
        w("left", 6.0),
        w("later", 20.0),
    ],
    "f": [
        w("right", 2.0),
        w("mmhm", 4.2),
        w("I", 8.0),
        w("don't", 8.5),
        w("have", 9.0),
        w("a", 9.5),
        w("mill", 10.0),
    ],
}
MENTION = (4.0, 4.9)  # "the mill"


def test_full_context_ends_with_giver_turn_containing_mention() -> None:
    turns = build_context(WORDS, *MENTION)
    assert [(t.speaker, t.text) for t in turns] == [
        ("g", "okay go up"),
        ("f", "right"),
        ("g", "go round the mill and then left"),
    ]


def test_follower_reaction_never_leaks() -> None:
    text = " ".join(t.text for t in build_context(WORDS, *MENTION))
    assert "mmhm" not in text  # overlaps the mention
    assert "don't" not in text  # the human follower's answer
    assert "later" not in text  # giver speech after the follower replied


def test_target_mode_keeps_only_last_giver_turn() -> None:
    turns = build_context(WORDS, *MENTION, mode=ContextMode.TARGET)
    assert [t.text for t in turns] == ["go round the mill and then left"]


def test_giver_monologue_runs_to_end_when_follower_never_replies() -> None:
    words = {"g": WORDS["g"], "f": [w("right", 2.0)]}
    turns = build_context(words, *MENTION, mode=ContextMode.TARGET)
    assert turns[0].text.endswith("left later")
