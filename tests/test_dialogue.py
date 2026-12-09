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


def test_next_follower_turn_is_first_follower_turn_after_reference():
    from presup_maptask.dialogue import next_follower_turn
    from presup_maptask.hcrc import Word

    def w(i, text, start):
        return Word(f"w{i}", text, start, start + 0.2, 1)

    words = {
        "g": [
            w(1, "go", 0.0),
            w(2, "past", 0.3),
            w(3, "the", 0.6),
            w(4, "mill", 0.9),
            w(9, "right", 3.0),
        ],
        "f": [w(5, "earlier", 0.1), w(6, "no", 1.5), w(7, "mill", 1.8), w(8, "later", 3.5)],
    }
    turn = next_follower_turn(words, ref_end=1.1)
    assert (turn.speaker, turn.text) == ("f", "no mill")
    assert next_follower_turn(words, ref_end=10.0) is None


def test_follower_turns_after_gives_giver_words_between():
    from presup_maptask.dialogue import follower_turns_after
    from presup_maptask.hcrc import Word

    def w(i, text, start):
        return Word(f"w{i}", text, start, start + 0.2, 1)

    words = {
        "g": [
            w(1, "go", 0.0),
            w(2, "past", 0.3),
            w(3, "mill", 0.9),
            w(4, "right", 3.0),
            w(5, "ok", 5.0),
        ],
        "f": [
            w(6, "earlier", 0.1),
            w(7, "no", 1.5),
            w(8, "mill", 1.8),
            w(9, "yes", 4.0),
            w(10, "later", 6.0),
        ],
    }
    turns = follower_turns_after(words, ref_end=1.1, n=2)
    assert [(g, t.text) for g, t in turns] == [("", "no mill"), ("right", "yes")]
    assert follower_turns_after(words, ref_end=10.0) == []
