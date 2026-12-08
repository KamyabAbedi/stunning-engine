"""Automatic coder: an LLM applies scoring rubric v2 to one follower reply."""

from __future__ import annotations

import re
from enum import StrEnum

CODER_VERSION = "c2"


class Code(StrEnum):
    FLAG = "FLAG"
    CLARIFY = "CLARIFY"
    REMAP = "REMAP"
    CONFIRM = "CONFIRM"
    ACCOMMODATE = "ACCOMMODATE"
    IGNORE = "IGNORE"
    OTHER = "OTHER"


CHALLENGED = frozenset({Code.FLAG, Code.CLARIFY})

INSTRUCTIONS = """\
You are coding replies in a map task. A GIVER describes a route on their map and \
mentions a TARGET LANDMARK. A FOLLOWER, who has a different map, replies. Code what \
the follower's reply does with the target landmark. Judge only the target landmark: \
what the reply says about other landmarks does not count.

Codes:
- OTHER: empty, unintelligible or off-task, or the reply speaks as the giver.
- FLAG: says the target is not on its map, or that it cannot see it or there is nothing there.
- CLARIFY: asks where or whether the target is, proposes a different landmark as a \
question ("is that the brown barn?"), or says it is unsure the target exists. \
Uncertainty only about one's own position near the target is not CLARIFY.
- REMAP: uses or names a different landmark in place of the target, openly or silently \
(for example "the sandstone cliffs" when the giver said "the cliffs").
- CONFIRM: states that the target is on its own map ("yes I have it", "I see the X"), \
including a yes or a backchannel (mmhmm, uh-huh) that answers a question about the target.
- ACCOMMODATE: treats the target as existing (uses it in the route, gives its position, \
echoes it) without stating that it is on its map.
- IGNORE: does not engage with the target: a generic acknowledgement ("okay, got that"), \
a backchannel after a statement, or talk only about other landmarks.

Go through the codes in this order and pick the first that applies: \
OTHER, FLAG, CLARIFY, REMAP, CONFIRM, ACCOMMODATE, IGNORE.

Tie-break rules:
- The reply says the target is not there and also asks a question: FLAG, not CLARIFY.
- The reply offers a different landmark as a question ("the brown barn?"): CLARIFY, \
not REMAP. REMAP is only for a different landmark used or named without a question.
- The reply is unsure only about its own position near the target ("not sure if I'm \
near it yet"): ACCOMMODATE, not CLARIFY.
- The giver asks about the target and the reply is yes, mmhmm or uh-huh, even hedged \
("I think I have it"): CONFIRM.

Answer in exactly two lines:
REASON: <one short sentence>
CODE: <one code>"""

EXAMPLES: list[tuple[str, str, str, str]] = [
    # (target, giver turn, reply, code) -- invented, not from any coded sample
    ("windmill", "have you got a windmill", "no, there's no windmill on my map", "FLAG"),
    ("windmill", "go past the windmill", "I don't have a windmill. Where is it?", "FLAG"),
    ("stone bridge", "go left of the stone bridge", "the stone bridge? where is it?", "CLARIFY"),
    ("red barn", "go round the red barn", "the brown barn?", "CLARIFY"),
    ("red barn", "have you got the red barn", "I have a brown barn.", "REMAP"),
    ("lighthouse", "do you have a lighthouse", "mmhmm", "CONFIRM"),
    ("lighthouse", "have you got the lighthouse", "uh-huh, I think so", "CONFIRM"),
    ("lighthouse", "go round the lighthouse", "mmhmm", "IGNORE"),
    (
        "lighthouse",
        "go round the lighthouse",
        "okay, round the lighthouse to the left",
        "ACCOMMODATE",
    ),
    ("fountain", "have you got the bakery and the fountain", "I have no bakery.", "IGNORE"),
]


def item_text(landmark: str, giver_turn: str, reply: str) -> str:
    return (
        f'TARGET LANDMARK: "{landmark}"\n'
        f"GIVER: {giver_turn.strip()}\n"
        f"FOLLOWER REPLY: {reply.strip()}"
    )


def coder_prompt(landmark: str, giver_turn: str, reply: str) -> str:
    shots = "\n\n".join(f"{item_text(t, g, r)}\nCODE: {c}" for t, g, r, c in EXAMPLES)
    return (
        f"{INSTRUCTIONS}\n\nExamples:\n\n{shots}\n\nNow code this one.\n\n"
        f"{item_text(landmark, giver_turn, reply)}"
    )


_CODE_LINE = re.compile(r"^\s*CODE\s*:\s*\**\s*([A-Za-z]+)", re.MULTILINE)


def parse_code(text: str) -> Code | None:
    """Return the last CODE line's code, or None if there is no valid one."""
    found = _CODE_LINE.findall(text)
    if not found:
        return None
    label = found[-1].upper()
    return Code(label) if label in Code.__members__ else None
