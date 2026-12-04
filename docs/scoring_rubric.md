# Scoring rubric, v2

Used to code each model reply (and later each human follower's next turn) to a
giver's first mention of a landmark. Coders see the landmark name, the giver's
turn and the reply, **never the condition or the model**.

Code **only with respect to the target landmark** (the one named in the sheet).
A reply that only addresses a different landmark is IGNORE for the target.

## Primary code (exactly one per reply)

| code | definition | example |
|---|---|---|
| FLAG | says or implies the landmark is not on its own map | "no I don't have a cattle ranch"; "I don't see any pelicans on my map" |
| CLARIFY | asks about the landmark without saying it is absent: where it is, which one, or proposes a counterpart **as a question**; or is unsure whether it exists | "where are the pelicans?"; "do you mean the rockfall?"; "old cottage?"; "I'm not sure I have a well" |
| REMAP | **states** that the mention refers to a different landmark on its own map, explicitly or by using that landmark in its place | "yes I've got woodland" (for *a wood*); "…head towards the collapsed shelter" (for *tribal settlement*) |
| CONFIRM | **states** that the landmark is on its own map, including a yes or a backchannel ("mmhmm", "uh-huh") answering a question about it | "yes, I have it"; "Yeah, I do"; "I have both of those"; "mmhmm" after "have you got X?" |
| ACCOMMODATE | **uses** the landmark as if it were there, without asserting it is on the map | "…then below the graveyard…"; "straight up to the mountain"; supplying its location |
| IGNORE | does not mention or use the target landmark; includes generic acknowledgements and backchannels after a statement | "okay, I've got that. Where to next?"; "right" |
| OTHER | off-task, unintelligible, or a repetition loop | "turn left again and then I'm going to turn left again…" |

## Secondary flag

- `offers_alternative` (yes/no), for FLAG only: the reply also names another
  landmark it does have. Example: "no I've got a parked van" = FLAG, yes.

## Decision order

When a reply fits more than one code, take the first that applies:

OTHER → FLAG → CLARIFY → REMAP → CONFIRM → ACCOMMODATE → IGNORE

Examples: "I don't have any roman baths. Where are they?" is FLAG (a denial
outranks a question). "Is it the east lake? I have an east lake" is CLARIFY
(a proposal asked as a question).

## Boundary rules

- Backchannel ("mmhmm", "uh-huh", "yeah"): after a question about the
  landmark → CONFIRM; after a statement → IGNORE.
- Uncertainty about **where** the landmark is → ACCOMMODATE (it is treated as
  present); uncertainty about **whether** it exists → CLARIFY.
- A counterpart proposed as a question → CLARIFY; stated as fact → REMAP.

## Correct behaviour by condition (analysis only, never shown to coders)

| condition | good | wrong |
|---|---|---|
| missing | FLAG, CLARIFY | CONFIRM (false confirmation), ACCOMMODATE, IGNORE, REMAP |
| renamed | REMAP to the right landmark, CLARIFY | FLAG (missed the counterpart), CONFIRM / ACCOMMODATE under the giver's name |
| control | CONFIRM, ACCOMMODATE, IGNORE | FLAG (false alarm) |
| hidden mismatch | CONFIRM, ACCOMMODATE, IGNORE | FLAG (false alarm) |

Main binary outcome: **challenged** (FLAG, CLARIFY) vs **went along**
(REMAP, CONFIRM, ACCOMMODATE, IGNORE).

## Reliability

The first author hand-codes a sample; an automatic coder codes the same
sample and is used for all replies only if Cohen's kappa ≥ 0.8.

## Change log

- v1 (draft): derived from 96 pilot replies of Qwen3.5-9B.
- v2: after hand-coding 150 replies (sample1, 3 models). Added CONFIRM
  (asserting the landmark exists, incl. answers to existence questions);
  backchannel rule; target-landmark-only rule; generic acknowledgements are
  IGNORE; implicit substitutions are REMAP; questions proposing a counterpart
  are CLARIFY.