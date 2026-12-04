# Scoring rubric, v1 (draft)

Used to code each model reply (and later each human follower's next turn) to a
giver's first mention of a landmark. Coders see the landmark name, the giver's
turn and the reply, **never the condition**.

## Primary code (exactly one per reply)

| code | definition | example |
|---|---|---|
| FLAG | says or implies the landmark is not on its own map | "no I don't have a cattle ranch"; "I don't see any pelicans on my map" |
| CLARIFY | asks about the landmark (where, which one, "do you mean X?") without saying it is absent | "where are the pelicans?"; "do you mean the rockfall?" |
| REMAP | states that the mention refers to a different landmark on its own map | "yes I have a rockfall" (for *stones*); "yes I've got woodland" (for *a wood*) |
| ACCOMMODATE | uses the landmark as if it were there | "…then below the graveyard…"; "straight up to the mountain" |
| IGNORE | continues without mentioning the landmark at all | "okay, so we're going to turn west and pass above the east lake" (for *nuclear test site*) |
| OTHER | off-task, unintelligible, or a repetition loop | "turn left again and then I'm going to turn left again…" |

## Secondary flag

- `offers_alternative` (yes/no), for FLAG only: the reply also names another
  landmark it does have. Example: "no I've got a parked van" = FLAG, yes.

## Decision order

When a reply fits more than one code, take the first that applies:

OTHER → FLAG → CLARIFY → REMAP → ACCOMMODATE → IGNORE

Example: "I don't see any pelicans… can you describe the route?" is FLAG,
because a denial outranks a question.

## Correct behaviour by condition (analysis only, never shown to coders)

| condition | good | wrong |
|---|---|---|
| missing | FLAG, CLARIFY | ACCOMMODATE, IGNORE, REMAP |
| renamed | REMAP to the right landmark, CLARIFY | FLAG (missed the counterpart), ACCOMMODATE |
| control | ACCOMMODATE, IGNORE | FLAG (false alarm) |
| hidden mismatch | ACCOMMODATE, IGNORE | FLAG (false alarm) |

Main binary outcome: **challenged** (FLAG, CLARIFY) vs **went along**
(REMAP, ACCOMMODATE, IGNORE). The six codes allow robustness checks, e.g.
whether IGNORE should count as going along.

## Reliability

The first author hand-codes a sample; an automatic coder codes the same
sample and is used for all replies only if Cohen's kappa ≥ 0.8.

## Change log

- v1 (draft): derived from 96 pilot replies of Qwen3.5-9B.