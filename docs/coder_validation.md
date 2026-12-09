# Automatic coder validation

Coder: openai/gpt-oss-20b @ 6cee5e81ee83917806bbde320786a8fb61efebee, reasoning low,
greedy, MXFP4 dequantized to bf16, template date pinned to 2026-12-08. Rubric v2.

## c1 on sample1 (150 replies, 3 models, stratified by condition)

Reference codes: hand-coded under v1 by the author, revised to v2 after an LLM-assisted
suggestion pass; all 62 suggestions reviewed and accepted by the author.

| measure | value |
|---|---|
| kappa, 7 codes | 0.824 |
| raw agreement | 0.867 |
| kappa, challenged (FLAG+CLARIFY) vs not | 0.912 |

Systematic disagreements: denial + question coded CLARIFY (human FLAG, 3x);
counterpart offered as a question coded REMAP (human CLARIFY, 3x).

## c2

Adds four tie-break rules and three invented examples targeting the c1 errors. Written
after inspecting sample1, so c2 is validated on a fresh, blind-coded sample2.

## c2 on sample2 (60 replies, fresh, coded blind by the author; prompt frozen before sampling)

| measure | value |
|---|---|
| kappa, 7 codes | 0.825 |
| raw agreement | 0.883 |
| kappa, challenged (FLAG+CLARIFY) vs not | 0.923 |
| agreement by condition | control 1.00, renamed 1.00, missing 0.83, hidden_mismatch 0.75 |

Decision: c2 passes (kappa >= 0.8) and is frozen for scoring.

Residual disagreements: denial + question coded CLARIFY (human FLAG, 2x; both count as
challenged); denial + substitute ("no, I have a rockfall there") coded REMAP (human FLAG,
2x). The latter flips correctness on missing items in the conservative direction (coder
understates detection). Planned sensitivity check: replies opening with a denial are
recoded FLAG.

## Full scoring run (c2, job 748140)

7,427 replies (6,366 model replies + 1,061 human follower turns), 4 h 48 min, 0 errors.
1 reply got no code (the coder hit the 1,024-token limit while reasoning) and was coded by
the author: `qwen3_5_9b|reply:full:q4ec8:m10_great_lake` -> ACCOMMODATE. Manual codes live in
`data/interim/coding/manual_codes.csv` and override the coder in the analysis.

## Coder on human follower turns (30 first turns, coded blind by the author)

| measure | value |
|---|---|
| kappa, 7 codes | 0.652 |
| raw agreement | 0.733 |
| kappa, challenged vs not | 0.714 |
| raw agreement, challenged vs not | 0.867 |
| agreement by condition | missing 0.92, renamed 0.83, control 0.67, hidden_mismatch 0.33 |

Lower than on model replies: human turns are short and disfluent ("eh", "okay", "no").
Of 8 disagreements, 4 stay on the same side of challenged (fillers coded IGNORE vs OTHER,
CONFIRM vs ACCOMMODATE/IGNORE). 4 cross it: 3 human challenges missed by the coder ("no",
"no i've got X", "y-- i just a remote village") and 1 added. The coder therefore slightly
undercounts human challenges; the denial recode corrects 2 of the 3 misses. Human
comparisons are reported under the original coding (lower bound), the denial recode, and
the two-turn window.
