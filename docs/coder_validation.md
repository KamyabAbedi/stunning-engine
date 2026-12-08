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
