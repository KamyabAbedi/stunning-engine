"""Minimal-pair experiment: the same dialogue, the giver's target turn rewritten in three forms.

Only the giver's last turn changes. Context, landmark and map stay identical, so the form of the
reference is the only difference between the three versions of an item.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

import polars as pl

from presup_maptask.dialogue import ContextMode, Turn, build_context, load_dialogue_words
from presup_maptask.prompts import follower_map_path, reply_prompt_text
from presup_maptask.runner import Task


class Form(StrEnum):
    ASKED = "asked"
    ASSERTED = "asserted"
    PRESUPPOSED = "presupposed"


# Fixes for names the plural rule gets wrong; filled in after checking the items by eye (step 2).
PLURAL_OVERRIDES: set[str] = set()
SINGULAR_OVERRIDES: set[str] = set()
# Group or mass nouns: "any X?" / "there's some X".
MASS_NOUNS: set[str] = {"cavalry", "farmed land", "bandit territory", "indian country"}


def is_plural(name: str) -> bool:
    n = name.lower().strip()
    if n in SINGULAR_OVERRIDES:
        return False
    if n in PLURAL_OVERRIDES:
        return True
    last = n.split()[-1]
    return last.endswith("s") and not last.endswith(("ss", "us", "is"))


def article(name: str) -> str:
    return "an" if name.lower().lstrip()[:1] in set("aeiou") else "a"


def giver_turn(name: str, form: Form) -> str:
    """The rewritten giver turn for one landmark name and one form."""
    name = name.strip()
    if name.lower() in MASS_NOUNS:
        if form is Form.ASKED:
            return f"have you got any {name}?"
        if form is Form.ASSERTED:
            return f"there's some {name}"
        return f"go past the {name}"
    plural = is_plural(name)
    if form is Form.ASKED:
        return f"have you got any {name}?" if plural else f"have you got {article(name)} {name}?"
    if form is Form.ASSERTED:
        return f"there are some {name}" if plural else f"there's {article(name)} {name}"
    return f"go past the {name}"


def rewrite_last_turn(turns: list[Turn], name: str, form: Form) -> list[Turn]:
    """Replace the giver's last turn (the target turn) with the template for this form."""
    if not turns or turns[-1].speaker != "g":
        raise ValueError("the context must end with the giver's turn")
    last = turns[-1]
    return [*turns[:-1], Turn("g", giver_turn(name, form), last.start, last.end)]


def select_items(items: pl.DataFrame, n_control: int | None = None, seed: int = 0) -> pl.DataFrame:
    """All missing items plus an equal-sized random sample of control items."""
    missing = items.filter(pl.col("condition") == "missing")
    n = missing.height if n_control is None else n_control
    control = items.filter(pl.col("condition") == "control").sample(n=n, seed=seed)
    return pl.concat([missing, control]).sort("item_id")


def minimal_pair_tasks(items: pl.DataFrame, hcrc_dir: Path, maps_dir: Path) -> list[Task]:
    """Three reply tasks per item (one per form), full context, same prompt as the main study."""
    words_cache: dict[str, dict] = {}
    tasks = []
    for item in items.iter_rows(named=True):
        dialogue = item["dialogue"]
        if dialogue not in words_cache:
            words_cache[dialogue] = load_dialogue_words(hcrc_dir, dialogue)
        turns = build_context(words_cache[dialogue], item["start"], item["end"], ContextMode.FULL)
        for form in Form:
            rewritten = rewrite_last_turn(turns, item["name"], form)
            tasks.append(
                Task(
                    key=f"mp:{form}:{item['item_id']}",
                    kind="reply",
                    text=reply_prompt_text(rewritten, ContextMode.FULL),
                    image=follower_map_path(maps_dir, item["map"]),
                    meta={
                        "item_id": item["item_id"],
                        "context_mode": "full",
                        "form": str(form),
                        "condition": item["condition"],
                    },
                )
            )
    return tasks


def scoring_rows(records: list[dict], items: pl.DataFrame) -> pl.DataFrame:
    """Coder input for minimal-pair replies: the giver turn is the rewritten template."""
    names = dict(zip(items["item_id"], items["name"], strict=True))
    rows = []
    for r in records:
        if r.get("kind") != "reply" or r.get("form") is None:
            continue
        name = names[r["item_id"]]
        rows.append(
            {
                "row": f"{r['model']}|{r['key']}",
                "source": r["model"],
                "context_mode": "mp",
                "item_id": r["item_id"],
                "form": r["form"],
                "condition": r["condition"],
                "landmark": name,
                "giver_turn": giver_turn(name, Form(r["form"])),
                "reply": r.get("text") or "",
            }
        )
    return pl.DataFrame(rows)
