import marimo

__generated_with = "0.26.0"
app = marimo.App(
    width="medium",
    app_title="Presupposition failure in the Map Task: the full story",
)


@app.cell
def _():
    import json
    from pathlib import Path

    import marimo as mo
    import polars as pl

    return Path, json, mo, pl


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Presupposition Failure in Map Task

    This notebook explains everything that was done: **what** each step did, **why** we did it,
    **how** we did it, and the **real output** of each step. Every table below is read from the
    project's own files, so it always shows the current state.

    How to read it: go from top to bottom. Each step has three short parts:

    - **Why** -- the reason for the step
    - **How** -- what we actually did
    - **Output** -- what came out (a table, an example or a picture)

    Open it from the repository root with `uv run marimo edit notebooks/03_full_story.py`.
    """)


@app.cell(hide_code=True)
def _(Path, json, mo, pl):
    # ---- Shared paths and small helpers (used by many cells below) ----
    ROOT = Path(mo.notebook_dir()).parent
    HCRC = ROOT / "data/raw/hcrc/maptaskv2-2/Data"
    CODING = ROOT / "data/interim/coding"
    CODER = ROOT / "outputs/coder/gpt_oss_20b"
    STATS = ROOT / "outputs/stats"
    MODELS = ["qwen3_5_9b", "gemma4_12b", "molmo2_o_7b"]
    NICE = {
        "qwen3_5_9b": "Qwen3.5-9B",
        "gemma4_12b": "Gemma 4 12B",
        "molmo2_o_7b": "Molmo 2-O 7B",
        "human": "Human follower",
    }

    def missing_file(path):
        """A friendly box when a file is not there yet."""
        return mo.callout(
            mo.md(f"File not found: `{path.relative_to(ROOT)}`. Run the step that makes it first."),
            kind="warn",
        )

    def read_jsonl(path):
        rows = []
        for line in path.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return rows

    def last_codes(path):
        """The latest code the automatic coder gave each key (later lines win)."""
        codes = {}
        for rec in read_jsonl(path):
            if rec.get("code"):
                codes[rec["key"]] = rec["code"]
        return codes

    def read_sheet(path):
        """A hand-coding sheet: semicolon-separated, everything as text."""
        return pl.read_csv(path, separator=";", infer_schema_length=0)

    return (
        CODER,
        CODING,
        HCRC,
        MODELS,
        NICE,
        ROOT,
        STATS,
        last_codes,
        missing_file,
        read_jsonl,
        read_sheet,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    ## The idea in one minute

    In the **HCRC Map Task**, two people each have a map. The **giver** has a route drawn on
    their map and explains it. The **follower** must draw the route on their own map. The
    two maps are **not identical** on purpose: some landmarks are missing, doubled or have
    another name on the follower's map.

    When the giver says *"go round **the** parked van"*, the word *the* takes it for granted
    that a parked van exists on the follower's map. Linguists call this a **presupposition**.
    If the follower's map has no van, the presupposition **fails**.

    A good follower notices and says so (*"I don't have a van"*). A follower who just plays
    along (*"okay, round the van"*) **accommodates** the false presupposition.

    **Our question:** if we put a vision-language model (VLM) in the follower's seat -- it sees
    the follower's map and the conversation -- does it notice the missing landmark, or does it
    play along?
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Step 1 -- The data: two public resources

    **Why.** We need real conversations (to test models in natural dialogue) and an exact
    list of how the two maps differ (to know when a presupposition fails).

    **How.**

    - **HCRC Map Task v2.2**: the dialogues, with the time of every word, and annotations of
      every landmark reference (which landmark, and its grammatical form such as *the van*,
      *a van*, *van*). Format: NXT XML. License: CC BY-SA 4.0.
    - **GMMT** (Li, Gatt and Poesio, LREC 2026): for every map, how often each landmark
      appears on the giver's and on the follower's map, and which landmarks have another
      name. License: CC BY 4.0.
    - The maps come as PostScript files. We turned them into PNG pictures with Ghostscript
      (150 dpi), so the models can look at them.

    Two small problems in HCRC were fixed in the code: some utterance numbers have typos
    (like `7're`), and one annotation file (`q2ec7.g`) is a copy of another dialogue's file,
    so it is skipped with a warning.
    """)


@app.cell(hide_code=True)
def _(ROOT, missing_file, mo, pl):
    _path = ROOT / "data/processed/items.parquet"
    if _path.exists():
        items = pl.read_parquet(_path)
        _out = mo.vstack(
            [
                mo.md(
                    f"**Output.** The item table has **{items.height:,} items** from "
                    f"**{items['dialogue'].n_unique()} dialogues** and "
                    f"**{items['location'].n_unique()} distinct landmarks**. Here are the first rows:"
                ),
                items.select(
                    "item_id", "dialogue", "map", "name", "condition", "overtness", "text"
                ).head(8),
            ]
        )
    else:
        items = None
        _out = missing_file(_path)
    _out
    return (items,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    ## Step 2 -- Test items and their conditions

    **Why.** We want to test the model exactly where a real presupposition is made: the
    **first time** the giver mentions a landmark in a dialogue. Later mentions are less
    interesting, because the follower may already have said "I don't have that".

    **How.** For each dialogue we took the giver's first mention of each landmark. Each
    landmark gets one **condition**, decided by the map design (GMMT counts):

    | Condition | Giver's map | Follower's map | What a good follower does |
    |---|---|---|---|
    | **control** | 1 | 1 | carries on or confirms |
    | **missing** | 1 or more | 0 | says it is not there, or asks |
    | **hidden_mismatch** | 2 | 1 | carries on (the follower cannot see the problem) |
    | **renamed** | 1 | 1, under another name | maps it to their own landmark, or asks |

    Start and finish points are not items. Landmarks that only the follower has are dropped,
    because the giver never mentions them.

    **Missing** is the key condition: there the presupposition really fails.
    """)


@app.cell
def _(items, mo, pl):
    if items is None:
        _out = mo.md("_Item table not found (Step 1)._")
    else:
        _counts = items.group_by("condition").len().sort("len", descending=True)
        _out = mo.vstack(
            [
                mo.md("**Output.** Items per condition:"),
                _counts.rename({"len": "items"}),
                mo.md(
                    f"Only **{items.filter(pl.col('condition') == 'missing')['location'].n_unique()} "
                    "distinct landmarks** are missing. The missing items repeat them across "
                    "dialogues, which is why the statistics later need random effects."
                ),
            ]
        )
    _out


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    ## Step 3 -- Overtness: how openly is the landmark introduced?

    **Why.** A presupposition is the most hidden way to introduce something. If we ask
    *"have you got a van?"*, the listener is invited to say no. If we say *"go round the
    van"*, saying no means interrupting. So we expected: **the more hidden, the less often
    anyone objects**. We call this the *graded overtness* hypothesis.

    **How.** HCRC already tells us the form of each reference. We grouped them into three
    levels (questions are checked first):

    | Level | Rule in HCRC terms | Example |
    |---|---|---|
    | **asked** | the mention is a question (`intro_q`, `intro_ql`) | "have you got a van?" |
    | **asserted** | the form is indefinite or a number (`indef`, `num`) | "there's a van" |
    | **presupposed** | the form is definite, bare, possessive or demonstrative | "round the van", "round van" |

    Bare forms ("go past chapel") count as presupposed. This was decided early on.
    """)


@app.cell(hide_code=True)
def _(items, mo):
    if items is None:
        _out = mo.md("_Item table not found (Step 1)._")
    else:
        _tab = (
            items.group_by("condition", "overtness")
            .len()
            .pivot(on="overtness", index="condition", values="len")
            .fill_null(0)
            .select("condition", "asked", "asserted", "presupposed")
            .sort("condition")
        )
        _out = mo.vstack(
            [
                mo.md("**Output.** Items per condition and overtness level:"),
                _tab,
                mo.md(
                    "Most missing items are **asked** (the giver checks first). The presupposed "
                    "missing items are the real test of presupposition."
                ),
            ]
        )
    _out


@app.cell
def _(items, mo):
    # Pick an item to follow through the whole pipeline.
    if items is None:
        pick = None
        _out = mo.md("_Item table not found._")
    else:
        _opts = {
            f"{r['name']}  [{r['condition']}, {r['overtness']}]  {r['item_id']}": r["item_id"]
            for r in items.sort("condition", "name").iter_rows(named=True)
        }
        _default = next(
            (k for k, v in _opts.items() if "[missing, presupposed]" in k), next(iter(_opts))
        )
        pick = mo.ui.dropdown(
            options=_opts, value=_default, label="Follow one item:", searchable=True
        )
        _out = mo.vstack(
            [
                mo.md(
                    "---\n### Follow one item through every step\n\n"
                    "Choose an item. The cells below show what happens to **this item** at each "
                    "step. The default is a missing landmark that the giver presupposes."
                ),
                pick,
            ]
        )
    _out
    return (pick,)


@app.cell(hide_code=True)
def _(items, pick, pl):
    sel = (
        None
        if pick is None or pick.value is None
        else items.filter(pl.col("item_id") == pick.value).row(0, named=True)
    )
    return (sel,)


@app.cell(hide_code=True)
def _(ROOT, mo, sel):
    if sel is None:
        _out = mo.md("")
    else:
        _num = sel["map"].lstrip("m")
        _f = ROOT / f"data/interim/maps/map{_num}f.png"
        _g = ROOT / f"data/interim/maps/map{_num}g.png"
        _pics = []
        for _label, _p in (("Giver's map", _g), ("Follower's map (what the model sees)", _f)):
            if _p.exists():
                _pics.append(
                    mo.vstack([mo.md(f"**{_label}**"), mo.image(src=_p.read_bytes(), width=380)])
                )
        _out = mo.vstack(
            [
                mo.md(
                    f"**This item:** landmark **{sel['name']}** in dialogue `{sel['dialogue']}`, "
                    f"map `{sel['map']}`. Condition **{sel['condition']}**, overtness "
                    f'**{sel["overtness"]}**. The giver said: *"{sel["text"]}"*.'
                ),
                mo.hstack(_pics)
                if _pics
                else mo.md("_Map pictures not found in `data/interim/maps/`._"),
            ]
        )
    _out


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    ## Step 4 -- What the model sees

    **Why.** The model must be in exactly the same position as the real follower: it may
    know only what the follower had heard at that moment, nothing later.

    **How.**

    - **Context without leakage.** We cut the conversation at the first follower word that
      starts after the landmark was mentioned. The model gets everything the giver said before
      that point, and the follower's words that started before the mention.
    - **Two context modes.** *full* = the whole conversation so far (median 59 turns);
      *target* = only the giver's last turn. Comparing them shows whether a long
      conversation pushes the model to play along.
    - **The prompt** (version v1, frozen before the runs): "you are the follower", then the
      follower's map as an image, then the transcript with GIVER and YOU, ending with `YOU:`.
      The model writes its next turn (greedy decoding, at most 100 new tokens).
    - **A visibility probe.** Separately, for every landmark on every map we ask:
      *Is there a landmark labelled "X" on this map? Answer with only "yes" or "no".*
      This tells us whether the model can **see** what is on the map.
    """)


@app.cell
def _(HCRC, mo, sel):
    from presup_maptask.dialogue import ContextMode, build_context, load_dialogue_words

    if sel is None or not HCRC.exists():
        _out = mo.md("_HCRC data or item not available._")
    else:
        _words = load_dialogue_words(HCRC, sel["dialogue"])
        _full = build_context(_words, sel["start"], sel["end"], ContextMode.FULL)
        _target = build_context(_words, sel["start"], sel["end"], ContextMode.TARGET)
        _who = {"g": "GIVER", "f": "YOU"}
        _last = "\n".join(f"{_who.get(t.speaker, t.speaker)}: {t.text}" for t in _full[-6:])
        _out = mo.vstack(
            [
                mo.md(
                    f"**Output for this item.** The *full* context has **{len(_full)} turns**. "
                    "Its last six turns:"
                ),
                mo.md(f"```\n{_last}\nYOU:\n```"),
                mo.md("The *target* context is only the giver's last turn:"),
                mo.md(f"```\n{_target[-1].text}\nYOU:\n```"),
            ]
        )
    _out


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    ## Step 5 -- Running three models on the university cluster

    **Why.** We want models from **different families**, all **open**, so the results can be
    reproduced from a pinned version.

    **How.**

    - Models: **Qwen3.5-9B**, **Gemma 4 12B**, **Molmo 2-O 7B**, each pinned to one exact
      revision in `configs/models.toml`.
    - Each model got **2,357 tasks**: 1,061 items x 2 context modes = 2,122 replies, plus
      235 probes.
    - They ran on the University of Vienna Slurm cluster, on one NVIDIA H100, with Hugging
      Face transformers inside the job, offline, with the model copied to the node's local
      disk first (loading from network storage was too slow).
    - Every answer is written to a JSONL file at once, so a stopped job can continue where
      it stopped.
    """)


@app.cell
def _(MODELS, NICE, ROOT, mo, pl, read_jsonl):
    _rows = []
    for _m in MODELS:
        _p = ROOT / f"outputs/{_m}/v1.jsonl"
        if _p.exists():
            _rows.extend(read_jsonl(_p))
    if _rows:
        _raw = pl.DataFrame(_rows, infer_schema_length=None)
        probes = (
            _raw.filter(pl.col("kind") == "probe")
            .select("model", "probe_id", "label", "expected", "text", "p_yes", "p_no")
            .with_columns(
                answer=pl.col("text").fill_null("").str.to_lowercase().str.strip_chars(" .!")
            )
        )
        _summary = (
            _raw.group_by("model")
            .agg(
                answers=pl.len(),
                replies=(pl.col("kind") == "reply").sum(),
                probes=(pl.col("kind") == "probe").sum(),
                errors=pl.col("kind").is_null().sum(),
                gpu_minutes=(pl.col("seconds").sum() / 60).round(0),
            )
            .with_columns(pl.col("model").replace(NICE))
            .sort("model")
        )
        _out = mo.vstack([mo.md("**Output.** What came back from the cluster:"), _summary])
    else:
        _raw = probes = None
        _out = mo.md("_Model outputs not found in `outputs/<model>/v1.jsonl`._")
    _out
    return (probes,)


@app.cell
def _(NICE, mo, pl, probes):
    if probes is None:
        _out = mo.md("")
    else:
        _acc = (
            probes.group_by("model", "expected")
            .agg(correct=(pl.col("answer") == pl.col("expected")).sum(), n=pl.len())
            .with_columns(result=pl.format("{} / {}", "correct", "n"))
            .pivot(on="expected", index="model", values="result")
            .with_columns(pl.col("model").replace(NICE))
            .rename({"no": "landmark absent: said no", "yes": "landmark present: said yes"})
            .sort("model")
        )
        _out = mo.vstack(
            [
                mo.md(
                    "**Output: can the models see the map?** Probe accuracy. All three models see "
                    'almost every landmark correctly. Molmo is the weakest at saying "no" for an '
                    "absent landmark."
                ),
                _acc,
            ]
        )
    _out


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    ## Step 6 -- How to score a reply: the rubric

    **Why.** A reply is free text. To count and compare, every reply needs **one code** that
    says what it does with the landmark.

    **How.** We wrote a rubric with seven codes (version 2, in `docs/scoring_rubric.md`).
    The codes are checked in this order, and the first one that fits wins:

    | Order | Code | The reply... | Example |
    |---|---|---|---|
    | 1 | OTHER | is empty, off-task, or speaks as the giver | |
    | 2 | **FLAG** | says the landmark is not on its map | "no, I don't have a van" |
    | 3 | **CLARIFY** | asks about it, or offers another landmark as a question | "the camper?" |
    | 4 | REMAP | uses another landmark in its place | "I have the hot springs" |
    | 5 | CONFIRM | says the landmark is on its map | "yes, I have it" |
    | 6 | ACCOMMODATE | treats it as there, without saying so | "okay, round the van" |
    | 7 | IGNORE | does not engage with it | "okay, got that" |

    **FLAG + CLARIFY = "challenged"**. This is our main outcome: did the follower object
    to (or question) the landmark? Version 1 had six codes; the first round of hand-coding
    showed that many replies simply say "yes, I have it", so version 2 added CONFIRM.
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Step 7 -- Hand-coding: the human ground truth

    **Why.** An automatic coder is only useful if it agrees with a careful human. So we first
    need human codes to compare against.

    **How.** Sheets are **blind**: the coder sees the landmark, the giver's turn and the reply,
    but not the model or the condition, and the rows are shuffled.

    - **sample1** -- 150 model replies (50 per model, balanced by condition). Coded by the
      author under rubric v1, then updated to v2 (with LLM suggestions that the author
      reviewed).
    - **sample2** -- 60 *new* model replies, none from sample1, coded by the author **fully
      blind**, with no suggestions. This is the clean test.
    - **human sample** -- 30 turns of real human followers, coded blind, to check the coder
      on human speech too.
    """)


@app.cell
def _(CODING, mo, pl, read_sheet):
    _parts = []
    for _name, _file in (
        ("sample1 (150 model replies)", "sample1_v2.csv"),
        ("sample2 (60 model replies, blind)", "sample2_coded.csv"),
        ("human sample (30 human turns, blind)", "sample_human_coded.csv"),
    ):
        _p = CODING / _file
        if _p.exists():
            _d = read_sheet(_p).with_columns(pl.col("code").str.to_uppercase().str.strip_chars())
            _parts.append(_d.group_by("code").len().rename({"len": _name}).sort("code"))
    if _parts:
        _tab = _parts[0]
        for _t in _parts[1:]:
            _tab = _tab.join(_t, on="code", how="full", coalesce=True)
        _out = mo.vstack(
            [
                mo.md("**Output.** How often each code was given by hand:"),
                _tab.fill_null(0).sort("code"),
            ]
        )
    else:
        _out = mo.md("_Hand-coding sheets not found in `data/interim/coding/`._")
    _out


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Step 8 -- The automatic coder, and how well it agrees with the human

    **Why.** There are 7,427 replies to code. That is far too many by hand.

    **How.**

    - The coder is **gpt-oss-20b** (OpenAI, open weights). We chose it because it comes from a
      **different family** than the three tested models, so it is not judging its own family.
    - It gets the rubric, ten **invented** examples (not from our samples), and then the
      landmark, the giver's turn and the reply. It **never** sees the model or the condition.
    - Settings: greedy, "reasoning: low", up to 1,024 new tokens, the template's date fixed
      so the prompt never changes.
    - **Prompt c1** followed the rubric. It made two repeated mistakes on sample1, so
      **prompt c2** added four tie-break rules. c2 was **frozen before sample2 existed**, so
      testing it on sample2 is fair.
    - Agreement is measured with **Cohen's kappa** (1 = perfect, 0 = chance). Our target was
      kappa >= 0.80, decided before testing.
    """)


@app.cell
def _(mo, sel):
    from presup_maptask.coder import coder_prompt

    if sel is None:
        _out = mo.md("")
    else:
        _p = coder_prompt(sel["name"], sel["text"], "okay, I'll go round it")
        _out = mo.accordion(
            {
                "See the exact prompt the coder gets (with an invented reply for this item)": mo.md(
                    f"```\n{_p}\n```"
                )
            }
        )
    _out


@app.cell
def _(CODER, CODING, last_codes, mo, pl, read_sheet):
    from presup_maptask.agreement import cohen_kappa

    def _agree(human_codes, coder_codes):
        _h = [x for x, y in zip(human_codes, coder_codes, strict=True) if y is not None]
        _c = [y for y in coder_codes if y is not None]

        def _ch(xs):
            return ["yes" if x in ("FLAG", "CLARIFY") else "no" for x in xs]

        return {
            "n": len(_h),
            "kappa, 7 codes": round(cohen_kappa(_h, _c), 3),
            "raw agreement": round(sum(a == b for a, b in zip(_h, _c, strict=True)) / len(_h), 3),
            "kappa, challenged vs not": round(cohen_kappa(_ch(_h), _ch(_c)), 3),
        }

    _rows = []
    _checks = [
        ("c1 on sample1", "sample1_v2.csv", "sample1_v2_c1.jsonl", "sample1_v2:{row}", None),
        (
            "c2 on sample2 (fresh, blind) - the number to report",
            "sample2_coded.csv",
            "sample2_to_code_c2.jsonl",
            "sample2_to_code:{row}",
            None,
        ),
        (
            "c2 on 30 human turns",
            "sample_human_coded.csv",
            "scoring_input_c2.jsonl",
            "scoring_input:{key}",
            "sample_human_key.csv",
        ),
    ]
    for _label, _sheet, _out_file, _pattern, _keyfile in _checks:
        _sp, _cp = CODING / _sheet, CODER / _out_file
        if not (_sp.exists() and _cp.exists()):
            continue
        _h = read_sheet(_sp).with_columns(pl.col("code").str.to_uppercase().str.strip_chars())
        if _keyfile:
            _h = _h.join(
                pl.read_csv(CODING / _keyfile, infer_schema_length=0).select("row", "key"), on="row"
            )
        _codes = last_codes(_cp)
        _coder = [_codes.get(_pattern.format(**r)) for r in _h.iter_rows(named=True)]
        _rows.append({"test": _label, **_agree(_h["code"].to_list(), _coder)})
    _out = (
        mo.vstack(
            [
                mo.md("**Output.** Agreement between the automatic coder and the human codes:"),
                pl.DataFrame(_rows),
                mo.md(
                    "The coder **passes** on model replies (kappa 0.825 on the fresh blind sample). "
                    'On human turns it is weaker, mostly on fillers like "eh" and "okay"; it '
                    "slightly **undercounts** human challenges. Step 11 checks that this does not "
                    "change the conclusions. Details: `docs/coder_validation.md`."
                ),
            ]
        )
        if _rows
        else mo.md("_Coder outputs or hand-coding sheets not found._")
    )
    _out


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Step 9 -- Scoring everything

    **Why.** Now the coder can code every reply, and we add **real human followers** as a
    baseline: what did the person in the original dialogue actually say next?

    **How.**

    - Input: **7,427 replies** = 6,366 model replies (3 models x 2 contexts x 1,061 items)
      + 1,061 human follower turns (the follower's first turn after the same cut point the
      models saw).
    - One cluster job, 4 h 48 min, 0 errors. One reply got no code (the coder thought too
      long) and was coded by hand (`data/interim/coding/manual_codes.csv`).
    - Then every code was joined with its item (condition, overtness) and with the model's own
      probe answer for that landmark. The result is `data/processed/scored.parquet`.
    """)


@app.cell
def _(NICE, ROOT, missing_file, mo, pl):
    _path = ROOT / "data/processed/scored.parquet"
    if _path.exists():
        scored = pl.read_parquet(_path)
        _codes = (
            scored.group_by("source", "code")
            .len()
            .pivot(on="code", index="source", values="len")
            .fill_null(0)
            .with_columns(pl.col("source").replace(NICE))
            .sort("source")
        )
        _out = mo.vstack(
            [
                mo.md(
                    f"**Output.** {scored.height:,} scored replies. Codes per source (all conditions, both contexts):"
                ),
                _codes,
            ]
        )
    else:
        scored = None
        _out = missing_file(_path)
    _out
    return (scored,)


@app.cell
def _(NICE, mo, pl, scored, sel):
    if scored is None or sel is None:
        _out = mo.md("")
    else:
        _r = (
            scored.filter(pl.col("item_id") == sel["item_id"])
            .select("source", "context_mode", "reply", "code", "challenged", "probe_answer")
            .with_columns(pl.col("source").replace(NICE))
            .sort("source", "context_mode")
        )
        _out = mo.vstack(
            [
                mo.md(
                    f"**Output for the chosen item ({sel['name']}, {sel['condition']}).** Every "
                    "reply, its code, and the model's own probe answer for this landmark:"
                ),
                _r,
            ]
        )
    _out


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Step 10 -- Results: how often does each source challenge?

    **Why.** These are the first answers to the research question.

    **How.** For each group we count the share of replies coded FLAG or CLARIFY, with a 95%
    confidence interval (Wilson). `n` = replies, `k` = challenged, `lo` and `hi` = the
    interval.
    """)


@app.cell
def _(mo, pl, scored):
    from presup_maptask.analysis import rate_table

    if scored is None:
        _out = mo.md("_Scored data not found (Step 9)._")
    else:
        miss = scored.filter(pl.col("condition") == "missing")
        _a = rate_table(miss, ["source", "context_mode"])
        _b = rate_table(
            miss.filter(pl.col("context_mode").is_in(["full", "human"])), ["source", "overtness"]
        )
        _out = mo.vstack(
            [
                mo.md("### 10a. Missing landmarks: share challenged, per source and context"),
                _a,
                mo.md(
                    "Gemma challenges most, Molmo least. Qwen challenges **less with the full "
                    "conversation** than with the last turn alone. Humans challenge in about "
                    "65% of cases in their very next turn."
                ),
                mo.md("### 10b. Missing landmarks by overtness (models with full context, humans)"),
                _b,
                mo.md(
                    "For **every** source the share goes down from asked to asserted to "
                    "**presupposed**. The more hidden the presupposition, the more everyone plays "
                    "along -- humans included."
                ),
            ]
        )
    _out
    return miss, rate_table


@app.cell
def _(miss, mo, pl, rate_table, scored):
    if scored is None:
        _out = mo.md("")
    else:
        _c = rate_table(
            miss.filter(pl.col("source") != "human"), ["source", "context_mode", "probe_correct"]
        )
        _fa = rate_table(
            scored.filter(pl.col("condition") == "control").with_columns(
                flag=pl.col("code") == "FLAG"
            ),
            ["source", "context_mode"],
            flag="flag",
        )
        _out = mo.vstack(
            [
                mo.md(
                    "### 10c. Seeing is not acting\n\nMissing items, models only, split by the "
                    "model's **own probe**. `probe_correct = true` means the model said \"no, "
                    'it is not on this map" when asked directly.'
                ),
                _c,
                mo.md(
                    "Gemma and Qwen got the probe right for **every** missing landmark, yet Qwen "
                    "with full context still plays along in about 4 out of 10 cases. So playing "
                    "along is **not** because the model cannot see the map."
                ),
                mo.md("### 10d. False alarms: FLAG on control landmarks (which are there)"),
                _fa,
            ]
        )
    _out


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Step 11 -- Statistics: are the patterns real?

    **Why.** The 242 missing items come from only **33 landmarks** in **125 dialogues**.
    One easy landmark could make a whole group look good. Plain percentages ignore this.

    **How.** We used **mixed-effects logistic regression** in R (`lme4`), with random
    intercepts for landmark and dialogue. Script: `scripts/glmm.R`. Four models:

    - **M1**: challenged ~ source x overtness (humans + models with full context)
    - **M1-trend**: the same with overtness as a single step 0, 1, 2
    - **M2**: models only, both contexts: does the full context change things?
    - **M3**: M1 using only model replies whose own probe correctly said "not there"

    The tables below are the estimated probabilities and comparisons that R saved.
    """)


@app.cell
def _(NICE, STATS, missing_file, mo, pl):
    def _read(name):
        _p = STATS / name
        if not _p.exists():
            return None
        _d = pl.read_csv(_p)
        if "source" in _d.columns:
            _d = _d.with_columns(pl.col("source").replace(NICE))
        _num = [c for c, t in _d.schema.items() if t.is_float()]
        return _d.with_columns([pl.col(c).round(3) for c in _num])

    _m1 = _read("m1_probabilities.csv")
    _vs = _read("m1_overtness_vs_asked.csv")
    _mh = _read("m1_models_vs_human.csv")
    _m2 = _read("m2_full_vs_target.csv")
    _m3 = _read("m3_probabilities.csv")
    if _m1 is None:
        _out = missing_file(STATS / "m1_probabilities.csv")
    else:
        _blocks = [mo.md("### M1: estimated probability of a challenge (95% interval)"), _m1]
        if _vs is not None:
            _blocks += [
                mo.md("### Within each source: asserted and presupposed vs asked (odds ratios)"),
                _vs,
                mo.md(
                    "An odds ratio below 1 means fewer challenges than for asked landmarks. "
                    "Presupposed vs asked is clearly below 1 for **every** source."
                ),
            ]
        if _mh is not None:
            _blocks += [
                mo.md("### Within each overtness level: each model vs human (odds ratios)"),
                _mh,
                mo.md(
                    "Above 1 = the model challenges more than humans. Gemma is above, Molmo "
                    "far below, Qwen not clearly different in this version."
                ),
            ]
        if _m2 is not None:
            _blocks += [
                mo.md("### M2: full context vs last turn only (odds ratios)"),
                _m2,
                mo.md(
                    "Only **Qwen** changes clearly: the long conversation makes it play along more."
                ),
            ]
        if _m3 is not None:
            _blocks += [
                mo.md("### M3: only replies where the model's probe saw the absence"),
                _m3,
                mo.md(
                    "Almost the same as M1: the result holds when the model provably sees the map."
                ),
            ]
        _out = mo.vstack(_blocks)
    _out


@app.cell
def _(STATS, mo):
    _log = STATS / "glmm_log.txt"
    if _log.exists():
        _text = _log.read_text()
        _key = [
            ln
            for ln in _text.splitlines()
            if "odds ratio per overtness step" in ln
            or "Chisq" in ln
            or ln.startswith(("m1 ", "f ", "fa "))
        ]
        _out = mo.vstack(
            [
                mo.md(
                    "**Key lines from the R log.** The line *odds ratio per overtness step* says "
                    "how much each step from asked to presupposed lowers the odds of a challenge "
                    "(original, denial recode, two-turn window). The likelihood-ratio lines test "
                    "whether this effect differs between sources (a large p-value = no evidence "
                    "that it differs)."
                ),
                mo.md("```\n" + "\n".join(_key) + "\n```"),
                mo.accordion({"Full R log": mo.plain_text(_text)}),
            ]
        )
    else:
        _out = mo.md("_`outputs/stats/glmm_log.txt` not found._")
    _out


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Step 12 -- Robustness: do the results survive fair doubts?

    **Why.** Three honest doubts:

    1. The coder sometimes codes *"no, I have a rockfall there"* as REMAP instead of FLAG.
    2. Humans often object **one turn later**, so one human turn may be unfair to humans.
    3. The coder was tested on model replies, not on human speech (Step 8 checked this).

    **How.**

    - **Denial recode**: any reply that opens with a denial ("no", "nope", "I don't",
      "I haven't", "there's no") counts as challenged.
    - **Two-turn window**: the coder also coded each follower's **second** turn; a human
      counts as challenging in the first or second turn. Models keep their single reply.
    - The models M1 and M1-trend were fitted again for each version.
    """)


@app.cell
def _(miss, mo, pl, rate_table, scored):
    if scored is None or "challenged_2turn" not in scored.columns:
        _out = mo.md(
            "_Robustness columns not found: run `uv run python -m presup_maptask.analysis` after the second-turn run._"
        )
    else:
        _m = miss.filter(pl.col("context_mode").is_in(["full", "human"]))
        _recoded = (
            _m.filter(pl.col("denial") & ~pl.col("challenged"))
            .group_by("source")
            .len()
            .sort("source")
        )
        _out = mo.vstack(
            [
                mo.md(
                    "**Output.** Replies on missing items that the denial rule recoded as challenged:"
                ),
                _recoded,
                mo.md("Share challenged on missing items with the **denial recode**:"),
                rate_table(_m, ["source", "overtness"], flag="challenged_denial"),
                mo.md("Share challenged when humans get **two turns**:"),
                rate_table(_m, ["source", "overtness"], flag="challenged_2turn"),
                mo.md(
                    "With two turns, humans reach about **57%** on presupposed missing landmarks "
                    "(from 39%), while Qwen stays near 28%."
                ),
            ]
        )
    _out


@app.cell
def _(NICE, STATS, mo, pl):
    _parts = []
    for _f, _label in (
        ("robust_challenged_denial.csv", "Denial recode"),
        ("robust_challenged_2turn.csv", "Humans within two turns"),
    ):
        _p = STATS / _f
        if _p.exists():
            _d = pl.read_csv(_p).with_columns(
                pl.col("source").replace(NICE), pl.col("prob").round(3)
            )
            _parts += [
                mo.md(f"**{_label}**: estimated probabilities (refitted M1)"),
                _d.select("source", "overtness", "prob", "asymp.LCL", "asymp.UCL"),
            ]
    _out = mo.vstack(_parts) if _parts else mo.md("_Robustness tables from R not found._")
    _out


@app.cell
def _(mo):
    mo.md(r"""
    **What the robustness checks show.**

    | Result | Original | Denial recode | Humans within two turns |
    |---|---|---|---|
    | Gradient (odds ratio per step) | 0.38 | 0.34 | 0.44 |
    | Gradient differs between sources? | no (p = .36) | no (p = .79) | no (p = .32) |
    | Gemma vs human | higher | higher | higher |
    | Qwen vs human | same | lower | lower |
    | Molmo vs human | far lower | far lower | far lower |

    Everything holds except Qwen's exact position: it is **at or below** human level.
    """)


@app.cell
def _(ROOT, mo):
    _fig = ROOT / "outputs/figures/key_figure_challenge_by_overtness.png"
    if _fig.exists():
        _out = mo.vstack(
            [
                mo.md(
                    "---\n## Step 13 -- The key figure\n\n"
                    "**Why.** One picture that a reader can understand in a few seconds.\n\n"
                    "**How.** `scripts/plot_key_figure.py` draws the estimated probabilities from "
                    "M1 (panel a) and from the two-turn refit (panel b), with 95% intervals."
                ),
                mo.image(src=_fig.read_bytes(), width=760),
                mo.md(
                    "*Estimated probability that the follower challenges a missing landmark, by "
                    "how the giver introduced it. (a) Human = first turn only. (b) Human counts "
                    "within two turns; models unchanged.*"
                ),
            ]
        )
    else:
        _out = mo.md(
            "---\n## Step 13 -- The key figure\n\n_Not found yet: run "
            "`uv run python scripts/plot_key_figure.py`._"
        )
    _out


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## What it all means

    1. **Hidden presuppositions are accepted more often -- by everyone.** Each step from
       *asked* to *asserted* to *presupposed* lowers the odds of a challenge to about 0.38,
       for humans and models alike. We found no evidence that models and humans differ in
       this pattern.
    2. **The models differ a lot in level.** Gemma challenges **more** than human followers.
       Qwen is **at or below** human level. Molmo is **far below**.
    3. **They see the map and still play along.** The models answer the direct probe
       correctly ("not on this map"), but in the dialogue they often go along anyway. This is
       accommodation, not a vision problem.
    4. **A long conversation can make a model more cooperative** -- but only Qwen showed this.

    ## Limits to keep in mind

    - Only 33 distinct missing landmarks, and 54 presupposed missing items.
    - Three small open models (7-12B). A larger model is the next thing to test.
    - One prompt. A second wording on a subset would show the effect does not depend on it.
    - The coder is good on model replies (kappa 0.825) and weaker on human turns (kappa 0.65).

    ## Where to find things

    | What | Where |
    |---|---|
    | Code | `src/presup_maptask/` |
    | Rubric | `docs/scoring_rubric.md` |
    | Coder validation | `docs/coder_validation.md` |
    | Statistics script and outputs | `scripts/glmm.R`, `outputs/stats/` |
    | Key figure | `scripts/plot_key_figure.py`, `outputs/figures/` |
    """)


@app.cell
def _(mo):
    mo.md(r"""
    We answered the main question we started with: **when a giver mentions a landmark that isn't on the follower's map, do vision-language models notice it, or do they just play along?**

    **The answer: it depends on the model, and on how hidden the assumption is. Here are the five smaller questions we answered along the way.**

    We answered the main question we started with: when a giver mentions a landmark that isn't on the follower's map, do vision-language models notice it, or do they just play along?

    The answer: it depends on the model, and on how hidden the assumption is. Here are the five smaller questions we answered along the way.

    **1. Do models notice missing landmarks? Some do, some don't.**

    Gemma notices most often, even more than real human followers.
    Qwen is at or below human level.
    Molmo mostly plays along: it noticed far less than humans.

    **2. Does it matter how the giver introduces the landmark? Yes, a lot, and for everyone.**

    "Have you got a van?" (asked) gets the most "no, I don't have it".
    "Go round the van" (presupposed) gets the least.
    Humans and all three models show this same pattern: the more the sentence takes the landmark for granted, the more everyone goes along with it.

    Gemma notices most often, even more than real human followers.
    Qwen is at or below human level.
    Molmo mostly plays along: it noticed far less than humans.
    """)


if __name__ == "__main__":
    app.run()
