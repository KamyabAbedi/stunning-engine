import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import warnings
    from pathlib import Path

    import marimo as mo
    import polars as pl

    ROOT = mo.notebook_dir().parent
    GMMT = ROOT / "data/raw/gmmt/annotations/assets"
    HCRC = ROOT / "data/raw/hcrc/maptaskv2-2/Data"
    MAPS = ROOT / "data/interim/maps"
    return GMMT, HCRC, MAPS, Path, ROOT, mo, pl, warnings


@app.cell
def _(mo):
    mo.md(r"""
    # Presupposition failure in the Map Task: the pipeline, step by step

    **The question.** In the Map Task a *giver* describes a route; a *follower* draws it on a
    slightly different map. When the giver says *"go round the old mill"* and the follower's
    map has no mill, the sentence's assumption (its **presupposition**) fails. Does a
    vision-language model playing the follower **notice**, or does it **go along**?

    This notebook runs the real code on the real data and shows what each step produced.
    Steps 0 to 4 set up the project and chose the data; their results are files, not tables.
    """)
    return


@app.cell
def _(GMMT, HCRC, MAPS, ROOT, mo, pl):
    _rows = [
        ("GMMT landmark files", GMMT, len(list(GMMT.glob("*"))) if GMMT.exists() else 0),
        (
            "HCRC transcript files (XML)",
            HCRC,
            len(list(HCRC.rglob("*.xml"))) if HCRC.exists() else 0,
        ),
        ("Map images (PNG)", MAPS, len(list(MAPS.glob("*.png"))) if MAPS.exists() else 0),
    ]
    _table = pl.DataFrame(
        {
            "what": [r[0] for r in _rows],
            "folder": [str(r[1].relative_to(ROOT)) for r in _rows],
            "files": [r[2] for r in _rows],
        }
    )
    mo.vstack(
        [
            mo.md(r"""
    ## Steps 0 to 4 and 6: project and data

    * **Steps 0 to 3:** a uv project with Python 3.14, ruff and pytest; raw data and model
      outputs are git-ignored, so they can never be committed.
    * **Step 4:** the GMMT repository gives the **map design**: which landmarks differ
      between giver and follower maps.
    * **Step 6:** the HCRC corpus gives the **words** and the **maps**.

    What is on disk now:
    """),
            _table,
        ]
    )
    return


@app.cell
def _(GMMT, mo, pl):
    from presup_maptask.landmarks import classify_landmarks, load_landmarks, load_renamed_pairs

    raw_landmarks = load_landmarks(GMMT / "landmarks_configuration.csv")
    renamed = load_renamed_pairs(GMMT / "lexical_variant_landmark_info.json")
    landmarks = classify_landmarks(raw_landmarks, renamed)

    _examples = ["m0_camera_shop", "m13_tribal_settlement", "m2_white_water", "m0_parked_van"]
    mo.vstack(
        [
            mo.md(r"""
    ## Step 5: landmark conditions (the answer key)

    Every landmark on the giver's map gets a condition, **seen from the follower's side**,
    using how often it is drawn on each map:

    | giver | follower | condition | what a good follower does |
    |---|---|---|---|
    | 1 | 1 | control | just follows |
    | 1 | 0 | missing | says "I don't have that" |
    | renamed pair | | renamed | asks "do you mean …?" |
    | 2 | 1 | hidden mismatch | follows (it has exactly one) |

    Renamed pairs are checked **first**, because each name alone looks missing.
    Raw input (first rows of the GMMT table):
    """),
            raw_landmarks.select("id", "name", "giver_map_appears", "follower_map_appears").head(6),
            mo.md("**Real examples after classification:**"),
            landmarks.filter(pl.col("id").is_in(_examples)).select(
                "id",
                "giver_map_appears",
                "follower_map_appears",
                "condition",
                "follower_counterpart",
            ),
            mo.md(
                f"**Result:** {raw_landmarks.height} rows in, {landmarks.height} giver-mentionable "
                f"landmarks out ({raw_landmarks.height - landmarks.height} follower-only rows dropped)."
            ),
            landmarks.group_by("condition").len().sort("condition"),
            mo.md(
                "Note: *control* includes the start points and *missing* includes the finish "
                "points (the follower's map never shows the finish). Both are excluded from the "
                "test items in step 10."
            ),
        ]
    )
    return landmarks, raw_landmarks, renamed


@app.cell
def _(MAPS, mo):
    map_picker = mo.ui.dropdown(
        options=sorted({p.stem[3:-1] for p in MAPS.glob("map*.png")}, key=int),
        value="12" if (MAPS / "map12f.png").exists() else None,
        label="Map number",
    )
    mo.vstack(
        [
            mo.md(r"""
    ## Step 7: map images

    The 32 PostScript maps were rendered to PNG at 150 dpi with Ghostscript in safe mode.
    The model only ever sees the **follower's** map. Compare the two versions of a map:
    """),
            map_picker,
        ]
    )
    return (map_picker,)


@app.cell
def _(MAPS, map_picker, mo):
    mo.stop(map_picker.value is None, mo.md("_No rendered maps found._"))
    mo.hstack(
        [
            mo.vstack(
                [
                    mo.md("**Giver's map**"),
                    mo.image(MAPS / f"map{map_picker.value}g.png", width=420),
                ]
            ),
            mo.vstack(
                [
                    mo.md("**Follower's map** (what the model sees)"),
                    mo.image(MAPS / f"map{map_picker.value}f.png", width=420),
                ]
            ),
        ],
        justify="start",
    )
    return


@app.cell
def _(HCRC, mo, pl, warnings):
    from presup_maptask.hcrc import load_references, parse_timed_units

    with warnings.catch_warnings(record=True) as _caught:
        warnings.simplefilter("always")
        refs = load_references(HCRC)
    _skipped = [str(w.message)[:110] + " …" for w in _caught]

    _words = [w for p in sorted((HCRC / "timed-units").glob("*.xml")) for w in parse_timed_units(p)]
    _no_utt = sum(w.utt is None for w in _words)

    mo.vstack(
        [
            mo.md(r"""
    ## Steps 8 and 9: reading the corpus

    Each row is one moment someone mentions a landmark. The **note file** says which words
    refer to which landmark (and how: `form`, `mention`); the **word file** gives the words
    and their timing.
    """),
            refs.group_by("speaker").len().sort("speaker"),
            mo.md("**First rows of one dialogue:**"),
            refs.filter(pl.col("dialogue") == refs["dialogue"][0])
            .select("speaker", "landmark_id", "form", "mention", "start", "text")
            .head(8),
            mo.md(r"""
    **What the codes mean** (worked out from real examples in step 8):
    `form`: def = "the X", indef = "a X", null = bare name, poss = "your X", pro = "it".
    `mention`: intro = first mention, intro_q = first mention inside a question, rep0 = a repeat.
    """),
            mo.hstack(
                [
                    refs.group_by("form").len().sort("len", descending=True).head(8),
                    refs.group_by("mention").len().sort("len", descending=True),
                ],
                justify="start",
            ),
            mo.md(
                "**Corpus problems found and handled:**\n\n"
                f"* words without an utterance number: **{_no_utt:,}** (GMMT reports 7,222)\n"
                "* two utterance-number typos (`7're`, `223r`): the leading number is kept\n"
                + "".join(f"* skipped file: `{m}`\n" for m in _skipped)
            ),
        ]
    )
    return (refs,)


@app.cell
def _(landmarks, mo, pl, refs, renamed):
    from presup_maptask.items import build_items

    items = build_items(refs, landmarks, renamed)
    _cells = (
        items.group_by("condition", "overtness")
        .len()
        .pivot(on="overtness", index="condition", values="len")
        .select("condition", "asked", "asserted", "presupposed")
        .sort("condition")
    )
    _asked = (items["overtness"] == "asked").mean()

    mo.vstack(
        [
            mo.md(r"""
    ## Step 10: test items

    An **item** is the giver's **first** mention of a landmark in a dialogue
    (follower-first mentions, start and finish are left out; renamed pairs count as one place).
    Each item is coded by how openly the giver puts the landmark on the table:

    | level | example | the giver … |
    |---|---|---|
    | asked | "have you got a well?" | checks first |
    | asserted | "you go past a well" | introduces it |
    | presupposed | "go round the well" | takes it for granted |
    """),
            mo.md(f"**{items.height:,} items from {items['dialogue'].n_unique()} dialogues:**"),
            _cells,
            mo.md(f"**{_asked:.0%}** of first mentions are questions: givers usually check first."),
        ]
    )
    return (items,)


@app.cell
def _(items, mo):
    condition_pick = mo.ui.dropdown(
        options=sorted(items["condition"].unique().to_list()), value="missing", label="condition"
    )
    overtness_pick = mo.ui.dropdown(
        options=["asked", "asserted", "presupposed"], value="presupposed", label="overtness"
    )
    mo.hstack([condition_pick, overtness_pick], justify="start")
    return condition_pick, overtness_pick


@app.cell
def _(condition_pick, items, mo, overtness_pick, pl):
    item_table = mo.ui.table(
        items.filter(
            pl.col("condition") == condition_pick.value,
            pl.col("overtness") == overtness_pick.value,
        ).select("item_id", "map", "form", "mention", "text"),
        selection="single",
        label="Pick an item to follow it through steps 12 and 13",
    )
    item_table
    return (item_table,)


@app.cell
def _(HCRC, item_table, items, mo, pl):
    from presup_maptask.dialogue import ContextMode, build_context, load_dialogue_words

    _chosen = item_table.value
    _item_id = _chosen["item_id"][0] if _chosen.height else items["item_id"][0]
    item = items.filter(pl.col("item_id") == _item_id).row(0, named=True)

    _words = load_dialogue_words(HCRC, item["dialogue"])
    turns = build_context(_words, item["start"], item["end"])
    _labels = {"g": "GIVER", "f": "YOU"}
    _tail = "\n".join(f"{_labels[t.speaker]}: {t.text}" for t in turns[-8:])

    mo.vstack(
        [
            mo.md(r"""
    ## Step 12: what the follower had heard

    Both speakers' words are merged by time into turns. **No-leakage rule:** giver speech
    counts until the follower next speaks after the mention; follower speech counts only if
    it began before the mention. So the model never sees the human's reaction.
    """),
            mo.md(
                f"**Item `{item['item_id']}`**: {item['condition']}, {item['overtness']}; "
                f'the giver said *"{item["text"]}"*. Full history: **{len(turns)} turns**; '
                "the last 8:"
            ),
            mo.plain_text(_tail + "\nYOU:"),
            mo.md(
                "**Target-only version** (the ablation): only the last giver turn:\n\n"
                f"> {build_context(_words, item['start'], item['end'], ContextMode.TARGET)[0].text}"
            ),
        ]
    )
    return ContextMode, item, turns


@app.cell
def _(ContextMode, MAPS, item, mo, pl, raw_landmarks, turns):
    from presup_maptask.prompts import (
        follower_map_path,
        probe_prompt_text,
        probe_targets,
        reply_prompt_text,
    )

    probes = probe_targets(raw_landmarks)
    _label = raw_landmarks.filter(pl.col("id") == item["location"])["name"][0]
    _image = follower_map_path(MAPS, item["map"])

    mo.vstack(
        [
            mo.md(r"""
    ## Step 13: the prompts (version v1, frozen)

    Two requests per item: the **spontaneous reply** (role-play, with the dialogue) and a
    **direct probe** (only the map). Together they separate "cannot read the map" from
    "reads it but goes along".
    """),
            mo.hstack(
                [
                    mo.image(_image, width=330),
                    mo.vstack(
                        [
                            mo.md("**Prompt 1, reply** (start and end):"),
                            mo.plain_text(reply_prompt_text(turns[-3:], ContextMode.FULL)),
                        ]
                    ),
                ],
                justify="start",
            ),
            mo.md(f"**Prompt 2, probe:** {probe_prompt_text(_label)}"),
            mo.md(
                f"Probes run once per landmark per map: **{probes.height}** in total, "
                f"**{(probes['expected'] == 'yes').sum()}** should be answered yes and "
                f"**{(probes['expected'] == 'no').sum()}** no."
            ),
        ]
    )
    return (probes,)


@app.cell
def _(items, mo, probes):
    from presup_maptask.runner import pilot_items

    _pilot = pilot_items(items)
    mo.md(
        f"""
    ## Step 14: the runner

    Every answer is written to disk immediately, so an interrupted cluster job resumes
    where it stopped. Requests per model:

    | run | items | replies (full + target) | probes | total |
    |---|---|---|---|---|
    | pilot | {_pilot.height} | {_pilot.height * 2} | {probes.height} | **{_pilot.height * 2 + probes.height}** |
    | full | {items.height} | {items.height * 2} | {probes.height} | **{items.height * 2 + probes.height}** |

    Next: run these on the cluster with three models, score the answers, and compare
    them with what the human followers actually said.
    """
    )
    return


if __name__ == "__main__":
    app.run()
