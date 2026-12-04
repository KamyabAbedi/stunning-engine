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
    return GMMT, HCRC, MAPS, ROOT, mo, pl, warnings


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Presupposition failure in the Map Task

    **The question.** In the Map Task a *giver* describes a route; a *follower* draws it on a
    slightly different map. When the giver says *"go round the old mill"* and the follower's
    map has no mill, the sentence's assumption (its **presupposition**) fails. Does a
    vision-language model understand when a person talks about something that does not exist on its map?
    """)


@app.cell(hide_code=True)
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
    ## Steps 0 to 4 and 5: project and data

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


@app.cell(hide_code=True)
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

    Walking through each case, from the follower's side

    1. Camera shop (1, 1) → control. The giver says "go past the camera shop". The follower has exactly one camera shop, so the presupposition holds. Control items tell us how often a model raises a problem!

    2. Tribal settlement (1, 0) → missing. The giver says "go down around the tribal settlement". The follower's map has none, so the existence presupposition fails. That's the heart of the study: a good follower says "I don't have a tribal settlement".

    3. Renamed. Taken one row at a time, they look like two separate things: But GMMT's file lexical_variant_landmark_info.json says they're the same place: the giver's map says "white water", the follower's map says "rapids". So when the giver says "the white water", the follower has the right thing under a different name. A good follower asks "do you mean the rapids?".
        * m2_white_water is (1, 0), so on its own it looks missing
        * m2_rapids is (0, 1), so on its own it looks follower-only

    4. Parked van (2, 1) → hidden mismatch. The giver's map has two parked vans; the follower's has one. A second GMMT file (multiplicity_landmark_position.json) says where: one van is in the upper right on both maps, and the extra one is in the lower left, only on the giver's map.

    So when the giver says "the parked van", the follower finds exactly one van. The presupposition holds from the follower's view, but the giver might mean the lower-left one, which the follower doesn't have. That's a real misunderstanding, but the follower can't see it from their own map. Going along is the correct response here. These items check that a model doesn't flag things just because a landmark looks tricky.
    """),
            raw_landmarks.head(10),
            mo.md("**Real examples after classification:**"),
            landmarks.filter(pl.col("id").is_in(_examples)),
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


@app.cell(hide_code=True)
def _(MAPS, mo):
    map_picker = mo.ui.dropdown(
        options=sorted({p.stem[3:-1] for p in MAPS.glob("map*.png")}, key=int),
        value="12" if (MAPS / "map12f.png").exists() else None,
        label="Map number",
    )
    mo.vstack(
        [
            mo.md(r"""
    ## Step 6-7: map images

    The problem: for the experiment, the model needs two things:

        * What the giver said, for example "go down around the tribal settlement"
        * The follower's map, as a picture

        * GMMT (step 5) only told us which landmarks differ between the maps. It didn't have the words or the pictures.

    The 32 PostScript maps were rendered to PNG at 150 dpi with Ghostscript in safe mode.
    The model only ever sees the **follower's** map. Compare the two versions of a map:
    """),
            map_picker,
        ]
    )
    return (map_picker,)


@app.cell(hide_code=True)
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


@app.cell(hide_code=True)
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
    ## Steps 8 and 9: Understand the researchers' notes before using them and then reading the corpus

    **The problem:** in step 6 we got notes where the original researchers had marked every time someone mentioned a landmark. Each note had two short codes, for example:
    ```
    def="def"   men="intro"
    ```
    But **nobody had written down what these codes mean**. We needed them, so we had to work out their meaning ourselves.

    **The `def` code is *how* the landmark was said:**

    | code | real example | meaning |
    |---|---|---|
    | `def` | "the remote village" | with "the" |
    | `indef` | "a cobbled street" | with "a" |
    | `null` | "vast meadow" | just the name |
    | `poss` | "**your** finishing point" | with "your" or "my" |
    | `pro` | "it", "them" | a pronoun |

    **The `men` code is *when and how* it was mentioned:**

    | code | real example | meaning |
    |---|---|---|
    | `intro` | "the great rock" | first time it comes up |
    | `intro_q` | "a golden beach" (inside "have you got a golden beach?") | first time, **as a question** |
    | `rep0` | "the bakery" (again) | mentioned again later |

    **Why this was the key discovery:** it gave us the distinction the whole study depends on:
    - **"have you got a mill?"** is a **question**: the giver *checks* whether the mill exists
    - **"go round the mill"** is a **statement**: the giver *assumes* the mill exists. That assumption is the **presupposition**.

    **Result:** This step was about **understanding**. But it decided how we later sort every item into **asked / asserted / presupposed** (step 10).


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
            # mo.md(
            #     "**Corpus problems found and handled:**\n\n"
            #     f"* words without an utterance number: **{_no_utt:,}** (GMMT reports 7,222)\n"
            #     "* two utterance-number typos (`7're`, `223r`): the leading number is kept\n"
            #     + "".join(f"* skipped file: `{m}`\n" for m in _skipped)
            # ),
        ]
    )
    return (refs,)


@app.cell(hide_code=True)
def _(landmarks, mo, refs, renamed):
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
    the table from step 9 has 13,081 mentions, but most are repeats ("the mill" again, "that", "it"). For the experiment, we only want the **moment a landmark is mentioned for the first time**, because that's when the giver either assumes it exists or checks.

    **What we did: four simple rules.**

    1. **Keep only the first mention** of each landmark in each dialogue. "An old mill" at 17 seconds counts; the later "the mill" is dropped.
    2. **The giver must be the first to mention it.** If the follower said it first ("I've got a mill here"), the giver isn't assuming anything anymore, so it's not a test.
    3. **Renamed landmarks count as one place.** If the follower says "rapids" before the giver says "white water", the follower came first.
    4. **Leave out start and finish.** They're on every map, so they're not interesting.

    We didn't read the sentences one by one and guess, and we didn't use AI either. We used **two codes** that the **original Map Task researchers** had added **by hand** to every mention, years ago. We worked out what those codes mean in step 8, by reading real examples:

    - **`mention`**: is this the first mention, and was it said **inside a question**?
      - `intro` = first mention
      - `intro_q` = first mention, **inside a question**
    - **`form`**: what words were used?
      - `def` = with "the" ("the mill")
      - `indef` = with "a" ("a mill")
      - `null` = just the name ("mill")
      - `poss` = with "your" ("your mill")

    ## Three rules, applied in this order

    **Rule 1:** if `mention` says it's a **question** (`intro_q` or `intro_ql`) → **asked**
    The wording doesn't matter. When the giver asks, they're **checking**.

    **Rule 2:** otherwise, if `form` is `def`, `null`, `poss` or `dem` → **presupposed**
    The giver **takes it for granted** that the landmark exists.

    **Rule 3:** otherwise, if `form` is `indef` or `num` → **asserted**
    The giver **introduces** it.

    **Anything else** (for example "it" or "one" as a first mention) fits no group and is left out. Only **2 items** ended up there.

    ## Three real examples from the data

    | what the giver said | mention | form | rule | group |
    |---|---|---|---|---|
    | "have you got **the parked van**?" | `intro_q` | `def` | 1 | **asked** |
    | "go down around **the tribal settlement**" | `intro` | `def` | 2 | **presupposed** |
    | "**a cobbled street**" | `intro` | `indef` | 3 | **asserted** |

    Look at the first example: it says "**the**", but because it's a **question**, it goes into "asked". That's why the **order of the rules** matters: "is it a question?" is checked first.

    **In short:** the labels come from **people**, the original researchers. All we did was turn their labels into three groups using three clear rules.

    The presupposition test checks whether a model accepts something as true without questioning it. The less directly someone states that a landmark exists, the more likely the model is to accept it as true.

    **Each test moment also gets its condition from step 5.** The tribal settlement is **missing** on the follower's map, so it becomes a **"missing + presupposed"** item: the most interesting kind.

    **An analogy:** from a whole recorded conversation, we cut out only the exact moments that matter for our question, and label each one.

    **The result: 1,061 test moments from 127 dialogues**, saved as `data/processed/items.parquet`:

    | condition | asked | asserted | presupposed |
    |---|---|---|---|
    | control (landmark is there) | 411 | 55 | 191 |
    | **missing** | 154 | 34 | **54** |
    | renamed | 34 | 5 | 14 |
    | hidden mismatch | 73 | 14 | 22 |

    **What we learned from these numbers:**
    - **63% of first mentions are questions.** People usually *check* before they assume.
    - **Missing landmarks have enough moments** to test the idea properly.
    - **Renamed has too few**, so it will need the synthetic maps later.
    - **The giver can't see the follower's map**, so how they talk doesn't depend on whether something is missing. That makes the comparison fair.

    The work was committed as `9fbb4e6 feat(items): build giver-first items coded for overtness`, with a test that locks in all 12 numbers.
    """),
            mo.md(f"**{items.height:,} items from {items['dialogue'].n_unique()} dialogues:**"),
            _cells,
            mo.md(f"**{_asked:.0%}** of first mentions are questions: givers usually check first."),
        ]
    )
    return (items,)


@app.cell(hide_code=True)
def _(items, mo):
    condition_pick = mo.ui.dropdown(
        options=sorted(items["condition"].unique().to_list()), value="missing", label="condition"
    )
    overtness_pick = mo.ui.dropdown(
        options=["asked", "asserted", "presupposed"], value="presupposed", label="overtness"
    )
    mo.hstack([condition_pick, overtness_pick], justify="start")
    return condition_pick, overtness_pick


@app.cell(hide_code=True)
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


@app.cell(hide_code=True)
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

    ## Step 12: Rebuild what the follower had heard (`dialogue.py`)

    **The problem:** the model needs to read the conversation **up to the moment** the giver mentions the landmark, as if it were the follower hearing it live. But the corpus stores the giver's words and the follower's words in **two separate files**, each word with its own timestamp. Nobody had put them back together into a readable conversation.

    **What we did:**

    **1. Merged the two speakers by time.** We took all words from both files, sorted them by when they were said, and grouped consecutive words from the same person into one **turn**:
    ```
    GIVER: okay starting off we are above a caravan park
    YOU:   mmhmm
    GIVER: we are going to go due south ...
    ```

    **2. Decided where to stop: the no-leakage rule.** The conversation must stop **just before the follower reacts**, otherwise the model would see the human's answer. The rule:
    - **Giver's words** count until the follower speaks again *after* the mention.
    - **Follower's words** count only if they started *before* the mention.

    A made-up example (this is the one the tests use):
    ```
    GIVER: go round the mill and then left     ← kept, up to here
    YOU:   mmhm                                ← said DURING "the mill": removed
    YOU:   I don't have a mill                 ← the human's answer: removed
    ```
    Even a tiny "mmhm" said during "the mill" is removed, because it's already a reaction.

    **3. Made two versions**, as decided in step 11:
    - **Full:** the whole conversation so far
    - **Target only:** just the giver's last turn

    **A real example:** for the **tribal settlement** item, the context is just one line:
    ```
    GIVER: start at the extinct volcano go down around the tribal settlement and then
    YOU:
    ```
    It stops at "…and then", in the middle of a sentence, because that's exactly where the real follower started talking. Most likely they said they don't have a tribal settlement.

    **How we checked it:** tests on **all 1,061 items** confirm two things:
    - the last line always contains the mention ("the tribal settlement" is really in it)
    - **no** follower word from after the mention ever appears

    **An analogy:** you're playing someone a recording of a phone call to see how *they* would answer. You must stop the recording **right before** the other person answers, or you've given it away.

    **Result:**
    - the program `dialogue.py` plus tests
    - typical conversations are **59 turns** long, and the longest is **481**, which is fine for the models
    - committed as `feat(dialogue): rebuild follower context without leakage`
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
                r"""192 should be answered yes (the landmark is on the followers map)
                43 should be answered no (33 missing landmarks + 10 old names of renamed landmarks)"""
                f"Probes run once per landmark per map: **{probes.height}** in total, "
                f"**{(probes['expected'] == 'yes').sum()}** should be answered yes and "
                f"**{(probes['expected'] == 'no').sum()}** no."
            ),
        ]
    )


@app.cell
def _():
    # from presup_maptask.runner import pilot_items

    # _pilot = pilot_items(items)
    # mo.md(
    #     f"""
    # ## Step 14: the runner

    # Every answer is written to disk immediately, so an interrupted cluster job resumes
    # where it stopped. Requests per model:

    # | run | items | replies (full + target) | probes | total |
    # |---|---|---|---|---|
    # | pilot | {_pilot.height} | {_pilot.height * 2} | {probes.height} | **{_pilot.height * 2 + probes.height}** |
    # | full | {items.height} | {items.height * 2} | {probes.height} | **{items.height * 2 + probes.height}** |

    # Next: run these on the cluster with three models, score the answers, and compare
    # them with what the human followers actually said.
    # """
    # )
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
