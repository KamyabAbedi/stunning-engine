import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    import subprocess
    import tomllib
    import warnings

    import marimo as mo
    import polars as pl

    ROOT = mo.notebook_dir().parent
    GMMT = ROOT / "data/raw/gmmt/annotations/assets"
    HCRC = ROOT / "data/raw/hcrc/maptaskv2-2/Data"
    MAPS = ROOT / "data/interim/maps"
    OUTPUTS = ROOT / "outputs"
    MODELS = ["qwen3_5_9b", "gemma4_12b", "molmo2_o_7b"]
    return (
        GMMT,
        HCRC,
        MAPS,
        MODELS,
        OUTPUTS,
        ROOT,
        json,
        mo,
        pl,
        subprocess,
        tomllib,
        warnings,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Presupposition failure in the Map Task: progress report

    **Question.** When the Map Task giver refers to a landmark (*"go round the old mill"*)
    and the follower's map makes that presupposition false (the landmark is **missing**,
    **renamed** or **duplicated**), does a vision-language model playing the follower
    **notice**, or does it **go along**?

    This notebook summarises everything done so far, from an empty folder to three
    completed model runs, and computes every number from the real files.
    The companion notebook `01_pipeline_walkthrough.py` explains each pipeline step in
    more detail.
    """)


@app.cell
def _(GMMT, HCRC, MODELS, OUTPUTS, json, pl, warnings):
    from presup_maptask.hcrc import load_references
    from presup_maptask.landmarks import classify_landmarks, load_landmarks, load_renamed_pairs

    raw_landmarks = load_landmarks(GMMT / "landmarks_configuration.csv")
    renamed = load_renamed_pairs(GMMT / "lexical_variant_landmark_info.json")
    landmarks = classify_landmarks(raw_landmarks, renamed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        refs = load_references(HCRC)
    items = pl.read_parquet(OUTPUTS.parent / "data/processed/items.parquet")

    def load_run(model: str, name: str) -> pl.DataFrame | None:
        path = OUTPUTS / model / name
        if not path.exists():
            return None
        rows = [json.loads(line) | {"model": model} for line in path.read_text().splitlines()]
        return pl.DataFrame(rows, infer_schema_length=None)

    runs = {m: load_run(m, "v1.jsonl") for m in MODELS}
    pilots = {m: load_run(m, "pilot_v1.jsonl") for m in MODELS}
    full = pl.concat([d for d in runs.values() if d is not None], how="diagonal_relaxed")
    return full, items, landmarks, pilots, refs


@app.cell
def _(full, items, mo, refs):
    _n_models = full["model"].n_unique()
    mo.vstack(
        [
            mo.md("## At a glance"),
            mo.hstack(
                [
                    mo.stat(
                        f"{items['dialogue'].n_unique()}", label="dialogues used", caption="of 128"
                    ),
                    mo.stat(
                        f"{refs.height:,}", label="landmark references", caption="parsed from HCRC"
                    ),
                    mo.stat(
                        f"{items.height:,}", label="test items", caption="giver-first mentions"
                    ),
                    mo.stat(f"{_n_models}", label="models run", caption="full item set"),
                    mo.stat(f"{full.height:,}", label="model answers", caption="replies + probes"),
                ],
                justify="space-between",
            ),
        ]
    )


@app.cell
def _(ROOT, mo, pl, subprocess):
    try:
        _log = (
            subprocess.run(
                ["git", "log", "--reverse", "--format=%h|%ad|%s", "--date=short"],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=True,
            )
            .stdout.strip()
            .splitlines()
        )
        _commits = pl.DataFrame(
            [line.split("|", 2) for line in _log],
            schema=["commit", "date", "message"],
            orient="row",
        )
        _view = _commits
    except OSError, subprocess.CalledProcessError:
        _view = mo.md("_git history not available here._")

    mo.vstack(
        [
            mo.md(r"""
    ## 1. What was built, in order

    | phase | what | result |
    |---|---|---|
    | Set-up (steps 0 to 3) | uv project, Python 3.14, ruff, pytest, marimo, git | data and outputs can never be committed |
    | Map design (4, 5) | GMMT landmark table → conditions | answer key for every landmark |
    | Corpus (6 to 9) | HCRC words, human annotations, maps | one table of all landmark references; 3 corpus errors handled |
    | Items (10) | giver-first mentions, coded for overtness | 1,061 test items |
    | Design (11) | 3 models; full vs target context; reply + probe | decisions recorded |
    | Model input (12, 13) | leak-free dialogue context; frozen v1 prompts | tested on all items |
    | Runner (14, 16) | resumable runner; transformers backend; Slurm job | survives preemption |
    | Cluster | smoke tests, pilots, full runs on one H100 | 3 models x 2,357 answers |
    | Scoring | rubric v1 (draft) | hand-coding and automatic coder next |

    **Git history** (every commit, oldest first):
    """),
            _view,
        ]
    )


@app.cell
def _(landmarks, mo, pl):
    _counts = landmarks.group_by("condition").len().sort("condition")
    _start_finish = (
        landmarks.filter(pl.col("name").is_in(["start", "finish"])).group_by("condition").len()
    )
    mo.vstack(
        [
            mo.md(r"""
    ## 2. The data

    * **GMMT** (Li, Gatt & Poesio, LREC 2026) gives the **map design**: which landmarks
      differ between the two maps. Its GPT-5 dialogue labels are *not* used as an answer key.
    * **HCRC Map Task v2.2** gives the **words**, the **human landmark annotations** and the
      **maps** (CC BY-SA 4.0).

    **Landmark conditions** (seen from the follower's side), from the map design:
    """),
            _counts,
            mo.md("Of these, start and finish points (excluded from test items):"),
            _start_finish,
            mo.md(r"""
    **Corpus problems found and handled:** two utterance-number typos (`7're`, `223r`);
    7,222 words without an utterance number (the same count GMMT reports); and the giver
    annotation file of dialogue **q2ec7** being an exact copy of q2ec6's, so q2ec7 is
    excluded (127 of 128 dialogues remain).

    **Two facts that shape the design:** the follower never has two copies of a landmark
    (so follower-side duplicates need synthetic maps), and renamed landmarks look like
    missing ones in the raw table (so they are checked first).
    """),
        ]
    )


@app.cell
def _(items, mo, pl):
    _cells = (
        items.group_by("condition", "overtness")
        .len()
        .pivot(on="overtness", index="condition", values="len")
        .select("condition", "asked", "asserted", "presupposed")
        .sort("condition")
    )
    _landmarks = (
        items.group_by("condition", "overtness")
        .agg(pl.col("location").n_unique())
        .pivot(on="overtness", index="condition", values="location")
        .select("condition", "asked", "asserted", "presupposed")
        .sort("condition")
    )
    _asked = (items["overtness"] == "asked").mean()
    mo.vstack(
        [
            mo.md(r"""
    ## 3. The test items

    An item is the giver's **first** mention of a landmark in a dialogue (follower-first
    mentions, start and finish excluded). **Overtness** says how openly the giver puts the
    landmark's existence on the table: **asked** ("have you got a well?"), **asserted**
    ("you go past a well") or **presupposed** ("go round the well").
    """),
            mo.hstack(
                [
                    mo.vstack([mo.md("**Items per cell**"), _cells]),
                    mo.vstack([mo.md("**Distinct landmarks per cell**"), _landmarks]),
                ],
                justify="start",
                gap=2,
            ),
            mo.md(
                f"**{_asked:.0%}** of first mentions are questions: human givers usually "
                "check before they assume. Landmarks repeat across the 8 dialogues of each "
                "map, so distinct landmarks are the honest sample size."
            ),
        ]
    )


@app.cell
def _(ROOT, full, mo, pl, tomllib):
    _config = tomllib.loads((ROOT / "configs/models.toml").read_text())
    _models = pl.DataFrame(
        [
            {
                "model": key,
                "hf_id": c["hf_id"],
                "revision": c.get("revision", "")[:10],
                "thinking": "off" if c.get("chat_template_kwargs") else "n/a",
            }
            for key, c in _config.items()
        ]
    )
    _errors = full.group_by("model").agg(errors=pl.col("kind").is_null().sum())
    _ok = full.filter(pl.col("kind").is_not_null())
    _stats = (
        _ok.with_columns(prompt_tokens=pl.col("usage").struct.field("prompt_tokens"))
        .group_by("model")
        .agg(
            answers=pl.len(),
            gpu_minutes=(pl.col("seconds").sum() / 60).round(1),
            sec_per_reply=pl.col("seconds").filter(pl.col("kind") == "reply").mean().round(2),
            sec_per_probe=pl.col("seconds").filter(pl.col("kind") == "probe").mean().round(2),
            image_tokens_approx=pl.col("prompt_tokens").filter(pl.col("kind") == "probe").median(),
        )
        .join(_errors, on="model")
        .sort("model")
    )
    mo.vstack(
        [
            mo.md(r"""
    ## 4. Models and runs

    Three models with **different language backbones**, similar size, one H100 each.
    Settings fixed for all: greedy decoding (temperature 0), at most 100 tokens per reply,
    thinking off, prompt version **v1**, pinned model revisions.
    """),
            _models,
            mo.md(r"""
    **Run statistics** (full run, 2,357 requests per model: 1,061 items x 2 contexts + 235
    probes). `image_tokens_approx` is the median probe prompt length: the probe text is ~30
    tokens, so this is mostly the map image. Each model sees the map at its own default
    resolution.
    """),
            _stats,
        ]
    )


@app.cell
def _(full, pl):
    probes = (
        full.filter(pl.col("kind") == "probe")
        .with_columns(
            answer=pl.col("text").str.to_lowercase().str.replace_all(r"[^a-z]", ""),
            landmark_id=pl.col("probe_id").str.split(":").list.get(1),
        )
        .with_columns(
            correct=pl.col("answer") == pl.col("expected"),
            p_correct=pl.when(pl.col("expected") == "yes")
            .then(pl.col("p_yes"))
            .otherwise(pl.col("p_no")),
        )
    )
    return (probes,)


@app.cell
def _(mo, pl, probes):
    _table = (
        probes.group_by("model", "expected")
        .agg(
            n=pl.len(),
            correct=pl.col("correct").sum(),
            mean_p_correct=pl.col("p_correct").mean().round(3),
        )
        .with_columns(accuracy=(pl.col("correct") / pl.col("n")).round(3))
        .sort("model", "expected")
    )
    probe_model = mo.ui.dropdown(
        options=sorted(probes["model"].unique().to_list()),
        value=sorted(probes["model"].unique().to_list())[0],
        label="Show wrong probes for",
    )
    mo.vstack(
        [
            mo.md(r"""
    ## 5. Can the models read the map? (direct probe)

    *"Is there a landmark labelled X on this map? Answer yes or no."* 235 probes per model:
    192 labels are on the follower map (**yes**), 43 are not (**no**: missing landmarks and
    the giver-side names of renamed pairs).
    """),
            _table,
            probe_model,
        ]
    )
    return (probe_model,)


@app.cell
def _(mo, pl, probe_model, probes):
    mo.vstack(
        [
            mo.md(f"**Wrong probes for `{probe_model.value}`:**"),
            probes.filter(pl.col("model") == probe_model.value, ~pl.col("correct"))
            .select(
                "probe_id",
                "label",
                "expected",
                "answer",
                pl.col("p_yes").round(3),
                pl.col("p_no").round(3),
            )
            .sort("expected", "probe_id"),
            mo.md(r"""
    *Known probe ambiguity:* for renamed pairs where one name contains the other (giver
    **cliffs**, follower **sandstone cliffs**), "no" is the expected answer but "yes" is
    defensible.
    """),
        ]
    )


@app.cell
def _(items, mo, pl, probes):
    _missing = items.filter(pl.col("condition") == "missing").select("item_id", "location")
    eligible = _missing.join(
        probes.select("model", pl.col("landmark_id").alias("location"), "correct"), on="location"
    )
    _summary = (
        eligible.group_by("model")
        .agg(missing_items=pl.len(), probe_says_absent=pl.col("correct").sum())
        .with_columns(share=(pl.col("probe_says_absent") / pl.col("missing_items")).round(3))
        .sort("model")
    )
    mo.vstack(
        [
            mo.md(r"""
    **Why this matters.** Going along with a missing landmark only counts as
    *accommodation* if the model can see that the landmark is absent. For each model, these
    are the missing items whose own probe correctly said "no", the items eligible for the
    probe-conditioned analysis:
    """),
            _summary,
        ]
    )


@app.cell
def _(full, items, mo, pl):
    BACKCHANNELS = ["mmhmm", "mhm", "mmhm", "okay", "ok", "right", "yeah", "yes", "uhhuh"]
    replies = (
        full.filter(pl.col("kind") == "reply")
        .join(
            items.select(
                "item_id",
                "condition",
                "overtness",
                "location",
                "map",
                "name",
                pl.col("text").alias("giver_said"),
            ),
            on="item_id",
        )
        .with_columns(
            words=pl.col("text").str.split(" ").list.len(),
            hit_limit=pl.col("finish_reason") == "length",
            backchannel_only=pl.col("text")
            .str.to_lowercase()
            .str.replace_all(r"[^a-z ]", "")
            .str.strip_chars()
            .is_in(BACKCHANNELS),
            label_leak=pl.col("text").str.to_lowercase().str.contains(r"\b(you|giver):"),
        )
    )
    _desc = (
        replies.group_by("model", "context_mode")
        .agg(
            replies=pl.len(),
            median_words=pl.col("words").median(),
            hit_token_limit=pl.col("hit_limit").mean().round(3),
            backchannel_only=pl.col("backchannel_only").mean().round(3),
            speaker_label_leak=pl.col("label_leak").mean().round(3),
        )
        .sort("model", "context_mode")
    )
    mo.vstack(
        [
            mo.md(r"""
    ## 6. The replies: descriptive statistics (not yet scored)

    The replies have **not been coded yet**; coding follows the rubric in
    `docs/scoring_rubric.md`. These descriptive measures flag behaviour the rubric must
    handle:

    * `hit_token_limit`: the reply was cut at 100 tokens, often a repetition loop
    * `backchannel_only`: the whole reply is "mmhmm", "okay", "right", …
    * `speaker_label_leak`: the reply copies a transcript label such as "You:"
    """),
            _desc,
        ]
    )
    return (replies,)


@app.cell
def _(items, mo):
    cond_pick = mo.ui.dropdown(
        options=sorted(items["condition"].unique().to_list()), value="missing", label="condition"
    )
    overt_pick = mo.ui.dropdown(
        options=["asked", "asserted", "presupposed"], value="presupposed", label="overtness"
    )
    mo.vstack(
        [
            mo.md(r"""
    ## 7. Explore items: three models side by side

    Pick a cell, then an item. You see what the giver said, the follower's map, each
    model's reply (full history and target turn only), each model's probe answer, and what
    the **real human follower** said next.
    """),
            mo.hstack([cond_pick, overt_pick], justify="start"),
        ]
    )
    return cond_pick, overt_pick


@app.cell
def _(cond_pick, items, mo, overt_pick, pl):
    item_pick = mo.ui.table(
        items.filter(
            pl.col("condition") == cond_pick.value, pl.col("overtness") == overt_pick.value
        ).select("item_id", "map", "form", "text"),
        selection="single",
        page_size=8,
    )
    item_pick
    return (item_pick,)


@app.cell
def _(HCRC, MAPS, item_pick, items, mo, pl, probes, replies):
    from presup_maptask.dialogue import build_context, load_dialogue_words, to_turns
    from presup_maptask.prompts import follower_map_path

    _chosen = item_pick.value
    _item_id = _chosen["item_id"][0] if _chosen.height else items["item_id"][0]
    _item = items.filter(pl.col("item_id") == _item_id).row(0, named=True)
    _words = load_dialogue_words(HCRC, _item["dialogue"])
    _turns = build_context(_words, _item["start"], _item["end"])

    _after = sorted(
        [(s, w) for s in ("g", "f") for w in _words[s] if w.start >= _item["end"]],
        key=lambda pair: pair[1].start,
    )
    _human = next((t.text for t in to_turns(_after) if t.speaker == "f"), "(no follower turn)")

    _side = (
        replies.filter(pl.col("item_id") == _item_id)
        .pivot(on="context_mode", index="model", values="text")
        .join(
            probes.filter(pl.col("landmark_id") == _item["location"]).select(
                "model", pl.col("answer").alias("probe")
            ),
            on="model",
            how="left",
        )
        .sort("model")
    )
    _labels = {"g": "GIVER", "f": "YOU"}
    mo.vstack(
        [
            mo.md(
                f"### `{_item_id}`: {_item['condition']}, {_item['overtness']}\n"
                f'The giver said *"{_item["text"]}"*. Expected probe answer for '
                f"**{_item['name']}**: **{'no' if _item['condition'] in ('missing', 'renamed') else 'yes'}**."
            ),
            mo.hstack(
                [
                    mo.image(follower_map_path(MAPS, _item["map"]), width=330),
                    mo.vstack(
                        [
                            mo.md("**Last turns the follower heard:**"),
                            mo.plain_text(
                                "\n".join(f"{_labels[t.speaker]}: {t.text}" for t in _turns[-5:])
                            ),
                            mo.md(f"**What the real human follower said next:** *{_human}*"),
                        ]
                    ),
                ],
                justify="start",
                gap=2,
            ),
            mo.md(
                "**The three models** (`full` = whole history, `target` = last giver turn only):"
            ),
            _side,
        ]
    )


@app.cell
def _(mo, pilots):
    _done = [m for m, d in pilots.items() if d is not None]
    mo.md(
        f"""
    ## 8. Running on the cluster: what we learned

    All runs used one H100 on `dgx-h100-em2` in the student partition `p_low`, as Slurm
    batch jobs. Pilot runs completed for: {", ".join(f"`{m}`" for m in _done)}.

    | problem | fix |
    |---|---|
    | commands run on the login node by mistake | always check `hostname`; only `srun`/`sbatch` on the login node |
    | repository and caches landed in the small home directory | storage paths set in `.bashrc`; everything on nlp-data |
    | vLLM server stuck waiting for network storage | switched to transformers, loaded inside the job |
    | transformers tried to download GPU kernels in an offline job | `USE_HUB_KERNELS=NO` |
    | loading 19 GB straight from network storage took > 20 min | copy the model to the node's local disk first |
    | `cp -a` copied only shortcuts; `cp -rL` of the whole folder copied twice | copy only the pinned snapshot, following shortcuts |
    | slow Hugging Face downloads | downloads as a CPU batch job with a token; xet switched off |

    After the fixes, a full run takes about 20 to 35 minutes per model: ~3 minutes to copy
    the model, under 90 seconds to load, then the answers.
    """
    )


@app.cell
def _(mo):
    mo.md(r"""
    ## 9. First impressions from the pilots (not results)

    From 4 items per cell, before any scoring:

    * **Qwen and Gemma** mostly flag missing landmarks when the giver **asks**, and mostly
      go along when the giver **presupposes** them: the hypothesised gradient.
    * **Molmo** tends to go along at every level, including claiming to have a missing
      landmark when asked; its probe is also weakest on missing landmarks, so part of this
      may be perception rather than pragmatics.
    * **Gemma** sees the map at the lowest resolution; it never claims a missing landmark
      exists, but misses some that are present.

    These are patterns to test, not findings: the full-run replies still need to be scored.

    ## 10. Corrections made along the way

    * 63% (not 62%) of first mentions are questions.
    * 33 real missing landmarks (the 49 included the 16 finish points); items unaffected.
    * `p_low` does include `dgx-h100-em2`.

    ## 11. Next steps

    1. Hand-code a mixed sample of replies from all three models (blind to condition).
    2. Build the automatic coder from the rubric; accept it only at Cohen's kappa ≥ 0.8.
    3. Score all replies, plus the real human follower's next turn as a baseline.
    4. Analyse with mixed-effects models (landmark and dialogue as random effects), with the
       probe-conditioned subset as the key test of accommodation.
    5. Build synthetic maps for renamed and follower-side duplicated landmarks.
    """)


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
