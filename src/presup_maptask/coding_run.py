"""Run the automatic coder over a table of replies, resumably, into JSONL."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import tomllib
from pathlib import Path

import polars as pl

from presup_maptask.coder import CODER_VERSION, coder_prompt, parse_code

FINAL_MARKER = "<|channel|>final<|message|>"
_SPECIAL = re.compile(r"<\|[a-z_]+\|>")
_DATE_LINE = re.compile(r"Current date: \d{4}-\d{2}-\d{2}")


def final_text(raw: str) -> str:
    """Keep only the final answer of a harmony-format reply, without special tokens."""
    return _SPECIAL.sub("", raw.rsplit(FINAL_MARKER, 1)[-1]).strip()


def pin_date(text: str, date: str | None) -> str:
    """Replace the date the chat template stamps into the prompt, so prompts never change."""
    return _DATE_LINE.sub(f"Current date: {date}", text) if date else text


def sample_input(path: Path) -> pl.DataFrame:
    """A hand-coding sheet (semicolon CSV) as coder input: key, landmark, giver_turn, reply."""
    df = pl.read_csv(path, separator=";", infer_schema_length=0)
    return df.select(
        pl.concat_str(pl.lit(f"{path.stem}:"), pl.col("row")).alias("key"),
        pl.col("landmark"),
        pl.col("giver_turn").fill_null(""),
        pl.col("reply").fill_null(""),
    )


def done_keys(path: Path) -> set[str]:
    """Keys already coded; rows with an error or without a code are retried."""
    if not path.exists():
        return set()
    keys = set()
    for line in path.read_text().splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "error" not in rec and rec.get("code") is not None:
            keys.add(rec["key"])
    return keys


def append_record(path: Path, rec: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


class TextBackend:
    def __init__(
        self,
        hf_id,
        revision,
        chat_template_kwargs=None,
        max_new_tokens=512,
        mxfp4_dequantize=False,
        fixed_date=None,
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        extra = {}
        if mxfp4_dequantize:  # unpack 4-bit weights to bf16: no hub kernels needed offline
            from transformers import Mxfp4Config

            extra["quantization_config"] = Mxfp4Config(dequantize=True)
        self.tok = AutoTokenizer.from_pretrained(hf_id, revision=revision)
        self.model = AutoModelForCausalLM.from_pretrained(
            hf_id, revision=revision, dtype="auto", device_map="cuda", **extra
        )
        self.kwargs = dict(chat_template_kwargs or {})
        self.max_new_tokens = max_new_tokens
        self.fixed_date = fixed_date

    def render(self, prompt: str) -> str:
        text = self.tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=False,
            **self.kwargs,
        )
        return pin_date(text, self.fixed_date)

    def __call__(self, prompt: str) -> str:
        inputs = self.tok(self.render(prompt), add_special_tokens=False, return_tensors="pt")
        inputs = inputs.to(self.model.device)
        out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        new = out[0, inputs["input_ids"].shape[1] :]
        return self.tok.decode(new, skip_special_tokens=False)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Code follower replies with rubric v2.")
    p.add_argument("--coder-key", required=True)
    p.add_argument("--config", type=Path, default=Path("configs/coders.toml"))
    p.add_argument("--input", type=Path, default=Path("data/interim/coding/sample1_v2.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("outputs/coder"))
    p.add_argument("--limit", type=int)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)

    rows = sample_input(a.input)
    if a.limit:
        rows = rows.head(a.limit)
    out = a.out_dir / a.coder_key / f"{a.input.stem}_{CODER_VERSION}.jsonl"
    done = done_keys(out)
    todo = [r for r in rows.iter_rows(named=True) if r["key"] not in done]
    print(f"{len(rows)} items, {len(done)} done, {len(todo)} to code -> {out}")
    if a.dry_run:
        if todo:
            r = todo[0]
            print(coder_prompt(r["landmark"], r["giver_turn"], r["reply"]))
        return

    cfg = tomllib.loads(a.config.read_text())[a.coder_key]
    t0 = time.time()
    print("loading", cfg["hf_id"], cfg["revision"], flush=True)
    backend = TextBackend(
        cfg["hf_id"],
        cfg["revision"],
        cfg.get("chat_template_kwargs"),
        cfg["max_new_tokens"],
        cfg.get("mxfp4_dequantize", False),
        cfg.get("fixed_date"),
    )
    print(f"loaded in {time.time() - t0:.0f}s", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(todo, 1):
        prompt = coder_prompt(r["landmark"], r["giver_turn"], r["reply"])
        if i == 1:
            print("--- rendered prompt head ---\n" + backend.render(prompt)[:400], flush=True)
        t = time.time()
        rec = {"key": r["key"], "coder": a.coder_key, "coder_version": CODER_VERSION}
        try:
            raw = backend(prompt)
            final = final_text(raw)
            code = parse_code(final)
            rec |= {"code": code.value if code else None, "final": final, "raw": raw}
        except Exception as e:
            rec["error"] = repr(e)
        rec["seconds"] = round(time.time() - t, 2)
        append_record(out, rec)
        if i <= 5 or i % 25 == 0:
            print(
                f"[{i}/{len(todo)}] {r['key']} -> {rec.get('code')} ({rec['seconds']}s)", flush=True
            )
    print(f"done in {time.time() - t0:.0f}s")
