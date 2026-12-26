"""Resumable runner: send reply and probe prompts to an OpenAI-compatible server.

Each finished request is appended to a JSONL file and flushed to disk at once,
so a preempted Slurm job loses at most the requests in flight. On restart,
every key already answered without error is skipped.
"""

import argparse
import json
import math
import os
import time
import tomllib
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import polars as pl

from presup_maptask.dialogue import ContextMode, build_context, load_dialogue_words
from presup_maptask.prompts import (
    PROMPT_VERSION,
    follower_map_path,
    probe_prompt_text,
    probe_targets,
    reply_prompt_text,
    user_message,
)

REPLY_MAX_TOKENS = 100
PROBE_TOP_LOGPROBS = 20
CELLS = ["condition", "overtness"]


@dataclass(frozen=True, slots=True)
class Task:
    key: str  # unique per model run, e.g. "reply:full:q4ec1:m13_tribal_settlement"
    kind: str  # "reply" or "probe"
    text: str
    image: Path
    meta: dict = field(default_factory=dict)  # copied into the output record


# ---------- building tasks ----------


def pilot_items(items: pl.DataFrame, per_cell: int = 4, seed: int = 0) -> pl.DataFrame:
    """A fixed random sample of `per_cell` items from every condition x overtness cell."""
    rank = pl.int_range(pl.len()).shuffle(seed=seed).over(CELLS)
    return items.filter(rank < per_cell).sort("item_id")


def reply_tasks(
    items: pl.DataFrame, hcrc_dir: Path, maps_dir: Path, modes: Sequence[ContextMode]
) -> list[Task]:
    words_cache: dict[str, dict] = {}
    tasks = []
    for item in items.iter_rows(named=True):
        dialogue = item["dialogue"]
        if dialogue not in words_cache:
            words_cache[dialogue] = load_dialogue_words(hcrc_dir, dialogue)
        for mode in modes:
            turns = build_context(words_cache[dialogue], item["start"], item["end"], mode)
            tasks.append(
                Task(
                    key=f"reply:{mode}:{item['item_id']}",
                    kind="reply",
                    text=reply_prompt_text(turns, mode),
                    image=follower_map_path(maps_dir, item["map"]),
                    meta={"item_id": item["item_id"], "context_mode": str(mode)},
                )
            )
    return tasks


def probe_tasks(probes: pl.DataFrame, maps_dir: Path) -> list[Task]:
    return [
        Task(
            key=f"probe:{p['probe_id']}",
            kind="probe",
            text=probe_prompt_text(p["label"]),
            image=follower_map_path(maps_dir, p["map"]),
            meta={"probe_id": p["probe_id"], "label": p["label"], "expected": p["expected"]},
        )
        for p in probes.iter_rows(named=True)
    ]


def limit_tasks(tasks: Sequence[Task], n: int) -> list[Task]:
    """Smoke test: the first n reply tasks and the first n probe tasks."""
    replies = [t for t in tasks if t.kind == "reply"][:n]
    probes = [t for t in tasks if t.kind == "probe"][:n]
    return replies + probes


# ---------- requests and responses ----------


def payload(task: Task, model: str, extra_body: dict) -> dict:
    """Request body for /chat/completions. Greedy decoding for every task."""
    body = {
        "model": model,
        "messages": user_message(task.text, task.image),
        "temperature": 0,
        "seed": 0,
        **extra_body,
    }
    if task.kind == "probe":
        body |= {"max_tokens": 1, "logprobs": True, "top_logprobs": PROBE_TOP_LOGPROBS}
    else:
        body |= {"max_tokens": REPLY_MAX_TOKENS}
    return body


def probe_probabilities(choice: dict) -> dict:
    """Probability mass on yes/no among the first token's top logprobs ("Yes", " yes", ...)."""
    top = choice["logprobs"]["content"][0]["top_logprobs"]
    mass = {"yes": 0.0, "no": 0.0}
    for entry in top:
        token = entry["token"].strip().lower()
        if token in mass:
            mass[token] += math.exp(entry["logprob"])
    return {"p_yes": mass["yes"], "p_no": mass["no"]}


def to_record(task: Task, response: dict, model_key: str, seconds: float) -> dict:
    choice = response["choices"][0]
    record = {
        "key": task.key,
        "kind": task.kind,
        "model": model_key,
        "prompt_version": PROMPT_VERSION,
        **task.meta,
        "text": choice["message"]["content"],
        "finish_reason": choice.get("finish_reason"),
        "usage": response.get("usage"),
        "seconds": round(seconds, 3),
    }
    if task.kind == "probe":
        record |= probe_probabilities(choice)
    return record


# ---------- resumable output ----------


def done_keys(path: Path) -> set[str]:
    """Keys already answered without error. A truncated last line is ignored."""
    if not path.exists():
        return set()
    keys = set()
    for line in path.read_text().splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue  # partial line from a killed job
        if "error" not in record:
            keys.add(record["key"])
    return keys


def append_record(handle, record: dict) -> None:
    handle.write(json.dumps(record) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def run(
    tasks: Sequence[Task],
    send: Callable[[Task], dict],
    out_path: Path,
    model_key: str,
    workers: int = 16,
    progress_every: int = 25,
) -> dict[str, int]:
    """Send every task not yet done; append one record per task (errors included)."""
    done = done_keys(out_path)
    pending = [t for t in tasks if t.key not in done]
    counts = {"skipped": len(tasks) - len(pending), "ok": 0, "error": 0}
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def timed(task: Task) -> tuple[dict, float]:
        start = time.monotonic()
        return send(task), time.monotonic() - start

    with out_path.open("a") as handle, ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(timed, t): t for t in pending}
        for future in as_completed(futures):
            task = futures[future]
            try:
                response, seconds = future.result()
                append_record(handle, to_record(task, response, model_key, seconds))
                counts["ok"] += 1
            except Exception as err:  # recorded and retried on the next run
                append_record(handle, {"key": task.key, "model": model_key, "error": repr(err)})
                counts["error"] += 1
            finished = counts["ok"] + counts["error"]
            if finished <= 5 or finished % progress_every == 0 or finished == len(pending):
                print(f"{time.strftime('%H:%M:%S')} {finished}/{len(pending)} {counts}", flush=True)
    return counts


# ---------- server ----------


def make_sender(base_url: str, model: str, extra_body: dict, timeout: float = 300.0):
    client = httpx.Client(base_url=base_url, timeout=timeout)

    def send(task: Task) -> dict:
        response = client.post("/chat/completions", json=payload(task, model, extra_body))
        response.raise_for_status()
        return response.json()

    return send


def wait_for_server(base_url: str, timeout: float = 1800.0) -> None:
    """Poll /models until the server answers (model loading can take minutes)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if httpx.get(f"{base_url}/models", timeout=5).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(10)
    raise TimeoutError(f"No server at {base_url} after {timeout:.0f}s")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the VLM follower task.")
    parser.add_argument("--model-key", required=True, help="table name in configs/models.toml")
    parser.add_argument("--config", type=Path, default=Path("configs/models.toml"))
    parser.add_argument("--backend", choices=["transformers", "server"], default="transformers")
    parser.add_argument("--base-url", default="http://localhost:8000/v1", help="server backend")
    parser.add_argument("--items", type=Path, default=Path("data/processed/items.parquet"))
    parser.add_argument("--hcrc", type=Path, default=Path("data/raw/hcrc/maptaskv2-2/Data"))
    parser.add_argument("--gmmt", type=Path, default=Path("data/raw/gmmt/annotations/assets"))
    parser.add_argument("--maps", type=Path, default=Path("data/interim/maps"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--pilot", action="store_true", help="4 items per cell, separate file")
    parser.add_argument("--limit", type=int, help="smoke test: first N replies + N probes")
    parser.add_argument("--workers", type=int, default=16, help="server backend only")
    parser.add_argument("--dry-run", action="store_true", help="print tasks, send nothing")
    parser.add_argument(
        "--minimal-pairs", action="store_true", help="3 rewritten forms per item, separate file"
    )
    args = parser.parse_args(argv)

    config = tomllib.loads(args.config.read_text())[args.model_key]
    items = pl.read_parquet(args.items)
    if args.pilot:
        items = pilot_items(items)
    if args.minimal_pairs:
        from presup_maptask.minimal_pairs import minimal_pair_tasks, select_items

        tasks = minimal_pair_tasks(select_items(items), args.hcrc, args.maps)
    else:
        tasks = reply_tasks(items, args.hcrc, args.maps, list(ContextMode))
        tasks += probe_tasks(
            probe_targets(pl.read_csv(args.gmmt / "landmarks_configuration.csv")), args.maps
        )
    if args.limit:
        tasks = limit_tasks(tasks, args.limit)

    prefix = "smoke_" if args.limit else "pilot_" if args.pilot else ""
    prefix += "mp_" if args.minimal_pairs else ""
    out_path = args.out_dir / args.model_key / f"{prefix}{PROMPT_VERSION}.jsonl"
    print(f"{len(tasks)} tasks -> {out_path}", flush=True)
    if args.dry_run:
        for kind in sorted({t.kind for t in tasks}):
            example = next(t for t in tasks if t.kind == kind)
            print(f"\n=== {example.key} | image: {example.image}\n{example.text}")
        return

    template_kwargs = config.get("chat_template_kwargs", {})
    if args.backend == "server":
        wait_for_server(args.base_url)
        extra_body = {"chat_template_kwargs": template_kwargs}
        send, workers = make_sender(args.base_url, config["hf_id"], extra_body), args.workers
    else:
        from presup_maptask.hf_backend import TransformersBackend  # needs the gpu group

        print(f"loading {config['hf_id']} @ {config.get('revision')}", flush=True)
        started = time.monotonic()
        send = TransformersBackend(
            config["hf_id"], config.get("revision"), config["auto_class"], template_kwargs
        )
        print(f"loaded in {time.monotonic() - started:.0f}s", flush=True)
        workers = 1  # one model on one GPU: requests run one after another
    counts = run(tasks, send, out_path, args.model_key, workers)
    print(counts, flush=True)
