"""Skill mode: Claude reads the threads, Pain Miner does everything that must be exact.

    painminer collect "topic" --out DIR    fetch threads, no AI, write claude/batch-*.md
    (Claude reads each batch and appends to claude/pains.jsonl)
    painminer build DIR                    verify quotes, cluster, rank, render

No API key is needed: the Claude session that runs these commands is the model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from painminer.llm_host import HOST_DIR, HOST_FILE, HostLLM, load_host_extractions
from painminer.models import Item
from painminer.pipeline.runner import STAGES, Runner, RunOptions
from painminer.prompts import load_prompt
from painminer.run_io import RunData, load_run, read_items
from painminer.textutil import truncate

BATCH_SIZE = 25
MAX_ITEM_CHARS = 2_500
REBUILD_FROM = "extract"

OUTPUT_FORMAT = """
## Output format (skill mode)

Append one JSON object per line to `claude/pains.jsonl` for EVERY item you read, including items
with nothing to extract (use empty lists). Use the item's `item_id` exactly as written in the batch.

{"item_id": "hackernews:123", "pains": [{"pain": "...", "quote": "...", "category": "pricing",
"products_mentioned": ["Asana"], "severity": 3, "wish": null, "willingness_to_pay_signal": false,
"switching_signal": false, "user_type": "agency"}], "praise": [{"product": "Linear",
"quote": "..."}], "switches": [{"from_product": "Asana", "to_product": "Linear",
"status": "switched", "quote": "..."}]}

Copy every quote character for character. `painminer build` checks each one against the source and
drops any that do not match.
"""


def instructions() -> str:
    text = load_prompt("extract").text
    return text.split("\n", 1)[1] if text.startswith("# version") else text


def _render_item(it: Item) -> str:
    kind = "post" if it.kind == "post" else "comment"
    head = f"### item_id: {it.id}  [{kind} in {it.display_community}]"
    return f"{head}\n{truncate(it.text, MAX_ITEM_CHARS)}"


def write_batches(
    run_dir: Path, topic: str, items: list[Item], size: int = BATCH_SIZE
) -> list[Path]:
    folder = run_dir / HOST_DIR
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("batch-*.md"):
        old.unlink()
    (folder / "INSTRUCTIONS.md").write_text(
        f"# Extract pain points\n\nResearch topic: {topic}\n\n{instructions()}\n{OUTPUT_FORMAT}",
        encoding="utf-8",
    )
    paths = []
    total = max(1, -(-len(items) // size))
    for n, start in enumerate(range(0, len(items), size), 1):
        chunk = items[start : start + size]
        body = "\n\n".join(_render_item(it) for it in chunk)
        path = folder / f"batch-{n:03d}.md"
        path.write_text(
            f"# Batch {n} of {total} · topic: {topic}\n\n"
            f"Follow claude/INSTRUCTIONS.md. Append one line per item to claude/{HOST_FILE}.\n\n"
            f"{body}\n",
            encoding="utf-8",
        )
        paths.append(path)
    return paths


async def collect_for_host(runner: Runner, opts: RunOptions) -> tuple[list[Item], list[Path]]:
    runner.init_meta(opts)
    plan = await runner.stage_discover(opts, None)
    items = await runner.stage_collect(opts, plan)
    relevance = await runner.stage_filter(opts, items)
    runner.save_meta()
    todo = [it for it in items if it.id in relevance]
    return todo, write_batches(runner.dir, opts.topic, todo)


def coverage(run_dir: Path) -> dict[str, Any]:
    """How many collected items Claude has answered so far."""
    rd_items = read_items(run_dir / "data" / "raw.jsonl")
    ext, problems = load_host_extractions(run_dir)
    batches = sorted((run_dir / HOST_DIR).glob("batch-*.md"))
    asked = set()
    for b in batches:
        for line in b.read_text(encoding="utf-8").splitlines():
            if line.startswith("### item_id: "):
                asked.add(line.split("### item_id: ", 1)[1].split()[0])
    done = asked & set(ext)
    return {
        "items": len(rd_items),
        "asked": len(asked),
        "answered": len(done),
        "missing": sorted(asked - set(ext)),
        "pains": sum(len(e.get("pains") or []) for e in ext.values()),
        "problems": problems,
        "batches": len(batches),
    }


def reset_for_rebuild(runner: Runner) -> None:
    assert runner.meta is not None
    start = STAGES.index(REBUILD_FROM)
    for stage in STAGES[start:]:
        runner.meta.stages[stage] = "pending"
    runner.save_meta()


async def build_from_host(runner: Runner, opts: RunOptions) -> RunData:
    assert isinstance(runner.llm, HostLLM)
    runner.init_meta(opts)
    reset_for_rebuild(runner)
    assert runner.meta is not None
    rd = await runner.run(opts)
    runner.meta = rd.meta
    rd.meta.params["llm"] = "host"
    rd.meta.params["host_extraction"] = {
        "items_by_claude": runner.llm.covered,
        "items_rule_based": runner.llm.fallback,
    }
    runner.save_meta()
    return load_run(runner.dir)
