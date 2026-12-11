"""`painminer ask`: question answering over a finished run, with cited, verified quotes."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from painminer import schemas
from painminer.commands._common import evidence_rows, render_evidence, retrieve
from painminer.llm import LLMClient, LLMRequest
from painminer.prompts import load_prompt
from painminer.run_io import RunData


@dataclass
class Answer:
    question: str
    answer: str
    citations: list[dict[str, Any]] = field(default_factory=list)


async def ask(rd: RunData, question: str, llm: LLMClient, model: str, k: int = 40) -> Answer:
    rows = evidence_rows(retrieve(rd, question, k), rd)
    themes = "\n".join(f"- {t.name} ({t.count} mentions): {t.summary}" for t in rd.themes)
    req = LLMRequest(
        stage="ask",
        task="ask",
        model=model,
        system=load_prompt("ask").text,
        user=(
            f"Topic: {rd.meta.topic}\n\nQuestion: {question}\n\nThemes:\n{themes}\n\n"
            f"Evidence:\n{render_evidence(rows)}"
        ),
        schema=schemas.ASK,
        max_tokens=3_000,
        effort="medium",
        expected_output_tokens=800,
        payload={"question": question, "evidence": rows},
    )
    res = await llm.run_one(req)
    if not res.ok or res.data is None:
        raise RuntimeError(f"Could not answer: {res.error}")
    by_n = {r["n"]: r for r in rows}
    cited = [by_n[int(n)] for n in res.data.get("cited", []) if int(n) in by_n]
    ans = Answer(question=question, answer=str(res.data.get("answer", "")), citations=cited)
    with (rd.data / "asks.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "at": datetime.now(UTC).isoformat(timespec="seconds"),
                    "question": question,
                    "answer": ans.answer,
                    "citations": [c["id"] for c in cited],
                }
            )
            + "\n"
        )
    return ans
