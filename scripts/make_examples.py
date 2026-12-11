"""Regenerate examples/ from the bundled synthetic fixtures. No network, no API key, no cost.

uv run python scripts/make_examples.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOPIC = "project management tools"
COMMON = ["--offline", "--threads", "240", "--yes", "--audience", "small agencies"]
EXAMPLES = {
    "project-management-tools": ["--goal", "idea"],
    "project-management-tools-compete": [
        "--goal",
        "compete",
        "--competitors",
        "ClickUp,Asana",
        "--context",
        "Flowdesk: a client portal with time tracking and invoices for agencies",
    ],
}
DROP = ("raw.jsonl",)  # large and duplicated by the fixtures; regenerate locally if needed


def scrub(out: Path, tmp: Path) -> None:
    """Remove machine-specific paths from the example files."""
    for f in out.rglob("*"):
        if f.is_file() and f.suffix in {".json", ".md", ".html", ".csv"}:
            text = f.read_text(encoding="utf-8")
            clean = text.replace(str(tmp), "reports").replace(str(ROOT), ".")
            if clean != text:
                f.write_text(clean, encoding="utf-8")


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        env = {**os.environ, "PAINMINER_HOME": str(tmp / "home"), "ANTHROPIC_API_KEY": ""}
        for name, args in EXAMPLES.items():
            run_dir = tmp / name
            cmd = [
                sys.executable,
                "-m",
                "painminer",
                "run",
                TOPIC,
                *COMMON,
                *args,
                "--out",
                str(run_dir),
            ]
            subprocess.run(cmd, check=True, env=env, cwd=ROOT, stdout=subprocess.DEVNULL)
            dest = ROOT / "examples" / name
            shutil.rmtree(dest, ignore_errors=True)
            shutil.copytree(run_dir, dest)
            for d in DROP:
                (dest / "data" / d).unlink(missing_ok=True)
            scrub(dest, tmp)
            meta = json.loads((dest / "data" / "run_meta.json").read_text())
            print(
                f"{name}: {meta['stats']['pains_verified']} verified pains, "
                f"{meta['stats']['themes']} themes, goal {meta['context']['goal']}"
            )


if __name__ == "__main__":
    main()
