from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from painminer import __version__
from painminer.cli import app

runner = CliRunner()
COMMANDS = [
    "init",
    "run",
    "resume",
    "compare",
    "ask",
    "personas",
    "ideas",
    "watch",
    "export",
    "config",
]


def test_version() -> None:
    res = runner.invoke(app, ["--version"])
    assert res.exit_code == 0 and __version__ in res.output


@pytest.mark.parametrize("cmd", COMMANDS)
def test_help_for_every_command(cmd: str) -> None:
    res = runner.invoke(app, [cmd, "--help"])
    assert res.exit_code == 0, res.output
    assert "Usage" in res.output


def test_top_level_help_lists_commands() -> None:
    res = runner.invoke(app, ["--help"])
    assert res.exit_code == 0
    for cmd in COMMANDS:
        assert cmd in res.output


def test_run_without_keys_explains_setup(tmp_path: Path) -> None:
    res = runner.invoke(app, ["run", "crm tools", "--yes", "--out", str(tmp_path / "x")])
    assert res.exit_code != 0
    assert "painminer init" in res.output or "--offline" in res.output


def test_offline_run_then_followups(tmp_path: Path) -> None:
    out = tmp_path / "run"
    res = runner.invoke(
        app,
        [
            "run",
            "project management tools",
            "--offline",
            "--yes",
            "--threads",
            "40",
            "--out",
            str(out),
        ],
    )
    assert res.exit_code == 0, res.output
    assert (out / "report.md").exists() and (out / "dashboard.html").exists()
    res = runner.invoke(app, ["ask", str(out), "Why do people leave?", "--offline"])
    assert res.exit_code == 0, res.output
    res = runner.invoke(app, ["export", str(out), "--format", "json"])
    assert res.exit_code == 0, res.output
    res = runner.invoke(app, ["resume", str(out)])
    assert res.exit_code == 0, res.output


def test_dry_run_prints_estimate(tmp_path: Path) -> None:
    res = runner.invoke(
        app,
        [
            "run",
            "project management tools",
            "--offline",
            "--dry-run",
            "--threads",
            "40",
            "--out",
            str(tmp_path / "x"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert "$" in res.output
    assert not (tmp_path / "x" / "report.md").exists()
