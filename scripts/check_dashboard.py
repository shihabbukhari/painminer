"""Open dashboard.html files in headless Chromium, fail on console errors, take screenshots.

uv run python scripts/check_dashboard.py reports/<run>/dashboard.html [--shots docs/]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

WIDTHS = {"mobile": (390, 844), "desktop": (1440, 900)}


def check(path: Path, shots: Path | None, prefix: str, tabs: list[str]) -> list[str]:
    problems: list[str] = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for label, (w, h) in WIDTHS.items():
            for scheme in ("light", "dark"):
                page = browser.new_page(viewport={"width": w, "height": h}, color_scheme=scheme)
                errors: list[str] = []
                page.on(
                    "console",
                    lambda m, errors=errors: errors.append(m.text) if m.type == "error" else None,
                )
                page.on("pageerror", lambda e, errors=errors: errors.append(str(e)))
                page.goto(path.resolve().as_uri())
                page.wait_for_function("window.echarts !== undefined", timeout=20000)
                page.wait_for_timeout(800)
                for tab in tabs:
                    btn = page.locator(f'nav.tabs button[data-tab="{tab}"]')
                    if btn.count():
                        btn.first.click()
                        page.wait_for_timeout(1500)
                        overflow = page.evaluate(
                            "document.documentElement.scrollWidth - window.innerWidth"
                        )
                        if overflow > 2:
                            problems.append(
                                f"{label}/{scheme}/{tab}: horizontal overflow {overflow}px"
                            )
                        if (shots and scheme == "light") or (shots and label == "desktop"):
                            shots.mkdir(parents=True, exist_ok=True)
                            page.screenshot(
                                path=str(shots / f"{prefix}{tab}-{label}-{scheme}.png"),
                                full_page=label == "desktop" and tab == "overview",
                            )
                problems += [f"{label}/{scheme}: console error: {e}" for e in errors]
                page.close()
        browser.close()
    return problems


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--shots", type=Path)
    ap.add_argument(
        "--tabs", default="overview,quotes,opps,compete,improve,language,personas,trends"
    )
    args = ap.parse_args()
    bad = []
    for f in args.files:
        prefix = f.parent.name + "-" if len(args.files) > 1 else ""
        probs = check(f, args.shots, prefix, args.tabs.split(","))
        print(f"{f}: {'OK' if not probs else str(len(probs)) + ' problems'}")
        for p in probs:
            print("   ", p)
        bad += probs
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
