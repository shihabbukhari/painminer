"""Capture README screenshots and the demo GIF from the example dashboards.

uv run python scripts/screenshots.py   (needs: uv run playwright install chromium)
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "img"
IDEA = ROOT / "examples" / "project-management-tools" / "dashboard.html"
COMPETE = ROOT / "examples" / "project-management-tools-compete" / "dashboard.html"

# (file, tab, output name, scroll to element id or "")
SHOTS = [
    (IDEA, "overview", "overview", ""),
    (IDEA, "overview", "opportunity-map", "ch-opp"),
    (COMPETE, "compete", "compete", ""),
    (IDEA, "language", "language-bank", ""),
    (IDEA, "personas", "personas", ""),
    (IDEA, "quotes", "quotes", ""),
]


def open_tab(page: Page, path: Path, tab: str) -> None:
    page.goto(path.as_uri())
    page.wait_for_function("window.echarts !== undefined", timeout=20000)
    page.wait_for_timeout(800)
    page.locator(f'nav.tabs button[data-tab="{tab}"]').click()
    page.wait_for_timeout(1500)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frames: list[Path] = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 900}, color_scheme="light")
        for path, tab, name, anchor in SHOTS:
            open_tab(page, path, tab)
            if anchor:
                page.locator(f"#{anchor}").scroll_into_view_if_needed()
                page.evaluate("window.scrollBy(0, 120)")
                page.wait_for_timeout(600)
            target = OUT / f"{name}.png"
            page.screenshot(path=str(target))
            frames.append(target)
        page.close()
        mobile = browser.new_page(viewport={"width": 390, "height": 844}, device_scale_factor=2)
        open_tab(mobile, IDEA, "overview")
        mobile.screenshot(path=str(OUT / "mobile.png"))
        browser.close()
    images = [Image.open(f).convert("RGB").resize((960, 600)) for f in frames]
    images[0].save(
        OUT / "demo.gif",
        save_all=True,
        append_images=images[1:],
        duration=2200,
        loop=0,
        optimize=True,
    )
    print(f"wrote {len(frames) + 1} screenshots and demo.gif to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
