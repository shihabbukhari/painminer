"""Text helpers shared by the pipeline: normalization, slugs, truncation."""

from __future__ import annotations

import html
import re
import unicodedata

_QUOTE_MAP = str.maketrans(
    {
        "‘": "'",
        "’": "'",
        "‚": "'",
        "‛": "'",
        "′": "'",
        "“": '"',
        "”": '"',
        "„": '"',
        "″": '"',
        "–": "-",
        "—": "-",
        "−": "-",
        " ": " ",
        "…": "...",
    }
)
_WS = re.compile(r"\s+")
# Markdown emphasis and block-quote markers that a model may drop when copying a span.
_MD = re.compile(r"(\*{1,3}|_{2,3}|~~|`+|^\s*>+\s?|\[|\]\([^)]*\))", re.MULTILINE)


def clean_source_text(text: str) -> str:
    """Prepare raw API text for display and for the model.

    Reddit returns HTML-escaped markdown (``&amp;``, ``&gt;``); unescape it so the model sees
    the same characters a reader does. We keep line breaks here.
    """
    return html.unescape(text or "").replace("\r\n", "\n").strip()


def normalize_for_match(text: str) -> str:
    """Normalize text for verbatim quote matching.

    Applies: HTML unescape, Unicode NFKC, curly quotes/dashes to ASCII, markdown emphasis
    removal and whitespace collapsing. Matching stays case-sensitive on purpose: a quote
    that changes letters is not verbatim.
    """
    t = html.unescape(text or "")
    t = unicodedata.normalize("NFKC", t)
    t = t.translate(_QUOTE_MAP)
    t = _MD.sub("", t)
    t = _WS.sub(" ", t)
    return t.strip()


def slugify(text: str, max_len: int = 60) -> str:
    t = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    t = re.sub(r"[^a-zA-Z0-9]+", "-", t).strip("-").lower()
    return t[:max_len].strip("-") or "run"


def truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1].rstrip() + "…"


def approx_tokens(text: str) -> int:
    """Cheap token estimate (about 4 characters per token for English)."""
    return max(1, len(text) // 4)


_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])|\n+")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT.split(text) if s and s.strip()]
