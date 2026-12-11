"""Quote verification: the anti-hallucination guarantee.

Every extracted quote must appear verbatim in its source text after normalization
(HTML unescape, Unicode NFKC, straight quotes, markdown markers removed, whitespace collapsed).
Matching is case-sensitive. Pain points whose quote fails are dropped (or kept but flagged with
``--keep-unverified``) and the drop rate is reported.
"""

from __future__ import annotations

from dataclasses import dataclass

from painminer.textutil import normalize_for_match

MIN_QUOTE_CHARS = 8
ELLIPSIS = "..."


def verify_quote(quote: str, source: str) -> bool:
    """True if ``quote`` appears verbatim in ``source`` after normalization.

    A quote containing an ellipsis is accepted only if every segment appears in the source in
    order, and each segment is itself long enough to be meaningful.
    """
    q = normalize_for_match(quote).strip(" \"'")
    if len(q) < MIN_QUOTE_CHARS:
        return False
    s = normalize_for_match(source)
    if q in s:
        return True
    if ELLIPSIS in q:
        parts = [p.strip() for p in q.split(ELLIPSIS) if p.strip()]
        if not parts or any(len(p) < MIN_QUOTE_CHARS for p in parts):
            return False
        pos = 0
        for p in parts:
            found = s.find(p, pos)
            if found < 0:
                return False
            pos = found + len(p)
        return True
    return False


@dataclass
class VerifyReport:
    total: int = 0
    verified: int = 0

    @property
    def dropped(self) -> int:
        return self.total - self.verified

    @property
    def rate(self) -> float:
        return self.verified / self.total if self.total else 0.0

    @property
    def drop_rate(self) -> float:
        return self.dropped / self.total if self.total else 0.0
