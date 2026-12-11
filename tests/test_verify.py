from painminer.pipeline.verify import VerifyReport, verify_quote
from painminer.textutil import normalize_for_match

SRC = (
    "We moved our agency off Monday.com last month.  The per-seat pricing was\n insane once we "
    "added clients as viewers &amp; guests. It’s **really** bad, like $400/mo."
)


def test_exact_span_verifies() -> None:
    assert verify_quote("We moved our agency off Monday.com last month.", SRC)


def test_whitespace_and_newlines_are_normalized() -> None:
    assert verify_quote("The per-seat pricing was insane once we added clients", SRC)


def test_html_entities_curly_quotes_and_markdown() -> None:
    assert verify_quote("clients as viewers & guests", SRC)
    assert verify_quote("It's really bad, like $400/mo.", SRC)


def test_paraphrase_is_rejected() -> None:
    assert not verify_quote("The per-seat pricing was crazy once we added clients", SRC)


def test_matching_is_case_sensitive() -> None:
    assert not verify_quote("we moved our agency off monday.com last month.", SRC)


def test_too_short_is_rejected() -> None:
    assert not verify_quote("We", SRC)


def test_ellipsis_segments_must_appear_in_order() -> None:
    assert verify_quote("We moved our agency off Monday.com... like $400/mo.", SRC)
    assert not verify_quote("like $400/mo... We moved our agency off Monday.com", SRC)


def test_surrounding_quote_marks_are_ignored() -> None:
    assert verify_quote('"We moved our agency off Monday.com last month."', SRC)


def test_report_rates() -> None:
    r = VerifyReport(total=10, verified=9)
    assert r.dropped == 1
    assert r.rate == 0.9
    assert abs(r.drop_rate - 0.1) < 1e-9
    assert VerifyReport().rate == 0.0


def test_normalize_collapses() -> None:
    assert normalize_for_match("a  b\n\n“c”") == 'a b "c"'
