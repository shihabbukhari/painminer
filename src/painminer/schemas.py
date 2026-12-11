"""JSON Schemas sent as ``output_config.format`` for each structured task.

Kept deliberately simple (types, enums, required, additionalProperties: false) so they work
with structured outputs; numeric ranges are enforced afterwards by Pydantic.
"""

from __future__ import annotations

from typing import Any

from painminer.models import CATEGORIES, USER_TYPES


def _obj(props: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": props,
        "required": required if required is not None else list(props),
        "additionalProperties": False,
    }


STR: dict[str, Any] = {"type": "string"}
INT: dict[str, Any] = {"type": "integer"}
NUM: dict[str, Any] = {"type": "number"}
BOOL: dict[str, Any] = {"type": "boolean"}
STR_LIST: dict[str, Any] = {"type": "array", "items": STR}
NULLABLE_STR: dict[str, Any] = {"anyOf": [{"type": "string"}, {"type": "null"}]}

DISCOVER = _obj({"communities": STR_LIST, "queries": STR_LIST, "products": STR_LIST})

FILTER = _obj(
    {
        "decisions": {
            "type": "array",
            "items": _obj({"id": STR, "relevant": BOOL, "relevance": NUM, "reason": STR}),
        }
    }
)

PAIN = _obj(
    {
        "pain": STR,
        "quote": STR,
        "category": {"type": "string", "enum": list(CATEGORIES)},
        "products_mentioned": STR_LIST,
        "severity": INT,
        "wish": NULLABLE_STR,
        "willingness_to_pay_signal": BOOL,
        "switching_signal": BOOL,
        "user_type": {"type": "string", "enum": list(USER_TYPES)},
    }
)

EXTRACT = _obj(
    {
        "items": {
            "type": "array",
            "items": _obj(
                {
                    "id": STR,
                    "pains": {"type": "array", "items": PAIN},
                    "praise": {"type": "array", "items": _obj({"product": STR, "quote": STR})},
                    "switches": {
                        "type": "array",
                        "items": _obj(
                            {
                                "from_product": STR,
                                "to_product": STR,
                                "status": {"type": "string", "enum": ["switched", "considering"]},
                                "quote": STR,
                            }
                        ),
                    },
                }
            ),
        }
    }
)

NAME_THEMES = _obj(
    {
        "themes": {
            "type": "array",
            "items": _obj(
                {
                    "cluster_ids": {"type": "array", "items": INT},
                    "name": STR,
                    "summary": STR,
                    "wish_summary": STR,
                    "sentiment": {
                        "type": "string",
                        "enum": ["frustrated", "angry", "resigned", "mixed"],
                    },
                }
            ),
        }
    }
)

SYNTHESIZE = _obj(
    {
        "one_line_summary": STR,
        "findings": {
            "type": "array",
            "items": _obj({"title": STR, "detail": STR, "theme_ids": STR_LIST}),
        },
        "opportunities": {
            "type": "array",
            "items": _obj({"title": STR, "gap": STR, "who": STR, "theme_ids": STR_LIST}),
        },
        "product_notes": {
            "type": "array",
            "items": _obj({"product": STR, "note": STR}),
        },
        "wtp_summary": STR,
        "switching_summary": STR,
    }
)

ASK = _obj({"answer": STR, "cited": {"type": "array", "items": INT}})

PERSONAS = _obj(
    {
        "personas": {
            "type": "array",
            "items": _obj(
                {
                    "name": STR,
                    "user_type": STR,
                    "who": STR,
                    "goals": STR_LIST,
                    "top_pains": STR_LIST,
                    "what_they_want": STR_LIST,
                    "buying_signals": STR,
                    "evidence_ids": {"type": "array", "items": INT},
                }
            ),
        }
    }
)

IDEAS = _obj(
    {
        "ideas": {
            "type": "array",
            "items": _obj(
                {
                    "title": STR,
                    "who_its_for": STR,
                    "the_pain": STR,
                    "theme_ids": STR_LIST,
                    "what_to_build_first": STR_LIST,
                    "risks": STR,
                }
            ),
        }
    }
)

COMPARE = _obj(
    {
        "products": {
            "type": "array",
            "items": _obj(
                {
                    "product": STR,
                    "headline": STR,
                    "strengths_by_absence": STR,
                    "worst_categories": STR_LIST,
                }
            ),
        },
        "verdict": STR,
    }
)


def _field(value: dict[str, Any]) -> dict[str, Any]:
    return _obj({"value": value, "confidence": NUM})


BRIEF = _obj(
    {
        "short_topic": STR,
        "goal": _field({"type": "string", "enum": ["idea", "improve", "compete", "marketing", ""]}),
        "audience": _field(STR),
        "product": _field(STR),
        "competitors": _field(STR_LIST),
    }
)

PRODUCT_SUMMARY = _obj({"summary": STR, "features": STR_LIST})


def _theme_text(key: str) -> dict[str, Any]:
    return {"type": "array", "items": _obj({"theme_id": STR, key: STR})}


PERSONALIZE = _obj(
    {
        "solve": {
            "type": "array",
            "items": _obj(
                {
                    "theme_id": STR,
                    "level": {"type": "string", "enum": ["unsolved", "partly", "solved"]},
                    "reason": STR,
                }
            ),
        },
        "fit": {
            "type": "array",
            "items": _obj(
                {
                    "theme_id": STR,
                    "status": {"type": "string", "enum": ["solved", "partly", "gap"]},
                    "note": STR,
                }
            ),
        },
        "build_first": _theme_text("suggestion"),
        "positioning": _theme_text("angle"),
        "hooks": _theme_text("text"),
        "objections": _theme_text("text"),
        "post_ideas": {
            "type": "array",
            "items": _obj({"theme_id": STR, "format": STR, "text": STR}),
        },
        "personas": {
            "type": "array",
            "items": _obj({"user_type": STR, "name": STR, "description": STR, "goals": STR_LIST}),
        },
        "action_plan": {
            "type": "array",
            "items": _obj({"step": STR, "theme_ids": STR_LIST}),
        },
    }
)
