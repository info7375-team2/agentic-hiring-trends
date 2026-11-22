"""Value lists shared by the agent tools, derived from settings so they cannot drift.

Role families come from `classify.role_family` (in rule order, de-duplicated) plus
`classify.default_role_family`; seniority levels are the S4 title levels plus Unknown, the
value the merged `jobs.seniority` takes when neither the title nor the LLM gives a level.
"""

from __future__ import annotations

from typing import Any

from etl.classify import SENIORITY_LEVELS as TITLE_LEVELS

UNKNOWN_SENIORITY = "Unknown"


def role_families(settings: dict[str, Any]) -> list[str]:
    classify = settings["classify"]
    names = [r["name"] for r in classify["role_family"]] + [classify["default_role_family"]]
    return list(dict.fromkeys(names))  # a family can have several rules; keep the first


def seniority_levels() -> list[str]:
    return [*TITLE_LEVELS, UNKNOWN_SENIORITY]


def years(settings: dict[str, Any]) -> list[str]:
    """Posting years the graph and trends cover, as strings ("2023" … "2026")."""
    first, last = settings["agent"]["FIRST_YEAR"], settings["agent"]["LAST_YEAR"]
    return [str(y) for y in range(int(first), int(last) + 1)]
