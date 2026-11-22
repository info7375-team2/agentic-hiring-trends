"""Pure data shaping for the trend dashboard (app/pages/dashboard.py); no Streamlit imports.

The page picks subjects, a period type, a segment and a period range, calls
`ai_services.trends.skill_trend` once per subject and draws the rows. Everything here is plain
Python, pandas or altair, so it is unit-tested without a Streamlit runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

import altair as alt
import pandas as pd

from ai_services import vocab
from ai_services.tool_result import ToolResult
from ai_services.trends import skill_trend
from app import names

# Shown first when present; the dashboard's headline story (agentic AI against a classic skill).
PREFERRED_DEFAULTS = ("cat:ai_any", "cat:agentic_ai", "skill:mcp", "skill:java")
ALL_SEGMENT = ("all", "all")
QUERY_FAILED = ("Trend query failed: {error}. If the live trend containers are not loaded yet, "
                "turn off 'Live trend data' in the sidebar to see the sample.")
TABLE_COLUMNS = ["subject", "period", "job_count", "total_jobs", "prevalence_pct", "ci_low_pct", "ci_high_pct"]


@dataclass
class SubjectTrend:
    """One `skill_trend` call: the result, or the error message when the call failed."""

    subject_id: str
    label: str
    result: ToolResult | None = None
    error: str | None = None


# ---------------------------------------------------------------- subjects

def subject_labels(taxonomy: dict[str, Any]) -> dict[str, str]:
    """Subject id -> display label for every category and skill in the taxonomy (categories first)."""
    labels = {f"{names.CATEGORY_PREFIX}{cid}": f"Category: {name}" for cid, name in names.TREND_CATEGORIES.items()}
    labels.update({f"{names.CATEGORY_PREFIX}{c['id']}": f"Category: {c['name']}" for c in taxonomy["categories"]})
    labels.update({f"{names.SKILL_PREFIX}{s['id']}": f"Skill: {s['name']}" for s in taxonomy["skills"]})
    return labels


def fixture_subjects(container: Any) -> list[str]:
    """Subject ids present in a FixtureContainer's documents (empty for a real container)."""
    documents = getattr(container, "documents", None) or []
    found = {d.get("skill_id") or d.get("category_id") for d in documents}
    return sorted(s for s in found if s)


def default_subjects(known: list[str], available: list[str] | None = None) -> list[str]:
    """Preferred defaults that are known (and, for the sample, available); else the first available."""
    pool = [s for s in known if available is None or s in available]
    picked = [s for s in PREFERRED_DEFAULTS if s in pool]
    return picked or pool[:1]


def subject_label(subject_id: str, labels: dict[str, str]) -> str:
    """Display label for a subject id, falling back to the id itself."""
    return labels.get(subject_id, subject_id)


# ---------------------------------------------------------------- segments and periods

def segment_options(settings: dict[str, Any]) -> list[tuple[str, str]]:
    """(segment_type, segment_value) pairs: all postings, each role family, each seniority level."""
    options = [ALL_SEGMENT]
    options += [("role_family", r) for r in vocab.role_families(settings)]
    options += [("seniority", s) for s in vocab.seniority_levels()]
    return options


def segment_label(segment: tuple[str, str]) -> str:
    """Display label for a segment pair."""
    segment_type, value = segment
    if segment_type == "all":
        return "All postings"
    return f"{'Role family' if segment_type == 'role_family' else 'Seniority'}: {value}"


def _month(value: Any) -> str:
    """A date (or ISO date string) as 'YYYY-MM'."""
    return str(value)[:7] if not isinstance(value, date) else value.strftime("%Y-%m")


def period_options(settings: dict[str, Any], period_type: str) -> list[str]:
    """Selectable periods: years FIRST_YEAR..LAST_YEAR, or every month of those years."""
    years = vocab.years(settings)
    if period_type == "year":
        return years
    if period_type != "month":
        raise ValueError(f"period_type must be 'month' or 'year', got {period_type!r}")
    return [f"{y}-{m:02d}" for y in years for m in range(1, 13)]


def default_range(settings: dict[str, Any], period_type: str) -> tuple[str, str]:
    """Default (since, until): all years, or months from the first snapshot month to the last option."""
    options = period_options(settings, period_type)
    if period_type == "year":
        return options[0], options[-1]
    first = _month(settings["scope"]["initial_load"]["start_date"])
    return (first if first in options else options[0]), options[-1]


# ---------------------------------------------------------------- tool calls and shaping

def fetch_trends(skill_container: Any, category_container: Any, settings: dict[str, Any],
                 subjects: list[str], labels: dict[str, str], *, period_type: str,
                 since: str | None, until: str | None, segment: tuple[str, str]) -> list[SubjectTrend]:
    """One `skill_trend` call per subject; a failure is kept as that subject's error message.

    ValueError (bad input) keeps its own text; any other error (e.g. CosmosResourceNotFoundError
    while the live containers do not exist yet, network or auth errors) becomes `QUERY_FAILED`.
    """
    out = []
    for subject_id in subjects:
        trend = SubjectTrend(subject_id, subject_label(subject_id, labels))
        try:
            trend.result = skill_trend(skill_container, category_container, settings, subject_id,
                                       period_type=period_type, since=since, until=until,
                                       segment_type=segment[0], segment_value=segment[1])
        except ValueError as exc:
            trend.error = str(exc)
        except Exception as exc:  # live container missing, network or auth errors: show, do not crash
            trend.error = QUERY_FAILED.format(error=exc)
        out.append(trend)
    return out


def trends_frame(trends: list[SubjectTrend]) -> pd.DataFrame:
    """All rows of the successful calls in one frame, with a `subject` label column."""
    records = [{"subject": t.label, **row} for t in trends if t.result is not None for row in t.result.rows]
    return pd.DataFrame.from_records(records, columns=TABLE_COLUMNS)


def empty_subjects(trends: list[SubjectTrend]) -> list[str]:
    """Labels of subjects whose call succeeded but returned no rows."""
    return [t.label for t in trends if t.result is not None and not t.result.rows]


def trend_chart(frame: pd.DataFrame, period_type: str) -> alt.LayerChart:
    """Prevalence line per subject with its Wilson interval as a shaded band."""
    title = "Month" if period_type == "month" else "Posting year"
    base = alt.Chart(frame).encode(
        x=alt.X("period:O", title=title, sort="ascending"),
        color=alt.Color("subject:N", title="Subject"),
    )
    band = base.mark_area(opacity=0.18).encode(
        y=alt.Y("ci_low_pct:Q", title="Share of postings (%)"),
        y2="ci_high_pct:Q",
    )
    tooltip = [alt.Tooltip("subject:N"), alt.Tooltip("period:O"),
               alt.Tooltip("prevalence_pct:Q", title="prevalence %"),
               alt.Tooltip("ci_low_pct:Q", title="CI low %"), alt.Tooltip("ci_high_pct:Q", title="CI high %"),
               alt.Tooltip("job_count:Q", title="postings with subject"),
               alt.Tooltip("total_jobs:Q", title="postings in period")]
    line = base.mark_line(point=True).encode(y="prevalence_pct:Q", tooltip=tooltip)
    return alt.layer(band, line)
