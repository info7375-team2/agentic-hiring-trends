"""Pure data shaping for the trend dashboard (app/pages/dashboard.py); no Streamlit imports.

The page picks subjects, a period type, a segment and a period range, calls
`ai_services.trends.skill_trend` once per subject and draws the rows. Everything here is plain
Python, pandas or altair, so it is unit-tested without a Streamlit runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import logging
import re

import altair as alt
import pandas as pd

from ai_services import vocab
from ai_services.cosmos import run_query
from ai_services.tool_result import ToolResult
from ai_services.trends import skill_trend
from app import names

# Shown first when present; the dashboard's headline story (agentic AI against a classic skill).
PREFERRED_DEFAULTS = ("cat:ai_any", "cat:agentic_ai", "skill:mcp", "skill:java")
ALL_SEGMENT = ("all", "all")
QUERY_FAILED = ("Trend query failed: {error}. If the live trend containers are not loaded yet, "
                "turn off 'Live trend data' in the sidebar to see the sample.")
TABLE_COLUMNS = ["subject", "period", "coverage", "job_count", "total_jobs", "prevalence_pct", "ci_low_pct",
                 "ci_high_pct"]
COMPLETE = "complete"
# The latest month in the data: a single-partition query on the headline series, a few RU.
LATEST_MONTH_SUBJECT = "cat:ai_any"
LATEST_MONTH_SQL = ("SELECT VALUE MAX(c.period) FROM c WHERE c.category_id = @subject_id "
                    "AND c.period_type = 'month' AND c.segment_type = 'all'")
MONTH = re.compile(r"\d{4}-\d{2}")

logger = logging.getLogger(__name__)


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


def subject_aliases() -> dict[str, list[str]]:
    """Subject id -> the aliases `app.names` resolves for it (k8s, genai, any AI, ...)."""
    aliases: dict[str, list[str]] = {}
    for table, prefix in ((names.SKILL_ALIASES, names.SKILL_PREFIX), (names.CATEGORY_ALIASES, names.CATEGORY_PREFIX),
                          (names.TREND_CATEGORY_ALIASES, names.CATEGORY_PREFIX)):
        for alias, target in table.items():
            aliases.setdefault(prefix + target, []).append(alias)
    return aliases


def menu_labels(labels: dict[str, str], aliases: dict[str, list[str]]) -> dict[str, str]:
    """Labels for the subject menu: the display label plus aliases it does not already contain,
    so typing an alias in the menu ("k8s") finds the subject ("Skill: Kubernetes · k8s").
    "&" and "and" count as the same, so "cloud and devops" is not repeated."""
    def plain(text: str) -> str:
        return text.lower().replace("&", "and")

    menu = {}
    for subject_id, label in labels.items():
        extra = [a for a in aliases.get(subject_id, []) if plain(a) not in plain(label)]
        menu[subject_id] = f"{label} · {', '.join(extra)}" if extra else label
    return menu


def resolve_typed(values: list[str], labels: dict[str, str]) -> tuple[list[str], list[str]]:
    """Menu values -> (subject ids, error messages). Known ids are kept; text typed into the menu
    and committed with Enter is resolved like the agent's names (aliases, `cat:` prefix), and an
    unknown name gives its close matches. Duplicates are dropped, order kept."""
    ids: list[str] = []
    errors: list[str] = []
    for value in values:
        if value not in labels:
            try:
                value = names.resolve_subject(value)
            except names.NameResolutionError as exc:
                errors.append(str(exc))
                continue
        if value in labels and value not in ids:
            ids.append(value)
    return ids, errors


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


def _add_month(month: str, n: int) -> str:
    """'YYYY-MM' moved by n months."""
    total = int(month[:4]) * 12 + int(month[5:7]) - 1 + n
    return f"{total // 12}-{total % 12 + 1:02d}"


def last_complete_month(today: date | None = None) -> str:
    """The month before today's: S6 writes months up to the latest complete month of the snapshots."""
    today = today or date.today()
    return _add_month(_month(today), -1)


def latest_month(category_container: Any) -> str | None:
    """Latest month of `cat:ai_any` in `category_trends`, or None when the query fails or finds none.

    S6 ends the series at the latest complete month of the snapshots, which lags the calendar
    when the pipeline does; the live dashboard uses this month instead of `last_complete_month`.
    """
    params = [{"name": "@subject_id", "value": LATEST_MONTH_SUBJECT}]
    try:
        items, _ = run_query(category_container, LATEST_MONTH_SQL, params, partition_key=LATEST_MONTH_SUBJECT)
    except Exception as exc:  # container missing or unreachable: fall back to the calendar
        logger.warning("Latest trend month not available: %s", exc)
        return None
    value = items[0] if items else None
    return value if isinstance(value, str) and MONTH.fullmatch(value) else None


def period_options(settings: dict[str, Any], period_type: str, today: date | None = None,
                   latest: str | None = None) -> list[str]:
    """Selectable periods: years FIRST_YEAR..LAST_YEAR, or the months S6 writes.

    Months run from `aggregate.month_series_start` (2026-01) to `latest` (the latest month in the
    data, live mode) or else the latest complete calendar month, capped at December of LAST_YEAR;
    earlier months have no trend documents.
    """
    years = vocab.years(settings)
    if period_type == "year":
        return years
    if period_type != "month":
        raise ValueError(f"period_type must be 'month' or 'year', got {period_type!r}")
    start = _month(settings["aggregate"]["month_series_start"])
    end = min(latest or last_complete_month(today), f"{years[-1]}-12")
    options, month = [], start
    while month <= end:
        options.append(month)
        month = _add_month(month, 1)
    return options or [start]


def default_range(settings: dict[str, Any], period_type: str, today: date | None = None,
                  latest: str | None = None) -> tuple[str, str]:
    """Default (since, until): every option, partial months included (they are marked)."""
    options = period_options(settings, period_type, today, latest)
    return options[0], options[-1]


def coverage(settings: dict[str, Any], period: str, today: date | None = None) -> str:
    """How complete a period is (docs/design.md section 6, month-over-month rule).

    Months before the month of `scope.mom_first_seen_cutoff` count every posting of the month by
    posting date; the cutoff month counts only postings first seen after the cutoff; the current
    posting year is year to date.
    """
    today = today or date.today()
    if len(period) == 4:
        return "year to date" if period == str(today.year) else COMPLETE
    cutoff = settings["scope"]["mom_first_seen_cutoff"]
    cutoff = cutoff if isinstance(cutoff, date) else date.fromisoformat(str(cutoff))
    if period < _month(cutoff):
        return "partial: posting date"
    if period == _month(cutoff):
        return f"partial: first seen from {(cutoff + timedelta(days=1)).isoformat()}"
    return COMPLETE


def coverage_caption(frame: pd.DataFrame) -> str | None:
    """One sentence naming the partial periods in the frame, or None when there are none."""
    if frame.empty:
        return None
    partial = frame.loc[frame["coverage"] != COMPLETE, ["period", "coverage"]].drop_duplicates().sort_values("period")
    if partial.empty:
        return None
    parts = "; ".join(f"{row.period} ({row.coverage})" for row in partial.itertuples())
    return (f"Hollow points are partial periods: {parts}. Months before the first-seen cutoff count "
            "every posting of the month by its posting date; the cutoff month counts only postings first "
            "seen after it, so its total is lower.")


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


def trends_frame(trends: list[SubjectTrend], settings: dict[str, Any], today: date | None = None) -> pd.DataFrame:
    """All rows of the successful calls in one frame, with `subject` label and `coverage` columns."""
    records = [{"subject": t.label, **row, "coverage": coverage(settings, str(row["period"]), today)}
               for t in trends if t.result is not None for row in t.result.rows]
    return pd.DataFrame.from_records(records, columns=TABLE_COLUMNS)


def empty_subjects(trends: list[SubjectTrend]) -> list[str]:
    """Labels of subjects whose call succeeded but returned no rows."""
    return [t.label for t in trends if t.result is not None and not t.result.rows]


def trend_chart(frame: pd.DataFrame, period_type: str) -> alt.LayerChart:
    """Prevalence line per subject with its Wilson interval as a shaded band; partial periods hollow."""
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
               alt.Tooltip("total_jobs:Q", title="postings in period"),
               alt.Tooltip("coverage:N")]
    line = base.mark_line().encode(y="prevalence_pct:Q")
    points = base.mark_point(size=60, filled=False, strokeWidth=2).encode(
        y="prevalence_pct:Q",
        fill=alt.condition(f"datum.coverage == '{COMPLETE}'", alt.Color("subject:N", legend=None), alt.value("transparent")),
        tooltip=tooltip,
    )
    return alt.layer(band, line, points)
