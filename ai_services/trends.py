"""skill_trend tool: prevalence of a skill or skill category over time, from the trend containers.

Reads `skill_trends` (partition key `/skill_id`) or `category_trends` (`/category_id`) in
Cosmos DB for NoSQL (docs/design.md section 5). Periods whose denominator is under
`thresholds.min_prevalence_denominator` are left out (section 6), and every kept period gets a
Wilson interval at `thresholds.confidence_interval.level`.

Assumed values (not yet fixed by docs/design.md; S6 must write the same):
  period_type    "month" (period "YYYY-MM") or "year" (period "YYYY")
  segment_type   "all" (segment_value "all"), "role_family" or "seniority"

`FixtureContainer` serves `tests/fixtures/trends_sample.json` (hand-written sample numbers) as a
stand-in for both containers until S6 / S7 load the real ones.

Commands:
  python -m ai_services.trends skill:mcp --since 2026-04 --fixture
  python -m ai_services.trends cat:agentic_ai --period-type year --segment-type seniority --segment-value Entry --fixture
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
from pathlib import Path
from statistics import NormalDist
from typing import Any

from ai_services.cosmos import get_container, run_query
from ai_services.tool_result import ToolResult
from ai_services.vocab import role_families, seniority_levels
from etl.common import PROJECT_ROOT, load_settings, setup_logging

log = logging.getLogger(__name__)

TOOL_NAME = "skill_trend"
FIXTURE_PATH = PROJECT_ROOT / "tests" / "fixtures" / "trends_sample.json"

PERIOD_FORMATS = {"month": re.compile(r"^\d{4}-(0[1-9]|1[0-2])$"), "year": re.compile(r"^\d{4}$")}
SEGMENT_TYPES = ("all", "role_family", "seniority")
# Subject prefix -> (partition key field, settings key of the container name).
SUBJECT_FIELDS = {"skill:": ("skill_id", "SKILL_TRENDS_CONTAINER"),
                  "cat:": ("category_id", "CATEGORY_TRENDS_CONTAINER")}
YEAR_CAVEAT = "Year buckets count postings still open in 2026, by posting year (survivorship)."


# ---------------------------------------------------------------- statistics

def z_for_level(level: float) -> float:
    """Two-sided normal quantile for a confidence level, e.g. 0.95 -> 1.96."""
    if not 0 < level < 1:
        raise ValueError(f"confidence level must be in (0, 1), got {level}")
    return NormalDist().inv_cdf(0.5 + level / 2)


def wilson_interval(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for successes / n, as proportions in [0, 1]."""
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= successes <= n:
        raise ValueError(f"successes must be in [0, n], got {successes}/{n}")
    p = successes / n
    z2 = z * z
    denom = 1 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    # The bounds are exactly 0 / 1 at the edges; set them so float error does not show.
    low = 0.0 if successes == 0 else max(0.0, center - half)
    high = 1.0 if successes == n else min(1.0, center + half)
    return low, high


# ---------------------------------------------------------------- validation and query

def _subject_field(subject_id: str) -> tuple[str, str]:
    """Partition key field and container settings key for a prefixed subject id."""
    for prefix, target in SUBJECT_FIELDS.items():
        if subject_id.startswith(prefix) and len(subject_id) > len(prefix):
            return target
    raise ValueError(f"subject_id must start with 'skill:' or 'cat:', got {subject_id!r}")


def segment_values(settings: dict[str, Any]) -> dict[str, list[str]]:
    """Allowed segment_value per segment_type (role families and levels from ai_services.vocab)."""
    return {"all": ["all"], "role_family": role_families(settings), "seniority": seniority_levels()}


def _validate(settings: dict[str, Any], period_type: str, since: str | None, until: str | None,
              segment_type: str, segment_value: str) -> None:
    """Raise ValueError on an unknown period / segment or a badly formatted bound."""
    if period_type not in PERIOD_FORMATS:
        raise ValueError(f"period_type must be one of {sorted(PERIOD_FORMATS)}, got {period_type!r}")
    expected = "YYYY-MM" if period_type == "month" else "YYYY"
    for name, value in (("since", since), ("until", until)):
        if value is not None and not PERIOD_FORMATS[period_type].match(value):
            raise ValueError(f"{name} must be {expected} for period_type {period_type!r}, got {value!r}")
    if since and until and since > until:
        raise ValueError(f"since {since!r} is after until {until!r}")
    if segment_type not in SEGMENT_TYPES:
        raise ValueError(f"segment_type must be one of {list(SEGMENT_TYPES)}, got {segment_type!r}")
    allowed = segment_values(settings)[segment_type]
    if segment_value not in allowed:
        raise ValueError(f"segment_value for {segment_type!r} must be one of {allowed}, got {segment_value!r}")


def build_query(field: str, subject_id: str, period_type: str, since: str | None, until: str | None,
                segment_type: str, segment_value: str) -> tuple[str, list[dict[str, Any]]]:
    """Parameterised SQL filtered on the partition key field, ordered by period."""
    clauses = [f"c.{field} = @subject_id", "c.period_type = @period_type",
               "c.segment_type = @segment_type", "c.segment_value = @segment_value"]
    params = [{"name": "@subject_id", "value": subject_id},
              {"name": "@period_type", "value": period_type},
              {"name": "@segment_type", "value": segment_type},
              {"name": "@segment_value", "value": segment_value}]
    if since is not None:
        clauses.append("c.period >= @since")
        params.append({"name": "@since", "value": since})
    if until is not None:
        clauses.append("c.period <= @until")
        params.append({"name": "@until", "value": until})
    sql = ("SELECT c.period, c.job_count, c.total_jobs, c.prevalence_pct FROM c WHERE "
           + " AND ".join(clauses) + " ORDER BY c.period")
    return sql, params


# ---------------------------------------------------------------- tool

def _row(item: dict[str, Any], z: float) -> dict[str, Any]:
    low, high = wilson_interval(int(item["job_count"]), int(item["total_jobs"]), z)
    return {"period": item["period"], "job_count": item["job_count"], "total_jobs": item["total_jobs"],
            "prevalence_pct": item["prevalence_pct"],
            "ci_low_pct": round(100 * low, 1), "ci_high_pct": round(100 * high, 1)}


def _months_between(first: str, last: str) -> list[str]:
    """"YYYY-MM" months from `first` to `last`, both included."""
    year, month = int(first[:4]), int(first[5:7])
    months = []
    while f"{year:04d}-{month:02d}" <= last:
        months.append(f"{year:04d}-{month:02d}")
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return months


def missing_periods(found: list[str], period_type: str, since: str | None,
                    first_year: str | None = None) -> list[str]:
    """Requested periods with no trend document, which S6 does not write for cells under the
    posting threshold (a subject with no mention in a cell is written with job_count 0).

    Years: from `since` (or `first_year`, the first data year) to the last year found. Months: only gaps between the months found,
    since the monthly series starts at `aggregate.month_series_start` and ends at the latest
    complete month, so months outside it are missing for another reason.
    """
    if not found:
        return []
    found = sorted(found)
    if period_type == "year":
        start = since or (str(first_year) if first_year else None)
        first = start if start and start < found[0] else found[0]
        expected = [str(y) for y in range(int(first), int(found[-1]) + 1)]
    else:
        expected = _months_between(found[0], found[-1])
    have = set(found)
    return [p for p in expected if p not in have]


def _note(dropped: list[str], kept: int, min_n: int, level: float, period_type: str,
          missing: list[str] = ()) -> str | None:
    parts = []
    if dropped:
        parts.append(f"{len(dropped)} period(s) left out with fewer than {min_n} postings: "
                     f"{', '.join(dropped)}.")
    if missing:
        parts.append(f"No data for {', '.join(missing)}: fewer than {min_n} postings in this segment, "
                     "so no share is reported (not zero).")
    if kept == 0:
        parts.append("No period has enough postings to report.")
    if kept and period_type == "year":
        parts.append(YEAR_CAVEAT)
    if kept:
        parts.append(f"ci_low_pct / ci_high_pct: Wilson {round(100 * level)}% interval.")
    return " ".join(parts) or None


def skill_trend(skill_container, category_container, settings: dict, subject_id: str, *,
                period_type: str = "month", since: str | None = None, until: str | None = None,
                segment_type: str = "all", segment_value: str = "all") -> ToolResult:
    """Prevalence of `subject_id` (`skill:<id>` or `cat:<id>`) per period, with Wilson intervals.

    Periods with total_jobs under `thresholds.min_prevalence_denominator` are left out and
    counted in the note, and so are requested periods with no document (`missing_periods`). Raises ValueError on invalid arguments.
    """
    field, _ = _subject_field(subject_id)
    _validate(settings, period_type, since, until, segment_type, segment_value)
    thresholds = settings["thresholds"]
    min_n = int(thresholds["min_prevalence_denominator"])
    level = float(thresholds["confidence_interval"]["level"])
    z = z_for_level(level)

    container = skill_container if field == "skill_id" else category_container
    sql, params = build_query(field, subject_id, period_type, since, until, segment_type, segment_value)
    # Every clause is on one subject, so the query stays in that subject's partition.
    items, ru = run_query(container, sql, params, partition_key=subject_id)

    kept = [item for item in items if int(item["total_jobs"]) >= min_n]
    dropped = [str(item["period"]) for item in items if int(item["total_jobs"]) < min_n]
    rows = [_row(item, z) for item in kept]
    log.info("skill_trend %s: %d periods, %d left out, %.2f RU", subject_id, len(rows), len(dropped), ru)
    if not items:
        note = f"No trend documents for {subject_id} ({period_type}, {segment_type}={segment_value})."
    else:
        missing = missing_periods([str(i["period"]) for i in items], period_type, since,
                                  first_year=(settings.get("agent") or {}).get("FIRST_YEAR"))
        note = _note(dropped, len(rows), min_n, level, period_type, missing)
    return ToolResult(tool=TOOL_NAME, rows=rows, query=sql,
                      params={p["name"]: p["value"] for p in params}, ru=ru, note=note)


# ---------------------------------------------------------------- fixture stand-in

class FixtureContainer:
    """Stand-in for `skill_trends` / `category_trends` until S7 loads the real containers.

    Reads the sample documents (default `tests/fixtures/trends_sample.json`, hand-written
    numbers) and answers only the queries `skill_trend` builds: it rebuilds the expected SQL from
    the bound parameters and raises ValueError when the SQL differs. One instance can serve as
    both containers, since documents carry either `skill_id` or `category_id`.
    """

    def __init__(self, path: Path | str = FIXTURE_PATH) -> None:
        with Path(path).open(encoding="utf-8") as f:
            self.documents: list[dict[str, Any]] = json.load(f)["documents"]

    def query_items(self, query: str, parameters: list[dict[str, Any]] | None = None,
                    partition_key: Any = None, **_: Any) -> list[dict[str, Any]]:
        bound = {p["name"]: p["value"] for p in parameters or []}
        known = {"@subject_id", "@period_type", "@segment_type", "@segment_value", "@since", "@until"}
        if not {"@subject_id", "@period_type", "@segment_type", "@segment_value"} <= bound.keys() \
                or not bound.keys() <= known:
            raise ValueError(f"FixtureContainer: unexpected parameters {sorted(bound)}")
        field, _ = _subject_field(bound["@subject_id"])
        expected, _ = build_query(field, bound["@subject_id"], bound["@period_type"], bound.get("@since"),
                                  bound.get("@until"), bound["@segment_type"], bound["@segment_value"])
        if query != expected:
            raise ValueError(f"FixtureContainer: unexpected query shape: {query}")
        if partition_key is not None and partition_key != bound["@subject_id"]:
            raise ValueError(f"FixtureContainer: partition_key {partition_key!r} is not the subject")
        matches = [d for d in self.documents if self._matches(d, field, bound)]
        matches.sort(key=lambda d: d["period"])
        return [{k: d[k] for k in ("period", "job_count", "total_jobs", "prevalence_pct")} for d in matches]

    @staticmethod
    def _matches(doc: dict[str, Any], field: str, bound: dict[str, Any]) -> bool:
        if doc.get(field) != bound["@subject_id"]:
            return False
        if (doc["period_type"], doc["segment_type"], doc["segment_value"]) != (
                bound["@period_type"], bound["@segment_type"], bound["@segment_value"]):
            return False
        if "@since" in bound and doc["period"] < bound["@since"]:
            return False
        return not ("@until" in bound and doc["period"] > bound["@until"])


# ---------------------------------------------------------------- CLI

def _print_result(result: ToolResult) -> None:
    print(result.query)
    print(json.dumps(result.params))
    print(f"{'period':<8} {'jobs':>6} {'total':>7} {'pct':>7} {'ci_low':>7} {'ci_high':>7}")
    for r in result.rows:
        print(f"{r['period']:<8} {r['job_count']:>6} {r['total_jobs']:>7} {r['prevalence_pct']:>7} "
              f"{r['ci_low_pct']:>7} {r['ci_high_pct']:>7}")
    if result.note:
        print(f"note: {result.note}")
    print(f"RU: {result.ru:.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prevalence of a skill or category over time.")
    parser.add_argument("subject_id", help="skill:<id> or cat:<id>")
    parser.add_argument("--period-type", default="month", choices=sorted(PERIOD_FORMATS))
    parser.add_argument("--since")
    parser.add_argument("--until")
    parser.add_argument("--segment-type", default="all", choices=list(SEGMENT_TYPES))
    parser.add_argument("--segment-value", default="all")
    parser.add_argument("--fixture", nargs="?", const=str(FIXTURE_PATH), default=None,
                        help="read the sample fixture (optionally a given path) instead of Cosmos DB")
    args = parser.parse_args()
    setup_logging()
    settings = load_settings()
    if args.fixture:
        skills = categories = FixtureContainer(args.fixture)
    else:
        agent = settings["agent"]
        skills = get_container(settings, agent["SKILL_TRENDS_CONTAINER"])
        categories = get_container(settings, agent["CATEGORY_TRENDS_CONTAINER"])
    result = skill_trend(skills, categories, settings, args.subject_id, period_type=args.period_type,
                         since=args.since, until=args.until, segment_type=args.segment_type,
                         segment_value=args.segment_value)
    _print_result(result)


if __name__ == "__main__":
    main()
