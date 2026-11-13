"""Snapshot profiling for the open-apply-jobs dataset.

Reports the available snapshot dates (MIN/MAX, distinct count, missing dates in the
initial-load range) and row counts per date and per source. Only the Hive partition
columns are touched; `description_html` is never read.

Run:
    python -m etl.profiling                      # initial-load range from settings
    python -m etl.profiling --start 2026-10-01 --end 2026-10-07
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import duckdb
import pandas as pd
from tqdm import tqdm

from etl.common import get_connection, load_env, load_settings, project_path, setup_logging

logger = logging.getLogger(__name__)

HF_API_TREE = "https://huggingface.co/api/datasets/{repo}/tree/main/data"
DATE_DIR_RE = re.compile(r"date=(\d{4}-\d{2}-\d{2})$")


def list_snapshot_dates(repo: str) -> list[date]:
    """List the `date=YYYY-MM-DD` partition folders via the Hugging Face tree API.

    A non-recursive listing is much cheaper than globbing every Parquet file.
    """
    url: str | None = HF_API_TREE.format(repo=repo)
    headers = {"User-Agent": "agentic-hiring-trends-etl"}
    token = os.getenv("HF_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    dates: list[date] = []
    while url:
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                entries = json.load(resp)
                url = _next_page(resp.headers.get("Link"))
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                raise RuntimeError(
                    "Hugging Face rate limit reached (HTTP 429). Set HF_TOKEN in .env "
                    "or wait a few minutes and retry."
                ) from exc
            raise
        for entry in entries:
            match = DATE_DIR_RE.search(entry.get("path", ""))
            if entry.get("type") == "directory" and match:
                dates.append(date.fromisoformat(match.group(1)))
    return sorted(set(dates))


def _next_page(link_header: str | None) -> str | None:
    """Return the rel="next" URL from an HTTP Link header, if any."""
    if not link_header:
        return None
    match = re.search(r'<([^>]+)>;\s*rel="next"', link_header)
    return match.group(1) if match else None


def missing_dates(available: list[date], start: date, end: date) -> list[date]:
    """Calendar dates in [start, end] that have no snapshot."""
    have = set(available)
    days = (end - start).days + 1
    return [start + timedelta(days=i) for i in range(days) if start + timedelta(days=i) not in have]


def count_rows_for_date(
    con: duckdb.DuckDBPyConnection, dataset_path: str, snapshot: date
) -> pd.DataFrame:
    """Row counts per source for one snapshot date (partition columns only)."""
    date_glob = dataset_path.replace("date=*", f"date={snapshot.isoformat()}")
    query = """
        SELECT CAST(date AS VARCHAR) AS date, source, COUNT(*) AS row_count
        FROM read_parquet(?, hive_partitioning = true)
        GROUP BY ALL
    """
    return con.execute(query, [date_glob]).df()


def count_rows(
    con: duckdb.DuckDBPyConnection, dataset_path: str, snapshots: list[date]
) -> pd.DataFrame:
    """Row counts per (date, source) for the given snapshot dates."""
    frames = []
    for snapshot in tqdm(snapshots, desc="Counting rows", unit="date"):
        frames.append(count_rows_for_date(con, dataset_path, snapshot))
    if not frames:
        return pd.DataFrame(columns=["date", "source", "row_count"])
    result = pd.concat(frames, ignore_index=True)
    return result.sort_values(["date", "source"]).reset_index(drop=True)


def build_summary(
    available: list[date], range_start: date, range_end: date, gaps: list[date]
) -> pd.DataFrame:
    """One-row-per-metric summary of snapshot dates."""
    in_range = [d for d in available if range_start <= d <= range_end]
    rows = [
        ("min_snapshot_date", available[0].isoformat() if available else ""),
        ("max_snapshot_date", available[-1].isoformat() if available else ""),
        ("distinct_snapshot_dates", len(available)),
        ("range_start", range_start.isoformat()),
        ("range_end", range_end.isoformat()),
        ("range_calendar_days", (range_end - range_start).days + 1),
        ("range_snapshot_dates", len(in_range)),
        ("range_missing_dates", len(gaps)),
    ]
    return pd.DataFrame(rows, columns=["metric", "value"])


def write_csvs(out_dir: Path, tables: dict[str, pd.DataFrame]) -> None:
    """Write each table to `<out_dir>/<name>.csv`, replacing earlier runs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        path = out_dir / f"{name}.csv"
        df.to_csv(path, index=False)
        logger.info("Wrote %s (%d rows)", path, len(df))


def write_report(
    path: Path,
    summary: pd.DataFrame,
    gaps: list[date],
    per_source: pd.DataFrame,
    per_date: pd.DataFrame,
) -> None:
    """Write a short Markdown summary of the profiling results."""
    s = dict(zip(summary["metric"], summary["value"]))
    run_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# Snapshot Profiling",
        "",
        f"Generated by `python -m etl.profiling` on {run_at}. "
        "Full results: `data/profiling/*.csv` (not committed).",
        "",
        "## Snapshot dates",
        "",
        f"- Dataset: {s['min_snapshot_date']} to {s['max_snapshot_date']}, "
        f"{s['distinct_snapshot_dates']} distinct snapshot dates.",
        f"- Profiled range: {s['range_start']} to {s['range_end']} "
        f"({s['range_calendar_days']} calendar days, {s['range_snapshot_dates']} with a snapshot).",
        f"- Missing dates in range: {s['range_missing_dates']}"
        + (f" ({', '.join(d.isoformat() for d in gaps)})" if gaps else ""),
        "",
    ]
    if not per_date.empty:
        rc = per_date["row_count"]
        lines += [
            "## Rows per snapshot date",
            "",
            f"- Total rows in range: {int(rc.sum()):,}",
            f"- Per date: min {int(rc.min()):,}, median {int(rc.median()):,}, max {int(rc.max()):,}",
            f"- Smallest snapshot: {per_date.loc[rc.idxmin(), 'date']}; "
            f"largest: {per_date.loc[rc.idxmax(), 'date']}",
            "",
            "## Rows per source (summed over the range)",
            "",
            "| Source | Rows | Snapshot dates | First date | Last date |",
            "|---|---:|---:|---|---|",
        ]
        for row in per_source.itertuples(index=False):
            lines.append(
                f"| {row.source} | {int(row.row_count):,} | {int(row.date_count)} "
                f"| {row.first_date} | {row.last_date} |"
            )
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Wrote %s", path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Profile dataset snapshot dates and row counts.")
    parser.add_argument("--start", type=date.fromisoformat, help="Range start (default: initial load)")
    parser.add_argument("--end", type=date.fromisoformat, help="Range end (default: initial load)")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    load_env()
    args = parse_args()
    settings = load_settings()
    dataset = settings["dataset"]
    initial = settings["scope"]["initial_load"]
    range_start: date = args.start or initial["start_date"]
    range_end: date = args.end or initial["end_date"]

    logger.info("Listing snapshot dates for %s", dataset["name"])
    available = list_snapshot_dates(dataset["name"])
    gaps = missing_dates(available, range_start, range_end)
    in_range = [d for d in available if range_start <= d <= range_end]
    logger.info(
        "Found %d snapshot dates; %d in range, %d missing", len(available), len(in_range), len(gaps)
    )

    con = get_connection()
    per_date_source = count_rows(con, dataset["path"], in_range)
    per_date = per_date_source.groupby("date", as_index=False)["row_count"].sum()
    per_source = (
        per_date_source.groupby("source")
        .agg(
            row_count=("row_count", "sum"),
            date_count=("date", "nunique"),
            first_date=("date", "min"),
            last_date=("date", "max"),
        )
        .reset_index()
        .sort_values("row_count", ascending=False)
    )
    summary = build_summary(available, range_start, range_end, gaps)

    paths = settings["paths"]
    write_csvs(
        project_path(paths["profiling_dir"]),
        {
            "date_summary": summary,
            "missing_dates": pd.DataFrame({"date": [d.isoformat() for d in gaps]}),
            "rows_per_date": per_date,
            "rows_per_source": per_source,
            "rows_per_date_source": per_date_source,
        },
    )
    write_report(project_path(paths["profiling_report"]), summary, gaps, per_source, per_date)


if __name__ == "__main__":
    main()
