"""Pure logic for the Job search page: sample jobs, a local stand-in search and result shaping.

Until S7 loads the `jobs` container, the page searches a hand-written sample
(tests/fixtures/jobs_sample.json) with `sample_search`, a keyword ranker that honours the same
filters as `ai_services.search.hybrid_search` and returns the same row shape and ToolResult, so
the page code does not change when it switches to the live container.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from ai_services.search import SNIPPET_CHARS, TOOL_NAME, clamp_top_k, extract_terms, validate_choice
from ai_services.tool_result import ToolResult
from ai_services.vocab import role_families, seniority_levels

SAMPLE_PATH = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "jobs_sample.json"

REMOTE_CHOICES: dict[str, bool | None] = {"Any": None, "Remote only": True, "Not remote": False}

# Same fields as the hybrid_search projection (ai_services.search.PROJECTION).
PROJECTED_FIELDS = ("job_id", "title", "company_name", "role_family", "seniority", "locations", "remote",
                    "copy_count", "copy_locations",
                    "posted_month", "apply_url", "embedding_source")

# Keyword weights of the local stand-in: a title hit counts more than a description hit.
TITLE_WEIGHT = 2
DESCRIPTION_WEIGHT = 1

SAMPLE_QUERY_TEXT = ("local keyword match over title and description_text (sample stand-in for "
                     "hybrid_search; no vector, no Cosmos DB)")


def load_sample_jobs(path: Path = SAMPLE_PATH) -> list[dict[str, Any]]:
    """Documents of the hand-written sample, in the `jobs` container format."""
    with open(path, encoding="utf-8") as f:
        return list(json.load(f)["documents"])


def remote_value(choice: str) -> bool | None:
    """Sidebar label to the `remote` argument of hybrid_search."""
    return REMOTE_CHOICES[choice]


def top_k_bounds(settings: dict[str, Any]) -> tuple[int, int]:
    """(default, maximum) for the result-count control, from `agent` settings."""
    agent = settings["agent"]
    return clamp_top_k(None, agent), int(agent["SEARCH_MAX_K"])


def _passes_filters(doc: dict[str, Any], *, role_family: str | None, seniority: str | None,
                    remote: bool | None, active_only: bool) -> bool:
    """Same WHERE rules as ai_services.search.build_query."""
    # Cosmos IS_NULL(c.duplicate_of) is false for a missing field, so such docs are dropped there too.
    if "duplicate_of" not in doc or doc["duplicate_of"] is not None:
        return False
    if active_only and doc.get("is_active") is not True:
        return False
    if role_family is not None and doc.get("role_family") != role_family:
        return False
    if seniority is not None and doc.get("seniority") != seniority:
        return False
    if remote is True and doc.get("remote") is not True:
        return False
    if remote is False and doc.get("remote") is True:  # null / missing counts as not remote
        return False
    return True


def keyword_score(doc: dict[str, Any], terms: list[str]) -> int:
    """Weighted count of query terms found in the title and the description."""
    title = (doc.get("title") or "").lower()
    description = (doc.get("description_text") or "").lower()
    return sum(TITLE_WEIGHT * (t in title) + DESCRIPTION_WEIGHT * (t in description) for t in terms)


def shape_row(doc: dict[str, Any], score: int) -> dict[str, Any]:
    """The hybrid_search row shape (projection, snippet, title_only) plus the local score."""
    row = {f: doc.get(f) for f in PROJECTED_FIELDS}
    row["description_snippet"] = (doc.get("description_text") or "")[:SNIPPET_CHARS]
    row["title_only"] = doc.get("embedding_source") == "title"
    row["score"] = score
    return row


def _sample_note(rows: list[dict[str, Any]], terms: list[str]) -> str:
    notes = ["Sample stand-in: keyword match on hand-written jobs, not the real hybrid search."]
    if not rows:
        notes.append("No matching postings found.")
    title_only = sum(r["title_only"] for r in rows)
    if title_only:
        notes.append(f"{title_only} result(s) have no description and were matched on the title only "
                     "(title_only: true).")
    if not terms:
        notes.append("The query has no usable keywords; showing the filtered sample by posting month.")
    return " ".join(notes)


def sample_search(docs: list[dict[str, Any]], settings: dict[str, Any], query: str, *,
                  role_family: str | None = None, seniority: str | None = None, remote: bool | None = None,
                  active_only: bool = True, top_k: int | None = None) -> ToolResult:
    """Local stand-in for hybrid_search over sample documents; same arguments, errors and result type.

    Postings without any query term are dropped when the query has keywords; ties are broken by the
    newer posting month, then job_id, so the order is deterministic.
    """
    if not query or not query.strip():
        raise ValueError("query must not be empty")
    validate_choice(role_family, role_families(settings), "role_family")
    validate_choice(seniority, seniority_levels(), "seniority")
    k = clamp_top_k(top_k, settings["agent"])
    terms = extract_terms(query)
    scored = [(keyword_score(d, terms), d) for d in docs
              if _passes_filters(d, role_family=role_family, seniority=seniority, remote=remote,
                                 active_only=active_only)]
    if terms:
        scored = [(s, d) for s, d in scored if s > 0]
    scored.sort(key=lambda sd: sd[1].get("job_id") or "")
    scored.sort(key=lambda sd: (sd[0], sd[1].get("posted_month") or ""), reverse=True)
    rows = [shape_row(d, s) for s, d in scored[:k]]
    params = {"@k": k, "@terms": terms, "@role_family": role_family, "@seniority": seniority,
              "@remote": remote, "@active_only": active_only}
    return ToolResult(tool=TOOL_NAME, rows=rows, query=SAMPLE_QUERY_TEXT, params=params, ru=0.0,
                      note=_sample_note(rows, terms))


def format_locations(locations: Any) -> str:
    """Locations array as one line; empty when missing."""
    if not locations:
        return ""
    if isinstance(locations, str):
        return locations
    return " | ".join(str(x) for x in locations)


def other_locations(row: dict[str, Any]) -> list[str]:
    """Locations of the job's other location copies (S7 `copy_locations`), minus its own locations."""
    own = set(row.get("locations") or [])
    return [str(x) for x in row.get("copy_locations") or [] if x not in own]


def format_remote(remote: Any) -> str:
    return {True: "Remote", False: "On-site / hybrid"}.get(remote, "Not stated")


def results_table(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """One line per result in rank order, with readable column names."""
    records = [{
        "Rank": i,
        "Title": r.get("title") or "",
        "Company": r.get("company_name") or "",
        "Location": format_locations(r.get("locations")),
        "Other locations": format_locations(other_locations(r)),
        "Remote": format_remote(r.get("remote")),
        "Seniority": r.get("seniority") or "",
        "Role family": r.get("role_family") or "",
        "Posted": r.get("posted_month") or "",
        "Title only": bool(r.get("title_only")),
        "Score": r.get("score"),
        "Link": r.get("apply_url") or None,
    } for i, r in enumerate(rows, start=1)]
    columns = ["Rank", "Title", "Company", "Location", "Other locations", "Remote", "Seniority", "Role family", "Posted",
               "Title only", "Score", "Link"]
    frame = pd.DataFrame(records, columns=columns)
    if not frame["Other locations"].astype(bool).any():  # no location copies among the results
        frame = frame.drop(columns="Other locations")
    if frame["Score"].isna().all():  # live hybrid search rows carry rank only, no score
        frame = frame.drop(columns="Score")
    return frame


def _also_at(row: dict[str, Any]) -> str:
    others = other_locations(row)
    return f"+{len(others)} other location{'s' if len(others) != 1 else ''}" if others else ""


def card_caption(row: dict[str, Any], rank: int) -> str:
    """One-line summary under a result card's title."""
    parts = [f"#{rank}", row.get("company_name") or "Unknown company", format_locations(row.get("locations")),
             _also_at(row), format_remote(row.get("remote")), row.get("seniority") or "", row.get("role_family") or "",
             f"posted {row['posted_month']}" if row.get("posted_month") else ""]
    if row.get("score") is not None:
        parts.append(f"score {row['score']}")
    if row.get("title_only"):
        parts.append("title only")
    return " · ".join(p for p in parts if p)
