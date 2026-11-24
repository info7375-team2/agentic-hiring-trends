"""Hybrid job search: Cosmos DB RRF over vector distance and full-text score (agent tool).

`hybrid_search` embeds the question, ranks `jobs` documents by Reciprocal Rank Fusion of
VectorDistance on `/embedding` and FullTextScore on each `agent.SEARCH_FULLTEXT_FIELDS`
path, filters in WHERE (duplicates always hidden), and returns a small projection.

Command line:
  python -m ai_services.search "java developer" [--database pilot] [--role Backend]
      [--seniority Senior] [--remote yes|no] [--all] [--top-k 10]
"""

from __future__ import annotations

import argparse
import logging
import re
from typing import Any

from ai_services.cosmos import get_container, run_query
from ai_services.tool_result import ToolResult
from ai_services.vocab import role_families, seniority_levels

logger = logging.getLogger(__name__)

TOOL_NAME = "hybrid_search"

# Search hides duplicates (docs/design.md section 6); `duplicate_of` is always written, null if none.
DUPLICATE_FILTER = "IS_NULL(c.duplicate_of)"

# remote=False means "not marked remote": null / missing remote counts as not remote.
NOT_REMOTE_FILTER = "NOT IS_DEFINED(c.remote) OR IS_NULL(c.remote) OR c.remote = false"

# Implementation limits, not tuning knobs, so they stay here rather than in settings.yaml:
# MAX_TERMS keeps each FullTextScore call short (long keyword lists only add RU and noise),
# and SNIPPET_CHARS keeps the projection small enough for the model context.
MAX_TERMS = 8            # full-text terms passed to each FullTextScore
MIN_TERM_LEN = 2         # shorter tokens are dropped ("a", "x")
SNIPPET_CHARS = 300
STOPWORDS = frozenset("""
    a an and are as at be by for from has have in into is it its of on or that the this to was
    were will with who what which where when how any all some our your their my me i we you
    looking want find show give list role roles job jobs position positions posting postings
    opening openings work working
""".split())

# Projection: never the embedding or the full description.
# copy_count / copy_locations: the other location copies of a kept job (S7; absent until then).
PROJECTION = ("c.job_id, c.title, c.company_name, c.role_family, c.seniority, c.locations, c.remote, "
              "c.copy_count, c.copy_locations, "
              f"c.posted_month, c.apply_url, c.embedding_source, "
              f"SUBSTRING(c.description_text, 0, {SNIPPET_CHARS}) AS description_snippet")

_TOKEN = re.compile(r"[a-z0-9][a-z0-9+#.\-]*")
_FIELD = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$")


def extract_terms(query: str, max_terms: int = MAX_TERMS) -> list[str]:
    """Lower-cased full-text terms: stopwords and very short tokens dropped, deduplicated, capped."""
    terms: list[str] = []
    for token in _TOKEN.findall(query.lower()):
        token = token.rstrip(".-")
        if len(token) < MIN_TERM_LEN or token in STOPWORDS or token in terms:
            continue
        terms.append(token)
        if len(terms) == max_terms:
            break
    return terms


def clamp_top_k(top_k: int | None, agent: dict[str, Any]) -> int:
    """`top_k` limited to [1, SEARCH_MAX_K]; default SEARCH_TOP_K."""
    if top_k is None:
        top_k = agent["SEARCH_TOP_K"]
    return max(1, min(int(top_k), int(agent["SEARCH_MAX_K"])))


def validate_choice(value: str | None, allowed: list[str], name: str) -> None:
    if value is not None and value not in allowed:
        raise ValueError(f"Unknown {name} {value!r}; expected one of {', '.join(allowed)}")


def _fulltext_fields(agent: dict[str, Any]) -> list[str]:
    fields = list(agent["SEARCH_FULLTEXT_FIELDS"])
    for f in fields:
        if not _FIELD.match(f):
            raise ValueError(f"Invalid full-text field name in settings: {f!r}")
    return fields


def build_query(
    fields: list[str], terms: list[str], top_k: int, *, role_family: str | None = None,
    seniority: str | None = None, remote: bool | None = None, active_only: bool = True,
) -> tuple[str, list[dict[str, Any]]]:
    """SQL text and the parameters other than the vector (@v is added by the caller).

    Only settings field names are inlined; `top_k` and user values are bound parameters.
    Each filter is parenthesised before joining with AND, so an OR inside one cannot leak.
    """
    where = [DUPLICATE_FILTER]
    params: list[dict[str, Any]] = [{"name": "@k", "value": int(top_k)}]
    if active_only:
        where.append("c.is_active = true")
    for name, value in (("role_family", role_family), ("seniority", seniority)):
        if value is not None:
            where.append(f"c.{name} = @{name}")
            params.append({"name": f"@{name}", "value": value})
    if remote is True:
        where.append("c.remote = @remote")
        params.append({"name": "@remote", "value": True})
    elif remote is False:
        where.append(NOT_REMOTE_FILTER)

    vector_rank = "VectorDistance(c.embedding, @v)"
    if terms:
        term_args = ", ".join(f"@t{i}" for i in range(len(terms)))
        params += [{"name": f"@t{i}", "value": t} for i, t in enumerate(terms)]
        scores = ", ".join(f"FullTextScore(c.{f}, {term_args})" for f in fields)
        order = f"ORDER BY RANK RRF({vector_rank}, {scores})"
    else:
        order = f"ORDER BY {vector_rank}"
    sql = f"SELECT TOP @k {PROJECTION} FROM c WHERE {' AND '.join(f'({w})' for w in where)} {order}"
    return sql, params


def _shape_row(item: dict[str, Any]) -> dict[str, Any]:
    row = dict(item)
    row.pop("embedding", None)          # never in the projection; guard against SELECT changes
    row.pop("description_text", None)
    row["title_only"] = row.get("embedding_source") == "title"
    return row


def _note(rows: list[dict[str, Any]], terms: list[str]) -> str | None:
    notes = []
    if not rows:
        notes.append("No matching postings found.")
    title_only = sum(r["title_only"] for r in rows)
    if title_only:
        notes.append(f"{title_only} result(s) have no description and were matched on the title only "
                     "(title_only: true).")
    if not terms:
        notes.append("The query has no usable keywords; ranked by vector similarity only.")
    return " ".join(notes) or None


def hybrid_search(container, openai_client, settings: dict, query: str, *, role_family: str | None = None,
                  seniority: str | None = None, remote: bool | None = None, active_only: bool = True,
                  top_k: int | None = None) -> ToolResult:
    """Hybrid (vector + full-text, RRF) search over `jobs`; duplicates always hidden.

    `remote`: True keeps postings marked remote; False keeps the rest (false, null or missing).
    Raises ValueError for an empty query or an unknown role_family / seniority.
    """
    if not query or not query.strip():
        raise ValueError("query must not be empty")
    validate_choice(role_family, role_families(settings), "role_family")
    validate_choice(seniority, seniority_levels(), "seniority")
    agent, ai = settings["agent"], settings["ai"]
    k = clamp_top_k(top_k, agent)
    terms = extract_terms(query)
    sql, params = build_query(_fulltext_fields(agent), terms, k, role_family=role_family,
                              seniority=seniority, remote=remote, active_only=active_only)

    vector = openai_client.embeddings.create(
        model=ai["EMBED_MODEL"], input=[query], dimensions=ai["EMBED_DIM"]
    ).data[0].embedding
    items, ru = run_query(container, sql, [{"name": "@v", "value": vector}] + params)
    rows = [_shape_row(i) for i in items]
    logger.info("hybrid_search %r: %d rows, %.1f RU", query, len(rows), ru)

    shown = {"@v": f"<{len(vector)}-d vector>", **{p["name"]: p["value"] for p in params}}
    return ToolResult(tool=TOOL_NAME, rows=rows, query=sql, params=shown, ru=ru, note=_note(rows, terms))


def _parse_remote(value: str) -> bool:
    if value.lower() in ("yes", "true", "1"):
        return True
    if value.lower() in ("no", "false", "0"):
        return False
    raise argparse.ArgumentTypeError("--remote takes yes or no")


def main() -> None:
    from ai_services.common import get_openai_client, load_settings, setup_logging

    settings = load_settings()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("query")
    parser.add_argument("--database", help="NoSQL database (default: azure.nosql_database)")
    parser.add_argument("--role", choices=role_families(settings))
    parser.add_argument("--seniority", choices=seniority_levels())
    parser.add_argument("--remote", type=_parse_remote)
    parser.add_argument("--all", action="store_true", help="include closed postings")
    parser.add_argument("--top-k", type=int)
    args = parser.parse_args()
    setup_logging()
    for noisy in ("azure", "httpx"):  # request and header dumps at INFO
        logging.getLogger(noisy).setLevel(logging.WARNING)
    container = get_container(settings, settings["agent"]["JOBS_CONTAINER"], database=args.database)
    result = hybrid_search(container, get_openai_client(settings), settings, args.query,
                           role_family=args.role, seniority=args.seniority, remote=args.remote,
                           active_only=not args.all, top_k=args.top_k)
    print(result.query)
    print(result.params)
    print(f"{len(result.rows)} results, {result.ru:.1f} RU")
    for r in result.rows:
        tag = "TTL" if r["title_only"] else "   "
        print(f"  {tag} {r.get('company_name') or '':<25} {r.get('title')}")
    if result.note:
        print(f"Note: {result.note}")


if __name__ == "__main__":
    main()
