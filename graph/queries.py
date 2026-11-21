"""Gremlin agent tools on the `skill_graph` (P2 section 10, docs/design.md section 5).

Three read-only tools, each returning an `ai_services.tool_result.ToolResult`:
- `skills_for_role`: Role –REQUIRES→ Skill for one posting year, optionally one seniority.
- `co_occurring_skills`: Skill –CO_OCCURS_WITH– Skill (stored once per pair, traversed both ways).
- `bridge_skills`: skills that connect a skill to a category in two co-occurrence hops.

Vertex ids are the prefixed contract ids (`role:Backend`, `skill:java`, `cat:rag_retrieval`),
Cosmos-encoded as in `graph.load`; each vertex is looked up with `has('pk', id).hasId(id)`, a
single-partition read. Every user value is passed as a binding, never interpolated. Rows come
from `project().by()`, so gremlinpython (GraphSON v2) returns them as plain dicts.

Usage:
  python -m graph.queries skills-for-role Backend --year 2026 [--seniority Entry] [--ai-only]
  python -m graph.queries co-occurring skill:java --year 2026
  python -m graph.queries bridge skill:react cat:rag_retrieval --year 2026
"""

from __future__ import annotations

import argparse
import logging
from typing import Any

from ai_services import vocab
from ai_services.tool_result import ToolResult
from etl.common import load_settings, setup_logging
from shared.cosmos_ids import decode_cosmos_id, encode_cosmos_id

logger = logging.getLogger(__name__)

BRIDGE_EXAMPLES = 3  # example target skills shown per bridge skill

# Edges are summed per skill: REQUIRES edges are stored per seniority.
SKILLS_FOR_ROLE = (
    "g.V().has('pk', rid).hasId(rid).outE('REQUIRES').has('period', period){filters}"
    ".group().by(inV()).by(values('job_count').sum()).unfold()"
    ".project('skill_id', 'name', 'is_ai_skill', 'job_count')"
    ".by(select(keys).values('key')).by(select(keys).values('name'))"
    ".by(select(keys).values('is_ai_skill')).by(select(values))"
    ".order().by(select('job_count'), decr).limit(n)"
)
# Order and limit the edges before projecting, so only the top n neighbours are read.
CO_OCCURRING = (
    "g.V().has('pk', sid).hasId(sid).bothE('CO_OCCURS_WITH').has('period', period)"
    ".order().by('lift', decr).by('count', decr).limit(n)"
    ".project('skill_id', 'name', 'is_ai_skill', 'count', 'lift')"
    ".by(otherV().values('key')).by(otherV().values('name')).by(otherV().values('is_ai_skill'))"
    ".by('count').by('lift')"
)
# Both hops are bounded by `fanout` (GRAPH_BRIDGE_FANOUT), because Cosmos Gremlin charges per
# vertex and edge touched. Hop 1 keeps the `fanout` strongest edges of S (by lift) and their
# neighbours X outside category C. Hop 2 runs inside the per-X `by()` scope: it keeps X's
# `fanout` strongest edges of the same period, then only the targets Y that are not S and
# belong to C. So at most fanout * fanout edges are read. Ranking happens in Python.
BRIDGE = (
    "g.V().has('pk', sid).hasId(sid).bothE('CO_OCCURS_WITH').has('period', period)"
    ".order().by('lift', decr).limit(fanout).as('e1')"
    ".otherV().not(hasId(sid)).not(out('BELONGS_TO').hasId(cid))"
    ".project('skill_id', 'name', 'is_ai_skill', 'lift_to_source', 'targets')"
    ".by('key').by('name').by('is_ai_skill').by(select('e1').values('lift'))"
    ".by(bothE('CO_OCCURS_WITH').has('period', period)"
    ".order().by('lift', decr).limit(fanout)"
    ".where(otherV().not(hasId(sid)).out('BELONGS_TO').hasId(cid))"
    ".project('skill_id', 'name', 'lift').by(otherV().values('key')).by(otherV().values('name')).by('lift')"
    ".fold())"
)


# ---------------------------------------------------------------- validation and settings

def _top_n(settings: dict[str, Any], top_n: int | None) -> int:
    agent = settings["agent"]
    if top_n is None:
        return int(agent["GRAPH_TOP_N"])
    return max(1, min(int(top_n), int(agent["GRAPH_MAX_N"])))


def _check_year(settings: dict[str, Any], year: str) -> str:
    allowed = vocab.years(settings)
    if not isinstance(year, str) or year not in allowed:
        raise ValueError(f"year must be one of {allowed} (a string), got {year!r}")
    return year


def _check_prefixed(value: str, prefix: str, what: str) -> str:
    if not isinstance(value, str) or not value.startswith(prefix) or len(value) == len(prefix):
        raise ValueError(f"{what} must look like '{prefix}<id>', got {value!r}")
    return value


def _check_role_family(settings: dict[str, Any], role_family: str) -> str:
    allowed = vocab.role_families(settings)
    if role_family not in allowed:
        raise ValueError(f"role_family must be one of {allowed}, got {role_family!r}")
    return role_family


def _check_seniority(seniority: str | None) -> str | None:
    allowed = vocab.seniority_levels()
    if seniority is not None and seniority not in allowed:
        raise ValueError(f"seniority must be one of {allowed}, got {seniority!r}")
    return seniority


# ---------------------------------------------------------------- query builders

def skills_for_role_query(role_vid: str, period: str, *, seniority: str | None, ai_only: bool,
                          n: int) -> tuple[str, dict[str, Any]]:
    """Gremlin text and bindings for `skills_for_role`; `role_vid` is the encoded vertex id."""
    filters, bindings = "", {"rid": role_vid, "period": period, "n": n}
    if seniority is not None:
        filters += ".has('seniority', seniority)"
        bindings["seniority"] = seniority
    if ai_only:
        filters += ".where(inV().has('is_ai_skill', true))"
    return SKILLS_FOR_ROLE.format(filters=filters), bindings


def co_occurring_query(skill_vid: str, period: str, n: int) -> tuple[str, dict[str, Any]]:
    return CO_OCCURRING, {"sid": skill_vid, "period": period, "n": n}


def bridge_query(skill_vid: str, category_vid: str, period: str, fanout: int) -> tuple[str, dict[str, Any]]:
    return BRIDGE, {"sid": skill_vid, "cid": category_vid, "period": period, "fanout": fanout}


# ---------------------------------------------------------------- execution and parsing

def run(gremlin: Any, query: str, bindings: dict[str, Any]) -> tuple[list[Any], float]:
    """Submit one query; return its results and request charge in RU."""
    result_set = gremlin.submit(query, bindings)
    items = result_set.all().result()
    ru = float((result_set.status_attributes or {}).get("x-ms-total-request-charge", 0))
    logger.info("Gremlin query: %d results, %.1f RU", len(items), ru)
    return items, ru


def _key(value: Any) -> str | None:
    return None if value is None else decode_cosmos_id(str(value))


def _int(value: Any) -> int:
    return int(round(float(value))) if value is not None else 0


def _float(value: Any) -> float | None:
    return None if value is None else round(float(value), 3)


def _skill(item: dict[str, Any]) -> dict[str, Any]:
    return {"skill_id": _key(item.get("skill_id")), "name": item.get("name"),
            "is_ai_skill": bool(item.get("is_ai_skill"))}


def parse_role_rows(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{**_skill(i), "job_count": _int(i.get("job_count"))} for i in items]


def parse_co_rows(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{**_skill(i), "count": _int(i.get("count")), "lift": _float(i.get("lift"))} for i in items]


def rank_bridges(items: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    """Keep bridge skills with at least one target; rank by target count, then path strength."""
    rows = []
    for item in items:
        targets = item.get("targets") or []
        if not targets:
            continue
        lift_to_source = _float(item.get("lift_to_source"))
        best_target_lift = max(_float(t.get("lift")) or 0.0 for t in targets)
        rows.append({
            **_skill(item),
            "score": len(targets),
            "lift_to_source": lift_to_source,
            "path_lift": round(min(lift_to_source or 0.0, best_target_lift), 3),
            "example_targets": [{"skill_id": _key(t.get("skill_id")), "name": t.get("name"),
                                 "lift": _float(t.get("lift"))} for t in targets[:BRIDGE_EXAMPLES]],
        })
    rows.sort(key=lambda r: (-r["score"], -r["path_lift"], r["skill_id"] or ""))
    return rows[:n]


# ---------------------------------------------------------------- tools

def skills_for_role(gremlin: Any, settings: dict, role_family: str, *, year: str, seniority: str | None = None,
                    ai_only: bool = False, top_n: int | None = None) -> ToolResult:
    """Top skills that postings of one role family require in one year.

    Without `seniority` the per-seniority REQUIRES edges are summed per skill. Rows: skill_id,
    name, is_ai_skill, job_count, ordered by job_count descending.
    """
    role_id = f"role:{_check_role_family(settings, role_family)}"
    query, bindings = skills_for_role_query(
        encode_cosmos_id(role_id), _check_year(settings, year), seniority=_check_seniority(seniority),
        ai_only=ai_only, n=_top_n(settings, top_n))
    items, ru = run(gremlin, query, bindings)
    rows = parse_role_rows(items)
    note = None
    if not rows:
        what = " AI-skill" if ai_only else ""
        level = f" at seniority {seniority}" if seniority else ""
        note = f"no{what} REQUIRES edges for {role_id}{level} in {year}"
    return ToolResult("skills_for_role", rows, query, bindings, ru, note)


def co_occurring_skills(gremlin: Any, settings: dict, skill_id: str, *, year: str,
                        top_n: int | None = None) -> ToolResult:
    """Skills that co-occur with `skill_id` in one year, ordered by lift (then shared postings).

    Rows: skill_id, name, is_ai_skill, count (shared postings), lift.
    """
    _check_prefixed(skill_id, "skill:", "skill_id")
    query, bindings = co_occurring_query(encode_cosmos_id(skill_id), _check_year(settings, year), _top_n(settings, top_n))
    items, ru = run(gremlin, query, bindings)
    rows = parse_co_rows(items)
    note = None if rows else f"no CO_OCCURS_WITH edges for {skill_id} in {year}"
    return ToolResult("co_occurring_skills", rows, query, bindings, ru, note)


def bridge_skills(gremlin: Any, settings: dict, skill_id: str, category_id: str, *, year: str,
                  top_n: int | None = None) -> ToolResult:
    """Skills X that connect skill S to category C: S –CO_OCCURS_WITH– X –CO_OCCURS_WITH– Y –BELONGS_TO→ C.

    Both hops use edges of the same year; X is not S and not in C, Y is not S. Both hops are
    bounded by `GRAPH_BRIDGE_FANOUT` (Cosmos Gremlin charges per vertex and edge touched): X is
    one of the fanout neighbours of S with the highest lift, and Y is one of the fanout
    neighbours of X with the highest lift. Score = number of distinct target skills Y in C among
    those strongest neighbours of X; ties are broken by path_lift = min(lift(S, X), max lift(X, Y)),
    the strength of X's best path.
    Rows: skill_id, name, is_ai_skill (of X), score, lift_to_source, path_lift and up to
    three example_targets (skill_id, name, lift), strongest first.
    """
    _check_prefixed(skill_id, "skill:", "skill_id")
    _check_prefixed(category_id, "cat:", "category_id")
    query, bindings = bridge_query(encode_cosmos_id(skill_id), encode_cosmos_id(category_id),
                                   _check_year(settings, year), int(settings["agent"]["GRAPH_BRIDGE_FANOUT"]))
    items, ru = run(gremlin, query, bindings)
    rows = rank_bridges(items, _top_n(settings, top_n))
    note = None if rows else f"no bridge skills from {skill_id} to {category_id} in {year}"
    return ToolResult("bridge_skills", rows, query, bindings, ru, note)


# ---------------------------------------------------------------- CLI

def _print(result: ToolResult) -> None:
    print(f"{result.tool}  ({result.ru:.1f} RU)\n  {result.query}\n  {result.params}")
    if result.note:
        print(f"  note: {result.note}")
    for row in result.rows:
        print("   ", row)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("skills-for-role")
    p.add_argument("role_family")
    p.add_argument("--seniority")
    p.add_argument("--ai-only", action="store_true")
    p = sub.add_parser("co-occurring")
    p.add_argument("skill_id")
    p = sub.add_parser("bridge")
    p.add_argument("skill_id")
    p.add_argument("category_id")
    for p in sub.choices.values():
        p.add_argument("--year", required=True)
        p.add_argument("--top-n", type=int)
    args = parser.parse_args()
    setup_logging()
    settings = load_settings()

    from graph.load import get_client  # imported here so the tools load without the driver setup

    gremlin = get_client(settings, pool_size=1)
    try:
        if args.command == "skills-for-role":
            result = skills_for_role(gremlin, settings, args.role_family, year=args.year,
                                     seniority=args.seniority, ai_only=args.ai_only, top_n=args.top_n)
        elif args.command == "co-occurring":
            result = co_occurring_skills(gremlin, settings, args.skill_id, year=args.year, top_n=args.top_n)
        else:
            result = bridge_skills(gremlin, settings, args.skill_id, args.category_id,
                                   year=args.year, top_n=args.top_n)
    finally:
        gremlin.close()
    _print(result)


if __name__ == "__main__":
    main()
