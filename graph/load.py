"""Load `graph_vertices.parquet` / `graph_edges.parquet` into the Cosmos DB Gremlin graph.

Input files follow `docs/data_contract.md`:
- vertices: `id`, `label` (Company / Role / Skill / SkillCategory), `name`, `is_ai_skill` (Skill only)
- edges: `label`, `out_id`, `in_id`, `period`, `seniority` (REQUIRES only), `job_count` / `count`,
  `lift` (CO_OCCURS_WITH only)

Every vertex id is encoded with `shared.cosmos_ids` (Cosmos rejects `/ \\ ? #` in ids) and is
also the partition key `/pk`; the original id is kept in the `key` property. Edge ids are
deterministic (label, endpoints, period, seniority), so re-running upserts instead of
duplicating: vertices are created once and their properties replaced, and edges are created
once and their counts updated.

Usage: python -m graph.load [--vertices PATH] [--edges PATH] [--workers N]
"""

from __future__ import annotations

import argparse
import logging
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd
from gremlin_python.driver import client, serializer
from tqdm import tqdm

from etl.common import load_env, load_settings, project_path, setup_logging
from shared.cosmos_ids import encode_cosmos_id

logger = logging.getLogger(__name__)

VERTEX_PROPERTIES = ["name", "is_ai_skill"]
EDGE_PROPERTIES = ["period", "seniority", "job_count", "count", "lift"]

UPSERT_VERTEX = (
    "g.V().has('pk', vid).hasId(vid).fold()"
    ".coalesce(unfold(), addV(lbl).property('id', vid).property('pk', vid))"
    ".property(single, 'key', key)"
)
UPSERT_EDGE = (
    "g.V().has('pk', o).hasId(o)"
    ".coalesce(outE(lbl).hasId(eid), addE(lbl).to(g.V().has('pk', i).hasId(i)).property('id', eid))"
)


def get_client(settings: dict[str, Any], pool_size: int) -> client.Client:
    load_env()
    database, graph = settings["azure"]["gremlin_database"], settings["azure"]["gremlin_graph"]
    return client.Client(
        os.environ["GREMLIN_ENDPOINT"], "g",
        username=f"/dbs/{database}/colls/{graph}",
        password=os.environ["GREMLIN_KEY"],
        message_serializer=serializer.GraphSONSerializersV2d0(),  # Cosmos DB has no GraphSON v3
        pool_size=pool_size,
    )


def submit(gremlin: client.Client, query: str, bindings: dict[str, Any]) -> float:
    """Run one query; return its request charge in RU."""
    result_set = gremlin.submit(query, bindings)
    result_set.all().result()
    return float(result_set.status_attributes.get("x-ms-total-request-charge", 0))


def _value(v: Any) -> Any | None:
    """Parquet value → Gremlin binding; None for missing values (the property is skipped)."""
    if v is None or v is pd.NA or (isinstance(v, float) and math.isnan(v)):
        return None
    return v.item() if hasattr(v, "item") else v


def _with_properties(query: str, row: dict[str, Any], names: list[str], cardinality: str) -> tuple[str, dict]:
    bindings = {}
    for name in names:
        value = _value(row.get(name))
        if value is not None:
            query += f".property({cardinality}'{name}', p_{name})"
            bindings[f"p_{name}"] = value
    return query, bindings


def vertex_query(row: dict[str, Any]) -> tuple[str, dict]:
    query, bindings = _with_properties(UPSERT_VERTEX, row, VERTEX_PROPERTIES, "single, ")
    vid = encode_cosmos_id(row["id"])
    return query, {"vid": vid, "lbl": row["label"], "key": row["id"], **bindings}


def edge_id(row: dict[str, Any]) -> str:
    parts = [row["label"], row["out_id"], row["in_id"], _value(row.get("period")), _value(row.get("seniority"))]
    return encode_cosmos_id("|".join("" if p is None else str(p) for p in parts))


def edge_query(row: dict[str, Any]) -> tuple[str, dict]:
    query, bindings = _with_properties(UPSERT_EDGE, row, EDGE_PROPERTIES, "")
    return query, {
        "o": encode_cosmos_id(row["out_id"]), "i": encode_cosmos_id(row["in_id"]),
        "lbl": row["label"], "eid": edge_id(row), **bindings,
    }


def run_all(gremlin: client.Client, queries: list[tuple[str, dict]], workers: int, desc: str) -> float:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        charges = list(tqdm(pool.map(lambda q: submit(gremlin, *q), queries), total=len(queries), desc=desc))
    return sum(charges)


def load(vertices_path: Path, edges_path: Path, workers: int, settings: dict[str, Any]) -> None:
    vertices = pd.read_parquet(vertices_path).to_dict("records")
    edges = pd.read_parquet(edges_path).to_dict("records")
    known = {v["id"] for v in vertices}
    dangling = [e for e in edges if e["out_id"] not in known or e["in_id"] not in known]
    if dangling:
        raise ValueError(f"{len(dangling)} edges point to vertices missing from the vertices file")

    gremlin = get_client(settings, pool_size=workers)
    try:
        ru_v = run_all(gremlin, [vertex_query(v) for v in vertices], workers, "vertices")
        ru_e = run_all(gremlin, [edge_query(e) for e in edges], workers, "edges")
    finally:
        gremlin.close()
    logger.info("Upserted %d vertices (%.0f RU) and %d edges (%.0f RU)", len(vertices), ru_v, len(edges), ru_e)


def main() -> None:
    settings = load_settings()
    exchange = settings["paths"]["exchange_dir"]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vertices", default=f"{exchange}/graph_vertices.parquet")
    parser.add_argument("--edges", default=f"{exchange}/graph_edges.parquet")
    parser.add_argument("--workers", type=int, default=8, help="parallel requests")
    args = parser.parse_args()
    setup_logging()
    load(project_path(args.vertices), project_path(args.edges), args.workers, settings)


if __name__ == "__main__":
    main()
