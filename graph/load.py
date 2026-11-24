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

Order: upsert vertices, upsert edges, write Skill metrics (`graph.analytics`), then prune, so a
failure part-way never leaves the graph emptier than before.

- `--prune` drops stale edges. Groups are (label, period); BELONGS_TO has no period and is its
  own group per label. For every group present in the new edges file, edges of that group whose
  id is not in the file are dropped; groups absent from the file are left alone (a file with
  only 2026 keeps 2023-2025). Vertices of the file's labels missing from the file are reported.
- `--prune-vertices` also drops those vertices (Gremlin drops their edges with them).
- `--dry-run` reads the graph and logs what would be upserted and dropped, and changes nothing.
- `--no-metrics` skips writing `community_<year>` / `centrality_<year>` onto Skill vertices.
- Only changes are sent: after a successful run the loader saves a fingerprint of every write
  (query and bindings) to `graph.STATE_FILE`; the next run skips writes whose fingerprint is
  unchanged. An unchanged upsert still costs about 17 RU (measured 2026-11-21: a new edge about
  29 RU), so re-sending the whole file daily would cost about 4M RU. The graph ends up the same
  either way. Without a state file, or when the graph has no vertices, everything is sent;
  `--full` forces that (e.g. after the graph was changed by hand).
- Progress is saved as the run goes: every `graph.STATE_SAVE_EVERY` writes and when a step
  fails, the state becomes (previous ∩ writes of the current file) ∪ writes sent so far, so a
  run that stops at 90% resends only the rest.
- A throttled request (Cosmos status 429 in the Gremlin error's `x-ms-status-code`) is retried
  up to RETRY_MAX times after the wait Cosmos asks for (`x-ms-retry-after-ms`), with exponential
  backoff when it gives none.
- One writer per state file: after the first load only the daily workflow writes the graph
  (graph/README.md); local runs use `--full` or `--dry-run`.

The daily refresh passes `--prune`; `--prune-vertices` stays a manual step. It keeps the state
file between runs (otherwise every run is a full load).

Usage: python -m graph.load [--vertices PATH] [--edges PATH] [--workers N] [--full]
                            [--prune] [--prune-vertices] [--dry-run] [--no-metrics]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd
from gremlin_python.driver import client, serializer
from gremlin_python.driver.protocol import GremlinServerError
from tqdm import tqdm

from etl.common import load_env, load_settings, project_path, setup_logging
from graph import analytics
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


DEFAULT_DROP_BATCH = 100

LIST_EDGE_IDS = "g.E().hasLabel(lbl).has('period', period).id()"
LIST_EDGE_IDS_NO_PERIOD = "g.E().hasLabel(lbl).hasNot('period').id()"
LIST_VERTEX_IDS = "g.V().hasLabel(lbl).id()"

EdgeGroup = tuple[str, str | None]  # (label, period); period None for edges without one


DEFAULT_STATE_SAVE_EVERY = 5000
RETRY_MAX = 8               # retries of one throttled (429) request
RETRY_BASE_SECONDS = 0.5    # backoff when Cosmos gives no x-ms-retry-after-ms: 0.5s, 1s, 2s, ...
RETRY_CAP_SECONDS = 60.0     # longest single wait, also when Cosmos asks for more


def cosmos_status(error: GremlinServerError) -> int | None:
    """Cosmos status code of a Gremlin error (e.g. 429), from its `x-ms-status-code` attribute."""
    try:
        return int((error.status_attributes or {}).get("x-ms-status-code"))
    except (TypeError, ValueError):
        return None


def retry_after_seconds(error: GremlinServerError) -> float | None:
    """The wait Cosmos asks for: `x-ms-retry-after-ms` in milliseconds or as a TimeSpan ("00:00:00.0500000")."""
    value = (error.status_attributes or {}).get("x-ms-retry-after-ms")
    if value is None:
        return None
    match = re.fullmatch(r"(\d+):(\d+):(\d+(?:\.\d+)?)", str(value).strip())
    if match:
        hours, minutes, seconds = match.groups()
        return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    try:
        return float(value) / 1000
    except ValueError:
        return None


def retry_wait(error: GremlinServerError, attempt: int) -> float:
    asked = retry_after_seconds(error)
    if asked is None:  # exponential backoff with jitter, so parallel workers do not retry together
        asked = RETRY_BASE_SECONDS * 2 ** attempt * (0.5 + random.random() / 2)
    return min(asked, RETRY_CAP_SECONDS)


def fetch(gremlin: client.Client, query: str, bindings: dict[str, Any],
          sleep: Any = time.sleep) -> tuple[list[Any], float]:
    """Run one query; return its results and request charge in RU. Throttled (429) requests are retried."""
    for attempt in range(RETRY_MAX + 1):
        try:
            result_set = gremlin.submit(query, bindings)
            items = result_set.all().result()
            return list(items or []), float(result_set.status_attributes.get("x-ms-total-request-charge", 0))
        except GremlinServerError as error:
            if cosmos_status(error) != 429 or attempt == RETRY_MAX:
                raise
            wait = retry_wait(error, attempt)
            logger.debug("Throttled (429): retry %d of %d in %.2fs", attempt + 1, RETRY_MAX, wait)
            sleep(wait)
    raise AssertionError("unreachable")


def submit(gremlin: client.Client, query: str, bindings: dict[str, Any]) -> float:
    """Run one query; return its request charge in RU."""
    return fetch(gremlin, query, bindings)[1]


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


def run_all(gremlin: client.Client, queries: list[tuple[str, dict]], workers: int, desc: str,
            on_done: Any = None) -> float:
    """Send `queries` in parallel, calling `on_done(query)` after each success; return the total RU.

    The first failure stops the run: queued writes are cancelled and writes already taken by a
    worker are skipped, so only those in flight finish (`pool.map` queues every write up front).
    """
    failed = threading.Event()

    def one(query: tuple[str, dict]) -> float:
        if failed.is_set():
            return 0.0
        try:
            ru = submit(gremlin, *query)
        except BaseException:
            failed.set()
            raise
        if on_done is not None:
            on_done(query)
        return ru

    with ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            charges = list(tqdm(pool.map(one, queries), total=len(queries), desc=desc))
        except BaseException:  # a failed write, or Ctrl+C in the main thread
            failed.set()
            pool.shutdown(wait=True, cancel_futures=True)
            raise
    return sum(charges)


def edge_groups(edges: list[dict[str, Any]]) -> dict[EdgeGroup, set[str]]:
    """Deterministic edge ids of the new file, per (label, period) group."""
    groups: dict[EdgeGroup, set[str]] = {}
    for e in edges:
        period = _value(e.get("period"))
        groups.setdefault((e["label"], None if period is None else str(period)), set()).add(edge_id(e))
    return groups


def _list_edge_query(group: EdgeGroup) -> tuple[str, dict[str, Any]]:
    label, period = group
    if period is None:
        return LIST_EDGE_IDS_NO_PERIOD, {"lbl": label}
    return LIST_EDGE_IDS, {"lbl": label, "period": period}


def stale_edges(gremlin: client.Client, groups: dict[EdgeGroup, set[str]]) -> tuple[dict[EdgeGroup, list[str]], float]:
    """Existing edge ids of each group in the file that the file no longer contains."""
    stale, ru = {}, 0.0
    for group in sorted(groups, key=lambda g: (g[0], g[1] or "")):
        existing, charge = fetch(gremlin, *_list_edge_query(group))
        ru += charge
        stale[group] = sorted(str(i) for i in existing if str(i) not in groups[group])
    return stale, ru


def stale_vertices(gremlin: client.Client, vertices: list[dict[str, Any]]) -> tuple[dict[str, list[str]], float]:
    """Per vertex label in the file, graph vertex ids (encoded) missing from the file."""
    wanted: dict[str, set[str]] = {}
    for v in vertices:
        wanted.setdefault(v["label"], set()).add(encode_cosmos_id(v["id"]))
    stale, ru = {}, 0.0
    for label in sorted(wanted):
        existing, charge = fetch(gremlin, LIST_VERTEX_IDS, {"lbl": label})
        ru += charge
        stale[label] = sorted(str(i) for i in existing if str(i) not in wanted[label])
    return stale, ru


def drop_queries(kind: str, ids: list[str], batch: int) -> list[tuple[str, dict[str, Any]]]:
    """`g.E(id0, id1, ...).drop()` (kind "E") or `g.V(...)` in chunks of `batch`, ids as bindings."""
    if kind not in ("E", "V"):
        raise ValueError(f"kind must be 'E' or 'V', got {kind!r}")
    queries = []
    for start in range(0, len(ids), batch):
        chunk = ids[start:start + batch]
        names = [f"id{n}" for n in range(len(chunk))]
        queries.append((f"g.{kind}({', '.join(names)}).drop()", dict(zip(names, chunk))))
    return queries


def _log_stale(what: str, stale: dict[Any, list[str]], dry_run: bool) -> None:
    verb = "would drop" if dry_run else "dropping"
    for group, ids in stale.items():
        logger.info("%s %s: %d stale, %s", what, group, len(ids), verb if ids else "nothing to drop")


def prune(gremlin: client.Client, vertices: list[dict[str, Any]], edges: list[dict[str, Any]], *,
          workers: int, batch: int, drop_edges: bool, drop_vertices: bool, dry_run: bool) -> float:
    """List stale edges and vertices, log them, and drop the requested kinds unless `dry_run`."""
    ru = 0.0
    groups = edge_groups(edges)
    labels = sorted({label for label, _ in groups})
    logger.info("Pruning edge groups present in the file only; other groups are left alone (labels: %s)",
                ", ".join(labels))
    edges_stale, charge = stale_edges(gremlin, groups)
    ru += charge
    _log_stale("Edges", edges_stale, dry_run or not drop_edges)
    vertices_stale, charge = stale_vertices(gremlin, vertices)
    ru += charge
    _log_stale("Vertices", vertices_stale, dry_run or not drop_vertices)
    if dry_run:
        return ru
    if drop_edges:
        ids = [i for group_ids in edges_stale.values() for i in group_ids]
        ru += run_all(gremlin, drop_queries("E", ids, batch), workers, "drop edges")
    if drop_vertices:
        ids = [i for label_ids in vertices_stale.values() for i in label_ids]
        ru += run_all(gremlin, drop_queries("V", ids, batch), workers, "drop vertices")
    return ru


# ---------------------------------------------------------------- change detection

GRAPH_HAS_VERTICES = "g.V().limit(1).count()"
Query = tuple[str, dict[str, Any]]


def fingerprint(query: Query) -> str:
    """Stable hash of one write (query text and bindings); equal fingerprints mean the same write."""
    text, bindings = query
    payload = json.dumps([text, bindings], sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def read_state(path: Path | None) -> set[str]:
    """Fingerprints of the last successful run; empty when there is no state file."""
    if path is None or not path.exists():
        return set()
    return set(pd.read_parquet(path)["fingerprint"])


def write_state(path: Path, fingerprints: set[str]) -> None:
    """Replace the state file atomically, so an interrupted write never leaves a partial state."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    pd.DataFrame({"fingerprint": sorted(fingerprints)}).to_parquet(tmp, index=False)
    os.replace(tmp, path)


def graph_is_empty(gremlin: client.Client) -> bool:
    items, _ = fetch(gremlin, GRAPH_HAS_VERTICES, {})
    return not items or int(items[0]) == 0


def changed(queries: list[Query], previous: set[str]) -> tuple[list[Query], set[str]]:
    """The writes not in `previous`, and the fingerprints of all writes (the next state)."""
    prints = [fingerprint(q) for q in queries]
    return [q for q, f in zip(queries, prints) if f not in previous], set(prints)


def previous_state(gremlin: client.Client, state: Path | None, full: bool) -> set[str]:
    """Fingerprints to skip: none for a full load, a missing state file or an empty graph."""
    if state is None or full:
        return set()
    previous = read_state(state)
    if not previous:
        logger.info("No load state at %s: sending every write", state)
    elif graph_is_empty(gremlin):
        logger.warning("Graph has no vertices but a load state exists: sending every write")
        return set()
    return previous


class Progress:
    """Load state during a run: fingerprints kept from the last run that the current file still has,
    plus every write sent so far. Saved every `every` writes and on `save()`, so the file only
    ever lists writes the graph has."""

    def __init__(self, path: Path, kept: set[str], every: int):
        self.path, self.done, self.every = path, set(kept), max(1, every)
        self._lock = threading.Lock()
        self._unsaved = 0

    def add(self, query: Query) -> None:
        with self._lock:
            self.done.add(fingerprint(query))
            self._unsaved += 1
            if self._unsaved >= self.every:
                write_state(self.path, self.done)
                self._unsaved = 0

    def save(self) -> None:
        with self._lock:
            write_state(self.path, self.done)
            self._unsaved = 0


def metric_queries(vertices: list[dict[str, Any]], edges: list[dict[str, Any]],
                   settings: dict[str, Any]) -> list[Query]:
    seed, resolution = analytics.graph_settings(settings)
    table = analytics.skill_metrics(pd.DataFrame(vertices), pd.DataFrame(edges), seed=seed, resolution=resolution)
    years = table["period"].astype(str).str.fullmatch(r"\d{4}")
    if not years.all():  # e.g. pilot files with monthly periods
        logger.warning("Skipping metrics for non-year periods: %s", sorted(table.loc[~years, "period"].unique()))
        table = table[years]
    return analytics.metrics_queries(table)


def load_records(gremlin: client.Client, vertices: list[dict[str, Any]], edges: list[dict[str, Any]],
                 settings: dict[str, Any], *, workers: int = 8, prune_edges: bool = False,
                 prune_vertices: bool = False, dry_run: bool = False, metrics: bool = True,
                 state: Path | None = None, full: bool = False) -> float:
    """Upsert vertices, upsert edges, write Skill metrics, then prune; return the total RU.

    With `state`, writes unchanged since the last load are skipped. The state file is saved every
    `graph.STATE_SAVE_EVERY` writes, when a step fails and at the end (never on a dry run).
    """
    known = {v["id"] for v in vertices}
    dangling = [e for e in edges if e["out_id"] not in known or e["in_id"] not in known]
    if dangling:
        raise ValueError(f"{len(dangling)} edges point to vertices missing from the vertices file")

    graph_settings = settings.get("graph") or {}
    previous = previous_state(gremlin, state, full)
    steps = [("vertices", [vertex_query(v) for v in vertices]), ("edges", [edge_query(e) for e in edges])]
    if metrics:
        steps.append(("skill metrics", metric_queries(vertices, edges, settings)))
    planned = [(desc, queries, *changed(queries, previous)) for desc, queries in steps]
    current = set().union(*(prints for *_, prints in planned))
    progress = None
    if state is not None and not dry_run:
        every = int(graph_settings.get("STATE_SAVE_EVERY", DEFAULT_STATE_SAVE_EVERY))
        progress = Progress(state, previous & current, every)

    ru = 0.0
    try:
        for desc, queries, todo, _ in planned:
            skipped = len(queries) - len(todo)
            if dry_run:
                logger.info("Dry run: would send %d of %d %s writes (%d unchanged)",
                            len(todo), len(queries), desc, skipped)
                continue
            ru_step = run_all(gremlin, todo, workers, desc, on_done=progress.add if progress else None)
            logger.info("Sent %d %s writes (%.0f RU); %d unchanged skipped", len(todo), desc, ru_step, skipped)
            ru += ru_step
    finally:
        if progress is not None:
            progress.save()
    if prune_edges or prune_vertices or dry_run:
        batch = int(graph_settings.get("DROP_BATCH", DEFAULT_DROP_BATCH))
        ru_p = prune(gremlin, vertices, edges, workers=workers, batch=batch, drop_edges=prune_edges,
                     drop_vertices=prune_vertices, dry_run=dry_run)
        logger.info("Prune step: %.0f RU", ru_p)
        ru += ru_p
    return ru


def load(vertices_path: Path, edges_path: Path, workers: int, settings: dict[str, Any], **options: Any) -> None:
    vertices = pd.read_parquet(vertices_path).to_dict("records")
    edges = pd.read_parquet(edges_path).to_dict("records")
    gremlin = get_client(settings, pool_size=workers)
    try:
        ru = load_records(gremlin, vertices, edges, settings, workers=workers, **options)
    finally:
        gremlin.close()
    logger.info("Total %.0f RU", ru)


def main() -> None:
    settings = load_settings()
    exchange = settings["paths"]["exchange_dir"]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vertices", default=f"{exchange}/graph_vertices.parquet")
    parser.add_argument("--edges", default=f"{exchange}/graph_edges.parquet")
    parser.add_argument("--workers", type=int, default=8, help="parallel requests")
    parser.add_argument("--prune", action="store_true", help="drop stale edges of the groups in the file")
    parser.add_argument("--prune-vertices", action="store_true", help="drop vertices missing from the file")
    parser.add_argument("--dry-run", action="store_true", help="log what would change; write nothing")
    parser.add_argument("--metrics", action=argparse.BooleanOptionalAction, default=True,
                        help="write community_<year> / centrality_<year> onto Skill vertices")
    parser.add_argument("--state", default=settings["graph"]["STATE_FILE"],
                        help="fingerprints of the last successful load; unchanged writes are skipped")
    parser.add_argument("--full", action="store_true", help="send every write, ignoring the state file")
    args = parser.parse_args()
    setup_logging()
    load(project_path(args.vertices), project_path(args.edges), args.workers, settings,
         prune_edges=args.prune, prune_vertices=args.prune_vertices, dry_run=args.dry_run, metrics=args.metrics,
         state=project_path(args.state), full=args.full)


if __name__ == "__main__":
    main()
