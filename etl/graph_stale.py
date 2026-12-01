"""List the graph vertices that `graph.load --prune-vertices` will drop, with their names.

A vertex is stale when it is in the Gremlin graph but no longer in `graph_vertices.parquet`
(e.g. a company whose postings are now all duplicates). `graph.load` logs only how many there
are; the daily workflow runs this module just before the graph load, so the names are kept in
the run summary after the vertices are gone. Read-only: it never writes to the graph.

Uses `graph.load` (`get_client`, `stale_vertices`, `fetch`) unchanged. Output: a Markdown list
on stdout; with `--summary PATH` it is also appended to that file (the workflow's Summary step
adds `logs/stale_vertices.md` to the run summary).

Run:
    python -m etl.graph_stale
    python -m etl.graph_stale --summary logs/stale_vertices.md
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from etl.common import load_settings, project_path, setup_logging
from graph import load as graph_load

logger = logging.getLogger(__name__)

# Ids are bound one by one (`g.V(id0, id1, ...)`), like graph.load's drop queries.
DESCRIBE_VERTICES = "g.V({ids}).project('id', 'label', 'key', 'name').by(id).by(label)" \
                    ".by(values('key').fold()).by(values('name').fold())"


def _first(value: Any) -> Any:
    """`values(...).fold()` gives a list (empty when the property is missing)."""
    if isinstance(value, list):
        return value[0] if value else None
    return value


def describe_queries(ids: list[str], batch: int) -> list[tuple[str, dict[str, Any]]]:
    """Queries that return id, label, key and name of the given (encoded) vertex ids, `batch` ids each."""
    queries = []
    for start in range(0, len(ids), batch):
        chunk = ids[start:start + batch]
        names = [f"id{n}" for n in range(len(chunk))]
        queries.append((DESCRIBE_VERTICES.format(ids=", ".join(names)), dict(zip(names, chunk))))
    return queries


def describe(gremlin: Any, ids: list[str], batch: int) -> tuple[list[dict[str, Any]], float]:
    """Rows (id, label, key, name) of the stale vertices, sorted by label and name, and the RU spent."""
    rows, ru = [], 0.0
    for query, bindings in describe_queries(ids, batch):
        items, charge = graph_load.fetch(gremlin, query, bindings)
        ru += charge
        for item in items:
            rows.append({"id": str(item.get("id")), "label": str(item.get("label")),
                         "key": _first(item.get("key")), "name": _first(item.get("name"))})
    found = {r["id"] for r in rows}
    rows += [{"id": i, "label": None, "key": None, "name": None} for i in ids if i not in found]
    rows.sort(key=lambda r: (r["label"] or "", (r["name"] or "").lower(), r["id"]))
    return rows, ru


def markdown(stale: dict[str, list[str]], rows: list[dict[str, Any]]) -> str:
    """Counts per label and one line per stale vertex."""
    total = sum(len(ids) for ids in stale.values())
    counts = ", ".join(f"{label} {len(ids)}" for label, ids in stale.items() if ids)
    lines = [f"### Stale graph vertices ({total})", ""]
    if total == 0:
        lines.append("None: every graph vertex is in `graph_vertices.parquet`.")
        return "\n".join(lines) + "\n"
    lines += [f"Dropped by `graph.load --prune-vertices` (with their edges): {counts}.", ""]
    for r in rows:
        name = r["name"] if r["name"] is not None else "(no name)"
        key = r["key"] if r["key"] is not None else r["id"]
        lines.append(f"- {r['label'] or '?'}: **{name}** (`{key}`)")
    return "\n".join(lines) + "\n"


def run(vertices_path: Path, settings: dict[str, Any], summary: Path | None = None) -> str:
    vertices = pd.read_parquet(vertices_path).to_dict("records")
    gremlin = graph_load.get_client(settings, pool_size=1)
    try:
        stale, ru = graph_load.stale_vertices(gremlin, vertices)
        ids = [i for label_ids in stale.values() for i in label_ids]
        rows, charge = describe(gremlin, ids, int(settings["graph"]["DROP_BATCH"]))
        ru += charge
    finally:
        gremlin.close()
    text = markdown(stale, rows)
    logger.info("%d stale vertices listed, %.0f RU", len(rows), ru)
    print(text, end="")
    if summary is not None:
        with summary.open("a", encoding="utf-8") as f:
            f.write(text + "\n")
    return text


def main() -> None:
    settings = load_settings()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vertices", default=f"{settings['paths']['exchange_dir']}/graph_vertices.parquet")
    parser.add_argument("--summary", type=Path, help="also append the list to this Markdown file")
    args = parser.parse_args()
    setup_logging()
    run(project_path(args.vertices), settings, args.summary)


if __name__ == "__main__":
    main()
