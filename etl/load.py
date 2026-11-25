"""S7 load: documents for the six Cosmos DB for NoSQL containers of database `jobmarket`.

Documents follow docs/design.md section 5 and are built from `data/staging.duckdb` (S3, S4, S6
tables) and `data/exchange/embeddings.parquet` (S5):
- `jobs`: one per `clean_job` posting of any posting year (older postings are only here).
  `id` is the Cosmos-encoded `job_id`; `company_id` keeps the original value (partition key).
  Dates are ISO-8601 strings; `posted_at` / `updated_at` are the source strings (already
  ISO-8601). `skill_ids` are prefixed (`skill:`) and sorted; `role_family` is bare.
  `description_text` is null without a description. `duplicate_of`, `copy_count` and
  `copy_locations` are written on every document: `copy_count` counts the postings marked
  `location_copy` that point to this one (not `other_company` duplicates), `copy_locations`
  are their locations, distinct and sorted, without this posting's own; a copy itself and a
  job without copies get 0 / []. A posting without an embedding yet (S5 has not reached it)
  is skipped and counted, so every written job has an embedding (hybrid search needs one).
  Embedding values are written with 9 significant digits, enough to recover each float32
  exactly: about 8 KB (a quarter) less JSON per document than the full decimal expansion.
- `companies`: `agg_company` (companies with a posting without `duplicate_of`), `id` encoded.
- `skills` / `skill_categories`: prefixed ids (`skill:x`, `cat:x`), from the taxonomy tables.
  The trend-only subjects `cat:ai_any` / `cat:ai_any_excl_mlops` are not categories.
- `skill_trends` / `category_trends`: `agg_skill_trend` / `agg_category_trend` (already in
  document shape), `id` encoded (`role_family=DevOps/SRE/Platform` contains `/`).

Setup (`--setup`, safe to re-run): database `jobmarket` with shared throughput
(`load.database_throughput`) and the six containers of `load.containers`. `jobs` gets its own
throughput and its vector embedding, full-text and indexing policies in the same create call
(the vector policy cannot be changed later; docs/azure.md section 5). An existing container is
not changed: its partition key and policies are read back and any difference is an error (the
fix is to delete and recreate it). Needs COSMOS_ENDPOINT and COSMOS_KEY in `.env`.

Run:
    python -m etl.load --setup                        # create the database and containers
    python -m etl.load --show jobs                    # print one document (embedding shortened)
    python -m etl.load --show jobs --id <job_id>      # a given document (job_id, company_id, ...)
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Iterator
from datetime import date, datetime
from pathlib import Path
from typing import Any

import os

import duckdb
import numpy as np
from azure.cosmos import CosmosClient, PartitionKey

from etl.common import load_env, load_settings, project_path, setup_logging
from shared.cosmos_ids import encode_cosmos_id

logger = logging.getLogger(__name__)

# Field order of a jobs document (docs/design.md section 5).
JOB_FIELDS = (
    "id", "job_id", "company_id", "company_name", "title", "role_family", "seniority",
    "min_years_experience", "source", "apply_url", "department", "locations", "remote",
    "employment_type", "posted_at", "updated_at", "posted_month", "first_seen_date",
    "last_seen_date", "is_active", "salary_min", "salary_max", "salary_currency", "salary_period",
    "skill_ids", "description_text", "embedding", "embedding_source", "duplicate_of",
    "copy_count", "copy_locations",
)
COMPANY_FIELDS = ("id", "company_id", "source", "source_slug", "company_name", "job_count", "ai_job_count")
TREND_FIELDS = ("id", "period", "period_type", "segment_type", "segment_value",
                "job_count", "total_jobs", "prevalence_pct")

JOBS_QUERY = """
WITH copies AS (
    SELECT duplicate_of AS job_id, count(*) AS copy_count,
           list_distinct(flatten(list(locations))) AS copy_locations
    FROM clean_job WHERE duplicate_reason = 'location_copy' GROUP BY 1
),
skills AS (
    SELECT job_id, list_sort(list('skill:' || skill_id)) AS skill_ids FROM job_skill GROUP BY 1
)
SELECT
    c.job_id, c.company_id, c.company_name, c.title, k.role_family, s.seniority,
    s.min_years_experience, c.source, c.apply_url, c.department, c.locations, c.remote,
    c.employment_type, c.posted_at, c.updated_at, c.posted_month, c.first_seen_date,
    c.last_seen_date, c.is_active, c.salary_min, c.salary_max, c.salary_currency, c.salary_period,
    coalesce(sk.skill_ids, []::VARCHAR[]) AS skill_ids,
    c.description_text, e.embedding, e.embedding_source, c.duplicate_of,
    coalesce(cp.copy_count, 0) AS copy_count,
    list_sort(list_filter(coalesce(cp.copy_locations, []::VARCHAR[]),
                          lambda x: NOT list_contains(coalesce(c.locations, []::VARCHAR[]), x)))
        AS copy_locations
FROM clean_job c
LEFT JOIN classify_job k USING (job_id)
LEFT JOIN job_seniority s USING (job_id)
LEFT JOIN skills sk USING (job_id)
LEFT JOIN copies cp USING (job_id)
LEFT JOIN read_parquet('{embeddings}') e USING (job_id)
{where}
ORDER BY c.job_id
"""


def _json_value(value: Any) -> Any:
    """Dates as ISO strings; everything else DuckDB returns is already JSON-safe."""
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return value


def embedding_values(values: list[float]) -> list[float]:
    """float32 values as floats of at most 9 significant digits (each float32 is recovered exactly).

    A float32 widened to a Python float prints its full decimal expansion (-0.0170135498046875);
    9 digits (-0.0170135498) are enough to round-trip any float32 and make the JSON shorter.
    """
    return [float(f"{v:.9g}") for v in np.asarray(values, dtype=np.float32)]


def job_document(row: dict[str, Any]) -> dict[str, Any]:
    """A `jobs` document from one row of JOBS_QUERY."""
    doc = {field: _json_value(row.get(field)) for field in JOB_FIELDS if field != "id"}
    if doc["embedding"] is not None:
        doc["embedding"] = embedding_values(doc["embedding"])
    doc["locations"] = list(doc["locations"] or [])
    doc["skill_ids"] = list(doc["skill_ids"] or [])
    doc["copy_locations"] = list(doc["copy_locations"] or [])
    doc["copy_count"] = int(doc["copy_count"] or 0)
    return {"id": encode_cosmos_id(row["job_id"]), **doc}


def iter_job_documents(
    con: duckdb.DuckDBPyConnection, embeddings_path: Path, embed_dim: int, batch_size: int,
    job_ids: list[str] | None = None,
) -> Iterator[list[dict[str, Any]]]:
    """`jobs` documents in batches, ordered by `job_id`; postings without an embedding are skipped."""
    where = ""
    if job_ids is not None:
        con.execute("CREATE OR REPLACE TEMP TABLE load_job_ids AS SELECT unnest(?::VARCHAR[]) AS job_id", [job_ids])
        where = "WHERE c.job_id IN (SELECT job_id FROM load_job_ids)"
    cursor = con.execute(JOBS_QUERY.format(embeddings=embeddings_path.as_posix(), where=where))
    columns = [d[0] for d in cursor.description]
    built = skipped = 0
    while rows := cursor.fetchmany(batch_size):
        batch = []
        for values in rows:
            row = dict(zip(columns, values))
            if row["embedding"] is None:
                skipped += 1
                continue
            if len(row["embedding"]) != embed_dim:
                raise ValueError(f"{row['job_id']}: embedding has {len(row['embedding'])} values, expected {embed_dim}")
            batch.append(job_document(row))
        built += len(batch)
        if batch:
            yield batch
    log = logger.warning if skipped else logger.info
    log("jobs: %d documents built, %d postings skipped without an embedding", built, skipped)


def company_documents(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    rows = con.execute(f"SELECT {', '.join(COMPANY_FIELDS[1:])} FROM agg_company ORDER BY company_id").fetchall()
    return [{"id": encode_cosmos_id(r[0]), **dict(zip(COMPANY_FIELDS[1:], r))} for r in rows]


def skill_documents(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    rows = con.execute(
        "SELECT skill_id, skill_name, category_id, is_ai_skill FROM skill_dictionary ORDER BY skill_id"
    ).fetchall()
    return [{"id": f"skill:{s}", "name": name, "category_id": f"cat:{c}", "is_ai_skill": bool(ai)}
            for s, name, c, ai in rows]


def skill_category_documents(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    rows = con.execute("SELECT category_id, category_name FROM skill_category ORDER BY category_id").fetchall()
    return [{"id": f"cat:{c}", "name": name} for c, name in rows]


def trend_documents(con: duckdb.DuckDBPyConnection, table: str, subject: str) -> list[dict[str, Any]]:
    """Trend documents of `agg_skill_trend` (subject `skill_id`) or `agg_category_trend` (`category_id`)."""
    fields = ("id", subject, *TREND_FIELDS[1:])
    rows = con.execute(f"SELECT {', '.join(fields)} FROM {table} ORDER BY id").fetchall()
    return [{**dict(zip(fields, r)), "id": encode_cosmos_id(r[0])} for r in rows]


def small_container_documents(con: duckdb.DuckDBPyConnection, container: str) -> list[dict[str, Any]]:
    """Documents of every container except `jobs` (each fits in memory)."""
    builders = {
        "companies": lambda: company_documents(con),
        "skills": lambda: skill_documents(con),
        "skill_categories": lambda: skill_category_documents(con),
        "skill_trends": lambda: trend_documents(con, "agg_skill_trend", "skill_id"),
        "category_trends": lambda: trend_documents(con, "agg_category_trend", "category_id"),
    }
    if container not in builders:
        raise ValueError(f"Unknown container {container!r}; expected jobs or one of {', '.join(builders)}")
    return builders[container]()


def partition_key_value(doc: dict[str, Any], partition_key: str) -> Any:
    """The document's value for a partition key path such as `/company_id`."""
    return doc[partition_key.lstrip("/")]


# --- Database and containers --------------------------------------------------------

FREE_TIER_RU = 1000   # account limit: the free tier covers 1000 RU/s in total


def jobs_policies(load_cfg: dict, embed_dim: int, fulltext_fields: list[str]) -> dict[str, Any]:
    """Vector embedding, full-text and indexing policies of `jobs` (set once, at create time)."""
    vector = load_cfg["vector"]
    language = load_cfg["fulltext_language"]
    text_paths = [f"/{f}" for f in fulltext_fields]
    return {
        "vector_embedding_policy": {"vectorEmbeddings": [{
            "path": vector["path"], "dataType": vector["data_type"],
            "distanceFunction": vector["distance"], "dimensions": int(embed_dim),
        }]},
        "full_text_policy": {
            "defaultLanguage": language,
            "fullTextPaths": [{"path": p, "language": language} for p in text_paths],
        },
        "indexing_policy": {
            "indexingMode": "consistent",
            "automatic": True,
            "includedPaths": [{"path": "/*"}],
            "excludedPaths": [{"path": '/"_etag"/?'}, {"path": f"{vector['path']}/*"}],
            "vectorIndexes": [{"path": vector["path"], "type": vector["index"]}],
            "fullTextIndexes": [{"path": p} for p in text_paths],
        },
    }


def container_definitions(settings: dict) -> dict[str, dict[str, Any]]:
    """Create arguments per container: partition key path, own throughput (or None), policies."""
    load_cfg = settings["load"]
    definitions = {}
    for name, cfg in load_cfg["containers"].items():
        definitions[name] = {"partition_key": cfg["partition_key"], "throughput": cfg.get("throughput"),
                             "policies": {}}
    definitions["jobs"]["policies"] = jobs_policies(
        load_cfg, settings["ai"]["EMBED_DIM"], settings["agent"]["SEARCH_FULLTEXT_FIELDS"])
    total = load_cfg["database_throughput"] + sum(d["throughput"] or 0 for d in definitions.values())
    if total > FREE_TIER_RU:
        raise ValueError(f"load throughput adds up to {total} RU/s, more than the free tier's {FREE_TIER_RU}")
    return definitions


def policy_differences(properties: dict[str, Any], definition: dict[str, Any]) -> list[str]:
    """What an existing container's properties lack compared with its definition (empty: matches)."""
    problems = []
    paths = properties.get("partitionKey", {}).get("paths", [])
    if paths != [definition["partition_key"]]:
        problems.append(f"partition key {paths}, expected [{definition['partition_key']!r}]")
    policies = definition["policies"]
    if not policies:
        return problems
    expected_vectors = policies["vector_embedding_policy"]["vectorEmbeddings"]
    if properties.get("vectorEmbeddingPolicy", {}).get("vectorEmbeddings") != expected_vectors:
        problems.append(f"vector embedding policy {properties.get('vectorEmbeddingPolicy')}, expected {expected_vectors}")
    expected_text = {(p["path"], p["language"]) for p in policies["full_text_policy"]["fullTextPaths"]}
    found_text = {(p.get("path"), p.get("language")) for p in properties.get("fullTextPolicy", {}).get("fullTextPaths", [])}
    if found_text != expected_text:
        problems.append(f"full-text paths {sorted(found_text)}, expected {sorted(expected_text)}")
    index = properties.get("indexingPolicy", {})
    want = policies["indexing_policy"]
    found_vector_idx = {(v.get("path"), v.get("type")) for v in index.get("vectorIndexes", [])}
    if found_vector_idx != {(v["path"], v["type"]) for v in want["vectorIndexes"]}:
        problems.append(f"vector indexes {sorted(found_vector_idx)}, expected {want['vectorIndexes']}")
    found_text_idx = {v.get("path") for v in index.get("fullTextIndexes", [])}
    if found_text_idx != {v["path"] for v in want["fullTextIndexes"]}:
        problems.append(f"full-text indexes {sorted(found_text_idx)}, expected {want['fullTextIndexes']}")
    excluded = {p.get("path") for p in index.get("excludedPaths", [])}
    for path in want["excludedPaths"]:
        if path["path"] not in excluded:
            problems.append(f"{path['path']} is not excluded from the range index")
    return problems


def cosmos_client() -> CosmosClient:
    load_env()
    return CosmosClient(os.environ["COSMOS_ENDPOINT"], credential=os.environ["COSMOS_KEY"])


def setup(settings: dict, client: CosmosClient | None = None) -> bool:
    """Create the database and containers if missing, then check each one against its definition."""
    definitions = container_definitions(settings)
    client = client or cosmos_client()
    db_name = settings["azure"]["nosql_database"]
    database = client.create_database_if_not_exists(db_name, offer_throughput=settings["load"]["database_throughput"])
    logger.info("Database %s: shared throughput %s RU/s", db_name, database.get_throughput().offer_throughput)
    ok = True
    for name, definition in definitions.items():
        kwargs: dict[str, Any] = {"id": name, "partition_key": PartitionKey(path=definition["partition_key"]),
                                  **definition["policies"]}
        if definition["throughput"]:
            kwargs["offer_throughput"] = definition["throughput"]
        container = database.create_container_if_not_exists(**kwargs)
        problems = policy_differences(container.read(), definition)
        throughput = container.get_throughput().offer_throughput if definition["throughput"] else "shared"
        if definition["throughput"] and throughput != definition["throughput"]:
            problems.append(f"throughput {throughput} RU/s, expected {definition['throughput']}")
        for problem in problems:
            logger.error("Container %s: %s (delete and recreate it to change this)", name, problem)
        logger.info("Container %s: partition key %s, throughput %s%s", name, definition["partition_key"],
                    throughput, ", policies checked" if definition["policies"] and not problems else "")
        ok &= not problems
    return ok


# --- CLI ----------------------------------------------------------------------------


def show_document(container: str, doc_id: str | None) -> None:
    """Print one document of `container` (the first, or the one whose original id is `doc_id`)."""
    settings = load_settings()
    con = duckdb.connect(str(project_path(settings["paths"]["staging_db"])), read_only=True)
    try:
        if container == "jobs":
            embeddings = project_path(settings["paths"]["exchange_dir"]) / "embeddings.parquet"
            if doc_id is None:
                doc_id = con.execute("SELECT min(job_id) FROM clean_job").fetchone()[0]
            batches = iter_job_documents(con, embeddings, int(settings["ai"]["EMBED_DIM"]), 1, [doc_id])
            docs = [d for batch in batches for d in batch]
        else:
            docs = small_container_documents(con, container)
            if doc_id is not None:
                docs = [d for d in docs if d["id"] in (doc_id, encode_cosmos_id(doc_id))]
    finally:
        con.close()
    if not docs:
        raise SystemExit(f"No {container} document for {doc_id!r}")
    doc = dict(docs[0])
    size = len(json.dumps(doc, ensure_ascii=False).encode())
    if "embedding" in doc:
        doc["embedding"] = doc["embedding"][:3] + [f"... {len(doc['embedding'])} values"]
    if isinstance(doc.get("description_text"), str) and len(doc["description_text"]) > 200:
        doc["description_text"] = doc["description_text"][:200] + f"... ({len(docs[0]['description_text'])} chars)"
    print(json.dumps(doc, indent=2, ensure_ascii=False))
    print(f"# {size:,} bytes as JSON")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--setup", action="store_true", help="create the database and containers (safe to re-run)")
    action.add_argument("--show", metavar="CONTAINER", help="print one document of this container and exit")
    parser.add_argument("--id", help="with --show: original id of the document (job_id, company_id, trend id, ...)")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    logging.getLogger("azure").setLevel(logging.WARNING)   # the SDK logs every HTTP call at INFO
    args = parse_args()
    if args.setup:
        if not setup(load_settings()):
            raise SystemExit("Some containers differ from their definition; see the log above")
        return
    show_document(args.show, args.id)


if __name__ == "__main__":
    main()
