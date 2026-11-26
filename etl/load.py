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
not changed: its partition key, policies and throughput are read back and any difference is an
error. Throughput can be changed in place and the full-text indexes with `--fulltext-index on`;
other differences need the container deleted and recreated. Needs COSMOS_ENDPOINT and COSMOS_KEY
in `.env`.

Writes (safe to re-run, resumable): each container has a state file
(`load.state_dir`/<container>.parquet: Cosmos `id`, partition key value and a hash of the
document) that mirrors what is in Cosmos. Only documents whose hash changed are upserted; ids in
the state but no longer built are deleted (only when the whole container was built, not with
`--sample-jobs`). A write updates the state only after it succeeded and a delete removes the id
only after it succeeded; the state is saved every `load.state_save_every` writes and when the run
stops, so an interrupted run resends only what is missing. `jobs` hashes leave out
`last_seen_date` (`load.hash_exclude`): it changes every day for every open posting, and a
rewrite costs about as much RU as the first write minus the full-text index, so a job document
is rewritten only when the posting is new, closes or changes otherwise (its `last_seen_date`
is then the date of that write). Throttled requests (HTTP 429) are retried by the SDK and then
here; any other error stops the run after saving the state. The state is valid only for the
machine that wrote it: after the first load, one place (the daily workflow) does all writes.

Point operations by id (read_item, delete_item, patch_item) put the id in the URL, where the
`%2F` of an encoded Workday id makes the request fail (HTTP 401); reads and deletes therefore
go through a transactional batch, which carries the id in the body.

Full-text index during the first load: writing a job with a description costs about 300-400 RU
more with the full-text indexes than without (about 0.06 RU per character), so the first full
load runs with them removed (`--fulltext-index off`) and adds them back afterwards
(`--fulltext-index on`); Cosmos then builds them in the background (`--index-status`). The
full-text policy and the vector policy are not changed by this.

Run:
    python -m etl.load --setup                        # create the database and containers
    python -m etl.load                                # write what changed in every container
    python -m etl.load --containers skills,companies  # only these containers
    python -m etl.load --sample-jobs 500              # small containers + 500 jobs (no deletes)
    python -m etl.load --dry-run                      # count writes and deletes, send nothing
    python -m etl.load --full                         # rewrite every document
    python -m etl.load --check                        # counts, one Workday read-back, a hybrid query
    python -m etl.load --fulltext-index off|on        # remove / add back the jobs full-text indexes
    python -m etl.load --index-status                 # progress of a background index rebuild
    python -m etl.load --show jobs [--id <job_id>]    # print one document (embedding shortened)
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from pathlib import Path
from typing import Any

import os

import duckdb
import numpy as np
import pandas as pd
from azure.cosmos import CosmosClient, PartitionKey, exceptions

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


def fix_hint(problem: str) -> str:
    """How to fix a setup difference: only the partition key and the vector policies need a new container."""
    if problem.startswith("throughput"):
        return "change it in place (portal: container → Scale & Settings) or make load.containers in config/settings.yaml match"
    if problem.startswith("full-text indexes"):
        return "run python -m etl.load --fulltext-index on"
    return "delete and recreate the container to change this"


def cosmos_client(settings: dict | None = None) -> CosmosClient:
    """Client with the throttling retries of `load.retry` (the SDK waits for x-ms-retry-after-ms)."""
    load_env()
    retry = (settings or load_settings())["load"]["retry"]
    return CosmosClient(os.environ["COSMOS_ENDPOINT"], credential=os.environ["COSMOS_KEY"],
                        retry_throttle_total=int(retry["sdk_throttle_retries"]),
                        retry_throttle_backoff_max=int(retry["sdk_max_wait_seconds"]))


def setup(settings: dict, client: CosmosClient | None = None) -> bool:
    """Create the database and containers if missing, then check each one against its definition."""
    definitions = container_definitions(settings)
    client = client or cosmos_client(settings)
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
            logger.error("Container %s: %s (%s)", name, problem, fix_hint(problem))
        logger.info("Container %s: partition key %s, throughput %s%s", name, definition["partition_key"],
                    throughput, ", policies checked" if definition["policies"] and not problems else "")
        ok &= not problems
    return ok


def set_fulltext_indexes(settings: dict, enabled: bool, client: CosmosClient | None = None) -> None:
    """Remove or add back the full-text indexes of `jobs`; the vector and full-text policies stay."""
    definition = container_definitions(settings)["jobs"]
    policies = copy.deepcopy(definition["policies"])
    if not enabled:
        policies["indexing_policy"].pop("fullTextIndexes")
    database = (client or cosmos_client(settings)).get_database_client(settings["azure"]["nosql_database"])
    database.replace_container(database.get_container_client("jobs"),
                               partition_key=PartitionKey(path=definition["partition_key"]), **policies)
    logger.info("jobs: full-text indexes %s", "added; Cosmos builds them in the background" if enabled else "removed")


def index_status(settings: dict, client: CosmosClient | None = None) -> str:
    """Full-text indexes present or not, and the progress of a running index transformation."""
    container = ((client or cosmos_client(settings)).get_database_client(settings["azure"]["nosql_database"])
                 .get_container_client("jobs"))
    headers: dict[str, str] = {}
    properties = container.read(populate_quota_info=True, response_hook=lambda h, _: headers.update(h))
    fulltext = [i["path"] for i in properties["indexingPolicy"].get("fullTextIndexes", [])]
    progress = headers.get("x-ms-documentdb-collection-index-transformation-progress", "unknown")
    return f"jobs: full-text indexes {fulltext or 'none'}; index transformation progress {progress}%"


# --- Writes -------------------------------------------------------------------------

STATE_COLUMNS = ["id", "pk", "hash"]


def _normalize(value: Any) -> Any:
    """Integral floats as ints, so a document read back from Cosmos (3.0 may come back as 3) hashes the same."""
    if isinstance(value, float):
        return int(value) if value.is_integer() else value
    if isinstance(value, list):
        return [_normalize(v) for v in value]
    if isinstance(value, dict):
        return {k: _normalize(v) for k, v in value.items()}
    return value


def document_hash(doc: dict[str, Any], exclude: Iterable[str] = ()) -> str:
    """Stable hash of a document without the `exclude` fields."""
    skip = set(exclude)
    payload = json.dumps({k: _normalize(v) for k, v in doc.items() if k not in skip}, sort_keys=True,
                         ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()[:20]


def read_state(path: Path) -> dict[str, tuple[Any, str]]:
    """id → (partition key value, hash) of the documents in Cosmos, as last written from here."""
    if not path.exists():
        return {}
    frame = pd.read_parquet(path)
    return {i: (pk, h) for i, pk, h in frame[STATE_COLUMNS].itertuples(index=False)}


def save_state(path: Path, state: dict[str, tuple[Any, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame([(i, pk, h) for i, (pk, h) in sorted(state.items())], columns=STATE_COLUMNS)
    tmp = path.with_suffix(".tmp.parquet")
    frame.to_parquet(tmp, index=False)
    tmp.replace(path)   # a crash never leaves a half-written state


def is_throttled(error: Exception) -> bool:
    return isinstance(error, exceptions.CosmosHttpResponseError) and error.status_code == 429


class Writer:
    """Upserts and deletes against one container; returns the RU of each request.

    The SDK retries HTTP 429 (`load.retry.sdk_*`); when it gives up, the request is retried here
    after `load.retry.wait_seconds`, up to `load.retry.attempts` times.
    """

    def __init__(self, container: Any, retry: dict, sleep: Callable[[float], None] = time.sleep) -> None:
        self.container, self.retry, self.sleep = container, retry, sleep

    def _call(self, request: Callable[[Callable], Any]) -> float:
        for attempt in range(1, int(self.retry["attempts"]) + 1):
            charge: list[float] = []
            hook = lambda headers, _body: charge.append(float(headers.get("x-ms-request-charge", 0)))  # noqa: E731
            try:
                request(hook)
                return sum(charge)
            except exceptions.CosmosHttpResponseError as error:
                if not is_throttled(error) or attempt == int(self.retry["attempts"]):
                    raise
                logger.warning("Throttled after the SDK retries (attempt %d); waiting %ss", attempt,
                               self.retry["wait_seconds"])
                self.sleep(float(self.retry["wait_seconds"]))
        raise AssertionError("unreachable")

    def upsert(self, doc: dict[str, Any]) -> float:
        return self._call(lambda hook: self.container.upsert_item(doc, response_hook=hook))

    def delete(self, doc_id: str, pk: Any) -> float:
        def request(hook: Callable) -> None:
            results = self.container.execute_item_batch([("delete", (doc_id,), {})], partition_key=pk,
                                                        response_hook=hook)
            status = results[0].get("statusCode") if results else None
            if status not in (200, 204, 404):   # 404: already gone, which is what we want
                raise RuntimeError(f"delete {doc_id}: status {status}")
        return self._call(request)


class Progress:
    """Counts, RU and an ETA in the log every `every` documents."""

    def __init__(self, name: str, total: int | None, every: int) -> None:
        self.name, self.total, self.every = name, total, every
        self.seen = self.written = self.deleted = 0
        self.ru = 0.0
        self.start = time.monotonic()
        self._next = every

    def log(self, force: bool = False) -> None:
        if not force and self.seen < self._next:
            return
        self._next = self.seen + self.every
        elapsed = max(time.monotonic() - self.start, 1e-9)
        eta = ""
        if self.total and self.seen and not force:
            eta = f", about {(self.total - self.seen) * elapsed / self.seen / 60:.0f} min left"
        logger.info("%s: %d/%s built, %d written, %d deleted, %.0f RU (%.0f RU/s)%s", self.name, self.seen,
                    self.total or "?", self.written, self.deleted, self.ru, self.ru / elapsed, eta)


def load_container(
    name: str, batches: Iterable[list[dict[str, Any]]], writer: Writer | None, state_path: Path, *,
    partition_key: str, hash_exclude: Iterable[str] = (), complete: bool = True, full: bool = False,
    workers: int = 4, save_every: int = 500, total: int | None = None, log_every: int = 5000,
) -> Progress:
    """Write the changed documents of one container and delete the ones no longer built.

    `writer` None is a dry run: nothing is sent and the state is not saved. `complete` False
    (a sample) skips the deletes. The state mirrors Cosmos at every save (see the module docstring).
    """
    state = read_state(state_path)
    seen: set[str] = set()
    progress = Progress(name, total, log_every)
    lock = threading.Lock()
    unsaved = 0

    def record(doc_id: str, value: tuple[Any, str] | None, ru: float) -> None:
        nonlocal unsaved
        with lock:
            if value is None:
                state.pop(doc_id, None)
                progress.deleted += 1
            else:
                state[doc_id] = value
                progress.written += 1
            progress.ru += ru
            unsaved += 1
            if unsaved >= save_every:
                save_state(state_path, state)
                unsaved = 0

    pool = ThreadPoolExecutor(max_workers=workers) if writer else None
    try:
        for batch in batches:
            pending = []
            for doc in batch:
                doc_id = doc["id"]
                seen.add(doc_id)
                value = (partition_key_value(doc, partition_key), document_hash(doc, hash_exclude))
                if not full and state.get(doc_id) == value:
                    continue
                if writer is None:
                    progress.written += 1
                    continue
                pending.append(pool.submit(lambda d=doc, v=value: record(d["id"], v, writer.upsert(d))))
            for future in pending:
                future.result()   # the first failure stops the run (state saved in `finally`)
            progress.seen += len(batch)
            progress.log()
        if complete:
            stale = [(i, pk) for i, (pk, _) in state.items() if i not in seen]
            if writer is None:
                progress.deleted += len(stale)
            else:
                for future in [pool.submit(lambda i=i, pk=pk: record(i, None, writer.delete(i, pk)))
                               for i, pk in stale]:
                    future.result()
    finally:
        if pool:
            pool.shutdown(wait=True, cancel_futures=True)
            save_state(state_path, state)
    progress.log(force=True)
    return progress


def sample_job_ids(con: duckdb.DuckDBPyConnection, n: int) -> list[str]:
    """A fixed pseudo-random sample of `n` postings (the same on every run)."""
    return [r[0] for r in con.execute("SELECT job_id FROM clean_job ORDER BY hash(job_id), job_id LIMIT ?",
                                      [n]).fetchall()]


def run_load(settings: dict, containers: list[str], *, sample_jobs: int | None = None, full: bool = False,
             dry_run: bool = False, workers: int | None = None) -> None:
    """Write the given containers, small ones first and `jobs` last."""
    load_cfg = settings["load"]
    definitions = container_definitions(settings)
    unknown = set(containers) - set(definitions)
    if unknown:
        raise ValueError(f"Unknown containers: {', '.join(sorted(unknown))}")
    con = duckdb.connect(str(project_path(settings["paths"]["staging_db"])), read_only=True)
    database = None if dry_run else cosmos_client(settings).get_database_client(settings["azure"]["nosql_database"])
    state_dir = project_path(load_cfg["state_dir"])
    try:
        for name in sorted(containers, key=lambda n: n == "jobs"):
            complete = True
            if name == "jobs":
                job_ids = sample_job_ids(con, sample_jobs) if sample_jobs else None
                complete = job_ids is None
                total = len(job_ids) if job_ids else con.execute("SELECT count(*) FROM clean_job").fetchone()[0]
                batches: Iterable[list[dict[str, Any]]] = iter_job_documents(
                    con, project_path(settings["paths"]["exchange_dir"]) / "embeddings.parquet",
                    int(settings["ai"]["EMBED_DIM"]), int(load_cfg["batch_size"]), job_ids)
            else:
                docs = small_container_documents(con, name)
                total = len(docs)
                batches = [docs[i:i + int(load_cfg["batch_size"])] for i in range(0, len(docs), int(load_cfg["batch_size"]))]
            writer = None if database is None else Writer(database.get_container_client(name), load_cfg["retry"])
            load_container(
                name, batches, writer, state_dir / f"{name}.parquet",
                partition_key=definitions[name]["partition_key"],
                hash_exclude=(load_cfg.get("hash_exclude") or {}).get(name, []), complete=complete, full=full,
                workers=int(workers or load_cfg["workers"]), save_every=int(load_cfg["state_save_every"]), total=total,
                log_every=int(load_cfg["log_every"]),
            )
    finally:
        con.close()


# --- Checks -------------------------------------------------------------------------


def run_checks(settings: dict) -> bool:
    """Document counts against the state files, one Workday job read back, one hybrid query."""
    definitions = container_definitions(settings)
    state_dir = project_path(settings["load"]["state_dir"])
    database = cosmos_client(settings).get_database_client(settings["azure"]["nosql_database"])
    ok = True
    for name in definitions:
        container = database.get_container_client(name)
        count = list(container.query_items("SELECT VALUE COUNT(1) FROM c", enable_cross_partition_query=True))[0]
        expected = len(read_state(state_dir / f"{name}.parquet"))
        passed = count == expected
        ok &= passed
        logger.log(logging.INFO if passed else logging.ERROR, "Check %s: %s has %d documents, state %d",
                   "passed" if passed else "FAILED", name, count, expected)
    jobs = database.get_container_client("jobs")
    state = read_state(state_dir / "jobs.parquet")
    workday = next((i for i in state if i.startswith("workday:")), None)
    if workday:
        pk = state[workday][0]
        result = jobs.execute_item_batch([("read", (workday,), {})], partition_key=pk)[0]
        body = result.get("resourceBody") or {}
        exclude = (settings["load"].get("hash_exclude") or {}).get("jobs", [])
        cosmos_fields = {k: v for k, v in body.items() if not k.startswith("_")}
        # Cosmos stores the vector as float32 (vector policy) and returns each value's full
        # expansion, so the same float32 values are written back the way they were sent.
        cosmos_fields["embedding"] = embedding_values(cosmos_fields.get("embedding") or [])
        passed = document_hash(cosmos_fields, exclude) == state[workday][1]
        ok &= passed
        logger.log(logging.INFO if passed else logging.ERROR, "Check %s: Workday job %s read back (company_id %s)",
                   "passed" if passed else "FAILED", body.get("job_id"), pk)
        vector = body["embedding"]
        sql = ("SELECT TOP 5 c.title, c.company_name FROM c WHERE IS_NULL(c.duplicate_of) AND c.is_active = true "
               "ORDER BY RANK RRF(VectorDistance(c.embedding, @v), FullTextScore(c.title, 'engineer'), "
               "FullTextScore(c.description_text, 'engineer'))")
        rows = list(jobs.query_items(sql, parameters=[{"name": "@v", "value": vector}],
                                     enable_cross_partition_query=True))
        passed = bool(rows)
        ok &= passed
        logger.log(logging.INFO if passed else logging.ERROR, "Check %s: hybrid query returned %d rows, first: %s",
                   "passed" if passed else "FAILED", len(rows), rows[0] if rows else None)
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
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--setup", action="store_true", help="create the database and containers (safe to re-run)")
    action.add_argument("--check", action="store_true", help="check counts, a Workday read-back and a hybrid query")
    action.add_argument("--fulltext-index", choices=["on", "off"], help="add back / remove the jobs full-text indexes")
    action.add_argument("--index-status", action="store_true", help="show the jobs index transformation progress")
    action.add_argument("--show", metavar="CONTAINER", help="print one document of this container and exit")
    parser.add_argument("--id", help="with --show: original id of the document (job_id, company_id, trend id, ...)")
    parser.add_argument("--containers", help="comma-separated containers to write (default: all)")
    parser.add_argument("--sample-jobs", type=int, metavar="N", help="write only N jobs (a fixed sample; no deletes)")
    parser.add_argument("--full", action="store_true", help="rewrite every document, changed or not")
    parser.add_argument("--dry-run", action="store_true", help="count writes and deletes without sending anything")
    parser.add_argument("--workers", type=int, help="parallel writes (default: load.workers)")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    logging.getLogger("azure").setLevel(logging.WARNING)   # the SDK logs every HTTP call at INFO
    args = parse_args()
    settings = load_settings()
    if args.setup:
        if not setup(settings):
            raise SystemExit("Some containers differ from their definition; see the log above")
    elif args.check:
        if not run_checks(settings):
            raise SystemExit("Load checks failed; see the log above")
    elif args.fulltext_index:
        set_fulltext_indexes(settings, args.fulltext_index == "on")
        logger.info("%s", index_status(settings))
    elif args.index_status:
        logger.info("%s", index_status(settings))
    elif args.show:
        show_document(args.show, args.id)
    else:
        containers = args.containers.split(",") if args.containers else list(settings["load"]["containers"])
        run_load(settings, containers, sample_jobs=args.sample_jobs, full=args.full, dry_run=args.dry_run,
                 workers=args.workers)


if __name__ == "__main__":
    main()
