"""Pilot only: does Cosmos DB hybrid search return job documents that have no embedding?

Loads `data/pilot/jobs_sample.parquet` (+ `data/pilot/embeddings.parquet`) into a temporary
database `pilot` / container `jobs` on the real NoSQL account, created with the same vector,
full-text and indexing policies planned for `jobmarket/jobs` (docs/azure.md section 5), plus a
full-text index on `/title`. Postings without a description carry a title-only embedding
(`embedding_source` = `title`).

Commands:
  python -m ai_services.pilot_search load      # create database + container (400 RU/s), upsert docs
  python -m ai_services.pilot_search query     # run the test queries, print results
  python -m ai_services.pilot_search delete    # delete the pilot database (frees its 400 RU/s)

The account is free tier with 1000 RU/s in total; delete the pilot before the real
`jobmarket` database is created.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
from typing import Any

import numpy as np
import pandas as pd
from azure.cosmos import CosmosClient, PartitionKey, exceptions

from ai_services.common import get_openai_client, load_settings, project_path, setup_logging
from etl.common import load_env
from shared.cosmos_ids import encode_cosmos_id

logger = logging.getLogger(__name__)

PILOT_DATABASE = "pilot"
PILOT_CONTAINER = "jobs"
PILOT_THROUGHPUT = 400
TOP_N = 10

def container_policies(dim: int) -> dict[str, Any]:
    """Vector, full-text and indexing policies; they must be set when the container is created."""
    text_paths = ["/description_text", "/title"]
    return {
        "vector_embedding_policy": {
            "vectorEmbeddings": [
                {"path": "/embedding", "dataType": "float32", "distanceFunction": "cosine", "dimensions": dim}
            ]
        },
        "full_text_policy": {
            "defaultLanguage": "en-US",
            "fullTextPaths": [{"path": p, "language": "en-US"} for p in text_paths],
        },
        "indexing_policy": {
            "indexingMode": "consistent",
            "automatic": True,
            "includedPaths": [{"path": "/*"}],
            "excludedPaths": [{"path": '/"_etag"/?'}, {"path": "/embedding/*"}],
            "vectorIndexes": [{"path": "/embedding", "type": "diskANN"}],
            "fullTextIndexes": [{"path": p} for p in text_paths],
        },
    }


def get_cosmos() -> CosmosClient:
    load_env()
    return CosmosClient(os.environ["COSMOS_ENDPOINT"], credential=os.environ["COSMOS_KEY"])


def clean(value: Any) -> Any:
    """Make a pandas value JSON-safe: NaN/NaT → None, timestamps → ISO dates, arrays → lists."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, pd.Timestamp):
        return value.date().isoformat()
    if value is None or value is pd.NA or value is pd.NaT or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def build_documents() -> list[dict[str, Any]]:
    pilot = project_path("data/pilot")
    jobs = pd.read_parquet(pilot / "jobs_sample.parquet")
    emb = pd.read_parquet(pilot / "embeddings.parquet").set_index("job_id")
    docs = []
    for row in jobs.to_dict("records"):
        doc = {k: clean(v) for k, v in row.items()}
        doc["id"] = encode_cosmos_id(doc["job_id"])
        doc["company_name"] = doc["source_slug"]  # stand-in until the pipeline sets company names
        if doc["job_id"] in emb.index:
            doc["embedding"] = [float(x) for x in emb.at[doc["job_id"], "embedding"]]
            doc["embedding_source"] = emb.at[doc["job_id"], "embedding_source"]
        docs.append(doc)
    return docs


def load(settings: dict) -> None:
    client = get_cosmos()
    database = client.create_database_if_not_exists(PILOT_DATABASE)
    container = database.create_container_if_not_exists(
        id=PILOT_CONTAINER,
        partition_key=PartitionKey(path="/company_id"),
        offer_throughput=PILOT_THROUGHPUT,
        **container_policies(settings["ai"]["EMBED_DIM"]),
    )
    docs = build_documents()
    for doc in docs:
        container.upsert_item(doc)  # the SDK retries HTTP 429 itself
    with_emb = sum("embedding" in d for d in docs)
    logger.info("Upserted %d documents into %s/%s (%d with embedding, %d without)",
                len(docs), PILOT_DATABASE, PILOT_CONTAINER, with_emb, len(docs) - with_emb)


def run_query(container, sql: str, params: list[dict]) -> tuple[list[dict], float]:
    items = list(container.query_items(sql, parameters=params, enable_cross_partition_query=True))
    charge = float(container.client_connection.last_response_headers.get("x-ms-request-charge", 0))
    return items, charge


def query(settings: dict, text: str) -> None:
    container = get_cosmos().get_database_client(PILOT_DATABASE).get_container_client(PILOT_CONTAINER)
    ai = settings["ai"]
    vector = get_openai_client(settings).embeddings.create(
        model=ai["EMBED_MODEL"], input=[text], dimensions=ai["EMBED_DIM"]
    ).data[0].embedding
    terms = [t for t in text.split() if len(t) > 2]
    term_args = ", ".join(f"@t{i}" for i in range(len(terms)))
    params = [{"name": "@v", "value": vector}] + [{"name": f"@t{i}", "value": t} for i, t in enumerate(terms)]
    fields = "c.title, c.source, IS_DEFINED(c.embedding) AS has_embedding, c.embedding_source"

    queries = {
        "vector only": f"SELECT TOP {TOP_N} {fields} FROM c ORDER BY VectorDistance(c.embedding, @v)",
        "full-text on title": f"SELECT TOP {TOP_N} {fields} FROM c ORDER BY RANK FullTextScore(c.title, {term_args})",
        "hybrid (vector + title + description)": (
            f"SELECT TOP {TOP_N} {fields} FROM c ORDER BY RANK RRF("
            f"VectorDistance(c.embedding, @v), FullTextScore(c.title, {term_args}), "
            f"FullTextScore(c.description_text, {term_args}))"
        ),
    }
    print(f'\nQuery: "{text}"')
    for name, sql in queries.items():
        try:
            items, charge = run_query(container, sql, params)
        except exceptions.CosmosHttpResponseError as e:
            print(f"\n[{name}] failed: {e.message.splitlines()[0]}")
            continue
        missing = sum(not i["has_embedding"] for i in items)
        title_only = sum(i.get("embedding_source") == "title" for i in items)
        print(f"\n[{name}] {len(items)} results, {missing} without embedding, "
              f"{title_only} title-only, {charge:.1f} RU")
        for i in items:
            tag = "NO " if not i["has_embedding"] else ("TTL" if i.get("embedding_source") == "title" else "   ")
            print(f"  {tag} {i['source']:<15} {i['title']}")


def delete() -> None:
    try:
        get_cosmos().delete_database(PILOT_DATABASE)
        logger.info("Deleted database %s", PILOT_DATABASE)
    except exceptions.CosmosResourceNotFoundError:
        logger.info("Database %s does not exist", PILOT_DATABASE)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["load", "query", "delete"])
    parser.add_argument("--text", action="append", help="query text (repeatable)")
    args = parser.parse_args()
    setup_logging()
    logging.getLogger("azure").setLevel(logging.WARNING)
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    settings = load_settings()
    if args.command == "load":
        load(settings)
    elif args.command == "query":
        for text in args.text or ["Java developer", "AngularJS UI developer", "LLM agents engineer"]:
            query(settings, text)
    else:
        delete()


if __name__ == "__main__":
    main()
