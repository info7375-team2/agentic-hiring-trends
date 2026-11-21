"""Cosmos DB for NoSQL helpers shared by search and trend queries."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

from azure.cosmos import ContainerProxy, CosmosClient

from etl.common import load_env

CHARGE_HEADER = "x-ms-request-charge"


def get_cosmos() -> CosmosClient:
    """Client for the NoSQL account from COSMOS_ENDPOINT / COSMOS_KEY in .env."""
    load_env()
    return CosmosClient(os.environ["COSMOS_ENDPOINT"], credential=os.environ["COSMOS_KEY"])


def get_container(settings: dict[str, Any], container: str, database: str | None = None) -> ContainerProxy:
    """A container of the NoSQL database (default `azure.nosql_database`)."""
    db = database or settings["azure"]["nosql_database"]
    return get_cosmos().get_database_client(db).get_container_client(container)


class ChargeCounter:
    """`response_hook` for `query_items` that sums the request charge of every response.

    azure-cosmos (4.17) calls the hook once per HTTP response: each page and, for hybrid
    search, each per-partition sub-request (global statistics, component queries).
    `client_connection.last_response_headers` only holds the last of these.
    """

    def __init__(self) -> None:
        self.total = 0.0
        self.calls = 0

    def __call__(self, headers: Mapping[str, Any], _body: Any = None) -> None:
        self.calls += 1
        self.total += float((headers or {}).get(CHARGE_HEADER, 0) or 0)


def _last_charge(container: Any) -> float:
    connection = getattr(container, "client_connection", None)
    headers = getattr(connection, "last_response_headers", None) or {}
    return float(headers.get(CHARGE_HEADER, 0) or 0)


def run_query(container: Any, sql: str, params: list[dict[str, Any]],
              partition_key: Any = None) -> tuple[list[dict], float]:
    """Run a query; return its items and total request charge in RU.

    With `partition_key` the query targets that one partition; otherwise it runs cross-partition.
    `container` is a ContainerProxy or any object with the same `query_items` method (test
    fakes). If the hook never fires (a fake that ignores it), the charge falls back to the last
    response headers, or 0 when there are none.
    """
    counter = ChargeCounter()
    scope: dict[str, Any] = ({"partition_key": partition_key} if partition_key is not None
                             else {"enable_cross_partition_query": True})
    items = list(container.query_items(sql, parameters=params, response_hook=counter, **scope))
    ru = counter.total if counter.calls else _last_charge(container)
    return items, ru
