This folder is owned by Ruoxuan Chen.

# Graph

| Module | Kind | Purpose |
|---|---|---|
| `load.py` | real | `graph_vertices.parquet` / `graph_edges.parquet` → Gremlin `skill_graph` (contract format, `docs/data_contract.md`) |
| `pilot_graph.py` | pilot | Builds pilot graph files from the pilot sample, demo traversals, delete (remove once S6 exists) |

Commands: [README.md](../README.md#ai-services-and-graph-pilot).

## Notes

- **Ids:** every vertex id is `shared.cosmos_ids.encode_cosmos_id(original)` and is also `/pk`; the original id is kept in the `key` property. Example: Role `ML/AI` is stored as `ML%2FAI`; Company `greenhouse:anthropic` is unchanged.
- **Idempotent:** vertex and edge ids are deterministic (edge: label, endpoints, period, seniority), so a re-run upserts instead of duplicating.
- **Cost:** a full pilot load (299 vertices, 1,677 edges) is about 55k RU, about $0.01 on serverless.
- **Data Explorer:** Gremlin account → Data Explorer → `jobmarket` → `skill_graph` → Graph, e.g. `g.V('skill:llm').bothE('CO_OCCURS_WITH').otherV()`.

## TODO

- [ ] Remove stale edges: the loader only adds and updates, so edges that disappear from a new graph file stay in the graph. Exchange files are replaced as a whole on each run, so drop edges (per label and period) that are not in the new file before the daily refresh.
- [ ] Agree the period grain with Sisi (S6): years (2023–2026) for the graph, monthly series in `skill_trends`; see the open discussion in the pilot PR.
- [ ] Community and centrality (`community_<year>`, `centrality_<year>` on Skill) from NetworkX once the S6 co-occurrence pairs exist.
- [ ] Agent tools: Gremlin traversals such as "skills that entry-level backend roles require" and "skills paired with Java".
- [ ] Empty `skill_graph` before the real load: `python -m graph.pilot_graph delete`.
