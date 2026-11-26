This folder is owned by Ruoxuan Chen.

# Graph

| Module | Kind | Purpose |
|---|---|---|
| `load.py` | real | `graph_vertices.parquet` / `graph_edges.parquet` → Gremlin `skill_graph` (contract format, `docs/data_contract.md`); writes Skill metrics, prunes stale edges; sends only writes that changed since the last load |
| `analytics.py` | real | NetworkX per year: `skill_metrics` (Louvain community, degree centrality), `ai_community_summary`, `community_shift`, `metrics_queries` (write-back as `community_<year>` / `centrality_<year>`) |
| `queries.py` | agent tool | `skills_for_role`, `co_occurring_skills`, `bridge_skills` (Gremlin traversals, P2 section 10) |
| `pilot_graph.py` | pilot | Builds pilot graph files from the pilot sample, demo traversals, delete (kept as the record of the pilot) |

Commands: [README.md](../README.md#ai-services-and-graph-pilot). Real load and analytics:

```bash
python -m graph.analytics [--out data/graph_metrics.parquet]   # local only: AI communities per year
python -m graph.load --dry-run --prune --prune-vertices         # read-only: what would be upserted / dropped
python -m graph.load --prune                                    # after each new S6 export: upsert, metrics, drop stale edges
python -m graph.load --prune-vertices                           # manual: also drop vertices missing from the file
python -m graph.load --full --prune                             # send every write, ignoring the load state
```

## Notes

- **Ids:** every vertex id is `shared.cosmos_ids.encode_cosmos_id(original)` and is also `/pk`; the original id is kept in the `key` property. Example: Role `ML/AI` is stored as `ML%2FAI`; Company `greenhouse:anthropic` is unchanged.
- **Idempotent:** vertex and edge ids are deterministic (edge: label, endpoints, period, seniority), so a re-run upserts instead of duplicating.
- **Cost:** a full pilot load (299 vertices, 1,677 edges) is about 55k RU, about $0.01 on serverless.
- **Load order:** upsert vertices, upsert edges, write Skill metrics (`--no-metrics` skips), then prune, so a failure part-way never leaves the graph emptier than before.
- **Only changes are sent:** after a successful load the loader saves a fingerprint of every write to `graph.STATE_FILE` (`data/graph_state/load_state.parquet`, local, not committed); the next run skips unchanged writes. Measured on `skill_graph` (2026-11-21, serverless): a new vertex about 23 RU, a new edge about 29 RU, an unchanged re-upsert about 17 RU. First real load (2026-11-25, laptop, 8 workers): 7,720 vertices, 240,620 edges and 856 metric writes in 68 minutes, 7.13M RU (about $1.80 at $0.25 per million RU), no failed writes; re-sending everything daily would be about 4.2M RU (about $1 a day), while an unchanged rerun now costs one 3 RU check. A missing state file or an empty graph sends everything; after changing the graph by hand, run with `--full`. The daily workflow must keep the state file between runs (in Blob Storage, see below), or every run is a full load.
- **Throttling and restarts:** a throttled request (Cosmos 429) is retried up to `load.RETRY_MAX` (8) times after the wait Cosmos asks for (`x-ms-retry-after-ms`), with exponential backoff when it gives none. The state file is saved every `graph.STATE_SAVE_EVERY` (5,000) writes and when a step fails, as (previous ∩ writes of the current file) ∪ writes sent so far, so a run that stops part-way resends only the rest.
- **One writer per state file:** the state lives on the machine that ran the load, so the graph has one writer. Until the daily workflow exists that is Ruoxuan's laptop. The plan: the workflow (its first run is the November catch-up) becomes the only writer and keeps the state file in Azure Blob Storage, seeded once with the laptop's file, so it needs no `--full` run. Local runs then stop, or use `--dry-run` / `--full`, since a local run without `--full` would skip writes based on an out-of-date state.
- **Pruning (`--prune`, opt-in; pass it after each new S6 export):** groups are (label, period), BELONGS_TO is one group without a period. Only groups present in the new edges file are pruned: a file with only 2026 leaves 2023–2025 untouched. Stale vertices (labels in the file, ids not in it) are always reported with `--prune` and dropped only with `--prune-vertices`. Drops go by id in chunks of `graph.DROP_BATCH`.
- **Analytics:** per year, all Skill vertices plus that year's CO_OCCURS_WITH rows. Louvain (`graph.LOUVAIN_SEED`, `graph.LOUVAIN_RESOLUTION`) weighted by `count`, not `lift`: lift is largest for rare pairs and near 1 for common skills, so it would build communities around niche skills. Centrality is degree centrality (share of other skills a skill is paired with). A community is labelled by its most central member (`skill:java`), so years can be compared; unpaired skills get no community and their `community_<year>` property is removed.
- **Data Explorer:** Gremlin account → Data Explorer → `jobmarket` → `skill_graph` → Graph, e.g. `g.V('skill:llm').bothE('CO_OCCURS_WITH').otherV()`.

## TODO

- [x] Remove stale edges: `graph.load --prune` (per label and period present in the file).
- [x] Period grain agreed: years (2023–2026) in the graph, monthly series in `skill_trends` (`docs/data_contract.md`).
- [x] Community and centrality (`community_<year>`, `centrality_<year>` on Skill): `graph/analytics.py`, written by `graph.load`. Checked on the real S6 pairs (2026-11-25): 1.0 was too coarse, `LOUVAIN_RESOLUTION` is 1.3; Louvain no longer depends on the process's hash seed.
- [x] Agent tools: `graph/queries.py`. On the real graph (2026-11-25): `skills_for_role` about 44 RU, `co_occurring_skills` about 60 RU, `bridge_skills` about 1,260 RU (about 180 on the 26-skill pilot).
- [x] Pilot vertices and edges deleted from `skill_graph` (2026-11-21); first real load 2026-11-25 (above).
- [ ] November graph load (by Dec 2–3): `python -m graph.load --prune` as a step of the daily workflow's first run, with the state file seeded in Blob Storage; by hand on the laptop only as a fallback.
