This folder is owned by Ruoxuan Chen.

# AI services

| Module | Kind | Purpose |
|---|---|---|
| `embeddings.py` | S5 | `cleaned_postings.parquet` → `embeddings.parquet` (`job_id`, `embedding`, `embedding_source`) |
| `search.py` | agent tool | `hybrid_search`: RRF of vector and full-text score on `jobs`, duplicates hidden, filters on role, seniority, remote, active |
| `trends.py` | agent tool | `skill_trend`: a skill or category share per month or year from `skill_trends` / `category_trends`, Wilson 95% interval, periods under 30 postings left out; `FixtureContainer` serves `tests/fixtures/trends_sample.json` (hand-written sample) until S7 |
| `tool_result.py` | helper | `ToolResult`: rows plus the executed query and RU, for the app's evidence panel |
| `cosmos.py` | helper | NoSQL client, container, query with request charge |
| `common.py` | helper | Azure OpenAI client, atomic Parquet write |
| `pilot_sample.py` | pilot | One-day sample in the S3 shape, under `data/pilot/` (remove once S3 exists) |
| `pilot_search.py` | pilot | Temporary `pilot/jobs` container: load, hybrid queries, delete |

Commands: [README.md](../README.md#ai-services-and-graph-pilot).

## Notes

- **Embedded text:** `title` + the full description (decided 2026-11-15; `ai.EMBED_MAX_CHARS` only guards the model's 8191-token limit: 9.8% of descriptions exceed 8,000 characters, and a cap there would save about 2.5% of tokens). Postings without a description are embedded from `title + company_name + department` (`embedding_source = title`); without a vector they never appear in hybrid search (pilot, 2026-11-15).
- **Run time:** the full initial run is 74,468 postings, about 87M tokens, and costs about $1.75. At the original 150K tokens/min it ran about 3 batches/min (about 12 hours); after the deployment was raised to 1M tokens/min (`docs/azure.md`) the same run, without a restart, went to about 25 batches/min (about 930K tokens/min), about 1.5 hours for the whole run. Keep the Mac awake (`caffeinate -i`, lid open, on power); if it stops, run the same command again: finished batches are kept in `<output>.parts/` and skipped.
- **Search:** the app should use hybrid search (vector + full text), never vector-only. Short title vectors crowd out role-style queries when vectors are used alone.

## TODO

- [x] Full embedding run (2026-11-17): 74,468 postings in `embeddings.parquet`, handed to Sisi.
- [ ] Remove `pilot_sample.py` and `pilot_search.py` once the real S3 output and `jobmarket/jobs` exist.
- [x] Deleted the `pilot` NoSQL database (2026-11-21), so `jobmarket` has the full 1000 free RU/s.
