This folder is owned by Ruoxuan Chen.

# AI services

| Module | Kind | Purpose |
|---|---|---|
| `embeddings.py` | S5 | `cleaned_postings.parquet` → `embeddings.parquet` (`job_id`, `embedding`, `embedding_source`) |
| `common.py` | helper | Azure OpenAI client, atomic Parquet write |
| `pilot_sample.py` | pilot | One-day sample in the S3 shape, under `data/pilot/` (remove once S3 exists) |
| `pilot_search.py` | pilot | Temporary `pilot/jobs` container: load, hybrid queries, delete |

Commands: [README.md](../README.md#ai-services-and-graph-pilot).

## Notes

- **Embedded text:** `title` + the full description (decided 2026-11-15; `ai.EMBED_MAX_CHARS` only guards the model's 8191-token limit: 9.8% of descriptions exceed 8,000 characters, and a cap there would save about 2.5% of tokens). Postings without a description are embedded from `title + company_name + department` (`embedding_source = title`); without a vector they never appear in hybrid search (pilot, 2026-11-15).
- **Run time:** the full initial run is 74,468 postings, about 87M tokens, and costs about $1.75. At the original 150K tokens/min it ran about 3 batches/min (about 12 hours); after the deployment was raised to 1M tokens/min (`docs/azure.md`) the same run, without a restart, went to about 25 batches/min (about 930K tokens/min), about 1.5 hours for the whole run. Keep the Mac awake (`caffeinate -i`, lid open, on power); if it stops, run the same command again: finished batches are kept in `<output>.parts/` and skipped.
- **Search:** the app should use hybrid search (vector + full text), never vector-only. Short title vectors crowd out role-style queries when vectors are used alone.

## TODO

- [ ] LLM seniority: `needs_llm_seniority.parquet` → `llm_seniority.parquet` with `gpt-5-mini` (parallel standard calls, `reasoning_effort` low, JSON output); check a hand-labelled sample.
- [ ] Full embedding run once S3 writes `data/exchange/cleaned_postings.parquet` with the agreed columns.
- [ ] Remove `pilot_sample.py` and `pilot_search.py` once the real S3 output and `jobmarket/jobs` exist.
- [ ] Delete the `pilot` NoSQL database before `jobmarket` is created (it holds 400 of the 1000 free RU/s): `python -m ai_services.pilot_search delete`.
