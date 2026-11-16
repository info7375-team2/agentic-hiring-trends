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

- **Embedded text:** `title` + description, cut to `ai.EMBED_MAX_CHARS`. Postings without a description are embedded from `title + company_name + department` (`embedding_source = title`); without a vector they never appear in hybrid search (pilot, 2026-11-15).
- **Run time:** the deployment allows 150K tokens/min, so the full initial run (about 73k postings, about 80M tokens) takes about 9 hours and costs about $1.60. Keep the Mac awake (`caffeinate -i`, lid open, on power); if it stops, run the same command again: finished batches are kept in `<output>.parts/` and skipped.
- **Search:** the app should use hybrid search (vector + full text), never vector-only. Short title vectors crowd out role-style queries when vectors are used alone.

## TODO

- [ ] LLM seniority: `needs_llm_seniority.parquet` → `llm_seniority.parquet` with `gpt-5-mini` (parallel standard calls, `reasoning_effort` low, JSON output); check a hand-labelled sample.
- [ ] Decide the embedding text length: full description (about 9 h) or cut to about 8,000 characters (about 4–5 h, drops benefits/EEO boilerplate). Compare search results on the pilot first.
- [ ] Full embedding run once S3 writes `data/exchange/cleaned_postings.parquet` with the agreed columns.
- [ ] Remove `pilot_sample.py` and `pilot_search.py` once the real S3 output and `jobmarket/jobs` exist.
- [ ] Delete the `pilot` NoSQL database before `jobmarket` is created (it holds 400 of the 1000 free RU/s): `python -m ai_services.pilot_search delete`.
