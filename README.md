# agentic-hiring-trends

**Hiring in the Agentic AI Era** tracks AI-skill demand in US software-engineering job postings. A Python data pipeline (DuckDB + pandas) reads the daily job-board snapshots of the Hugging Face dataset [`edwarddgao/open-apply-jobs`](https://huggingface.co/datasets/edwarddgao/open-apply-jobs), keeps US software-engineering postings, extracts skills, roles and seniority, and loads the results into a multi-model Azure Cosmos DB (NoSQL documents with vector and full-text search, plus a Gremlin skill graph). A Streamlit app with an AI agent serves trend dashboards, hybrid job search and graph queries on top of it.

## Documentation

- [AGENTS.md](AGENTS.md): working rules, ownership, repository layout and conventions
- [docs/design.md](docs/design.md): authoritative design (data source, scope dates, pipeline stages, data model, business rules)
- [docs/data_contract.md](docs/data_contract.md): files exchanged between the pipeline and AI services / graph
- [docs/azure.md](docs/azure.md): Azure resources, access, secrets, Northeastern policies, and who creates what
- [docs/](docs/): results such as `docs/profiling.md`

## Setup

Requires Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Then edit `.env`. The Cosmos DB, Gremlin and Azure OpenAI values come from the Azure portal (see [docs/azure.md](docs/azure.md), section 4). For the pipeline, set at least `HF_TOKEN` (a Hugging Face **read** token from https://huggingface.co/settings/tokens). Without it, requests are anonymous and quickly rate-limited. Non-secret settings (dates, filters, model names, thresholds) are in `config/settings.yaml`.

## Pipeline overview

Run the modules from the project root with the virtual environment active. Each step reads the output of the previous one; stages are defined in [docs/design.md](docs/design.md) section 4.

| Order | Step | Command | Reads | Writes |
|---|---|---|---|---|
| 0 (optional) | Profiling | `python -m etl.profiling` | Hugging Face dataset (no descriptions) | `data/profiling/`, `docs/profiling.md` |
| 1 | S1 extract and filter | `python -m etl.extract` | Hugging Face dataset (no descriptions) | `snapshot_job`, `extract_stats` in `data/staging.duckdb` |
| 2 | S2 merge snapshots | `python -m etl.merge` | `snapshot_job`, `extract_stats`; descriptions from Hugging Face | `stg_job`, `stg_job_description` in `data/staging.duckdb` |
| 3 | S3 clean | `python -m etl.clean` | `stg_job`, `stg_job_description` | `clean_job_text`, `clean_job`, `clean_excluded` in `data/staging.duckdb`; `data/exchange/cleaned_postings.parquet` |
| 4 | S4 classify | `python -m etl.classify` | `clean_job`, `config/skill_taxonomy.yaml` | `classify_job`, `skill_category`, `skill_dictionary`, `job_skill` in `data/staging.duckdb`; `data/exchange/needs_llm_seniority.parquet` |
| 6 | S6 aggregate | `python -m etl.aggregate` | S3 and S4 tables; `data/exchange/llm_seniority.parquet` (S5) | `job_seniority`, `agg_skill_trend`, `agg_category_trend`, `agg_cooccurrence`, `agg_company_skill`, `agg_role_skill`, `agg_company_role`, `agg_company` in `data/staging.duckdb`; `data/exchange/graph_vertices.parquet`, `graph_edges.parquet` |
| 7 | S7 load | `python -m etl.load` | S3, S4 and S6 tables; `data/exchange/embeddings.parquet` (S5) | the six containers of Cosmos DB database `jobmarket`; `data/load_state/<container>.parquet` |

S5 (embeddings and LLM seniority) runs in `ai_services/` (section "AI services (S5)" below); the Gremlin graph load runs in `graph/` (section "Agent and graph load"). Every step is safe to re-run.

## Run snapshot profiling

```bash
python -m etl.profiling                                  # initial-load range from config/settings.yaml
python -m etl.profiling --start 2026-10-01 --end 2026-10-07   # custom range, for a quick check
python -m etl.profiling --check-duplicates               # also check duplicate ids on every date
```

Row counts read only the partition columns (`date`, `source`); the duplicate check also reads light metadata columns (`id`, `title`, `locations`, …). `description_html` is never read. It writes:

- `data/profiling/*.csv` (git-ignored): date summary, missing dates, rows per date, per source, and per date and source, and the duplicate check
- `docs/profiling.md`: short summary for the team (regenerated on each run; a short custom range overwrites it)

## Extract and filter snapshots (S1)

```bash
python -m etl.extract                                     # initial-load range from config/settings.yaml
python -m etl.extract --start 2026-11-01 --end 2026-11-12 # any range, e.g. new snapshots
python -m etl.extract --skip-existing                     # resume an interrupted run
```

Reads each snapshot without `description_html`, resolves duplicate rows, applies the SWE title and US location filters and stores the result in `data/staging.duckdb` (git-ignored): table `snapshot_job` (one row per snapshot date and posting) and `extract_stats` (counts per date and source, also written to `data/extract/extract_stats.csv`). Each date is replaced in one transaction, so re-running is safe. The full initial load takes about an hour.

### Review the filters

```bash
python -m etl.extract --review                      # date from extract.review.date in settings
python -m etl.extract --review --date 2026-10-01
```

Reads one snapshot (without `description_html`), resolves duplicate rows and applies the title and location filters from `config/settings.yaml`. It writes CSV files to `data/extract/review/<date>/` (git-ignored): a per-source summary, top kept / excluded / possibly missed titles, and location strings by classification. Use them to refine the filter patterns before the full extract.

## Merge snapshots (S2)

```bash
python -m etl.merge                    # stg_job, then the missing descriptions
python -m etl.merge --no-descriptions  # stg_job only (local, a few seconds)
python -m etl.merge --dry-run          # list the description partitions that would be read
python -m etl.merge --limit-dates 3    # read descriptions for the first 3 pending dates only (trial)
```

Requires S1 first: S2 reads only what is already in `snapshot_job`. It rebuilds table `stg_job` (one row per posting: latest field values, earliest `posted_at`, `first_seen_date`, `last_seen_date`, `is_active`) and logs consistency checks and postings by posting year. It then reads the earliest non-empty `description_html` of each posting into `stg_job_description`, only from the snapshot partitions that still hold postings without one. For the initial load this downloads about 50 GB (about 50 minutes); only the kept descriptions are stored. Each partition is committed on its own, so an interrupted run continues where it stopped when started again. Field rules: [docs/design.md](docs/design.md) section 6.

## Clean (S3)

```bash
python -m etl.clean            # convert new or changed descriptions, rebuild clean_job, export
python -m etl.clean --rebuild  # convert every description again (after changing the conversion rules)
python -m etl.clean --sample 3 # print 3 converted descriptions per source; writes nothing
```

Requires S2 first. Turns each `description_html` into plain text (`clean_job_text`; about 1 minute for the initial load, then only new or changed descriptions), and rebuilds `clean_job`: one row per posting (test and demo postings, and ambiguous titles whose description shows they are not software engineering, are left out and listed in `clean_excluded` with the reason) with cleaned `title` and `department`, `company_name`, `posted_month`, `description_text` and the duplicate flag `duplicate_of` with `duplicate_reason` (the same job under another `company_id`, or one job posted once per location). It logs checks (no HTML tags or entities left, every posting present), duplicates per source and the companies with the most location copies, and writes `data/exchange/cleaned_postings.parquet` for AI services ([docs/data_contract.md](docs/data_contract.md)). Company display names can be corrected in `clean.company_name_overrides` in `config/settings.yaml`. Rules: [docs/design.md](docs/design.md) section 6.

### Manual review samples

```bash
python -m etl.review s3            # S3: sample A (kept postings) and sample B (possibly missed), as CSV
python -m etl.review s3 --only a   # sample A only (local, seconds)
```

Writes `data/clean/review/sample_a_kept.csv` (200 postings from `clean_job`, per source) and `sample_b_missed.csv` (100 US postings of one snapshot whose title looks like engineering but that the SWE filter did not keep). Fill the blank columns with Y / N to measure filter precision, text quality and missed postings. Sizes, seed and date: `clean.review` in `config/settings.yaml`. Running it again overwrites both files, so keep marked copies under another name. The S4 samples (below) have other names and a separate folder.

## Classify (S4)

```bash
python -m etl.classify              # roles, title seniority and skills (about 5 minutes)
python -m etl.classify --no-skills  # roles and title seniority only (seconds)
```

Requires S3 first. Rebuilds `classify_job` (`role_family`, and `title_seniority`, NULL when the title rules give no level) and writes `data/exchange/needs_llm_seniority.parquet` (postings with a description and no title seniority) for the LLM step ([docs/data_contract.md](docs/data_contract.md)). Then rebuilds `skill_category`, `skill_dictionary` and `job_skill` from `config/skill_taxonomy.yaml`, matching every skill against the title and description in DuckDB. It logs checks and shares (roles, seniority, AI-skill share, top skills). Role and seniority rules are in `classify` in `config/settings.yaml`; all rules: [docs/design.md](docs/design.md) section 6.

Manual review of S4 (local, seconds; requires `python -m etl.classify` first):

```bash
python -m etl.review s4                # both S4 samples
python -m etl.review s4 --only skills  # or --only roles
```

Writes to `data/classify/review/`: `s4_skill_matches.csv` (every AI-skill match in 50 postings with an AI skill, plus a few postings for each word that is often a company or a person, such as Braintrust or Envoy; each row shows the text around the match) and `s4_role_titles.csv` (100 postings per role family). Fill `correct` / `requirement` and `role_ok` / `seniority_ok` with Y / N. Settings: `classify.review` in `config/settings.yaml`.

## Aggregate (S6)

```bash
python -m etl.aggregate   # about 2 seconds on the initial load
```

Requires S4 and `data/exchange/llm_seniority.parquet` from S5. Rebuilds the merged seniority (`job_seniority`: title level, else LLM level, else Unknown), the trend rows in the shape of the `skill_trends` / `category_trends` documents, co-occurrence pairs with lift, company–skill, role–skill and company–role counts and per-company totals in `data/staging.duckdb`, and writes `graph_vertices.parquet` / `graph_edges.parquet` for the graph load ([docs/data_contract.md](docs/data_contract.md)). It logs checks and a summary (seniority sources, trend denominators per period, pairs per year). Settings: `aggregate`, `trends` and `thresholds` in `config/settings.yaml`; rules: [docs/design.md](docs/design.md) section 6, "Aggregates (S6)". Postings with a description that the LLM step has not reached yet are Unknown until the next run (the count is logged).

## Load (S7)

```bash
python -m etl.load --setup            # once: database jobmarket and its six containers (safe to re-run)
python -m etl.load --dry-run          # count writes and deletes, send nothing
python -m etl.load                    # write what changed in every container
python -m etl.load --check            # counts against the state files, a Workday read-back, a hybrid query
```

Builds the documents of [docs/design.md](docs/design.md) section 5 from `data/staging.duckdb` and `data/exchange/embeddings.parquet` and upserts them into Cosmos DB for NoSQL (`COSMOS_ENDPOINT` / `COSMOS_KEY` in `.env`). Small containers are written first, `jobs` last. Each container has a state file in `data/load_state/` (Cosmos `id`, partition key, document hash) that mirrors what is in Cosmos: only changed documents are written, documents no longer built are deleted, and an interrupted run resends only what is missing (run the same command again). A job's `last_seen_date` alone does not trigger a rewrite. Keep `data/load_state/` between runs; without it every document is written again.

Other options: `--containers skills,companies` (only these), `--sample-jobs 500` (small containers plus a fixed sample of jobs, no deletes), `--full` (rewrite everything), `--show jobs --id <job_id>` (print one document), `--workers N`.

**First full load.** `jobs` writes are slow: about 3 documents per second, limited by the vector index, not by throughput. The full-text indexes add about 300–400 RU to the first write of a job with a description (about 0.06 RU per character), which would make the 74,468 jobs take about 18 hours instead of about 7. So the first load runs without them and adds them back at the end; Cosmos then builds them in the background (initial load, 2026-11-24/25: 7 h 11 min to write, about 71 RU per job, then 4 h 51 min to rebuild the indexes):

```bash
python -m etl.load --fulltext-index off   # remove the jobs full-text indexes (policies stay)
caffeinate -i python -m etl.load          # about 7 hours for the initial load; keep the Mac awake
python -m etl.load --fulltext-index on    # add them back
python -m etl.load --index-status         # repeat until 100% (about 5 hours); full-text search works only after that
python -m etl.load --check
```

Settings: `load` in `config/settings.yaml` (throughput, containers, vector policy, batch size, workers, retries). Rules and limits (Workday ids and point operations, embedding format): [docs/design.md](docs/design.md) section 5; Azure setup: [docs/azure.md](docs/azure.md) section 5.

## Daily update

New snapshots (from 2026-11-01) are added with the same modules, in order:

```bash
python -m etl.extract --start 2026-11-01 --end 2026-11-13   # S1 for the new dates
python -m etl.merge                                          # S2: rebuild stg_job, read descriptions for the new dates only
python -m etl.clean                                          # S3: convert the new descriptions, rebuild clean_job
python -m etl.classify                                       # S4: role family, title seniority and skills
python -m etl.aggregate                                      # S6: after the LLM seniority step (S5) for the new postings
python -m etl.load                                           # S7: after the embeddings (S5) for the new postings
```

S5 for the new postings runs between S4 and S6 (`ai_services.seniority`) and before S7 (`ai_services.embeddings`), section "AI services (S5)"; the Gremlin graph is loaded after S6 with `python -m graph.load --prune --prune-vertices` (section "Agent and graph load"). A new snapshot adds about 0.4 GB of description reads.

### Daily workflow (GitHub Actions)

[`.github/workflows/daily.yml`](.github/workflows/daily.yml) runs these steps every day at 21:23 UTC (the dataset's daily refresh lands between about 11:00 and 19:00 UTC; off the hour, because GitHub delays scheduled runs most at the top of the hour, sometimes by hours). It is the only writer of the pipeline outputs, the Cosmos containers and the graph; local runs of S1–S7 or `graph.load` would make the state in Blob Storage out of date.

1. `python -m etl.state pull`: download the pipeline state from Blob Storage (`docs/azure.md` section 4) to `data/`.
2. `python -m etl.extract --new --max-dates 3`: the snapshots after the last extracted date (at most 3).
3. S2, S3, S4, S5 (`ai_services.seniority`, `ai_services.embeddings`), S6, S7, then the graph: `python -m etl.graph_stale` lists the vertices that are no longer in `graph_vertices.parquet` (label, name, id; read-only, in the run summary), and `graph.load --prune --prune-vertices` drops them with the stale edges.
4. `python -m etl.state push`: upload the changed state files, also after a failed step.

With no new snapshot the run stops after step 2. Run it by hand from the Actions tab (**Run workflow**) with:

- `max_dates`: more dates per run, e.g. for a catch-up. A job may run for at most 6 hours (the workflow stops at 330 minutes to upload the state); S7 writes about 3 new jobs per second, slower with the full-text indexes on, so a catch-up runs in parts.
- `start` / `end`: a fixed date range instead of "after the last extracted date" (dates already extracted are skipped).
- `rerun`: run S2–S7 and the graph load without a new snapshot, to finish a failed run. Every stage resumes: S2 commits each partition, S5 skips postings already done, S7 and `graph.load` save their state files as they write.
- `graph`: off skips the graph load.

The step summary lists the dates and the last lines of each step's log; the full logs are kept as a run artifact for 30 days. To look at the state locally without touching `data/`: `python -m etl.state pull --dest /tmp/state` (needs `AZURE_STORAGE_CONNECTION_STRING` in `.env`); `python -m etl.state list` shows the blobs.

## AI services (S5)

```bash
python -m ai_services.embeddings                  # cleaned_postings.parquet → embeddings.parquet
python -m ai_services.seniority --limit 200 --output data/pilot/llm_seniority.parquet   # pilot sample
python -m ai_services.seniority                   # needs_llm_seniority.parquet → llm_seniority.parquet
```

Both read and write `data/exchange/` by default ([docs/data_contract.md](docs/data_contract.md)), skip postings already done and resume after an interruption: run the same command again. Initial load: embeddings about 2 hours for 74,468 postings (about $1.74); seniority 49 minutes for 24,703 postings (about $12.20), plus a top-up of 381 postings after the S4 review (25,016 in all). Rules and pilot results: [ai_services/README.md](ai_services/README.md).

## AI services and graph pilot

Runs embeddings, hybrid search and the Gremlin graph on one snapshot before S3–S6 exist. Pilot files go to `data/pilot/` (git-ignored), never `data/exchange/`. Background and results: `ai_services/README.md`, `graph/README.md`.

```bash
# 1. One-day staging file: run S1 + S2 for one date, then keep the result as the pilot database
python -m etl.extract --start 2026-10-31 --end 2026-10-31
python -m etl.merge
mkdir -p data/pilot && mv data/staging.duckdb data/pilot/staging_2026-10-31.duckdb

# 2. Sample (314 postings) and embeddings
python -m ai_services.pilot_sample
python -m ai_services.embeddings --input data/pilot/cleaned_postings.parquet --output data/pilot/embeddings.parquet

# 3. Hybrid search in a temporary Cosmos DB database `pilot` (400 RU/s)
python -m ai_services.pilot_search load
python -m ai_services.pilot_search query --text "Java developer"

# 4. Skill graph in Gremlin `skill_graph`
python -m graph.pilot_graph build
python -m graph.load --vertices data/pilot/graph_vertices.parquet --edges data/pilot/graph_edges.parquet
python -m graph.pilot_graph demo

# Clean up (both done on 2026-11-21; the pilot database and graph no longer exist)
python -m ai_services.pilot_search delete
python -m graph.pilot_graph delete

# Tests
python -m unittest discover tests
```

Step 1 replaces `data/staging.duckdb`; skip it if that file holds a full load you want to keep, and run it in a separate checkout instead. Without `--input` / `--output` / `--vertices` / `--edges`, `ai_services.embeddings` and `graph.load` read and write `data/exchange/` (the real exchange files).

## Agent and graph load

```bash
# Agent (P2 section 10): five tools over NoSQL and Gremlin; trends read skill_trends / category_trends (S7); --fixture reads the hand-written sample
python -m app.agent "Which skills are paired with Java now vs 2024?"
python -m app.demo --live-trends      # 15 demo questions on the loaded data → app/demo_questions.md

# One tool at a time
python -m ai_services.search "java developer" --role Backend
python -m ai_services.trends skill:mcp --since 2026-04 --fixture
python -m graph.queries co-occurring skill:java --year 2026

# Graph load, after each S6 export of graph_vertices.parquet / graph_edges.parquet (one writer: whoever holds data/graph_state/, see graph/README.md)
python -m graph.analytics              # communities and centrality per year, local only
python -m graph.load --dry-run --prune # what would be upserted and dropped
python -m graph.load --prune           # upsert, write the analytics, drop stale edges
```

Details: [app/README.md](app/README.md), [graph/README.md](graph/README.md), [ai_services/README.md](ai_services/README.md).
