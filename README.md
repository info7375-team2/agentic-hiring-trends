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
