# Design Summary

Condensed from the P2 architecture design document. This file is the reference for implementation.

## 1. Data source

- Hugging Face dataset `edwarddgao/open-apply-jobs`, Hive-partitioned Parquet: `hf://datasets/edwarddgao/open-apply-jobs/data/date=YYYY-MM-DD/source={ats}/*.parquet`. Read with DuckDB `read_parquet(..., hive_partitioning=1)`.
- **Each `date` partition is a full snapshot of all postings open that day, not a delta.** A posting appears with the same `id` in every snapshot while it is open.
- Fields: `id` (`{source}:{slug}:{native_id}`; identifies a posting, but is not unique within a snapshot, see below), `source`, `source_slug`, `title`, `apply_url`, `description_html`, `employment_type`, `department`, `locations` (list), `remote` (nullable), `posted_at` (nullable), `updated_at`, `salary_min`, `salary_max`, `salary_currency`, `salary_period`.
- Known limitations:
  - Workday / SmartRecruiters `description_html` exists only on the first day a posting appears → use the earliest non-null value.
  - `posted_at` can be null → fall back to `first_seen_date`.
  - No `closed_at` → a posting is closed when its `id` is missing from the newest snapshot.
  - Structured salary is mostly empty.
  - Some sources were added mid-history: Greenhouse, Lever and Ashby are present from 2026-04-17; Workday, SmartRecruiters, Rippling and Gem only from 2026-09-26. Workday lists at most 2,000 postings per site.
  - Snapshots are not daily without exception: some dates have no partition at all (gaps found in the initial-load range are listed in `docs/profiling.md`). A posting first seen right after a gap may have opened during it.
  - The same `id` can appear more than once in one snapshot. Never count raw rows; count distinct `id` per snapshot. Three causes (counts in `docs/profiling.md`):
    - Repeated scrape runs: a few dates hold several Parquet files per source, occasionally with different metadata between runs. Resolve differing values with a deterministic rule.
    - Rippling: one row per location for multi-location postings (same title and URL, different `locations`). Merge the `locations` of all rows into one list before the US filter.
    - SmartRecruiters: occasional exact duplicate rows; drop them.
  - The schema changes over time: e.g. `updated_at` is absent from older partitions. Multi-date reads need `read_parquet(..., union_by_name=true)`. `posted_at` is stored as a string and must be parsed.
- Performance: do not select `description_html` in profiling or counting queries. A Hugging Face read token (`HF_TOKEN`) can be registered in DuckDB with `CREATE SECRET hf (TYPE HUGGINGFACE, TOKEN ...)`.

## 2. Scope and dates

- Initial load: snapshots **2026-04-17 → 2026-10-31** (inclusive).
- Daily incremental refresh (GitHub Actions) starts with the **2026-11-01** snapshot.
- Only US software-engineering postings are kept; filtering happens in the pipeline.
- All dates live in `config/settings.yaml`.

## 3. Architecture

- **Local (initial load and development):** Python ETL pipeline (DuckDB + pandas + NetworkX) → DuckDB staging file → cleaned JSON/Parquet → Cosmos DB Emulator for tests → Azure.
- **GitHub Actions:** runs the same pipeline daily in incremental mode (newest snapshot → diff against active ids in Cosmos DB → upsert).
- **Azure:** Cosmos DB for NoSQL (documents + vector + full-text index), Cosmos DB for Gremlin (skill graph), Azure OpenAI (embeddings, GPT model).
- **Consumption:** Streamlit app — trend dashboard, hybrid job search, AI agent that uses SQL, hybrid search and Gremlin traversals.

## 4. Pipeline stages

| Stage | Output |
|---|---|
| S1 Extract & filter | Remote Parquet read without `description_html`; duplicate rows resolved per snapshot; SWE title filter and US location filter → `snapshot_job` (one row per `date` + `id`) and `extract_stats` |
| S2 Merge snapshots | `stg_job`: one row per `id`; `first_seen_date` = MIN(date), `last_seen_date` = MAX(date), earliest non-null `description_html`, MIN(`posted_at`) |
| S3 Clean | HTML → text, entities decoded, whitespace normalized; `company_name` (readable `source_slug`); `posted_month` (YYYY-MM from `posted_at`, else `first_seen_date`); cross-source dedup hash |
| S4 Classify | `job_skill`; `role_family`; title-based `seniority` |
| S5 Embed | Embeddings and LLM seniority (AI services) |
| S6 Aggregate | `skill_trends`, `category_trends`, co-occurrence pairs, company–skill and role–skill counts, graph metrics |
| S7 Load | Cosmos DB for NoSQL and Gremlin |

## 5. Data model

**DuckDB staging (local only):** `snapshot_job` (PK `date` + `id`; S1 output, source fields plus `location_basis`), `extract_stats` (PK `date` + `source`; row counts per filter step), `stg_job` (PK `job_id`), `skill_dictionary` (PK `skill_id`; `skill_name`, `category_id`, `is_ai_skill`, `regex_pattern`), `job_skill` (PK `job_id` + `skill_id`).

**Cosmos DB for NoSQL (database `jobmarket`):**

| Container | Partition key | Fields |
|---|---|---|
| `companies` | `/id` | id (`source:source_slug`), source, source_slug, company_name, job_count, ai_job_count |
| `jobs` | `/company_id` | id, company_id, company_name, title, role_family, seniority, min_years_experience, source, apply_url, department, locations, remote, employment_type, posted_at, updated_at, posted_month, first_seen_date, last_seen_date, is_active, salary_min, salary_max, salary_currency, salary_period, skill_ids, description_text, embedding |
| `skills` | `/id` | id, name, category_id, is_ai_skill |
| `skill_categories` | `/id` | id, name |
| `skill_trends` | `/skill_id` | id, skill_id, period, period_type, segment_type, segment_value, job_count, total_jobs, prevalence_pct |
| `category_trends` | `/category_id` | id, category_id, period, period_type, segment_type, segment_value, job_count, total_jobs, prevalence_pct |

- `jobs.embedding`: float32 vector, length `EMBED_DIM` (planned 1536 with text-embedding-3-small); DiskANN index, cosine. Full-text index on `/description_text`; `/embedding/*` excluded from the range index.
- Dates are ISO-8601 strings. Trend ids: `{subject_id}|{period}|{period_type}|{segment_type}={segment_value}`.

**Cosmos DB for Gremlin (graph `skill_graph`, partition key `/pk` = vertex id):**
- Vertices: `Company` (id = `companies.id`), `Role` (id = `role_family` value), `Skill` (id = `skills.id`; `community_<year>`, `centrality_<year>`), `SkillCategory` (id = `skill_categories.id`).
- Edges: Company –HIRES_FOR→ Role (period, job_count); Company –USES→ Skill (period, job_count); Role –REQUIRES→ Skill (period, seniority, job_count); Skill –BELONGS_TO→ SkillCategory; Skill –CO_OCCURS_WITH– Skill (period, count, lift; stored once, traversed with `both()`).

## 6. Business rules

- **SWE filter** (title, case-insensitive; patterns in `config/settings.yaml`): a title is kept when it matches an include pattern and no exclude pattern.
  - Included: software / backend / frontend / full-stack / web / mobile / iOS / Android / platform / infrastructure / cloud / DevOps / SRE / data / analytics / ML / AI / LLM / embedded / firmware / research / forward-deployed … engineer or developer; language- or framework-named titles (e.g. "Java Developer", "React Engineer"); QA / test-automation engineer and SDET; software architect; Member of Technical Staff.
  - Excluded: sales, solutions and support engineers; customer engineers; hardware, chip, field and data-center roles (unless the title says "software"); mechanical, civil, electrical; technicians; people managers, directors and heads of (an "(Manager, IC)" level is kept); recruiters; developer advocates and relations; trainers, tutors and language-data roles; business / product developers; SCADA / PLC / HMI.
  - Not SWE: data scientists and analysts, research scientists, and ambiguous titles such as Product, Security and Systems Engineer or a bare "Senior Engineer".
- **US filter:** a posting is US when at least one location is US. Each location string is checked in order:
  1. US by name: "United States", "USA", "US", "U.S.", a state name, or Puerto Rico.
  2. Non-US override: listed countries and cities, e.g. "Pune, IN" or "Munich, DE" (state codes that are also country codes).
  3. US by ", XX" state code (not followed by another comma part, so "Chennai, TN, India" is not US) or by a listed US city ("San Francisco", "NYC", …).
  4. Otherwise non-US. A location of only "Remote" or a placeholder (e.g. Workday "2 Locations") is not US.
  - Workday postings that list only placeholders use the primary location from the job URL (`.../job/Seattle-WA-USA/...`); `snapshot_job.location_basis` is then `apply_url`.
- **Role family** (from title, first match wins): ML/AI → Data → DevOps/SRE/Platform → Mobile → Frontend → Full-stack → Backend → General SWE.
- **Seniority** (from title): Intern/Co-op → Intern; New Grad, Graduate, Entry, Junior, Associate, "Engineer I" → Entry; "Engineer II" → Mid; Senior, Sr., Lead, "Engineer III" → Senior; Staff, Principal, Distinguished, "Engineer IV/V" → Staff+; otherwise sent to the LLM step (Unknown if still unclear).
- **Skill ambiguity:** "agent" only as AI/LLM/autonomous agent(s) or "agentic"; "MCP" only with "Model Context Protocol" or "MCP server/client"; "Go" only as "Golang" or in a language list; "Copilot" only as GitHub Copilot or in a coding-tool context.
- A skill counts once per posting; a skill belongs to exactly one category.
- Prevalence is published only when the denominator is at least 30 postings (otherwise roll up to a longer period). Co-occurrence pairs need at least 5 shared postings per period. Confidence intervals: Wilson 95%.
- Month-over-month series from April 2026 uses postings first seen after 2026-04-17; earlier months use `posted_at` and are marked partial.
- **Trend population:** headline trend series (skill and category prevalence over time) use only the sources present for the whole period: Greenhouse, Lever and Ashby (`trends.headline_sources` in `config/settings.yaml`). Search, the graph and company views use all sources. The app marks 2026-09-26, when the other sources start.
- **Conflicting values within one snapshot:** when one `id` has several rows in the same snapshot, each field takes its most common value across those rows, ties broken by the smallest value (alphabetical). Exception: `locations` is the union of all rows' locations (needed for Rippling's one-row-per-location format). Exact duplicate rows are dropped first.
