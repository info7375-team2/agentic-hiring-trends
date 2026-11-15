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
  - Old `posted_at` values: about 3,100 SmartRecruiters postings from staffing agencies (e.g. `sonsoftinc`, `usm2`, `atriagroupllc`) carry `posted_at` dates from 2012–2017 while still open in 2026, i.e. long-running re-posted listings, not real 2012–2017 demand. Postings with `posted_at` before 2023 are outside the yearly comparison.
  - Workday has no usable `posted_at` (all NULL after S1); its postings fall back to `first_seen_date` (from 2026-09-26) and so never appear in 2023–2025.
  - The schema changes over time: e.g. `updated_at` is absent from older partitions. Multi-date reads need `read_parquet(..., union_by_name=true)`. `posted_at` is stored as a string and must be parsed.
  - Daily counts are not perfectly smooth: the level can step after a snapshot gap (US SWE postings of Greenhouse, Lever and Ashby rose about 7% on 2026-07-22, right after the 2026-07-09 → 07-18 gap) and single days can dip and recover the next day (e.g. 2026-08-03, 2026-10-22). Treat one-day changes with care in trends.
- Performance:
  - `description_html` is about 95% of the file bytes (2026-10-31: Greenhouse about 153 MB, Workday about 81 MB, Lever about 13 MB for that column alone). Do not select it in profiling, counting or S1 queries; read it only for the dates and postings that need it.
  - Files have few, large row groups (1–16 per file), so filtering by `id` does not reduce the download: reading the description of any posting on a date costs about the whole column for that date and source.
  - The full S1 read of the initial-load range without descriptions takes about 25 minutes. Hugging Face allows about 5,000 file requests per 5 minutes per token; on HTTP 429 the pipeline waits for `Retry-After` and retries (`etl/common.py`).
  - A Hugging Face read token (`HF_TOKEN`) is registered in DuckDB with `CREATE SECRET hf (TYPE HUGGINGFACE, TOKEN ...)`.

## 2. Scope and dates

- Initial load: snapshots **2026-04-17 → 2026-10-31** (inclusive).
- Daily incremental refresh (GitHub Actions) starts with the **2026-11-01** snapshot.
- Only US software-engineering postings are kept; filtering happens in the pipeline.
- **Snapshot dates are crawl dates, not posting dates.** No posting is dropped because of its `posted_at`: a posting from 2023, 2024 or 2025 is kept if it was still open in at least one snapshot. These older postings are what the 2023 / 2024 / 2025 vs 2026 comparison uses (section 6). Posting dates come from `posted_at`, else `first_seen_date`.
- US SWE postings in the initial load by `posted_at` year (73,050 postings; in brackets: Greenhouse + Lever + Ashby): 2023: 427 (380), 2024: 809 (711), 2025: 6,253 (5,917), 2026: 59,287 (41,257), before 2023: 3,432, no `posted_at`: 2,842 (all Workday).
- All dates live in `config/settings.yaml`.

## 3. Architecture

- **Local (initial load and development):** Python ETL pipeline (DuckDB + pandas + NetworkX) → DuckDB staging file → cleaned JSON/Parquet → Cosmos DB Emulator for tests → Azure.
- **GitHub Actions:** runs the same pipeline daily in incremental mode (newest snapshot → diff against active ids in Cosmos DB → upsert).
- **Azure:** Cosmos DB for NoSQL (documents + vector + full-text index; free tier), Cosmos DB for Gremlin (skill graph; serverless), Azure OpenAI (embeddings: `text-embedding-3-small`; chat: `gpt-5-mini`, which replaces the planned gpt-4o-mini because new gpt-4o-mini deployments are no longer accepted). Resource names, regions, access and setup rules: `docs/azure.md`.
- **Consumption:** Streamlit app — trend dashboard, hybrid job search, AI agent that uses SQL, hybrid search and Gremlin traversals.

## 4. Pipeline stages

| Stage | Output |
|---|---|
| S1 Extract & filter | Remote Parquet read without `description_html`; duplicate rows resolved per snapshot; SWE title filter and US location filter → `snapshot_job` (one row per `date` + `id`) and `extract_stats` |
| S2 Merge snapshots | `stg_job`: one row per `id`; `first_seen_date` = MIN(date), `last_seen_date` = MAX(date), earliest non-null `description_html`, MIN(`posted_at`) |
| S3 Clean | HTML → text, entities decoded, whitespace normalized; `company_name` (readable `source_slug`); `posted_month` (YYYY-MM from `posted_at`, else `first_seen_date`); cross-source dedup hash |
| S4 Classify | `job_skill`; `role_family`; title-based `seniority` |
| S5 Embed | Embeddings and LLM seniority (AI services; parallel standard calls, no Batch API for `gpt-5-mini`) |
| S6 Aggregate | `skill_trends`, `category_trends`, co-occurrence pairs, company–skill and role–skill counts, graph metrics |
| S7 Load | Cosmos DB for NoSQL and Gremlin |

## 5. Data model

**Ids:** `job_id` = the source `id` (`{source}:{slug}:{native_id}`); `company_id` = `{source}:{source_slug}`.

**DuckDB staging (local only, `data/staging.duckdb`):** `snapshot_job` (PK `date` + `id`; S1 output, source fields plus `location_basis`), `extract_stats` (PK `date` + `source`; row counts per filter step), `stg_job` (PK `job_id`), `skill_dictionary` (PK `skill_id`; `skill_name`, `category_id`, `is_ai_skill`, `regex_pattern`), `job_skill` (PK `job_id` + `skill_id`).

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
  4. Otherwise non-US. A location of only "Remote" or a placeholder (e.g. Workday "2 Locations") is not US. "Remote"-only postings (about 3.6% of the US result on 2026-10-31) are excluded for now and may be revisited.
  - Workday postings that list only placeholders use the primary location from the job URL (`.../job/Seattle-WA-USA/...`); `snapshot_job.location_basis` is then `apply_url`.
- **Role family** (from title, first match wins): ML/AI → Data → DevOps/SRE/Platform → Mobile → Frontend → Full-stack → Backend → General SWE.
- **Seniority** (from title): Intern/Co-op → Intern; New Grad, Graduate, Entry, Junior, Associate, "Engineer I" → Entry; "Engineer II" → Mid; Senior, Sr., Lead, "Engineer III" → Senior; Staff, Principal, Distinguished, "Engineer IV/V" → Staff+; otherwise sent to the LLM step (Unknown if still unclear).
- **Skill ambiguity:** "agent" only as AI/LLM/autonomous agent(s) or "agentic"; "MCP" only with "Model Context Protocol" or "MCP server/client"; "Go" only as "Golang" or in a language list; "Copilot" only as GitHub Copilot or in a coding-tool context.
- A skill counts once per posting; a skill belongs to exactly one category.
- Prevalence is published only when the denominator is at least 30 postings (otherwise roll up to a longer period). Co-occurrence pairs need at least 5 shared postings per period. Confidence intervals: Wilson 95%.
- **Month assignment:** a posting belongs to the month of `posted_at`, or of `first_seen_date` when `posted_at` is missing (`posted_month`).
- **Month-over-month in 2026:** from April 2026 the series uses postings first seen after 2026-04-17 (true new postings; postings already open on 2026-04-17 have an unknown start); January–March 2026 uses `posted_at` and is marked partial. The series extends to the latest complete month as new snapshots arrive.
- **2023 / 2024 / 2025 vs 2026:** yearly buckets by posting year, shown as prevalence (%) with Wilson 95% intervals, never raw counts. Survivorship: snapshots start 2026-04-17, so an older posting is included only if it was still open in 2026; describe these buckets as "postings still open in 2026, by posting year". Buckets are small (2023: 427 US SWE postings), so segment-level cells often fall under the 30-posting threshold and roll up to the year.
- **Seniority mix over time:** only postings first seen from April 2026 on, because senior roles stay open longer and are over-represented among older surviving postings.
- **Trend population:** headline trend series (skill and category prevalence over time) use only the sources present for the whole period: Greenhouse, Lever and Ashby (`trends.headline_sources` in `config/settings.yaml`). Search, the graph and company views use all sources. The app marks 2026-09-26, when the other sources start.
- **Conflicting values within one snapshot:** when one `id` has several rows in the same snapshot, each field takes its most common non-null value across those rows (NULL only when all rows are NULL), ties broken by the smallest value (alphabetical). Exception: `locations` is the union of all rows' locations (needed for Rippling's one-row-per-location format). Exact duplicate rows are dropped first.
