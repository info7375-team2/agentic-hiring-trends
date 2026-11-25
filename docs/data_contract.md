# Data Contract

Files exchanged between the data pipeline (Sisi) and AI services / graph (Ruoxuan). Location: `data/exchange/` (git-ignored). Format: Parquet. Ids follow `docs/design.md`: `job_id` is the source posting `id` (`{source}:{slug}:{native_id}`).

Posting files cover the pipeline's population: US software-engineering postings from all sources, one row per `job_id` (filters in `docs/design.md` section 6). Data scientists and "Remote"-only postings are not included. `cleaned_postings.parquet` holds every posting except those S3 leaves out: test and demo postings, and ambiguous titles whose description shows they are not software engineering (e.g. a "Mobile Engineer" doing building maintenance; `docs/design.md` section 6); `needs_llm_seniority.parquet` holds only the subset described below.

| File | Producer → Consumer | Columns |
|---|---|---|
| `cleaned_postings.parquet` | Pipeline → AI services | `job_id` (string), `title` (string), `company_name` (string), `department` (string, nullable), `description_text` (string; empty string when the posting has no description) |
| `needs_llm_seniority.parquet` | Pipeline → AI services | `job_id` (string), `title` (string), `description_text` (string); only postings with a description whose title rules give no seniority |
| `embeddings.parquet` | AI services → Pipeline | `job_id` (string), `embedding` (list<float32>, length `EMBED_DIM`), `embedding_source` (string: `description` / `title`) |
| `llm_seniority.parquet` | AI services → Pipeline | `job_id` (string), `seniority` (string: Entry / Mid / Senior / Staff+ / Unknown), `min_years_experience` (float, nullable) |
| `graph_vertices.parquet` | Pipeline → Graph | `id` (string; prefixed for Role / Skill / SkillCategory: `role:Backend`, `skill:mcp`, `cat:agentic_ai`, `docs/design.md` section 5), `label` (Company / Role / Skill / SkillCategory), `name` (string), `is_ai_skill` (bool, Skill only) |
| `graph_edges.parquet` | Pipeline → Graph | `label` (HIRES_FOR / USES / REQUIRES / BELONGS_TO / CO_OCCURS_WITH), `out_id`, `in_id`, `period` (string, posting year `YYYY`; the monthly 2026 series lives in `skill_trends`, not in the graph), `seniority` (REQUIRES only), `job_count` / `count`, `lift` (CO_OCCURS_WITH only) |

## Rules

- Files are replaced as a whole on each run; consumers must not modify them.
- A change to columns or types is made in this document first, in a pull request reviewed by both members.
- Job documents are written with their embedding in one pass; a posting without a row in `embeddings.parquet` is not written to Cosmos until the next run after it gets one.
- Postings without a description (about 15%, mostly Workday and SmartRecruiters) are embedded from the title, company and department (`embedding_source` = `title`), because Cosmos DB hybrid search never returns documents without an embedding. They are not sent to the LLM seniority step: if the title rules cannot place them, `seniority` is Unknown.
