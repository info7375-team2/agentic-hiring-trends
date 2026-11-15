# Data Contract

Files exchanged between the data pipeline (Sisi) and AI services / graph (Ruoxuan). Location: `data/exchange/` (git-ignored). Format: Parquet. Ids follow `docs/design.md`: `job_id` is the source posting `id` (`{source}:{slug}:{native_id}`).

Posting files cover the pipeline's population: US software-engineering postings from all sources, one row per `job_id` (filters in `docs/design.md` section 6). Data scientists and "Remote"-only postings are not included.

| File | Producer → Consumer | Columns |
|---|---|---|
| `cleaned_postings.parquet` | Pipeline → AI services | `job_id` (string), `title` (string), `description_text` (string) |
| `needs_llm_seniority.parquet` | Pipeline → AI services | `job_id` (string), `title` (string), `description_text` (string) |
| `embeddings.parquet` | AI services → Pipeline | `job_id` (string), `embedding` (list<float32>, length `EMBED_DIM`) |
| `llm_seniority.parquet` | AI services → Pipeline | `job_id` (string), `seniority` (string: Entry / Mid / Senior / Staff+ / Unknown), `min_years_experience` (float, nullable) |
| `graph_vertices.parquet` | Pipeline → Graph | `id` (string), `label` (Company / Role / Skill / SkillCategory), `name` (string), `is_ai_skill` (bool, Skill only) |
| `graph_edges.parquet` | Pipeline → Graph | `label` (HIRES_FOR / USES / REQUIRES / BELONGS_TO / CO_OCCURS_WITH), `out_id`, `in_id`, `period`, `seniority` (REQUIRES only), `job_count` / `count`, `lift` (CO_OCCURS_WITH only) |

## Rules

- Files are replaced as a whole on each run; consumers must not modify them.
- A change to columns or types is made in this document first, in a pull request reviewed by both members.
- Job documents can be loaded before embeddings exist; the `embedding` field is added later with an upsert.
