# AGENTS.md — agentic-hiring-trends

Shared working rules for everyone on the team and for any AI coding assistant (Claude Code, GitHub Copilot, Codex, Cursor, …). Read this file and the documents it links before changing code.

## Project

**Hiring in the Agentic AI Era — AI Skill Demand in US Software-Engineering Job Postings, 2023–2026.**
A data pipeline turns the daily job-board snapshots of the Hugging Face dataset `edwarddgao/open-apply-jobs` into a multi-model database on Azure Cosmos DB (NoSQL + Gremlin), served through a Streamlit app with an AI agent.

## Read before coding

| Document | Purpose |
|---|---|
| `docs/design.md` | Authoritative design: data source facts, scope dates, pipeline stages, data model, business rules |
| `docs/data_contract.md` | Files and fields exchanged between the two work areas |
| `docs/azure.md` | Azure resources, access, secrets, policies and setup order |

If code and these documents disagree, raise it with the team and update the document in the same pull request.

## Ownership

| Area | Owner | Folders |
|---|---|---|
| Data pipeline: profiling, staging, cleaning, classification, aggregates, NoSQL load, daily refresh | Sisi Tian | `etl/`, `.github/workflows/` |
| Azure setup, AI services (embeddings, LLM calls), Gremlin graph, search, agent, Streamlit app | Ruoxuan Chen | `ai_services/`, `graph/`, `app/` |
| Shared | Both | `config/`, `docs/`, `requirements.txt`, `README.md` |

- Do not change another owner's folders without agreement.
- Changes to shared files go through a pull request reviewed by the other member.

## Repository layout

```
config/settings.yaml        # dates, filters, model names, thresholds (no secrets)
config/skill_taxonomy.yaml  # skill dictionary
etl/                        # data pipeline
ai_services/                # embeddings and LLM calls
graph/                      # Gremlin graph and graph analytics
app/                        # Streamlit app
shared/                     # code used by both areas, e.g. Cosmos id encoding (shared ownership)
tests/                      # unit tests: python -m unittest discover tests
notebooks/                  # exploration only
data/                       # local data; never committed
docs/                       # design, data contract, results
.github/workflows/          # GitHub Actions
```

## Coding conventions

- Python 3.12, type hints, small functions; use `logging` in pipeline code.
- **All code comments, docstrings, log messages, commit messages and repository documentation are written in English.**
- Settings live in `config/settings.yaml`, never hard-coded. Secrets live only in `.env` (git-ignored) and GitHub Secrets; keep `.env.example` updated with variable names only.
- Every job must be safe to re-run: deterministic ids and upserts, no duplicates.
- Each module can be run on its own, e.g. `python -m etl.profiling`.
- New dependencies are added to `requirements.txt` in the same pull request.
- Large files (DuckDB databases, Parquet, CSV extracts) go to `data/` and are never committed.

## Git workflow

- Branch per task, named `<area>/<topic>`, e.g. `etl/staging`, `agent/tools`. Merge into `main` through a pull request.
- Commit messages: short imperative English, e.g. `Add snapshot profiling script`.
- Commits are authored by team members. Do not add AI attribution lines (e.g. `Co-Authored-By` for an AI tool, "Generated with …", session links) to commits or pull requests.
- Never commit secrets, data files or personal tool settings.

## AI assistants

Tool-specific instruction files (for example `.claude/`) are personal and git-ignored. This file, `docs/design.md` and `docs/data_contract.md` are the shared source of truth for all tools.
