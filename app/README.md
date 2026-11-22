This folder is owned by Ruoxuan Chen.

# App

| Module | Purpose |
|---|---|
| `agent.py` | AI agent (P2 section 10): `gpt-5-mini` with tool calling over five tools (`hybrid_search`, `skill_trend`, `skills_for_role`, `co_occurring_skills`, `bridge_skills`); every call is kept as evidence (query, parameters, RU) |
| `demo.py` | Demo question set (15 questions: every tool, multi-tool, limits, name handling) and a runner that writes `demo_questions.md` with an overview table, evidence and answers; the hand-written Findings section between the markers is kept on regenerate |
| `main.py` | Streamlit entry point (`streamlit run app/main.py`): page menu and the shared "Live trend data" switch |
| `state.py` | Shared by the pages: settings, Azure clients (built once; only the trend containers change with the "Live trend data" switch), kept page choices and results that survive page switches (`keep` / `kept`), the sample notice and the evidence block (query, parameters, RU) |
| `pages/` | `dashboard.py` (trends), `search.py` (job search), `chat.py` (agent chat with evidence), `skill_graph.py` (traversals and communities) |
| `views/` | Pure logic of each page (data shaping, charts, the sample job search), tested without Streamlit |
| `names.py` | Turns what the model says ("Java", "RAG", "backend") into ids (`skill:java`, `cat:rag_retrieval`, `Backend`) from `config/skill_taxonomy.yaml` |

Command: `python -m app.agent "question" [--nosql-database pilot] [--live-trends]`. Settings: `agent` in `config/settings.yaml`.

Demo run (after each data change): `python -m app.demo [--nosql-database pilot] [--only Q1 Q5] [--out app/demo_questions.md] [--live-trends]`, then update the Findings in `demo_questions.md`. With `--only`, write to another `--out` file, since the output holds only the selected questions.

## Notes

- **Tests:** the page tests run the pages headless with `streamlit.testing` and fake backends (no network); `tests/test_app_main.py` renders every page through `main.py`.
- **Until S7:** trend tools read the hand-written sample `tests/fixtures/trends_sample.json` (the answer says so); search and graph tools have no data until S7 and the graph load (the pilot containers were deleted on 2026-11-21), so they return an error or no rows. `app/demo_questions.md` holds the last run on the pilot data.
- **Any AI skill:** `cat:ai_any` and `cat:ai_any_excl_mlops` are trend-only categories (S6 `aggregate.ai_any_series`, PR #12): `names.resolve_category(..., trends=True)` and `resolve_subject` know them ("any AI skill", "AI without MLOps"), the graph tools do not. The dashboard shows `cat:ai_any` first; the trend sample has hand-written rows for both.
- **Dashboard months:** month choices run from `aggregate.month_series_start` (2026-01) to the latest month S6 wrote: with live trend data, `MAX(period)` of `cat:ai_any` monthly rows in `category_trends` (one partition, a few RU, cached for an hour), since S6 ends at the latest complete month of the snapshots and lags the calendar when the pipeline does; on the sample, or when that query fails, the latest complete calendar month. The `coverage` column and hollow chart points mark partial periods (docs/design.md section 6): months before the month of `scope.mom_first_seen_cutoff` count postings by posting date, the cutoff month counts only postings first seen after it (from 2026-04-18), and the current year is year to date.
- **Location copies in search:** S3 marks per-location copies of one job as duplicates and search shows only the kept job; S7 adds `copy_count` and `copy_locations` to it. `hybrid_search` projects both, and the page shows the copies' locations (other than the job's own) as "Other locations" in the table and "+N other locations" on the card. Until S7 only the first sample job has them.
- **Assumed trend values (S6 must match):** `period_type` `month` (`YYYY-MM`) or `year` (`YYYY`); `segment_type` `all` (`segment_value` `all`), `role_family` or `seniority`.

## Streamlit app

### Pages

| Page | Reads | Until S6 / S7 (no real data yet) | Needs real data for |
|---|---|---|---|
| Trend dashboard | `skill_trend` (`skill_trends`, `category_trends`) | hand-written sample `tests/fixtures/trends_sample.json`, labelled "sample data" | which skills to headline; periods left out under 30 postings |
| Job search | `hybrid_search` (`jobs`) | 12 hand-written job documents `tests/fixtures/jobs_sample.json` (made-up companies) searched locally with the same filters; switch to the live container in the sidebar | ranking quality; RU per search |
| Agent chat | `app/agent.py`, with an evidence panel (tool, query, parameters, RU per call) | trend questions on the sample; other tools show "no data loaded yet" | answer quality: re-run `python -m app.demo` |
| Skill graph | `skills_for_role`, `co_occurring_skills`, `bridge_skills`, `graph/analytics.py` communities | hand-written graph `tests/fixtures/graph_sample.json` (2024 and 2026) for the communities; traversals need the live graph | whether the communities tell a real story (2024 vs 2026) |

The pages call the same tool functions as the agent, so real data changes the numbers, not the code.

### Setup

- No account is needed to build or run the app: Streamlit is a Python library (`pip install -r requirements.txt`).
- Run: `streamlit run app/main.py`, then open `http://localhost:8501`. The app reads the same `.env` keys as the scripts (`COSMOS_*`, `GREMLIN_*`, `AZURE_OPENAI_*`, `docs/azure.md` section 4).

### Hosting

P2 plans "Local / Streamlit Community Cloud".

| Option | Accounts and setup | Keys | Cost | Notes |
|---|---|---|---|---|
| **Local** (default) | none | `.env` on the presenter's laptop | free | Enough for the final demo; the laptop needs network access to Azure |
| **Streamlit Community Cloud** | sign in with GitHub; the `info7375-team2` org must allow Streamlit's GitHub access, since the repo is private | pasted into the app's Secrets settings, so stored by a third-party service: team decision | free | Gives a public URL; check the free plan's limits for private repos at setup; the app sleeps when idle and wakes on the next visit |
| **Azure** (App Service or Container Apps) | in `rg-agentic-hiring`; build and deploy steps to add | app settings in Azure, so they stay in our subscription | uses the US$100 student credit; check the free tiers and WebSocket support (Streamlit needs it) before choosing | Most setup; only if a hosted URL is required and keys must stay in Azure |

**Decision (Ruoxuan and Sisi, 2026-11-22): local.** The course asks for a live demo of each function (P5) and screenshots and code (P3 / P4), not a public URL, so the app runs on the presenter's laptop with `.env`, after S7 and the graph load. No keys go to a third-party service.

If a public URL becomes necessary, before Community Cloud: (a) the app gets the Cosmos **read-only** key (it only reads; the pipeline keeps the read-write key), and (b) the agent page gets a password or a per-session limit, since anyone with the URL could spend the Azure OpenAI quota. If that gets complicated, App Service keeps the keys in our subscription.

## TODO

- [x] Streamlit pages: dashboard, search, agent with the evidence panel, skill graph.
- [ ] Run the pages on the real containers and the graph after S7 and the graph load (live switches in the sidebar).
- [x] Decide hosting: local (above).
- [ ] First run on the real containers after S7; check `tool_choice="none"` on the final call at the step limit.
