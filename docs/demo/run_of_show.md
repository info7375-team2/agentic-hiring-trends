# Run of show (30 min + 10 min Q&A)

Speakers are a proposal: Sisi for the data and pipeline (sections 2–3), Ruoxuan for Azure and the app (sections 4–6). Numbers and screenshots are from 2026-12-05 (snapshots up to 2026-12-04; trends through 2026-11, the latest complete month) and change with each daily refresh; check them the day before (`README.md` checklist).

**Story in one line:** AI skills in US software-engineering postings went from a niche to about a quarter of postings, and they did not merge into backend work: they formed their own agent cluster, and coding agents split off as a new group.

| # | Section | Time | Speaker | Show |
|---|---|---|---|---|
| 1 | Problem and questions | 0:00–3:00 | Ruoxuan | Slides |
| 2 | Data source and scope | 3:00–5:00 | Sisi | Slides |
| 2b | Architecture recap | 5:00–7:00 | Sisi | Slides |
| 3 | Pipeline and daily workflow | 7:00–11:00 | Sisi | Slides, GitHub Actions run (live) |
| 4 | Azure architecture | 11:00–14:00 | Ruoxuan | Slides |
| 5 | Live app | 14:00–27:00 | Ruoxuan (Sisi drives the dashboard) | Streamlit |
| 6 | Findings, limits, next steps | 27:00–30:00 | Both | Slides |
| | Q&A | 30:00–40:00 | Both | `qna_prep.md` |

## 1. Problem and questions (3 min)

- Why: "agentic AI" is everywhere in tech news; does it show up in what employers actually ask for?
- Questions:
  1. How fast is the share of postings that mention AI skills growing (2023 → 2026, month by month in 2026)?
  2. Which AI skills, for which roles and seniority levels?
  3. Do AI skills merge with classic software skills, or form their own cluster?
- What we built: a daily pipeline into a multi-model database, a Streamlit app and an AI agent on top of it.

## 2. Data source and scope (2 min)

- Hugging Face `edwarddgao/open-apply-jobs`: one full snapshot of open postings per day from job boards (Greenhouse, Lever, Ashby, Workday, …).
- Kept: US software-engineering postings; initial load 2026-04-17 → 2026-10-31, then daily from 2026-11-01. 85,575 postings (2026-12-04).
- Data date on the slide: "Trends through 2026-11 (the latest complete month); search and graph as of the latest snapshot (2026-12-0X)". Only complete months are published, so December appears in January.
- Two caveats to say early (they come back in Q&A):
  - **Survivorship:** 2023–2025 counts are postings still open in 2026, not the whole market of those years.
  - **Headline sources:** trend shares use only Greenhouse, Lever and Ashby, the sources present for the whole period.
- Skills are **mentions, not requirements**: a dictionary of 214 skills in AI and non-AI categories (`config/skill_taxonomy.yaml`).

## 2b. Architecture recap (2 min)

- One slide with the architecture as built (the P3 diagram): pipeline, GitHub Actions, Azure and the app. Over a month has passed since P2, and P5 asks for all deliverables to be in sync.
- Next to it, the main changes since P2, one line each:
  - the pipeline state is kept in Blob Storage;
  - the graph is loaded daily, not weekly;
  - no Cosmos DB Emulator;
  - `gpt-5-mini` instead of gpt-4o-mini.

## 3. Pipeline and daily workflow (4 min)

- One diagram: S1 extract → S2 merge snapshots → S3 clean → S4 classify → S5 embeddings + LLM seniority → S6 aggregate → S7 load NoSQL, plus the Gremlin graph load.
- Points worth one sentence each:
  - Snapshots are full lists, not deltas: S2 turns them into one row per posting with first and last seen dates.
  - Duplicates: the same job under several companies or once per location.
  - Seniority from the title first, `gpt-5-mini` only when the title is unclear.
  - Every step re-runs safely: deterministic ids, upserts, state files.
- **Show, live:** after the run started by hand that day (`README.md` checklist), press "Run workflow" on `main` once more in class. It finds no new date, stops after S1 in about 1 minute, and we show its summary.
- **Show, recorded:** a full run as the example of the whole pipeline, e.g. #9 of 12-04 (2 dates, 45 min), with its step summary (dates, steps, times) and the Blob state. The November catch-up: 30 dates in four manual runs (3, 12, 11 and 4 dates), 7 h 19 min in all.

## 4. Azure architecture (3 min)

- The Azure part of the recap diagram (2b), not a second diagram: Cosmos DB for NoSQL (`jobs` with vector + full-text index; trend containers) and Cosmos DB for Gremlin (skill graph) → Streamlit app and agent, with Azure OpenAI for embeddings and the agent.
- Why multi-model: documents for search and trends, a graph for "which skills go together" questions.
- Cost choices: NoSQL free tier (1,000 RU/s: `jobs` 600 for search, shared 400 for the trend containers), Gremlin serverless, about $3 for the November catch-up; a daily graph load is about 0.4–0.5M RU, under the 1M RU a day we set, so the graph stays daily. The graph: about 8,200 vertices and 261,000 edges (it grows a little every day).

## 5. Live app (13 min)

Keep each step to the planned time; if a call is slow, move on and come back, or show the screenshot.

**5a. Trend dashboard (3 min).** Screenshots `01`–`03`. Sidebar: Live trend data on.
- Category **Agentic AI**, by month in 2026: 21 % (Jan) → 31.6 % (Nov), the highest month.
- By year: 3.7 % (2023) → 10.4 % → 20.3 % → 26.0 % (2026, year to date). Say the survivorship caveat.
- Add **Claude Code**, by month: 2.7 % (Jan) → 6.7 % (May), about 5.5–6 % over the summer, 6.4 % in November. Point at the hollow points: partial months.

**5b. Job search (2 min).** Screenshots `04`. Sidebar: Job data **Live jobs container** (the page starts on the sample jobs).
- Query "multi-agent systems", Remote **Remote only**: ClickUp "Senior AI Engineer - Multi-Agent Frameworks" first, with the start of its description (about 460–600 RU).
- Mention hybrid = vector + full-text; the RU per search is in the evidence line under the results.
- Avoid Entry + Backend + "Kafka": most hits are old title-only postings.
- Avoid examples whose best answer is a Workday company: since 12-02 the upstream Workday crawl is partial, so "Active postings only" shows almost no Workday jobs.

**5c. Skill graph (4 min).** Screenshots `05`–`10`. Sidebar: Graph source **Live graph** (the page starts on the sample graph). The Communities tab takes about 20 s the first time (warm it up).
- **Co-occurring skills:** Java, 2026, ranked by lift: Hibernate, Spring, JUnit, Scala, Cassandra (one quick query). The chart labels every other bar; the table under it has all 15.
- **Communities**, the main point of the demo:
  - 2024: 6 communities; AI is one **LLMs** group of 33 skills (94 % AI); Cursor and Copilot sit with the data group, Claude Code with Python.
  - 2026: 10 communities; an **AI agents** group of 69 skills (MCP, LangGraph, CrewAI, Bedrock …) and a new **AI coding assistants** group (Claude Code, Cursor, Copilot, Codex, Windsurf).
  - How to read the chart: colour = community, diamond = AI skill, thicker line = more shared postings; hover for numbers. Keep "Pairs drawn" at 300: at 100 the AI skills mostly drop out. Colours are assigned per year, so the same colour means a different community in 2024 and 2026.
  - **Community shift** (opens on LLMs, 2023 → 2026): a Machine learning group of 8 skills in 2023, the AI agents group of 69 in 2026; non-AI skills that joined: graph databases, Jupyter, Neo4j, NumPy, pandas. With 2024 → 2026 it is 33 → 69 skills, same joiners.
- Say: "AI skills did not merge into backend; they grew their own cluster, and coding agents became a group of their own."

**5d. Agent chat (4 min).** Screenshots `11`–`13`. Use the sidebar example buttons.
- **Combined** "How fast is Claude Code growing, and which skills go with it in 2026?": about 30 s; two tools (trend + graph, 68 RU) in one answer; scroll to the footer line (tool calls, RU, tokens) and open an evidence panel to show the query.
- **Limits** "What is the average salary for ML engineers in 2026?": declines and lists what it can answer; the footer shows 0 tool calls, 0 RU. Press **Clear chat** between questions so the answer starts at the top.
- If time is left: "Which skills connect React to the RAG category?" (graph two-hop; about 1,300 RU, run it once only).

## 6. Findings, limits, next steps (3 min)

- Findings:
  1. Agentic AI mentions: about 1 in 4 postings in 2026 (almost 1 in 3 in November), up from under 4 % among 2023 postings still open.
  2. AI coding tools (Claude Code, Cursor, Copilot) grew fastest in 2026 and now form their own skill group.
  3. AI skills cluster together rather than spreading into every stack; Python data tools joined the AI cluster.
- Limits: survivorship for 2023–2025; mentions, not requirements; job boards in the dataset, not the whole US market; seniority partly from an LLM; the upstream Workday crawl has been partial since 12-02 (trends do not use Workday; active Workday postings in search are few).
- Next: run the daily refresh for a few more months for a cleaner month-over-month series; show posting dates or filter old postings in search; company-level views.

## Timing rules

- Hard stops at 11:00 (end of pipeline) and 27:00 (end of the live app). If behind at 14:00, drop 5b's second query and the React → RAG question.
- Every live step has a screenshot fallback in [screenshots/](screenshots/) (file names below); switch to it after about 15 seconds of waiting.
