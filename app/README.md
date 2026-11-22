This folder is owned by Ruoxuan Chen.

# App

| Module | Purpose |
|---|---|
| `agent.py` | AI agent (P2 section 10): `gpt-5-mini` with tool calling over five tools (`hybrid_search`, `skill_trend`, `skills_for_role`, `co_occurring_skills`, `bridge_skills`); every call is kept as evidence (query, parameters, RU) |
| `demo.py` | Demo question set (15 questions: every tool, multi-tool, limits, name handling) and a runner that writes `demo_questions.md` with an overview table, evidence and answers; the hand-written Findings section between the markers is kept on regenerate |
| `names.py` | Turns what the model says ("Java", "RAG", "backend") into ids (`skill:java`, `cat:rag_retrieval`, `Backend`) from `config/skill_taxonomy.yaml` |

Command: `python -m app.agent "question" [--nosql-database pilot] [--live-trends]`. Settings: `agent` in `config/settings.yaml`.

Demo run (after each data change): `python -m app.demo [--nosql-database pilot] [--only Q1 Q5] [--out app/demo_questions.md] [--live-trends]`, then update the Findings in `demo_questions.md`. With `--only`, write to another `--out` file, since the output holds only the selected questions.

## Notes

- **Until S7:** trend tools read the hand-written sample `tests/fixtures/trends_sample.json` (the answer says so); search and graph tools have no data until S7 and the graph load (the pilot containers were deleted on 2026-11-21), so they return an error or no rows. `app/demo_questions.md` holds the last run on the pilot data.
- **Assumed trend values (S6 must match):** `period_type` `month` (`YYYY-MM`) or `year` (`YYYY`); `segment_type` `all` (`segment_value` `all`), `role_family` or `seniority`.

## TODO

- [ ] Streamlit pages: dashboard, search, agent with the evidence panel.
- [ ] First run on the real containers after S7; check `tool_choice="none"` on the final call at the step limit.
