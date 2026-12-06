# Final demo

Plan for the final demo: 30 minutes of presentation and live demo, then 10 minutes of Q&A.

| File | Purpose |
|---|---|
| [run_of_show.md](run_of_show.md) | Minute-by-minute outline: sections, speaker, what to show and what to say |
| [qna_prep.md](qna_prep.md) | Likely questions with short answers and where the numbers come from |
| [screenshots/](screenshots/) | Fallback screenshots of each live step, taken 2026-12-05 on the loaded data (snapshots up to 2026-12-04, graph files of 12-04; trends through 2026-11); retake them with the same names, do not add a second set |
| `*.local.md` (git-ignored) | Personal speaking notes, e.g. `notes.local.md` |
| [../../app/demo_questions.md](../../app/demo_questions.md) | Agent answers to the 15 demo questions on the loaded data (regenerate with `python -m app.demo --live-trends`) |

## Checklist before the demo

**The day before**
- [ ] The latest daily workflow run passed (Actions tab).
- [ ] Pull the latest graph files into `data/exchange/` (`graph_vertices.parquet`, `graph_edges.parquet` from Blob `pipeline-state/exchange/`): the Communities tab reads these local files, not Gremlin.
- [ ] `python -m app.demo --live-trends`, check the overview table, update the Findings and the numbers in `run_of_show.md` if they moved.
- [ ] Retake the screenshots in `screenshots/` if the numbers moved (same file names), as the fallback if Azure or the network fails.
- [ ] Throughput is `jobs` 600 / shared 400 RU/s (Azure portal, or `docs/azure.md` section "Throughput split").
- [ ] On demo day, after that day's snapshot has landed (usually by 11:00 PST), start a run by hand (Actions → Daily pipeline → Run workflow on `main`). The schedule is 21:23 UTC, but GitHub starts scheduled runs hours late (5–13 h in December), so one can start during class; after the manual run it finds no new date and stops after S1 in about 1 minute, without writing to Cosmos.

**30 minutes before**
- [ ] `streamlit run app/main.py`; each page has its own data switch: **Live trend data** (sidebar, all pages), Job search **Live jobs container**, Skill graph **Live graph**.
- [ ] Warm up: run one dashboard subject, one search, one graph query and one agent question, so the clients are connected and the communities are cached.
- [ ] Open the browser tabs in order: slides, GitHub Actions (a successful run), the Streamlit app, Azure portal (Cosmos Data Explorer) as a backup.
- [ ] Browser zoom about 125 %, notifications off, `.env` and the portal keys pages closed.
- [ ] Timer visible to the speaker.
