# Final demo

Plan for the final demo: 30 minutes of presentation and live demo, then 10 minutes of Q&A.

| File | Purpose |
|---|---|
| [run_of_show.md](run_of_show.md) | Minute-by-minute outline: sections, speaker, what to show and what to say |
| [qna_prep.md](qna_prep.md) | Likely questions with short answers and where the numbers come from |
| [screenshots/](screenshots/) | Fallback screenshots of each live step, taken 2026-11-29 on the loaded data (snapshots up to 2026-11-26); replace them, do not add a second set, after the 11-30 run |
| `*.local.md` (git-ignored) | Personal speaking notes, e.g. `notes.local.md` |
| [../../app/demo_questions.md](../../app/demo_questions.md) | Agent answers to the 15 demo questions on the loaded data (regenerate with `python -m app.demo --live-trends`) |

## Checklist before the demo

**The day before**
- [ ] The daily workflow ran after the 11-30 snapshot, so November shows in the monthly trends.
- [ ] Pull the latest graph files into `data/exchange/` (`graph_vertices.parquet`, `graph_edges.parquet` from Blob `pipeline-state/exchange/`): the Communities tab reads these local files, not Gremlin.
- [ ] `python -m app.demo --live-trends`, check the overview table, update the Findings and the numbers in `run_of_show.md` if they moved.
- [ ] Retake the screenshots in `screenshots/` if the numbers moved (same file names), as the fallback if Azure or the network fails.
- [ ] Throughput is `jobs` 600 / shared 400 RU/s (Azure portal, or `docs/azure.md` section "Throughput split").
- [ ] No workflow run scheduled during the demo: the schedule is 20:00 UTC; check the Actions tab.

**30 minutes before**
- [ ] `streamlit run app/main.py`; each page has its own data switch: **Live trend data** (sidebar, all pages), Job search **Live jobs container**, Skill graph **Live graph**.
- [ ] Warm up: run one dashboard subject, one search, one graph query and one agent question, so the clients are connected and the communities are cached.
- [ ] Open the browser tabs in order: slides, GitHub Actions (a successful run), the Streamlit app, Azure portal (Cosmos Data Explorer) as a backup.
- [ ] Browser zoom about 125 %, notifications off, `.env` and the portal keys pages closed.
- [ ] Timer visible to the speaker.
