# Q&A prep (10 min)

Short answers, one or two sentences each. Who answers: pipeline and data questions Sisi, Azure / graph / agent questions Ruoxuan.

## Data and method

| Question | Answer | Source |
|---|---|---|
| How do you have 2023 data if snapshots start in 2026? | Snapshots are crawl dates. A posting from 2023 that was still open in 2026 is kept with its own posting date, so 2023–2025 are survivors, not the whole market of those years. | `docs/design.md` section 2 |
| Why only Greenhouse, Lever and Ashby for trends? | They are present for the whole period; Workday and others start 2026-09-26, and mixing them in would make a jump that is only a source change. Search and the graph use all sources. | `docs/design.md` section 6 |
| Does "mentions" mean the job requires the skill? | No. A skill counts when the description names it; "nice to have" and "required" both count. | `config/skill_taxonomy.yaml` |
| How do you find skills? | A dictionary of 214 skills with aliases and patterns, matched on the cleaned description text. | `etl/classify.py` |
| How is seniority decided? | From the title first; `gpt-5-mini` reads the description only when the title is unclear (about 29,200 postings so far). | `ai_services/seniority.py` |
| What are the confidence intervals? | Wilson 95 % intervals on each share; cells with fewer than 30 postings are not reported at all. | `ai_services/trends.py`, `etl/aggregate.py` |
| Why no December in the trend chart? | Only complete months are published; December appears after its last snapshot. The 2026 year bucket is year to date. | `etl/aggregate.py` |
| Why are there so few Workday jobs? | The upstream Workday crawl has been partial since 12-02 (about 450 US SWE postings a day instead of about 9,000), while the other sources are steady. We keep `is_active` tied to the latest snapshot instead of guessing; if Workday comes back, the next run marks those postings active again. Trends do not use Workday. | PR #20 comment (Sisi) |
| Duplicates? | The same job under several company boards, or posted once per location, is kept once; search shows the other locations. | `docs/design.md` section 6 |

## Architecture and cost

| Question | Answer | Source |
|---|---|---|
| Why Cosmos DB with both NoSQL and Gremlin? | Documents with vector + full-text index for search and trend lookups; a graph for "which skills go together" and multi-hop questions. | `docs/design.md` section 3 |
| Why compute communities locally? | Cosmos Gremlin has no whole-graph algorithms, so NetworkX runs Louvain on the exported graph and writes the results back as properties. | `graph/analytics.py` |
| What does it cost? | NoSQL free tier, Gremlin serverless, Azure OpenAI per use: about $3 for the November catch-up, cents to about $1 a day after it; within the $100 student credit. A daily graph load is about 0.4–0.5M RU. | `docs/azure.md` section 7 |
| How does the daily refresh work? | A GitHub Actions workflow scheduled at 21:23 UTC: download state from Blob Storage, process the new snapshot, load only what changed, upload state. | `.github/workflows/daily.yml` |
| Does the schedule run on time? | Not always: GitHub starts scheduled runs late under load (5–13 h in December). A late run loses nothing, because it takes every snapshot after the last one processed. | PR #20 comment (Sisi) |
| What if a run fails half-way? | Every stage resumes from its state files, and the state is uploaded after a failed step too, so the next run only sends the rest. | `etl/state.py` |

## Agent

| Question | Answer | Source |
|---|---|---|
| How do you stop the agent from making numbers up? | Every number comes from a tool result shown in the evidence panel; salary, forecast and non-US questions are declined without a tool call; unknown skills are reported as not tracked. | `app/agent.py`, `app/demo_questions.md` |
| How do you test it? | 15 fixed demo questions covering every tool, combinations and limits; the runner checks that the expected tools were called. Last run 15/15. | `app/demo.py` |
| Why `gpt-5-mini`? | New `gpt-4o-mini` deployments are no longer accepted; mini is cheap enough for the seniority labels and the agent. | `docs/design.md` section 3 |

## Weak spots (answer honestly)

- **Old postings in search** (2015–2017): some boards keep listings open for years; trends start at 2023, search does not filter them yet.
- **Monthly series before April 2026** use posting dates and are partial; from 2026-04-18 they count postings first seen that month.
- **Louvain communities** depend on the resolution setting (1.3); we compared 1.0, 1.3 and 1.6 and kept 1.3 because it separates the AI groups without splitting into many small ones.
