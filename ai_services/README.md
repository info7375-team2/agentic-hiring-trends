This folder is owned by Ruoxuan Chen.

# AI services

| Module | Kind | Purpose |
|---|---|---|
| `embeddings.py` | S5 | `cleaned_postings.parquet` → `embeddings.parquet` (`job_id`, `embedding`, `embedding_source`) |
| `seniority.py` | S5 | `needs_llm_seniority.parquet` → `llm_seniority.parquet` (`job_id`, `seniority`, `min_years_experience`) with `gpt-5-mini` |
| `search.py` | agent tool | `hybrid_search`: RRF of vector and full-text score on `jobs`, duplicates hidden, filters on role, seniority, remote, active |
| `trends.py` | agent tool | `skill_trend`: a skill or category share per month or year from `skill_trends` / `category_trends`, Wilson 95% interval, periods under 30 postings left out and requested years with no row (S6 writes none under 30) named in the note; `FixtureContainer` serves `tests/fixtures/trends_sample.json` (hand-written sample) until S7 |
| `tool_result.py` | helper | `ToolResult`: rows plus the executed query and RU, for the app's evidence panel |
| `cosmos.py` | helper | NoSQL client, container, query with request charge |
| `common.py` | helper | Azure OpenAI client, atomic Parquet write |
| `pilot_sample.py` | pilot | One-day sample in the S3 shape, under `data/pilot/` (kept as the record of the pilot) |
| `pilot_search.py` | pilot | Temporary `pilot/jobs` container: load, hybrid queries, delete |

Commands: [README.md](../README.md#ai-services-and-graph-pilot).

## Notes

- **Embedded text:** `title` + the full description (decided 2026-11-15; `ai.EMBED_MAX_CHARS` only guards the model's 8191-token limit: 9.8% of descriptions exceed 8,000 characters, and a cap there would save about 2.5% of tokens). Postings without a description are embedded from `title + company_name + department` (`embedding_source = title`); without a vector they never appear in hybrid search (pilot, 2026-11-15).
- **Run time:** the full initial run is 74,468 postings, about 87M tokens, and costs about $1.75. At the original 150K tokens/min it ran about 3 batches/min (about 12 hours); after the deployment was raised to 1M tokens/min (`docs/azure.md`) the same run, without a restart, went to about 25 batches/min (about 930K tokens/min); the whole run took about 2 hours 10 minutes (18:42 to 20:51). Keep the Mac awake (`caffeinate -i`, lid open, on power); if it stops, run the same command again: finished batches are kept in `<output>.parts/` and skipped.
- **LLM seniority:** one `gpt-5-mini` call per posting (16 in parallel, `reasoning_effort` low, JSON output; settings `ai.SENIORITY_*`). The model returns the minimum years of experience required and a level only when the posting names one. Years decide the level (below 2 Entry, 2–4 Mid, 5–7 Senior, 8 and more Staff+; P2 section 7.2); without years the named level is used; otherwise Unknown. Prompt rules from the pilot: the lower bound of a range; the bachelor's path when years depend on the degree ("BS + 5 or MS + 3" → 5; the lowest degree listed if there is no bachelor's path). No posting-data standard covers this case; the bachelor's path follows BLS's "typical path to entry" (https://www.bls.gov/emp/documentation/education/tech.htm) and bachelor's-based SWE ladders, while the smallest number would put "PhD + 0" roles in Entry. Indeed Hiring Lab uses the highest number when a posting lists several (https://hiringlab.indeed.com/2024/05/23/tenure-requirements/), which gives the same result here. About 2.5% of the pilot is affected; years that are not the candidate's (company age, equity vesting) are ignored; "Member of Technical Staff", "founding engineer" and company level codes (IC4, L5) are not levels, and the model must not guess one.
- **Seniority pilot (2026-11-17, 200 random postings):** Mid 74, Unknown 61, Senior 44, Staff+ 12, Entry 9; 132 with years. A first prompt guessed levels from unrelated words ("entry point") and counted MTS and "founding engineer" as Staff+; the rules above fixed all 5 such cases. Every posting left without years that mentions "N years" was checked: all were other years (a system's or company's age, equity vesting). About 1,290 prompt and 80 completion tokens per posting, about 7 postings a second: the full run is about 32M + 2M tokens, about $12 at gpt-5-mini list prices ($0.25 / $2.00 per 1M; Azure's rate not confirmed), about an hour.
- **Seniority full run (2026-11-17):** all 24,703 postings in 49 minutes, 0 failures: Mid 8,922 (36.1%), Unknown 7,409 (30.0%), Senior 5,600 (22.7%), Entry 1,486 (6.0%), Staff+ 1,286 (5.2%). 16,384 have years (0 to 25; checked: 15+ years are stated as such); 910 more get the level the posting names. 31.4M prompt + 2.2M completion tokens, about $12.20 at list prices. The 200 pilot postings got the same level in 199 cases (99.5%).
- **Seniority top-up after the S4 review (2026-11-21):** the reviewed title rules (PR #7) give a new `needs_llm_seniority.parquet` of 25,016 postings: 381 new (bank grades and "Associate" titles, now left to the LLM: Entry 268, Mid 88, Senior 14, Unknown 11) and 68 dropped (bare "Mid", the Netflix ladder; they now get the title level). The re-run labelled only the 381 in about a minute (0.52M prompt + 0.06M completion tokens, about $0.26); the other 24,635 labels are unchanged. Result: Mid 8,966 (35.8%), Unknown 7,419 (29.7%), Senior 5,594 (22.4%), Entry 1,753 (7.0%), Staff+ 1,284 (5.1%); 16,577 have years, 1,020 more get the level the posting names.
- **Seniority hand check (2026-11-17, P2 section 7.2):** 50 random postings from `llm_seniority.parquet` (Mid 17, Unknown 15, Senior 14, Entry 3, Staff+ 1), each label checked against the title and description: 50 correct. One was questioned and confirmed: "Software Engineer (Crypto - SV)" (`greenhouse:nubank:7729825`) is Senior because the description names the role "Lead Software Engineer, Crypto", though the title has no level. The marked sample (`seniority_check.csv`) is in the team's Teams folder (Files) under `data/classify/S4_samples/`.
- **Search:** the app should use hybrid search (vector + full text), never vector-only. Short title vectors crowd out role-style queries when vectors are used alone.

## TODO

- [x] Full embedding run (2026-11-17): 74,468 postings in `embeddings.parquet`, handed to Sisi.
- [x] Pilot scripts (`pilot_sample.py`, `pilot_search.py`) kept as the record of the pilot (decided 2026-11-25); they write only to `data/pilot/` and the temporary `pilot` database.
- [x] First run on the loaded `jobs` (2026-11-25): a hybrid search costs about 40–540 RU (filters make it cheaper), so `jobs` has 600 RU/s (`docs/azure.md`). Full text stays on `description_text` and `title`: dropping either saved only 15–50% RU and lost matches.
- [x] Deleted the `pilot` NoSQL database (2026-11-21), so `jobmarket` has the full 1000 free RU/s.
