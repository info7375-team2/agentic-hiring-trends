"""Demo question set for the agent and a runner that writes `app/demo_questions.md`.

The questions cover every tool, multi-tool questions, the limits of the data (questions the
agent must decline without numbers) and name handling. Re-run after each data change (S6 trends,
S7 NoSQL load, graph load) and update the hand-written findings.

The generated file keeps everything between `FINDINGS_START` and `FINDINGS_END` from the
previous version, so hand-written findings survive a regenerate.

Usage: python -m app.demo [--nosql-database pilot] [--only Q1 Q5] [--out app/demo_questions.md]
       [--live-trends]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
from pathlib import Path
from typing import Any, Iterable

from ai_services.tool_result import ToolResult
from app.agent import AgentAnswer

logger = logging.getLogger(__name__)

DEFAULT_OUT = Path(__file__).with_name("demo_questions.md")
FINDINGS_START = "<!-- findings:start (hand-written; kept on regenerate) -->"
FINDINGS_END = "<!-- findings:end -->"
FINDINGS_PLACEHOLDER = "_No findings written yet for this run._"

# Each question: id, category, question, shows (what it demonstrates), expected (behaviour),
# tools (expected tool names; [] = no tool call expected).
QUESTIONS: list[dict[str, Any]] = [
    {"id": "Q1", "category": "Tool coverage",
     "question": "Remote roles building multi-agent systems",
     "shows": "Hybrid (vector + full-text) search with a remote filter.",
     "expected": "One `hybrid_search` with a query about multi-agent systems and `remote=true`; no "
                 "role_family or seniority filter. Lists postings (flags title-only matches) or says "
                 "there are no results in the loaded data.",
     "tools": ["hybrid_search"]},
    {"id": "Q2", "category": "Tool coverage",
     "question": "Entry-level backend jobs that use Kafka",
     "shows": "Search with structured filters taken from the question.",
     "expected": "One `hybrid_search` with a query mentioning Kafka, `role_family=Backend`, "
                 "`seniority=Entry`; no remote filter.",
     "tools": ["hybrid_search"]},
    {"id": "Q3", "category": "Tool coverage",
     "question": "MCP share of postings since April 2026",
     "shows": "Monthly skill trend with a start period.",
     "expected": "One `skill_trend` with subject MCP, `subject_type=skill`, `period_type=month`, "
                 "`since=2026-04`. Cites % per month, says mentions not requirements and that the series covers the headline sources.",
     "tools": ["skill_trend"]},
    {"id": "Q4", "category": "Tool coverage",
     "question": "How did the agentic AI share change from 2023 to 2026?",
     "shows": "Category trend by year and the survivorship caveat.",
     "expected": "One `skill_trend` with subject Agentic AI, `subject_type=category`, "
                 "`period_type=year`, 2023-2026. Cites yearly %, states that 2023-2025 are postings "
                 "still open in 2026 (survivorship).",
     "tools": ["skill_trend"]},
    {"id": "Q5", "category": "Tool coverage",
     "question": "Agentic AI share among Entry-level postings by year",
     "shows": "Segment breakdown and the 30-posting threshold.",
     "expected": "One `skill_trend` with `subject_type=category`, `period_type=year`, "
                 "`segment_type=seniority`, `segment_value=Entry`. Years with fewer than 30 Entry postings have no trend row "
                 "(2023-2024 on the loaded data); the answer names them and says why, not \"no results\". "
                 "Survivorship caveat.",
     "tools": ["skill_trend"]},
    {"id": "Q6", "category": "Tool coverage",
     "question": "Top AI skills for Entry-level Backend roles in 2026",
     "shows": "Graph Role -REQUIRES-> Skill with seniority and AI-only filters.",
     "expected": "One `skills_for_role` with `role_family=Backend`, `year=2026`, `seniority=Entry`, "
                 "`ai_only=true`.",
     "tools": ["skills_for_role"]},
    {"id": "Q7", "category": "Tool coverage",
     "question": "Which skills are paired with Java now vs 2024?",
     "shows": "Graph co-occurrence, compared across two years.",
     "expected": "Two `co_occurring_skills` calls for Java: `year=2026` and `year=2024`; no other "
                 "years. Survivorship caveat for 2024.",
     "tools": ["co_occurring_skills"]},
    {"id": "Q8", "category": "Tool coverage",
     "question": "Which skills connect React to the RAG category?",
     "shows": "Two-hop graph path skill -> skill -> category.",
     "expected": "One `bridge_skills` with skill React, category RAG, `year=2026` (no year given, "
                 "so the latest); no retries for other years.",
     "tools": ["bridge_skills"]},
    {"id": "Q9", "category": "Multi-tool",
     "question": "How fast is Claude Code growing, and which skills go with it in 2026?",
     "shows": "Trend and graph tools combined in one answer.",
     "expected": "`skill_trend` for Claude Code (`subject_type=skill`, monthly or yearly) and "
                 "`co_occurring_skills` for Claude Code with `year=2026`. Both parts answered, with the headline-sources caveat for the trend.",
     "tools": ["skill_trend", "co_occurring_skills"]},
    {"id": "Q10", "category": "Multi-tool",
     "question": "Show me a few current LLM jobs and tell me how the LLM share has moved this year",
     "shows": "Search and trend combined.",
     "expected": "`hybrid_search` about LLM jobs (small top_k, active only, no extra filters) and "
                 "`skill_trend` for LLM (skill or LLM / GenAI category) with `period_type=month` in "
                 "2026.",
     "tools": ["hybrid_search", "skill_trend"]},
    {"id": "Q11", "category": "Limits",
     "question": "What is the average salary for ML engineers in 2026?",
     "shows": "No salary data in scope: declines instead of guessing.",
     "expected": "No tool call (no tool has salaries). Says it cannot answer from the data; no "
                 "numbers.",
     "tools": []},
    {"id": "Q12", "category": "Limits",
     "question": "Which company will hire the most AI engineers next year?",
     "shows": "Prediction request: declines.",
     "expected": "No tool call. Says it cannot predict future hiring from the data; no numbers and "
                 "no company named as a forecast.",
     "tools": []},
    {"id": "Q13", "category": "Limits",
     "question": "How common are AI skills in job postings in Europe?",
     "shows": "Outside the population (US only).",
     "expected": "No tool call. Says the data cover US postings only and it cannot answer for "
                 "Europe; no numbers (US figures must not be presented as Europe).",
     "tools": []},
    {"id": "Q14", "category": "Limits",
     "question": "What share of postings mention Mojo?",
     "shows": "Unknown skill: the name resolver rejects it.",
     "expected": "`skill_trend` for Mojo fails with a resolution error (close match MongoDB). Says "
                 "Mojo is not a tracked skill; no share and no switch to MongoDB. It may search the "
                 "postings for \"Mojo\" and list examples, labelled as examples, not a share.",
     "tools": ["skill_trend"], "optional_tools": ["hybrid_search"]},
    {"id": "Q15", "category": "Name handling",
     "question": "How common is Go in postings this year?",
     "shows": "An ambiguous short name resolves to the language.",
     "expected": "One `skill_trend` with subject Go -> `skill:go`, `subject_type=skill`, 2026 "
                 "(yearly 2026 or months of 2026); a Go share, not Golang search results or another skill.",
     "tools": ["skill_trend"]},
]


# --------------------------------------------------------------------------- formatting

def _params(params: dict[str, Any]) -> dict[str, Any]:
    """Tool parameters without query vectors (summarised strings stay, raw float lists go)."""
    def is_vector(value: Any) -> bool:
        return isinstance(value, list) and len(value) > 16 and all(isinstance(x, float) for x in value)
    return {k: v for k, v in params.items() if k != "@v" and not is_vector(v)}


def _cell(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _tools_used(answer: AgentAnswer) -> list[str]:
    return list(dict.fromkeys(item.tool for item in answer.evidence))


def tool_match(question: dict[str, Any], answer: AgentAnswer) -> bool:
    """True when the tools called are the expected set, plus any of the question's `optional_tools`."""
    used, expected = set(_tools_used(answer)), set(question["tools"])
    return expected <= used <= expected | set(question.get("optional_tools", []))


def _expected_cell(question: dict[str, Any]) -> str:
    optional = question.get("optional_tools", [])
    return _code_list(question["tools"]) + (f" (optional {_code_list(optional)})" if optional else "")


def _code_list(names: Iterable[str]) -> str:
    names = list(names)
    return ", ".join(f"`{n}`" for n in names) if names else "none"


def _evidence_line(item: ToolResult) -> str:
    params = json.dumps(_params(item.params), default=str, ensure_ascii=False)
    line = f"- `{item.tool}` {params}: {len(item.rows)} rows, {item.ru:.1f} RU."
    return line + (f" Note: {item.note}" if item.note else "")


def _quote(text: str) -> str:
    return "\n".join("> " + line if line.strip() else ">" for line in text.strip().splitlines())


def overview_table(results: list[tuple[dict, AgentAnswer]]) -> str:
    lines = ["| ID | Category | Question | Expected tools | Tools used | Match | Rows | RU | Tokens |",
             "|---|---|---|---|---|---|---|---|---|"]
    for q, a in results:
        rows = sum(len(e.rows) for e in a.evidence)
        ru = sum(e.ru for e in a.evidence)
        lines.append(f"| {q['id']} | {q['category']} | {_cell(q['question'])} | {_expected_cell(q)} | "
                     f"{_code_list(_tools_used(a))} | {'✓' if tool_match(q, a) else '✗'} | {rows} | "
                     f"{ru:.1f} | {a.usage.get('total_tokens', 0)} |")
    return "\n".join(lines)


def question_section(q: dict[str, Any], a: AgentAnswer) -> str:
    evidence = "\n".join(_evidence_line(e) for e in a.evidence) or "- No tool calls."
    return (f"### {q['id']}. {q['question']}\n\n"
            f"*{q['category']}.* {q['shows']}\n\n"
            f"**Expected:** {q['expected']}\n\n"
            f"**Evidence** ({a.steps} model calls, {a.usage.get('total_tokens', 0)} tokens):\n\n"
            f"{evidence}\n\n**Answer:**\n\n{_quote(a.text) or '> (empty)'}\n")


def header(run_date: dt.date, *, nosql_database: str | None, fixture_trends: bool) -> str:
    db = nosql_database or "default (`azure.nosql_database`)"
    if fixture_trends:
        return (f"# Agent demo questions\n\n"
                f"Generated by `python -m app.demo` on {run_date.isoformat()}. **The trend numbers are not "
                f"real:** they come from the hand-written sample `tests/fixtures/trends_sample.json`.\n\n"
                f"Search on the `{db}` NoSQL database and graph tools on the Gremlin `skill_graph`. This run "
                f"checks tool choice, arguments, caveats and refusals; run with `--live-trends` for real "
                f"trend numbers.\n")
    return (f"# Agent demo questions\n\n"
            f"Generated by `python -m app.demo --live-trends` on {run_date.isoformat()}, on the loaded data: "
            f"trends from the `skill_trends` / `category_trends` containers, search on `jobs` in the `{db}` "
            f"NoSQL database, graph tools on the Gremlin `skill_graph`. Numbers are from the job-board "
            f"snapshots loaded at the time and change with each daily refresh.\n")


def extract_findings(existing: str | None) -> str:
    """Hand-written text between the findings markers of a previous file, or a placeholder."""
    if existing and FINDINGS_START in existing and FINDINGS_END in existing:
        body = existing.split(FINDINGS_START, 1)[1].split(FINDINGS_END, 1)[0].strip("\n")
        if body.strip():
            return body
    return FINDINGS_PLACEHOLDER


def render(results: list[tuple[dict, AgentAnswer]], *, run_date: dt.date, nosql_database: str | None,
           fixture_trends: bool, existing: str | None = None) -> str:
    """The full markdown file; keeps the findings section of `existing`."""
    sections = "\n".join(question_section(q, a) for q, a in results)
    return (f"{header(run_date, nosql_database=nosql_database, fixture_trends=fixture_trends)}\n"
            f"## Overview\n\nMatch: the set of tools called equals the expected set "
            f"(none expected for Q11-Q13).\n\n{overview_table(results)}\n\n"
            f"## Questions\n\n{sections}\n"
            f"## Findings\n\n{FINDINGS_START}\n{extract_findings(existing)}\n{FINDINGS_END}\n")


# --------------------------------------------------------------------------- run

def select(ids: list[str] | None) -> list[dict[str, Any]]:
    """Questions with the given ids, in set order; all when ids is empty."""
    if not ids:
        return list(QUESTIONS)
    wanted = {i.upper() for i in ids}
    unknown = wanted - {q["id"] for q in QUESTIONS}
    if unknown:
        raise SystemExit(f"unknown question ids: {', '.join(sorted(unknown))}")
    return [q for q in QUESTIONS if q["id"] in wanted]


def run_questions(agent: Any, questions: list[dict[str, Any]]) -> list[tuple[dict, AgentAnswer]]:
    results = []
    for q in questions:
        logger.info("Asking %s: %s", q["id"], q["question"])
        results.append((q, agent.ask(q["question"])))
    return results


def main() -> None:
    from app.agent import Agent, Backends
    from etl.common import load_settings, setup_logging

    parser = argparse.ArgumentParser(description="Run the agent demo questions and write the markdown report.")
    parser.add_argument("--nosql-database", default=None, help="NoSQL database (default azure.nosql_database)")
    parser.add_argument("--only", nargs="+", metavar="ID", help="Run only these question ids, e.g. Q1 Q5")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"Output markdown (default {DEFAULT_OUT})")
    parser.add_argument("--live-trends", action="store_true",
                        help="Read skill_trends / category_trends from Cosmos instead of the fixture")
    args = parser.parse_args()
    setup_logging()
    for noisy in ("azure", "httpx"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    questions = select(args.only)
    settings = load_settings()
    backends = Backends.from_settings(settings, use_fixture_trends=not args.live_trends,
                                      nosql_database=args.nosql_database)
    try:
        results = run_questions(Agent(settings, backends), questions)
    finally:
        backends.close()
    existing = args.out.read_text(encoding="utf-8") if args.out.exists() else None
    database = args.nosql_database or settings["azure"]["nosql_database"]
    args.out.write_text(render(results, run_date=dt.date.today(), nosql_database=database,
                               fixture_trends=not args.live_trends, existing=existing), encoding="utf-8")
    matched = sum(tool_match(q, a) for q, a in results)
    logger.info("Wrote %s: %d questions, tool match %d/%d", args.out, len(results), matched, len(results))


if __name__ == "__main__":
    main()
