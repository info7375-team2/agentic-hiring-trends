"""Tool-calling agent over the job-postings database (P2 section 10).

The chat model (gpt-5-mini, a reasoning model) chooses among five tools:

| Tool | Backend |
|---|---|
| hybrid_search | NoSQL `jobs`, RRF of vector and full-text scores (`ai_services.search`) |
| skill_trend | NoSQL `skill_trends` / `category_trends` (`ai_services.trends`) |
| skills_for_role | Gremlin Role -REQUIRES-> Skill (`graph.queries`) |
| co_occurring_skills | Gremlin CO_OCCURS_WITH (`graph.queries`) |
| bridge_skills | Gremlin two-hop path skill -> skill -> category (`graph.queries`) |

The model passes human names ("Java", "RAG", "backend"); dispatch resolves them with
`app.names` before calling a tool. Every executed query comes back as a `ToolResult` in
`AgentAnswer.evidence`, in call order, so the app can show an evidence panel. Tool errors are
returned to the model as `{"error": ...}` and recorded as evidence; they never end the loop.
Enum values (role families, seniority levels, years) come from `ai_services.vocab`.

Usage: python -m app.agent "question" [--nosql-database pilot] [--live-trends]
"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Callable

from ai_services import vocab
from ai_services.tool_result import ToolResult
from app.names import (mentions_role, mentions_seniority, resolve_category, resolve_role,
                       resolve_seniority, resolve_skill)

logger = logging.getLogger(__name__)

PERIOD_TYPES = ["month", "year"]
SEGMENT_TYPES = ["all", "role_family", "seniority"]
SUBJECT_TYPES = ["skill", "category"]

SYSTEM_PROMPT = """You answer questions about AI and software skill demand in US software-engineering \
job postings, {first_year}-{last_year}, using only the tools provided. Today is {today}.

Scope:
- "Now", "this year" and "latest" mean {last_year}. For a monthly trend, leave `until` out so every \
month up to the latest is included. Graph tools use {last_year} when the question names no year.
- The tools cannot answer questions about salaries or pay, forecasts (next year, what will happen), \
markets outside the US, or one company's plans. For those, say plainly that this data cannot answer \
it, without calling a tool and without numbers, and say what you can answer instead.
- If a tool error says a skill, category or role is unknown, say it is not among the skills this \
project tracks; do not substitute a different skill.

Rules:
- Answer only from tool results; never guess numbers. When a tool returns no rows, say there are \
"no results in the loaded data"; do not claim the skill, category or role does not exist. When a \
tool note says periods were left out or have no data (too few postings), name those periods and give \
that reason.
- Use only the filters the question asks for; do not add a role family, seniority or remote filter \
on your own.
- Do not retry the same tool for other years unless the question asks about those years.
- Cite every number with its period (e.g. "12.4% of postings in 2026-05") and segment.
- Skill shares count postings that mention a skill: say "mentions, not requirements".
- Years 2023-2025 are postings still open in the 2026 snapshots (survivorship), not the full market \
of those years; say so when you compare years.
- Trend shares (skill_trend) cover only {headline_sources} postings, the sources present for the \
whole period; search and the graph use all sources. From {first_seen} the monthly series counts postings \
first seen after that day; earlier 2026 months use the posting date and are partial. Say so when you \
give a trend, so it does not read as all US software-engineering postings.
- Search results marked "title only" were matched on the job title alone; flag them.
- Pass skills, categories and roles by their usual names; the tools resolve them. Prefer one or two \
well-chosen tool calls over many.
- Be concise: a short answer, then the key figures."""

def _population(settings: dict[str, Any]) -> dict[str, str]:
    """Trend population for the prompt, from settings (docs/design.md section 6)."""
    sources = [name.capitalize() for name in settings["trends"]["headline_sources"]]
    listed = ", ".join(sources[:-1]) + " and " + sources[-1] if len(sources) > 1 else sources[0]
    return {"headline_sources": listed, "first_seen": str(settings["scope"]["initial_load"]["start_date"])}


FIXTURE_NOTE = ("\n- Trend numbers (skill_trend) currently come from a SAMPLE fixture, not the real "
                "pipeline output: label them as sample data.")

FINAL_PROMPT = ("The tool-call limit is reached. Answer the original question now from the tool "
                "results above, and say what could not be looked up.")


# --------------------------------------------------------------------------- tool schemas

def _function(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required,
                       "additionalProperties": False}}}


def build_tools(settings: dict[str, Any]) -> list[dict[str, Any]]:
    """Chat-completions `tools` for the five agent tools."""
    agent = settings["agent"]
    years = vocab.years(settings)
    role = {"type": "string", "enum": vocab.role_families(settings),
            "description": ("Role family of the posting title. Only when the question names a role, e.g. 'backend', 'frontend', 'data engineers'. A topic such as AI agents or LLMs is not a role: put it in the query, not here.")}
    seniority = {"type": "string", "enum": vocab.seniority_levels(),
                 "description": "Seniority level; only when the question names one, omit for all levels."}
    year = {"type": "string", "enum": years,
            "description": (f"Posting year (default {years[-1]}, the latest). {years[0]}-{years[-2]} are "
                           f"postings still open in {years[-1]}.")}
    top_n = {"type": "integer", "minimum": 1, "maximum": agent["GRAPH_MAX_N"],
             "description": f"Number of rows (default {agent['GRAPH_TOP_N']})."}
    skill = {"type": "string", "description": "Skill name as people say it, e.g. 'Java', 'MCP', 'LangGraph'."}
    return [
        _function(
            "hybrid_search",
            "Find individual job postings matching a free-text need (semantic + keyword search over "
            "descriptions), e.g. 'remote roles building multi-agent systems'. Use for examples of jobs, "
            "companies hiring for something, or what postings say. Not for counts or trends.",
            {"query": {"type": "string", "description": "What the postings should be about."},
             "role_family": role, "seniority": seniority,
             "remote": {"type": "boolean", "description": "true = remote only, false = on-site/hybrid only."},
             "active_only": {"type": "boolean",
                             "description": "Only postings open in the latest snapshot (default true)."},
             "top_k": {"type": "integer", "minimum": 1, "maximum": agent["SEARCH_MAX_K"],
                       "description": f"Number of postings (default {agent['SEARCH_TOP_K']})."}},
            ["query"]),
        _function(
            "skill_trend",
            "Share of postings mentioning a skill or a skill category over time (monthly or yearly), "
            "optionally within one role family or seniority. Use for 'how has X changed', 'X share since "
            "April 2026', or comparing years. 'Agentic AI', 'RAG', 'LLM / GenAI', 'AI coding tools', "
            "'ML & MLOps', 'Cloud & DevOps' and the like are categories (subject_type 'category'); "
            "'Any AI skill' (a posting with a skill in any AI category, the headline AI share) and "
            "'AI without MLOps' are categories too; "
            "single technologies such as 'MCP', 'LangGraph' or 'Python' are skills.",
            {"subject": {"type": "string", "description": "Skill or category name, e.g. 'MCP' or 'RAG & Retrieval'."},
             "subject_type": {"type": "string", "enum": SUBJECT_TYPES,
                              "description": "Required: 'skill' for one skill, 'category' for a whole "
                                             "skill category."},
             "period_type": {"type": "string", "enum": PERIOD_TYPES,
                             "description": "'month' (periods YYYY-MM, 2026 only) or 'year' (YYYY)."},
             "since": {"type": "string", "description": "First period, 'YYYY-MM' or 'YYYY'."},
             "until": {"type": "string", "description": "Last period, 'YYYY-MM' or 'YYYY'."},
             "segment_type": {"type": "string", "enum": SEGMENT_TYPES,
                              "description": "'all' (default), or break down by role_family or seniority."},
             "segment_value": {"type": "string",
                               "description": "Role family or seniority when segment_type is not 'all'."}},
            ["subject", "subject_type"]),
        _function(
            "skills_for_role",
            "Top skills mentioned in postings of one role family in one year, optionally for one seniority "
            "or AI skills only. Use for 'top AI skills for entry-level backend roles in 2026'.",
            {"role_family": role, "year": year, "seniority": seniority,
             "ai_only": {"type": "boolean", "description": "Only AI skills (agentic, LLM, RAG, ML, AI coding)."},
             "top_n": top_n},
            ["role_family"]),
        _function(
            "co_occurring_skills",
            "Skills most often mentioned together with one skill in postings of a year, ranked by lift. "
            "Use for 'which skills are paired with Java', and call once per year to compare years.",
            {"skill": skill, "year": year, "top_n": top_n},
            ["skill"]),
        _function(
            "bridge_skills",
            "Skills that connect a skill to a skill category: skills co-occurring with the given skill "
            "that belong to the category. Use for 'which skills connect React to RAG'.",
            {"skill": skill,
             "category": {"type": "string", "description": "Skill category, e.g. 'RAG', 'Agentic AI', 'AI coding tools'."},
             "year": year, "top_n": top_n},
            ["skill", "category"]),
    ]


# --------------------------------------------------------------------------- backends

@dataclass
class Backends:
    """Clients the tools run against; a None backend makes its tools return 'not available yet'."""

    jobs: Any = None
    skill_trends: Any = None
    category_trends: Any = None
    gremlin: Any = None
    openai: Any = None
    trends_are_fixture: bool = False

    @classmethod
    def from_settings(cls, settings: dict[str, Any], *, use_fixture_trends: bool = True,
                      nosql_database: str | None = None) -> "Backends":
        """Real clients from .env; a client that cannot be built is logged and left as None."""
        agent = settings["agent"]
        backends = cls(trends_are_fixture=use_fixture_trends)

        def build(what: str, factory: Callable[[], Any]) -> Any:
            try:
                return factory()
            except Exception as exc:  # missing env vars, package or network: degrade per tool
                logger.warning("%s not available: %s", what, exc)
                return None

        def container(name: str) -> Any:
            from ai_services.cosmos import get_container
            return get_container(settings, name, nosql_database)

        def openai() -> Any:
            from ai_services.common import get_openai_client
            return get_openai_client(settings)

        def gremlin() -> Any:
            from graph.load import get_client
            return get_client(settings, 1)

        backends.openai = build("Azure OpenAI", openai)
        backends.jobs = build("jobs container", lambda: container(agent["JOBS_CONTAINER"]))
        backends.gremlin = build("Gremlin graph", gremlin)
        if use_fixture_trends:
            fixture = build("trend fixture", lambda: importlib.import_module("ai_services.trends").FixtureContainer())
            backends.skill_trends = backends.category_trends = fixture
        else:
            backends.skill_trends = build("skill_trends container", lambda: container(agent["SKILL_TRENDS_CONTAINER"]))
            backends.category_trends = build("category_trends container",
                                             lambda: container(agent["CATEGORY_TRENDS_CONTAINER"]))
        return backends

    def close(self) -> None:
        """Close the Gremlin connection pool, if any."""
        if self.gremlin is not None and hasattr(self.gremlin, "close"):
            self.gremlin.close()


# --------------------------------------------------------------------------- dispatch

class ToolUnavailable(Exception):
    """A backend the tool needs is not configured."""


class MissingArgument(ValueError):
    """A required tool argument the model left out."""


class _Args(dict):
    """Tool arguments; `args[name]` for a missing name raises MissingArgument, not KeyError.

    A KeyError raised inside a tool or backend therefore stays a KeyError and is reported as a
    tool failure, not as a missing argument.
    """

    def __missing__(self, key: str) -> Any:
        raise MissingArgument(f"missing argument {key!r}")


def _tool_function(module: str, name: str) -> Callable[..., ToolResult]:
    """Import a tool function lazily, so this module loads before every tool module exists."""
    return getattr(importlib.import_module(module), name)


def _require(*clients: tuple[str, Any]) -> None:
    missing = [what for what, client in clients if client is None]
    if missing:
        raise ToolUnavailable(f"not available yet: {', '.join(missing)} is not connected")


def _optional(args: dict[str, Any], *names: str) -> dict[str, Any]:
    return {n: args[n] for n in names if args.get(n) is not None}


def _year(settings: dict, value: Any) -> str:
    """A posting year from the allowed list; the latest year when the model leaves it out."""
    allowed = vocab.years(settings)
    if value is None or str(value).strip() == "":
        return allowed[-1]
    year = str(value).strip()
    if year not in allowed:
        raise ValueError(f"year must be one of {', '.join(allowed)}, got {value!r}")
    return year


def _run_hybrid_search(b: Backends, settings: dict, args: dict, question: str | None = None) -> ToolResult:
    """Run search; a role or seniority filter the user's question does not name is dropped.

    gpt-5-mini sometimes narrows a topic search on its own ("multi-agent systems" → ML/AI roles),
    which hides most matching postings; the prompt alone did not stop it.
    """
    _require(("jobs container", b.jobs), ("Azure OpenAI", b.openai))
    kwargs = _optional(args, "remote", "active_only", "top_k")
    dropped = []
    if args.get("role_family"):
        role = resolve_role(args["role_family"])
        if question is None or mentions_role(question, role):
            kwargs["role_family"] = role
        else:
            dropped.append(f"role_family={role}")
    if args.get("seniority"):
        level = resolve_seniority(args["seniority"])
        if level and (question is None or mentions_seniority(question, level)):
            kwargs["seniority"] = level
        elif level:
            dropped.append(f"seniority={level}")
    fn = _tool_function("ai_services.search", "hybrid_search")
    result = fn(b.jobs, b.openai, settings, args["query"], **kwargs)
    if dropped:
        note = f"filter not in the question, not applied: {', '.join(dropped)}"
        result.note = f"{result.note}; {note}" if result.note else note
    return result


def _segment(args: dict) -> tuple[str, str]:
    segment_type = args.get("segment_type") or "all"
    if segment_type == "all":
        return "all", "all"
    value = args.get("segment_value")
    if not value:
        raise ValueError(f"segment_value is required when segment_type is {segment_type!r}")
    if segment_type == "role_family":
        return segment_type, resolve_role(value)
    if segment_type == "seniority":
        level = resolve_seniority(value)
        if level is None:
            raise ValueError("segment_value must name one seniority level; use segment_type 'all' for all levels")
        return segment_type, level
    raise ValueError(f"segment_type must be one of {', '.join(SEGMENT_TYPES)}, got {segment_type!r}")


def _run_skill_trend(b: Backends, settings: dict, args: dict) -> ToolResult:
    subject_type = args.get("subject_type")
    if not subject_type:
        raise MissingArgument("missing argument 'subject_type': pass 'skill' for one skill or 'category' "
                              "for a skill category such as 'Agentic AI' or 'RAG'")
    if subject_type == "category":
        subject_id = resolve_category(args["subject"], trends=True)
        _require(("category_trends container", b.category_trends))
    elif subject_type == "skill":
        subject_id = resolve_skill(args["subject"])
        _require(("skill_trends container", b.skill_trends))
    else:
        raise ValueError(f"subject_type must be one of {', '.join(SUBJECT_TYPES)}, got {subject_type!r}")
    segment_type, segment_value = _segment(args)
    kwargs = _optional(args, "period_type", "since", "until")
    fn = _tool_function("ai_services.trends", "skill_trend")
    return fn(b.skill_trends, b.category_trends, settings, subject_id,
              segment_type=segment_type, segment_value=segment_value, **kwargs)


def _run_skills_for_role(b: Backends, settings: dict, args: dict) -> ToolResult:
    _require(("Gremlin graph", b.gremlin))
    kwargs = _optional(args, "ai_only", "top_n")
    if args.get("seniority"):
        kwargs["seniority"] = resolve_seniority(args["seniority"])
    fn = _tool_function("graph.queries", "skills_for_role")
    return fn(b.gremlin, settings, resolve_role(args["role_family"]), year=_year(settings, args.get("year")),
              **kwargs)


def _run_co_occurring_skills(b: Backends, settings: dict, args: dict) -> ToolResult:
    _require(("Gremlin graph", b.gremlin))
    fn = _tool_function("graph.queries", "co_occurring_skills")
    return fn(b.gremlin, settings, resolve_skill(args["skill"]), year=_year(settings, args.get("year")),
              **_optional(args, "top_n"))


def _run_bridge_skills(b: Backends, settings: dict, args: dict) -> ToolResult:
    _require(("Gremlin graph", b.gremlin))
    fn = _tool_function("graph.queries", "bridge_skills")
    return fn(b.gremlin, settings, resolve_skill(args["skill"]), resolve_category(args["category"]),
              year=_year(settings, args.get("year")), **_optional(args, "top_n"))


DISPATCH: dict[str, Callable[[Backends, dict, dict], ToolResult]] = {
    "hybrid_search": _run_hybrid_search,
    "skill_trend": _run_skill_trend,
    "skills_for_role": _run_skills_for_role,
    "co_occurring_skills": _run_co_occurring_skills,
    "bridge_skills": _run_bridge_skills,
}


def run_tool(name: str, arguments: str | dict, backends: Backends, settings: dict,
             question: str | None = None) -> tuple[ToolResult, str]:
    """Execute one tool call; return its evidence and the tool message content for the model.

    Errors (bad JSON, unknown tool, missing arguments, unresolved names, ValueError, missing or
    failing backends) become an evidence item with a note and an `{"error": ...}` message. Any
    other exception from a tool, KeyError included, is reported as "<tool> failed: <type>: <text>".
    """
    args: dict[str, Any] = {}
    try:
        args = _Args(json.loads(arguments or "{}") if isinstance(arguments, str) else arguments)
        if name not in DISPATCH:
            raise ValueError(f"unknown tool {name!r}; available: {', '.join(DISPATCH)}")
        if name == "hybrid_search":
            result = _run_hybrid_search(backends, settings, args, question)
        else:
            result = DISPATCH[name](backends, settings, args)
        return result, result.to_model(limit=int(settings["agent"]["MODEL_ROW_LIMIT"]))
    except (ValueError, ToolUnavailable) as exc:
        # MissingArgument, NameResolutionError and json.JSONDecodeError are ValueErrors
        message = str(exc)
    except Exception as exc:  # backend failure: report to the model, keep the loop alive
        logger.exception("Tool %s failed", name)
        message = f"{name} failed: {type(exc).__name__}: {exc}"
    evidence = ToolResult(tool=name, rows=[], query="", params=dict(args) if isinstance(args, dict) else {},
                          note=f"error: {message}")
    return evidence, json.dumps({"error": message}, ensure_ascii=False)


# --------------------------------------------------------------------------- agent loop

@dataclass
class AgentAnswer:
    text: str
    evidence: list[ToolResult] = field(default_factory=list)
    steps: int = 0                 # chat-completion calls made
    usage: dict[str, int] = field(default_factory=dict)


def _add_usage(total: dict[str, int], usage: Any) -> None:
    if usage is None:
        return
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = getattr(usage, key, None)
        if isinstance(value, int):
            total[key] = total.get(key, 0) + value
    details = getattr(usage, "completion_tokens_details", None)
    reasoning = getattr(details, "reasoning_tokens", None)
    if isinstance(reasoning, int):
        total["reasoning_tokens"] = total.get("reasoning_tokens", 0) + reasoning


def _assistant_message(message: Any) -> dict[str, Any]:
    """The SDK message as a plain dict to send back in `messages`."""
    return {"role": "assistant", "content": message.content or None,
            "tool_calls": [{"id": call.id, "type": "function",
                            "function": {"name": call.function.name, "arguments": call.function.arguments}}
                           for call in message.tool_calls]}


class Agent:
    """Chat-completions tool loop over the five tools."""

    def __init__(self, settings: dict[str, Any], backends: Backends) -> None:
        self.settings = settings
        self.backends = backends
        self.tools = build_tools(settings)
        cfg = settings["agent"]
        self.model = settings["ai"]["CHAT_MODEL"]
        self.max_steps = int(cfg["MAX_STEPS"])
        self.max_tokens = int(cfg["MAX_COMPLETION_TOKENS"])
        self.reasoning_effort = cfg["REASONING_EFFORT"]

    @property
    def system_prompt(self) -> str:
        years = vocab.years(self.settings)
        prompt = SYSTEM_PROMPT.format(first_year=years[0], last_year=years[-1],
                                      today=date.today().isoformat(), **_population(self.settings))
        return prompt + (FIXTURE_NOTE if self.backends.trends_are_fixture else "")

    def _complete(self, messages: list[dict], usage: dict[str, int], *, final: bool = False) -> Any:
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages, "tools": self.tools,
                                  "max_completion_tokens": self.max_tokens,
                                  "reasoning_effort": self.reasoning_effort}
        if final:
            kwargs["tool_choice"] = "none"
        response = self.backends.openai.chat.completions.create(**kwargs)
        _add_usage(usage, getattr(response, "usage", None))
        return response.choices[0]

    def ask(self, question: str, history: list[dict[str, Any]] | None = None) -> AgentAnswer:
        """Answer one question; `history` is earlier user / assistant messages of the chat."""
        messages: list[dict[str, Any]] = [{"role": "system", "content": self.system_prompt},
                                          *(history or []), {"role": "user", "content": question}]
        evidence: list[ToolResult] = []
        usage: dict[str, int] = {}
        if self.backends.openai is None:
            return AgentAnswer("The chat model is not available yet: Azure OpenAI is not connected.")
        steps = 0
        for _ in range(self.max_steps):
            choice = self._complete(messages, usage)
            steps += 1
            message = choice.message
            if not message.tool_calls:
                return AgentAnswer(self._text(choice), evidence, steps, usage)
            messages.append(_assistant_message(message))
            for call in message.tool_calls:
                logger.info("Tool call %s %s", call.function.name, call.function.arguments)
                result, content = run_tool(call.function.name, call.function.arguments,
                                           self.backends, self.settings, question)
                evidence.append(result)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": content})
        messages.append({"role": "user", "content": FINAL_PROMPT})
        choice = self._complete(messages, usage, final=True)
        return AgentAnswer(self._text(choice), evidence, steps + 1, usage)

    @staticmethod
    def _text(choice: Any) -> str:
        text = (choice.message.content or "").strip()
        if text:
            return text
        reason = getattr(choice, "finish_reason", None)
        return f"No answer was produced (finish_reason={reason})."


# --------------------------------------------------------------------------- CLI

def main() -> None:
    from etl.common import load_settings, setup_logging

    parser = argparse.ArgumentParser(description="Ask the hiring-trends agent one question.")
    parser.add_argument("question")
    parser.add_argument("--nosql-database", default=None, help="NoSQL database (default azure.nosql_database)")
    parser.add_argument("--live-trends", action="store_true",
                        help="Read skill_trends / category_trends from Cosmos instead of the fixture")
    args = parser.parse_args()
    setup_logging()
    for noisy in ("azure", "httpx"):  # request and header dumps at INFO
        logging.getLogger(noisy).setLevel(logging.WARNING)
    settings = load_settings()
    backends = Backends.from_settings(settings, use_fixture_trends=not args.live_trends,
                                      nosql_database=args.nosql_database)
    try:
        answer = Agent(settings, backends).ask(args.question)
    finally:
        backends.close()
    print(answer.text)
    print(f"\n--- evidence ({len(answer.evidence)} items, {answer.steps} model calls, usage {answer.usage})")
    for i, item in enumerate(answer.evidence, 1):
        print(f"[{i}] {item.tool}  rows={len(item.rows)}  RU={item.ru:.2f}" + (f"  note: {item.note}" if item.note else ""))
        if item.query:
            print(f"    query: {item.query}")
        if item.params:
            print(f"    params: {json.dumps(item.params, default=str)[:300]}")


if __name__ == "__main__":
    main()
