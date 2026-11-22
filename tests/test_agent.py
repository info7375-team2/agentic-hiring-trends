"""Tests for app.agent with a fake chat client and fake tool modules (no network).

Run: python -m unittest discover tests
"""

import json
import sys
import types
import unittest
from types import SimpleNamespace as NS
from unittest import mock

from ai_services.tool_result import ToolResult
from app.agent import (FIXTURE_NOTE, PERIOD_TYPES, SEGMENT_TYPES, SYSTEM_PROMPT, Agent, Backends, build_tools,
                       run_tool)

SETTINGS = {
    "ai": {"CHAT_MODEL": "gpt-5-mini"},
    "trends": {"headline_sources": ["greenhouse", "lever", "ashby"]},
    "scope": {"initial_load": {"start_date": "2026-04-17"}},
    "agent": {"MAX_STEPS": 3, "REASONING_EFFORT": "low", "MAX_COMPLETION_TOKENS": 4000,
              "SEARCH_TOP_K": 10, "SEARCH_MAX_K": 25, "GRAPH_TOP_N": 15, "GRAPH_MAX_N": 25,
              "MODEL_ROW_LIMIT": 7, "FIRST_YEAR": 2024, "LAST_YEAR": 2026},
    "classify": {  # Backend has two rules, as in config/settings.yaml
        "role_family": [{"name": n} for n in ["ML/AI", "Data", "Backend", "Mobile", "Backend"]],
        "default_role_family": "General SWE",
    },
}


class FakeResult(ToolResult):
    """ToolResult whose to_model records the row limit it was given."""

    limits: list = []

    def to_model(self, limit=None):
        FakeResult.limits.append(limit)
        return json.dumps({"tool": self.tool, "rows": self.rows[:limit]})


def tool_call(call_id, name, args):
    arguments = args if isinstance(args, str) else json.dumps(args)
    return NS(id=call_id, type="function", function=NS(name=name, arguments=arguments))


def response(content=None, tool_calls=None, tokens=10):
    message = NS(content=content, tool_calls=tool_calls or None, role="assistant")
    usage = NS(prompt_tokens=tokens, completion_tokens=tokens, total_tokens=2 * tokens,
               completion_tokens_details=NS(reasoning_tokens=1))
    return NS(choices=[NS(message=message, finish_reason="stop")], usage=usage)


class FakeOpenAI:
    """Returns scripted responses and records every create() call."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(json.loads(json.dumps(kwargs, default=str)))
        return self.responses.pop(0)


class FakeTools:
    """Fake tool modules installed in sys.modules; every call is recorded."""

    def __init__(self):
        self.calls = []

    def _fn(self, name):
        def fn(*args, **kwargs):
            self.calls.append((name, args, kwargs))
            return FakeResult(tool=name, rows=[{"n": len(self.calls)}], query=f"{name} query", ru=1.5)
        return fn

    def modules(self):
        search = types.ModuleType("ai_services.search")
        search.hybrid_search = self._fn("hybrid_search")
        trends = types.ModuleType("ai_services.trends")
        trends.skill_trend = self._fn("skill_trend")
        queries = types.ModuleType("graph.queries")
        for name in ("skills_for_role", "co_occurring_skills", "bridge_skills"):
            setattr(queries, name, self._fn(name))
        return {"ai_services.search": search, "ai_services.trends": trends, "graph.queries": queries}


class AgentTestCase(unittest.TestCase):
    def setUp(self):
        FakeResult.limits = []
        self.tools = FakeTools()
        patcher = mock.patch.dict(sys.modules, self.tools.modules())
        patcher.start()
        self.addCleanup(patcher.stop)

    def backends(self, client, **overrides):
        values = dict(jobs="JOBS", skill_trends="ST", category_trends="CT", gremlin="G", openai=client)
        values.update(overrides)
        return Backends(**values)


class LoopTest(AgentTestCase):
    def test_single_tool_call_then_answer(self):
        client = FakeOpenAI([
            response(tool_calls=[tool_call("c1", "co_occurring_skills", {"skill": "Java", "year": "2026"})]),
            response(content="Java pairs with Spring (mentions, not requirements)."),
        ])
        answer = Agent(SETTINGS, self.backends(client)).ask("Which skills pair with Java?")
        self.assertIn("Spring", answer.text)
        self.assertEqual(answer.steps, 2)
        self.assertEqual([e.tool for e in answer.evidence], ["co_occurring_skills"])
        name, args, kwargs = self.tools.calls[0]
        self.assertEqual(args, ("G", SETTINGS, "skill:java"))
        self.assertEqual(kwargs, {"year": "2026"})
        self.assertEqual(answer.usage, {"prompt_tokens": 20, "completion_tokens": 20, "total_tokens": 40,
                                        "reasoning_tokens": 2})
        # request shape: reasoning model parameters, no temperature
        first = client.calls[0]
        self.assertEqual(first["model"], "gpt-5-mini")
        self.assertEqual(first["max_completion_tokens"], 4000)
        self.assertEqual(first["reasoning_effort"], "low")
        self.assertNotIn("temperature", first)
        # second request carries the assistant tool call and the tool message
        second = client.calls[1]["messages"]
        self.assertEqual(second[-2]["tool_calls"][0]["id"], "c1")
        self.assertEqual(second[-1]["role"], "tool")
        self.assertEqual(second[-1]["tool_call_id"], "c1")
        self.assertEqual(json.loads(second[-1]["content"])["tool"], "co_occurring_skills")
        self.assertEqual(FakeResult.limits, [7])  # agent.MODEL_ROW_LIMIT

    def test_two_tools_in_one_turn_keep_order(self):
        client = FakeOpenAI([
            response(tool_calls=[
                tool_call("a", "skills_for_role", {"role_family": "backend", "year": "2026", "seniority": "entry",
                                                   "ai_only": True}),
                tool_call("b", "bridge_skills", {"skill": "React", "category": "RAG", "year": "2025"}),
            ]),
            response(content="done"),
        ])
        answer = Agent(SETTINGS, self.backends(client)).ask("q")
        self.assertEqual([e.tool for e in answer.evidence], ["skills_for_role", "bridge_skills"])
        self.assertEqual(self.tools.calls[0][1], ("G", SETTINGS, "Backend"))
        self.assertEqual(self.tools.calls[0][2], {"year": "2026", "seniority": "Entry", "ai_only": True})
        self.assertEqual(self.tools.calls[1][1], ("G", SETTINGS, "skill:react", "cat:rag_retrieval"))
        tool_ids = [m["tool_call_id"] for m in client.calls[1]["messages"] if m["role"] == "tool"]
        self.assertEqual(tool_ids, ["a", "b"])

    def test_tool_error_goes_back_to_model(self):
        client = FakeOpenAI([
            response(tool_calls=[tool_call("x", "co_occurring_skills", {"skill": "Kubernets", "year": "2026"}),
                                 tool_call("y", "no_such_tool", {}),
                                 tool_call("z", "skill_trend", "{not json")]),
            response(content="Could not find that skill."),
        ])
        answer = Agent(SETTINGS, self.backends(client)).ask("q")
        self.assertEqual(answer.text, "Could not find that skill.")
        self.assertEqual(len(answer.evidence), 3)
        self.assertTrue(all(e.note.startswith("error:") for e in answer.evidence))
        self.assertIn("Kubernetes", answer.evidence[0].note)
        self.assertIn("unknown tool", answer.evidence[1].note)
        tool_msgs = [json.loads(m["content"]) for m in client.calls[1]["messages"] if m["role"] == "tool"]
        self.assertTrue(all("error" in m for m in tool_msgs))
        self.assertEqual(self.tools.calls, [])

    def test_backend_exception_does_not_crash(self):
        sys.modules["graph.queries"].co_occurring_skills = mock.Mock(side_effect=RuntimeError("timeout"))
        client = FakeOpenAI([
            response(tool_calls=[tool_call("x", "co_occurring_skills", {"skill": "Java", "year": "2026"})]),
            response(content="The graph is unavailable."),
        ])
        with self.assertLogs("app.agent", level="ERROR"):
            answer = Agent(SETTINGS, self.backends(client)).ask("q")
        self.assertIn("RuntimeError: timeout", answer.evidence[0].note)

    def test_max_steps_then_final_call_without_tools(self):
        call = tool_call("c", "hybrid_search", {"query": "multi-agent", "remote": True})
        client = FakeOpenAI([response(tool_calls=[call]) for _ in range(3)] + [response(content="final")])
        answer = Agent(SETTINGS, self.backends(client)).ask("q")
        self.assertEqual(answer.text, "final")
        self.assertEqual(answer.steps, 4)
        self.assertEqual(len(answer.evidence), 3)
        self.assertEqual(len(client.calls), 4)
        last = client.calls[-1]
        self.assertEqual(last["tool_choice"], "none")
        self.assertEqual(last["messages"][-1]["role"], "user")
        self.assertTrue(all("tool_choice" not in c for c in client.calls[:3]))

    def test_history_is_passed_through(self):
        client = FakeOpenAI([response(content="hi")])
        history = [{"role": "user", "content": "earlier"}, {"role": "assistant", "content": "reply"}]
        Agent(SETTINGS, self.backends(client)).ask("now", history)
        roles = [m["role"] for m in client.calls[0]["messages"]]
        self.assertEqual(roles, ["system", "user", "assistant", "user"])

    def test_system_prompt_rules(self):
        self.assertIn("Use only the filters the question asks for; do not add a role family, seniority or "
                      "remote filter on your own.", SYSTEM_PROMPT)
        self.assertIn("no results in the loaded data", SYSTEM_PROMPT)
        self.assertIn("Do not retry the same tool for other years unless the question asks", SYSTEM_PROMPT)

    def test_system_prompt_states_trend_population(self):
        prompt = Agent(SETTINGS, self.backends(FakeOpenAI([]))).system_prompt
        self.assertIn("cover only Greenhouse, Lever and Ashby postings", prompt)
        self.assertIn("From 2026-04-17 the monthly series counts postings first seen after that day", prompt)

    def test_fixture_flag_in_system_prompt(self):
        client = FakeOpenAI([response(content="a"), response(content="b")])
        Agent(SETTINGS, self.backends(client, trends_are_fixture=True)).ask("q")
        self.assertIn(FIXTURE_NOTE.strip(), client.calls[0]["messages"][0]["content"])
        Agent(SETTINGS, self.backends(client)).ask("q")
        self.assertNotIn("SAMPLE", client.calls[1]["messages"][0]["content"])

    def test_no_openai_client(self):
        answer = Agent(SETTINGS, self.backends(None)).ask("q")
        self.assertIn("not available", answer.text)


class DispatchTest(AgentTestCase):
    def test_hybrid_search_resolves_filters(self):
        result, _ = run_tool("hybrid_search", {"query": "agents", "role_family": "sre", "seniority": "senior",
                                               "top_k": 5}, self.backends("OAI"), SETTINGS)
        self.assertEqual(result.tool, "hybrid_search")
        name, args, kwargs = self.tools.calls[0]
        self.assertEqual(args, ("JOBS", "OAI", SETTINGS, "agents"))
        self.assertEqual(kwargs, {"role_family": "DevOps/SRE/Platform", "seniority": "Senior", "top_k": 5})

    def test_skill_trend_skill_and_category(self):
        b = self.backends("OAI")
        run_tool("skill_trend", {"subject": "MCP", "subject_type": "skill", "since": "2026-04"}, b, SETTINGS)
        run_tool("skill_trend", {"subject": "RAG", "subject_type": "category", "period_type": "year",
                                 "segment_type": "role_family", "segment_value": "backend"}, b, SETTINGS)
        (_, a1, k1), (_, a2, k2) = self.tools.calls
        self.assertEqual(a1, ("ST", "CT", SETTINGS, "skill:mcp"))
        self.assertEqual(k1, {"segment_type": "all", "segment_value": "all", "since": "2026-04"})
        self.assertEqual(a2[3], "cat:rag_retrieval")
        self.assertEqual(k2, {"segment_type": "role_family", "segment_value": "Backend", "period_type": "year"})

    def test_skill_trend_any_ai_category(self):
        b = self.backends("OAI")
        run_tool("skill_trend", {"subject": "any AI skill", "subject_type": "category"}, b, SETTINGS)
        self.assertEqual(self.tools.calls[-1][1][3], "cat:ai_any")

    def test_subject_type_is_required(self):
        result, content = run_tool("skill_trend", {"subject": "Agentic AI"}, self.backends("OAI"), SETTINGS)
        error = json.loads(content)["error"]
        self.assertIn("subject_type", error)
        self.assertIn("category", error)
        self.assertTrue(result.note.startswith("error:"))
        _, content = run_tool("skill_trend", {"subject": "MCP", "subject_type": "tool"}, self.backends("OAI"),
                              SETTINGS)
        self.assertIn("subject_type must be one of", json.loads(content)["error"])
        self.assertEqual(self.tools.calls, [])

    def test_segment_value_required(self):
        result, content = run_tool("skill_trend", {"subject": "MCP", "subject_type": "skill",
                                                   "segment_type": "seniority"}, self.backends("OAI"), SETTINGS)
        self.assertIn("segment_value", json.loads(content)["error"])

    def test_bad_year_and_missing_argument(self):
        _, content = run_tool("co_occurring_skills", {"skill": "Java", "year": "2019"}, self.backends("OAI"),
                              SETTINGS)
        self.assertIn("year", json.loads(content)["error"])
        _, content = run_tool("co_occurring_skills", {"skill": "Java", "year": "2023"}, self.backends("OAI"),
                              SETTINGS)  # outside FIRST_YEAR..LAST_YEAR of these settings
        self.assertIn("2024, 2025, 2026", json.loads(content)["error"])
        _, content = run_tool("co_occurring_skills", {"year": "2026"}, self.backends("OAI"), SETTINGS)
        self.assertEqual(json.loads(content), {"error": "missing argument 'skill'"})

    def test_graph_year_defaults_to_latest(self):
        run_tool("co_occurring_skills", {"skill": "Java"}, self.backends("OAI"), SETTINGS)
        self.assertEqual(self.tools.calls[-1][2]["year"], "2026")

    def test_search_drops_filters_the_question_does_not_name(self):
        args = {"query": "multi-agent systems", "role_family": "ML/AI", "seniority": "Entry"}
        result, _ = run_tool("hybrid_search", args, self.backends("OAI"), SETTINGS,
                             question="Remote roles building multi-agent systems")
        self.assertNotIn("role_family", self.tools.calls[-1][2])
        self.assertNotIn("seniority", self.tools.calls[-1][2])
        self.assertIn("not applied", result.note)
        run_tool("hybrid_search", args, self.backends("OAI"), SETTINGS,
                 question="Entry-level ML engineer roles building agents")
        self.assertEqual(self.tools.calls[-1][2]["role_family"], "ML/AI")
        self.assertEqual(self.tools.calls[-1][2]["seniority"], "Entry")

    def test_key_error_inside_a_tool_is_a_tool_failure(self):
        sys.modules["graph.queries"].co_occurring_skills = mock.Mock(side_effect=KeyError("GRAPH_TOP_N"))
        with self.assertLogs("app.agent", level="ERROR"):
            result, content = run_tool("co_occurring_skills", {"skill": "Java", "year": "2026"},
                                       self.backends("OAI"), SETTINGS)
        error = json.loads(content)["error"]
        self.assertEqual(error, "co_occurring_skills failed: KeyError: 'GRAPH_TOP_N'")
        self.assertNotIn("missing argument", error)
        self.assertEqual(result.params, {"skill": "Java", "year": "2026"})

    def test_tool_value_error_is_reported(self):
        sys.modules["ai_services.search"].hybrid_search = mock.Mock(side_effect=ValueError("top_k too large"))
        result, content = run_tool("hybrid_search", {"query": "x"}, self.backends("OAI"), SETTINGS)
        self.assertEqual(json.loads(content), {"error": "top_k too large"})
        self.assertEqual(result.note, "error: top_k too large")

    def test_missing_backends_return_not_available(self):
        b = Backends()
        cases = [("hybrid_search", {"query": "x"}),
                 ("skill_trend", {"subject": "MCP", "subject_type": "skill"}),
                 ("skill_trend", {"subject": "RAG", "subject_type": "category"}),
                 ("skills_for_role", {"role_family": "Backend", "year": "2026"}),
                 ("co_occurring_skills", {"skill": "Java", "year": "2026"}),
                 ("bridge_skills", {"skill": "React", "category": "RAG", "year": "2026"})]
        for name, args in cases:
            result, content = run_tool(name, args, b, SETTINGS)
            self.assertIn("not available yet", json.loads(content)["error"], name)
            self.assertEqual(result.tool, name)
            self.assertEqual(result.rows, [])
        self.assertEqual(self.tools.calls, [])


class SchemaTest(unittest.TestCase):
    def test_schemas_are_valid_and_enums_match_spec(self):
        tools = build_tools(SETTINGS)
        names = [t["function"]["name"] for t in tools]
        self.assertEqual(names, ["hybrid_search", "skill_trend", "skills_for_role", "co_occurring_skills",
                                 "bridge_skills"])
        roles = ["ML/AI", "Data", "Backend", "Mobile", "General SWE"]  # from settings, de-duplicated
        seniorities = ["Intern", "Entry", "Mid", "Senior", "Staff+", "Unknown"]
        years = ["2024", "2025", "2026"]  # FIRST_YEAR..LAST_YEAR
        allowed = {"role_family": roles, "seniority": seniorities, "year": years,
                   "period_type": PERIOD_TYPES, "segment_type": SEGMENT_TYPES, "subject_type": ["skill", "category"]}
        for tool in tools:
            self.assertEqual(tool["type"], "function")
            fn = tool["function"]
            self.assertTrue(fn["description"])
            params = fn["parameters"]
            self.assertEqual(params["type"], "object")
            self.assertTrue(set(params["required"]) <= set(params["properties"]), fn["name"])
            for prop, spec in params["properties"].items():
                self.assertIn(spec["type"], {"string", "integer", "boolean"})
                self.assertTrue(spec.get("description"), f"{fn['name']}.{prop}")
                if prop in allowed:
                    self.assertEqual(spec["enum"], allowed[prop], f"{fn['name']}.{prop}")
                if "enum" in spec:
                    self.assertIn(prop, allowed)
        json.dumps(tools)  # serialisable
        trend = tools[1]["function"]
        self.assertEqual(trend["parameters"]["required"], ["subject", "subject_type"])
        for category in ("Agentic AI", "RAG", "LLM / GenAI", "AI coding tools", "ML & MLOps"):
            self.assertIn(category, trend["description"])

    def test_every_tool_has_a_dispatcher(self):
        from app.agent import DISPATCH
        self.assertEqual(set(DISPATCH), {t["function"]["name"] for t in build_tools(SETTINGS)})


class BackendsTest(unittest.TestCase):
    def test_from_settings_degrades_to_none_and_uses_fixture(self):
        settings = {"agent": {"JOBS_CONTAINER": "jobs", "SKILL_TRENDS_CONTAINER": "skill_trends",
                              "CATEGORY_TRENDS_CONTAINER": "category_trends"}, "azure": {}}
        fixture = object()
        trends = types.ModuleType("ai_services.trends")
        trends.FixtureContainer = lambda: fixture
        with mock.patch.dict(sys.modules, {"ai_services.trends": trends}), \
                mock.patch("ai_services.cosmos.get_container", side_effect=KeyError("COSMOS_ENDPOINT")), \
                mock.patch("ai_services.common.get_openai_client", return_value="OAI"), \
                mock.patch("graph.load.get_client", side_effect=RuntimeError("no gremlin")), \
                self.assertLogs("app.agent", level="WARNING"):
            b = Backends.from_settings(settings)
        self.assertIsNone(b.jobs)
        self.assertIsNone(b.gremlin)
        self.assertEqual(b.openai, "OAI")
        self.assertIs(b.skill_trends, fixture)
        self.assertIs(b.category_trends, fixture)
        self.assertTrue(b.trends_are_fixture)


if __name__ == "__main__":
    unittest.main()
