"""Tests for the agent chat page: pure logic in app.views.chat_data and a headless AppTest.

The agent and its backends are fakes; nothing calls Azure OpenAI or Cosmos DB.
Run: python -m unittest discover tests
"""

import unittest
from pathlib import Path
from unittest import mock

from ai_services.tool_result import ToolResult
from app.agent import AgentAnswer, Backends
from app.demo import QUESTIONS
from app.views.chat_data import (Turn, answer_turn, ask_agent, error_turn, example_groups, example_questions,
                                 history_for_agent, history_limit, summary_caption, total_ru)

SETTINGS = {"agent": {"CHAT_HISTORY_MESSAGES": 20}}
PAGE = str(Path(__file__).resolve().parents[1] / "app" / "pages" / "chat.py")

RESULT = ToolResult(tool="skill_trend", rows=[{"period": "2026-04", "share_pct": 3.2}],
                    query="SELECT * FROM c WHERE c.subject = @subject", params={"@subject": "MCP"},
                    ru=2.5, note="Sample data")
ANSWER = AgentAnswer("MCP was mentioned in 3.2% of postings.", [RESULT], steps=2,
                     usage={"prompt_tokens": 1200, "completion_tokens": 300, "total_tokens": 1500})


class FakeAgent:
    """Records calls; answers with ANSWER or raises `error`."""

    calls: list = []
    error: Exception | None = None

    def __init__(self, settings, backends):
        self.backends = backends

    def ask(self, question, history=None):
        FakeAgent.calls.append((question, history))
        if FakeAgent.error is not None:
            raise FakeAgent.error
        return ANSWER


def reset_fake() -> None:
    FakeAgent.calls = []
    FakeAgent.error = None


class ChatDataTest(unittest.TestCase):
    def setUp(self):
        reset_fake()

    def test_example_questions_come_from_demo_set(self):
        examples = example_questions()
        self.assertEqual([e["id"] for e in examples], [q["id"] for q in QUESTIONS])
        self.assertEqual(examples[0]["question"], QUESTIONS[0]["question"])

    def test_every_example_is_in_exactly_one_group(self):
        grouped = [q["id"] for g in example_groups() for q in g["questions"]]
        self.assertCountEqual(grouped, [q["id"] for q in QUESTIONS])
        self.assertEqual(len(grouped), len(set(grouped)))
        self.assertTrue(all(g["title"] and g["caption"] for g in example_groups()))

    def test_history_is_plain_text_pairs(self):
        turns = [Turn("user", "q1"), answer_turn(ANSWER), Turn("user", "q2"), Turn("assistant", "a2")]
        self.assertEqual(history_for_agent(turns, 20), [
            {"role": "user", "content": "q1"}, {"role": "assistant", "content": ANSWER.text},
            {"role": "user", "content": "q2"}, {"role": "assistant", "content": "a2"}])

    def test_history_drops_failed_exchanges_and_unpaired_messages(self):
        turns = [Turn("user", "bad"), error_turn(RuntimeError("x")), Turn("user", "q"),
                 Turn("assistant", "a"), Turn("user", "dangling")]
        self.assertEqual(history_for_agent(turns, 20),
                         [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}])

    def test_history_limit_keeps_latest_and_starts_with_user(self):
        turns = []
        for i in range(3):
            turns += [Turn("user", f"q{i}"), Turn("assistant", f"a{i}")]
        self.assertEqual([m["content"] for m in history_for_agent(turns, 3)], ["q2", "a2"])
        self.assertEqual(history_for_agent(turns, 0), [])

    def test_history_limit_from_settings(self):
        self.assertEqual(history_limit({"agent": {"CHAT_HISTORY_MESSAGES": 4}}), 4)
        self.assertEqual(history_limit({"agent": {"CHAT_HISTORY_MESSAGES": -1}}), 0)
        with self.assertRaises(KeyError):  # no hard-coded fallback: the setting is required
            history_limit({"agent": {}})

    def test_summary_caption(self):
        turn = answer_turn(AgentAnswer("x", [RESULT, RESULT], 3, {"total_tokens": 1500}))
        self.assertEqual(total_ru(turn.evidence), 5.0)
        self.assertEqual(summary_caption(turn), "2 tool calls · 5.0 RU total · 3 model calls · tokens: total 1,500")
        self.assertEqual(summary_caption(Turn("assistant", "x", steps=1)), "0 tool calls · 0.0 RU total · 1 model call")

    def test_ask_agent_passes_history_and_catches_errors(self):
        earlier = [Turn("user", "q0"), Turn("assistant", "a0")]
        with mock.patch("app.agent.Agent", FakeAgent):
            turn = ask_agent(SETTINGS, Backends(), "q1", earlier)
            self.assertEqual(turn.content, ANSWER.text)
            self.assertEqual(turn.evidence, [RESULT])
            self.assertEqual(FakeAgent.calls[-1], ("q1", [{"role": "user", "content": "q0"},
                                                          {"role": "assistant", "content": "a0"}]))
            FakeAgent.error = RuntimeError("rate limited")
            failed = ask_agent(SETTINGS, Backends(), "q2", earlier)
        self.assertTrue(failed.error)
        self.assertIn("rate limited", failed.content)


class ChatPageTest(unittest.TestCase):
    """Headless run of app/pages/chat.py with fake backends and a fake agent."""

    def setUp(self):
        reset_fake()

    def run_page(self, backends: Backends):
        from streamlit.testing.v1 import AppTest

        patches = [mock.patch("app.state._backends", lambda live: backends),
                   mock.patch("app.agent.Agent", FakeAgent)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        return AppTest.from_file(PAGE, default_timeout=30).run()

    def test_answer_and_evidence_render(self):
        at = self.run_page(Backends(openai=object(), trends_are_fixture=True))
        self.assertFalse(at.exception)
        self.assertTrue(any("Sample data" in i.value for i in at.info))
        at.chat_input[0].set_value("MCP share since April 2026").run()
        self.assertFalse(at.exception)
        self.assertEqual(FakeAgent.calls, [("MCP share since April 2026", [])])
        self.assertIn(ANSWER.text, [m.value for m in at.markdown])
        self.assertEqual(len(at.expander), 1)
        self.assertIn("skill_trend", at.expander[0].label)
        self.assertIn("2.5 RU", at.expander[0].label)
        self.assertIn(RESULT.query, [c.value for c in at.code])
        self.assertTrue(any("2.5 RU total" in c.value and "total 1,500" in c.value for c in at.caption))

        at.chat_input[0].set_value("And in 2025?").run()
        self.assertEqual(FakeAgent.calls[-1][1], [{"role": "user", "content": "MCP share since April 2026"},
                                                  {"role": "assistant", "content": ANSWER.text}])
        self.assertEqual(len(at.expander), 2)

    def test_example_button_and_clear_chat(self):
        at = self.run_page(Backends(openai=object()))
        self.assertFalse(at.button(key=f"example_{QUESTIONS[0]['id']}").disabled)
        at.button(key=f"example_{QUESTIONS[0]['id']}").click().run()
        self.assertEqual(FakeAgent.calls[0][0], QUESTIONS[0]["question"])
        self.assertIn(ANSWER.text, [m.value for m in at.markdown])
        at.button(key="clear_chat").click().run()
        self.assertNotIn(ANSWER.text, [m.value for m in at.markdown])

    def test_error_is_shown_and_history_kept(self):
        at = self.run_page(Backends(openai=object()))
        at.chat_input[0].set_value("first").run()
        FakeAgent.error = RuntimeError("model timeout")
        at.chat_input[0].set_value("second").run()
        self.assertFalse(at.exception)
        self.assertTrue(any("model timeout" in e.value for e in at.error))
        self.assertIn(ANSWER.text, [m.value for m in at.markdown])

    def test_no_openai_shows_notice_and_does_not_call(self):
        at = self.run_page(Backends(openai=None))
        self.assertTrue(any("Azure OpenAI is not configured" in i.value for i in at.info))
        self.assertTrue(at.chat_input[0].disabled)
        examples = [b for b in at.sidebar.button if b.key.startswith("example_")]
        self.assertEqual(len(examples), len(QUESTIONS))
        self.assertTrue(all(b.disabled for b in examples))
        self.assertFalse(at.button(key="clear_chat").disabled)
        self.assertEqual(FakeAgent.calls, [])


if __name__ == "__main__":
    unittest.main()
