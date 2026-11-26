"""Pure logic for the agent chat page (app/pages/chat.py), testable without Streamlit.

The conversation is a list of `Turn`s kept in `st.session_state`. Only the text of earlier
successful turns goes back to the agent as history, in the format `Agent.ask` expects:
`[{"role": "user" | "assistant", "content": str}, ...]`. Tool calls and evidence stay in the
app; the model sees them again only if it calls the tools again.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ai_services.tool_result import ToolResult
from app.demo import QUESTIONS

# Sidebar groups of the example questions, by what each part of the project answers:
# (heading, one-line caption, question ids of app.demo.QUESTIONS in display order).
EXAMPLE_GROUPS = [
    ("Find jobs", "Search postings by meaning, with filters", ["Q1", "Q2"]),
    ("Skill trends", "How often postings mention a skill, over time", ["Q3", "Q4", "Q5", "Q15"]),
    ("Skill graph", "Which skills go together, by role and year", ["Q6", "Q7", "Q8"]),
    ("Combined", "Several tools in one answer", ["Q9", "Q10"]),
    ("Limits", "Questions the data cannot answer, so the agent says so", ["Q11", "Q12", "Q13", "Q14"]),
]

USAGE_LABELS = [("prompt_tokens", "prompt"), ("completion_tokens", "completion"),
                ("reasoning_tokens", "reasoning"), ("total_tokens", "total")]


@dataclass
class Turn:
    """One chat message as shown on the page."""

    role: str                                   # "user" or "assistant"
    content: str
    evidence: list[ToolResult] = field(default_factory=list)
    steps: int = 0
    usage: dict[str, int] = field(default_factory=dict)
    error: bool = False                         # the call failed; content is the error text


def example_questions() -> list[dict[str, str]]:
    """Sidebar examples: id and question text from the demo set (`app.demo.QUESTIONS`)."""
    return [{"id": q["id"], "question": q["question"]} for q in QUESTIONS]


def example_groups() -> list[dict[str, Any]]:
    """Example questions grouped for the sidebar: heading, caption and questions (id, text)."""
    by_id = {q["id"]: q for q in example_questions()}
    return [{"title": title, "caption": caption, "questions": [by_id[i] for i in ids]}
            for title, caption, ids in EXAMPLE_GROUPS]


def history_limit(settings: dict[str, Any]) -> int:
    """How many earlier messages to send as history (settings.agent.CHAT_HISTORY_MESSAGES)."""
    return max(0, int(settings["agent"]["CHAT_HISTORY_MESSAGES"]))


def history_for_agent(turns: list[Turn], limit: int) -> list[dict[str, str]]:
    """Earlier turns as `Agent.ask` history: plain text, failed exchanges left out, last `limit`.

    A user message whose answer failed is dropped together with the error, so the model does
    not see an unanswered question. The result starts with a user message.
    """
    messages: list[dict[str, str]] = []
    i = 0
    while i < len(turns):
        turn = turns[i]
        nxt = turns[i + 1] if i + 1 < len(turns) else None
        if turn.role == "user" and nxt is not None and nxt.role == "assistant":
            if not nxt.error:
                messages += [{"role": "user", "content": turn.content},
                             {"role": "assistant", "content": nxt.content}]
            i += 2
        else:
            i += 1  # unpaired message (e.g. a question still being answered): skip it
    if limit <= 0:
        return []
    messages = messages[-limit:]
    while messages and messages[0]["role"] != "user":
        messages = messages[1:]
    return messages


def answer_turn(answer: Any) -> Turn:
    """Assistant turn from an `AgentAnswer`."""
    return Turn("assistant", answer.text, list(answer.evidence), int(answer.steps), dict(answer.usage))


def error_turn(exc: BaseException) -> Turn:
    """Assistant turn for a failed `ask()` call."""
    return Turn("assistant", f"The agent failed: {type(exc).__name__}: {exc}", error=True)


def total_ru(evidence: list[ToolResult]) -> float:
    """Sum of request charges over the tool calls of one answer."""
    return float(sum(item.ru for item in evidence))


def summary_caption(turn: Turn) -> str:
    """One line under an answer: tool calls, total RU, model calls and token usage."""
    parts = [f"{len(turn.evidence)} tool call{'s' if len(turn.evidence) != 1 else ''}",
             f"{total_ru(turn.evidence):.1f} RU total",
             f"{turn.steps} model call{'s' if turn.steps != 1 else ''}"]
    tokens = [f"{label} {turn.usage[key]:,}" for key, label in USAGE_LABELS if key in turn.usage]
    if tokens:
        parts.append("tokens: " + ", ".join(tokens))
    return " · ".join(parts)


def ask_agent(settings: dict[str, Any], backends: Any, question: str, turns: list[Turn]) -> Turn:
    """Ask the agent with the earlier turns as history; any exception becomes an error turn."""
    from app import agent  # looked up at call time so tests can patch app.agent.Agent

    history = history_for_agent(turns, history_limit(settings))
    try:
        return answer_turn(agent.Agent(settings, backends).ask(question, history=history))
    except Exception as exc:  # shown on the page; the chat history is kept
        return error_turn(exc)
