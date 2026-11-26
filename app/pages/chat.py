"""Agent chat page: questions to `app.agent.Agent` with an evidence panel under every answer."""

from __future__ import annotations

import streamlit as st

from app.state import get_backends, get_settings, sample_banner, show_tool_result
from app.views.chat_data import Turn, ask_agent, example_groups, summary_caption

TURNS_KEY = "chat_turns"
PENDING_KEY = "chat_pending_question"


def _turns() -> list[Turn]:
    return st.session_state.setdefault(TURNS_KEY, [])


def _sidebar(configured: bool) -> None:
    """Example questions in groups (disabled without Azure OpenAI, like the chat input) and Clear chat."""
    st.sidebar.subheader("Example questions")
    for group in example_groups():
        st.sidebar.markdown(f"**{group['title']}**")
        st.sidebar.caption(group["caption"])
        for item in group["questions"]:
            if st.sidebar.button(item["question"], key=f"example_{item['id']}", width="stretch",
                                 disabled=not configured):
                st.session_state[PENDING_KEY] = item["question"]
    if st.sidebar.button("Clear chat", key="clear_chat", type="primary"):
        st.session_state[TURNS_KEY] = []
        st.session_state.pop(PENDING_KEY, None)


def _render_turn(turn: Turn) -> None:
    with st.chat_message(turn.role):
        if turn.error:
            st.error(turn.content)
            return
        st.markdown(turn.content)
        if turn.role == "assistant":
            st.caption(summary_caption(turn))
            for result in turn.evidence:
                show_tool_result(result)


def main() -> None:
    st.title("Agent chat")
    backends = get_backends()
    configured = backends.openai is not None
    _sidebar(configured)
    sample_banner(backends.trends_are_fixture)
    if backends.trends_are_fixture:
        st.caption("Trend numbers in answers come from the sample fixture, not the real postings.")
    if not configured:
        st.info("Azure OpenAI is not configured: set the AZURE_OPENAI_* keys in .env "
                "(docs/azure.md section 4) and restart the app.")

    turns = _turns()
    for turn in turns:
        _render_turn(turn)

    typed = st.chat_input("Ask about AI skill demand in software-engineering postings",
                          disabled=not configured)
    question = typed or st.session_state.pop(PENDING_KEY, None)
    if not question or not configured:
        return
    user = Turn("user", question)
    _render_turn(user)
    with st.spinner("The agent is looking it up..."):
        answer = ask_agent(get_settings(), backends, question, turns)
    turns += [user, answer]
    _render_turn(answer)


main()
