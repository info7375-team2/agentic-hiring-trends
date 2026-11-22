"""Job search page: hybrid search over `jobs`, or a keyword stand-in over hand-written sample jobs."""

from __future__ import annotations

from typing import Any

import streamlit as st

from ai_services.search import SNIPPET_CHARS, hybrid_search
from ai_services.tool_result import ToolResult
from ai_services.vocab import role_families, seniority_levels
from app.state import get_backends, get_settings, keep, kept, kept_index, sample_banner, show_tool_result
from app.views.search_data import (REMOTE_CHOICES, card_caption, load_sample_jobs, remote_value,
                                   results_table, sample_search, top_k_bounds)

SAMPLE_MODE = "Sample jobs"
LIVE_MODE = "Live jobs container"
ANY = "Any"

# Kept session values (app.state.keep): they survive page switches, unlike widget state.
MODE_KEY = "search_mode"
TABLE_VIEW_KEY = "search_table_view"
FORM_KEY = "search_form"            # last submitted form fields
ARGS_KEY = "search_args"            # hybrid_search arguments of the last submit with a query
SUBMIT_COUNT_KEY = "search_submits"
OUTCOME_KEY = "search_outcome"      # {"request", "result", "notice"} of the last search


@st.cache_data
def _sample_docs() -> list[dict[str, Any]]:
    return load_sample_jobs()


def _form_value(name: str, default: Any) -> Any:
    """Last submitted value of one form field, so the form is refilled after a page switch."""
    return kept(FORM_KEY, {}).get(name, default)


def _controls(settings: dict[str, Any]) -> dict[str, Any] | None:
    """Search form; the hybrid_search arguments of the last submit with a query, or None."""
    default_k, max_k = top_k_bounds(settings)
    roles, levels, remotes = [ANY, *role_families(settings)], [ANY, *seniority_levels()], list(REMOTE_CHOICES)
    with st.form("job_search"):
        query = st.text_input("Search", value=_form_value("query", ""), key="search_query",
                              placeholder="e.g. LLM agent engineer with Python and MCP")
        c1, c2, c3 = st.columns(3)
        role = c1.selectbox("Role family", roles, index=_option_index(roles, _form_value("role", ANY)),
                            key="search_role")
        seniority = c2.selectbox("Seniority", levels, index=_option_index(levels, _form_value("seniority", ANY)),
                                 key="search_seniority")
        remote = c3.selectbox("Remote", remotes, index=_option_index(remotes, _form_value("remote", ANY)),
                              key="search_remote")
        c4, c5 = st.columns(2)
        top_k = c4.slider("Results", 1, max_k, min(max(int(_form_value("top_k", default_k)), 1), max_k),
                          key="search_top_k")
        active_only = c5.checkbox("Active postings only", value=bool(_form_value("active_only", True)),
                                  key="search_active")
        submitted = st.form_submit_button("Search")
    if not submitted:
        return kept(ARGS_KEY)
    keep(FORM_KEY, {"query": query, "role": role, "seniority": seniority, "remote": remote,
                    "top_k": top_k, "active_only": active_only})
    if not query.strip():
        st.warning("Enter a search query.")
        return keep(ARGS_KEY, None)
    keep(SUBMIT_COUNT_KEY, kept(SUBMIT_COUNT_KEY, 0) + 1)  # a new submit always searches again
    return keep(ARGS_KEY, {"query": query, "role_family": None if role == ANY else role,
                           "seniority": None if seniority == ANY else seniority, "remote": remote_value(remote),
                           "active_only": active_only, "top_k": top_k})


def _option_index(options: list[str], value: str) -> int:
    return options.index(value) if value in options else 0


def _run(mode: str, settings: dict[str, Any], args: dict[str, Any]) -> dict[str, Any]:
    """Search in the chosen mode: {"result": ToolResult | None, "notice": (level, text) | None}.

    The live mode gives a notice instead of a result when its backend is missing or fails.
    """
    if mode == SAMPLE_MODE:
        return {"result": sample_search(_sample_docs(), settings, **args), "notice": None}
    backends = get_backends()
    if backends.jobs is None or backends.openai is None:
        return {"result": None, "notice": (
            "info", "The `jobs` container or Azure OpenAI is not loaded yet (the container is filled in S7). "
                    f"Switch to “{SAMPLE_MODE}” in the sidebar to try the page.")}
    try:
        return {"result": hybrid_search(backends.jobs, backends.openai, settings, **args), "notice": None}
    except Exception as exc:  # container absent or empty before S7, network or auth errors
        return {"result": None, "notice": ("warning", f"Live search failed: {exc}")}


def _search(mode: str, settings: dict[str, Any], args: dict[str, Any]) -> dict[str, Any]:
    """The kept outcome for (mode, args, submit); searches only on a new submit or changed mode or args.

    Other reruns (table view, the trend toggle) render the kept result, so a live search does not
    pay for a new query embedding and RU each time.
    """
    request = {"mode": mode, "args": args, "submit": kept(SUBMIT_COUNT_KEY, 0)}
    outcome = kept(OUTCOME_KEY)
    if outcome is None or outcome["request"] != request:
        outcome = keep(OUTCOME_KEY, {"request": request, **_run(mode, settings, args)})
    return outcome


def _show_cards(rows: list[dict[str, Any]]) -> None:
    for rank, row in enumerate(rows, start=1):
        with st.container(border=True):
            title = row.get("title") or "(untitled)"
            url = row.get("apply_url")
            st.markdown(f"**[{title}]({url})**" if url else f"**{title}**")
            st.caption(card_caption(row, rank))
            snippet = row.get("description_snippet") or ""
            if snippet:
                st.write(snippet + ("…" if len(snippet) >= SNIPPET_CHARS else ""))


def _show_results(result: ToolResult) -> None:
    if result.note:
        st.caption(result.note)
    if not result.rows:
        st.info("No postings match this query and these filters. Try fewer filters or other keywords.")
    elif keep(TABLE_VIEW_KEY, st.toggle("Table view", value=bool(kept(TABLE_VIEW_KEY, False)),
                                        key=TABLE_VIEW_KEY)):
        st.dataframe(results_table(result.rows), hide_index=True, width="stretch",
                     column_config={"Link": st.column_config.LinkColumn("Link", display_text="Apply")})
    else:
        _show_cards(result.rows)
    show_tool_result(result, show_note=False)


def _mode() -> str:
    modes = [SAMPLE_MODE, LIVE_MODE]
    return keep(MODE_KEY, st.sidebar.radio(
        "Job data", modes, index=kept_index(MODE_KEY, modes), key=MODE_KEY,
        help="Live needs the `jobs` container (S7) and Azure OpenAI for the query embedding."))


def main() -> None:
    st.title("Job search")
    settings = get_settings()
    mode = _mode()
    sample_banner(mode == SAMPLE_MODE)
    args = _controls(settings)
    if args is None:
        st.caption("Enter a query and press Search. Duplicate postings are always hidden.")
        return
    outcome = _search(mode, settings, args)
    if outcome["notice"] is not None:
        level, text = outcome["notice"]
        (st.info if level == "info" else st.warning)(text)
    if outcome["result"] is not None:
        _show_results(outcome["result"])


main()
