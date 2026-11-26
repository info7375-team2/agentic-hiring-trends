"""Skill graph page: the three Gremlin tools of `graph.queries` and the communities of `graph.analytics`.

Sidebar "Sample graph" shows the communities of the hand-written sample graph; "Live graph"
runs the traversals against Cosmos Gremlin and computes communities from the contract files in
`data/exchange` (or the sample, labelled, while those files are missing). Logic lives in
`app.views.graph_data`; this script only lays out widgets.
"""

from __future__ import annotations

from typing import Any, Callable

import pandas as pd
import streamlit as st

from ai_services import vocab
from ai_services.tool_result import ToolResult
from app.names import NameResolutionError, resolve_category, resolve_role, resolve_seniority, resolve_skill
from app.state import get_backends, get_settings, keep, kept, kept_index, sample_banner, show_tool_result
from app.views import graph_data
from graph import analytics, queries

SAMPLE, LIVE = "Sample graph", "Live graph"
ALL_LEVELS = "All levels"
MODE_KEY = "graph_mode"  # kept (app.state.keep) so the source survives page switches


def _inputs_key(tab: str) -> str:
    """Kept name of one query tab's last submitted inputs; the tab's result is kept as graph_result_<tab>."""
    return f"graph_inputs_{tab}"


def _last(tab: str, name: str, default: Any) -> Any:
    """Last submitted value of one input of a query tab, so its form is refilled after a page switch."""
    return kept(_inputs_key(tab), {}).get(name, default)


def _index(options: list[Any], value: Any, default: int = 0) -> int:
    return options.index(value) if value in options else default


NAME_HELP = ("Type to filter; aliases work too, e.g. 'k8s'. A name that is not in the list "
             "is matched when you press Run.")


def _name_menu(container: Any, label: str, kind: str, tab: str, name: str, default: str, key: str) -> str:
    """Skill or category menu with type-to-filter on names and aliases (`graph_data.name_menu`).

    Returns an id, or text typed and committed with Enter, which the tab resolves on Run (so an
    unknown name shows its close matches). The last submitted value is selected again.
    """
    menu = graph_data.name_menu(kind)
    resolve = resolve_skill if kind == "skill" else resolve_category
    try:
        chosen = resolve(_last(tab, name, default))
    except NameResolutionError:
        chosen = resolve(default)
    options = list(menu)
    return container.selectbox(label, options, index=_index(options, chosen), key=key,
                               format_func=lambda sid: menu.get(sid, sid), accept_new_options=True, help=NAME_HELP)


# ---------------------------------------------------------------- data (cached)

@st.cache_data(show_spinner=False)
def _sample_graph() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    vertices, edges = graph_data.load_sample_graph()
    return vertices, edges, graph_data.compute_metrics(vertices, edges, graph_data.sample_settings(get_settings()))


@st.cache_data(show_spinner="Computing communities ...")
def _exchange_graph(mtimes: tuple[float, float]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | None:
    """Real graph files; `mtimes` is unused in the body but hashed into the cache key, so a new export
    is picked up (st.cache_data does not hash arguments whose name starts with an underscore)."""
    loaded = graph_data.load_exchange_graph(get_settings())
    if loaded is None:
        return None
    vertices, edges = loaded
    return vertices, edges, graph_data.compute_metrics(vertices, edges, get_settings())


def _graph_source(mode: str) -> tuple[tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame], bool]:
    """(vertices, edges, metrics) and whether they are the sample."""
    if mode == LIVE:
        paths = graph_data.exchange_graph_paths(get_settings())
        if all(p.exists() for p in paths):
            real = _exchange_graph(tuple(p.stat().st_mtime for p in paths))
            if real is not None:
                return real, False
        st.caption(f"Graph files not found in `{paths[0].parent}`; showing the sample graph instead.")
    return _sample_graph(), True


# ---------------------------------------------------------------- query tabs

def _run_tool(key: str, call: Callable[[], ToolResult]) -> None:
    """Run one tool on submit and keep its result in the session, showing errors plainly."""
    try:
        st.session_state[key] = call()
    except NameResolutionError as exc:
        st.session_state.pop(key, None)
        st.error(str(exc))
    except ValueError as exc:
        st.session_state.pop(key, None)
        st.error(f"Invalid input: {exc}")
    except Exception as exc:  # network or Gremlin server errors: show them, do not crash the page
        st.session_state.pop(key, None)
        st.error(f"Gremlin query failed: {exc}")


def _show_result(key: str) -> None:
    result: ToolResult | None = st.session_state.get(key)
    if result is None:
        return
    if graph_data.is_empty(result):
        st.info(graph_data.NO_DATA)
    else:
        if result.note:
            st.caption(result.note)
        chart = graph_data.bar_chart(result)
        if chart is not None:
            st.altair_chart(chart, width="stretch")
        st.dataframe(graph_data.result_frame(result), hide_index=True, width="stretch")
    show_tool_result(result, show_note=False)


def _year_and_top_n(settings: dict[str, Any], key: str) -> tuple[str, int]:
    years = vocab.years(settings)
    left, right = st.columns(2)
    year = left.selectbox("Year", years, index=_index(years, _last(key, "year", None), len(years) - 1),
                          key=f"{key}_year")
    agent = settings["agent"]
    top_n = right.number_input("Top n", min_value=1, max_value=int(agent["GRAPH_MAX_N"]),
                               value=graph_data.clamp_top_n(_last(key, "top_n", int(agent["GRAPH_TOP_N"])), settings),
                               key=f"{key}_top_n")
    return year, graph_data.clamp_top_n(top_n, settings)


def _role_tab(gremlin: Any, settings: dict[str, Any]) -> None:
    st.caption("Role –REQUIRES→ Skill: the skills postings of one role family require.")
    with st.form("graph_role"):
        families = vocab.role_families(settings)
        role = st.selectbox("Role family", families, key="role_family_choice",
                            index=_index(families, _last("role", "role", "Backend")))
        levels = [ALL_LEVELS, *vocab.seniority_levels()]
        level = st.selectbox("Seniority", levels, index=_index(levels, _last("role", "level", ALL_LEVELS)),
                             key="role_level")
        ai_only = st.checkbox("AI skills only", value=bool(_last("role", "ai_only", False)), key="role_ai_only")
        year, top_n = _year_and_top_n(settings, "role")
        if st.form_submit_button("Run"):
            keep(_inputs_key("role"), {"role": role, "level": level, "ai_only": ai_only, "year": year, "top_n": top_n})
            _run_tool("graph_result_role", lambda: queries.skills_for_role(
                gremlin, settings, resolve_role(role), year=year,
                seniority=resolve_seniority(None if level == ALL_LEVELS else level), ai_only=ai_only, top_n=top_n))
    _show_result("graph_result_role")


def _co_tab(gremlin: Any, settings: dict[str, Any]) -> None:
    st.caption("Skill –CO_OCCURS_WITH– Skill: skills that appear in the same postings, by lift.")
    with st.form("graph_co"):
        skill = _name_menu(st, "Skill", "skill", "co", "skill", "Java", "co_skill")
        year, top_n = _year_and_top_n(settings, "co")
        if st.form_submit_button("Run"):
            keep(_inputs_key("co"), {"skill": skill, "year": year, "top_n": top_n})
            _run_tool("graph_result_co", lambda: queries.co_occurring_skills(
                gremlin, settings, resolve_skill(skill), year=year, top_n=top_n))
    _show_result("graph_result_co")


def _bridge_tab(gremlin: Any, settings: dict[str, Any]) -> None:
    st.caption("Skill → X → category: skills X that connect a skill to a category in two co-occurrence hops.")
    with st.form("graph_bridge"):
        left, right = st.columns(2)
        skill = _name_menu(left, "From skill", "skill", "bridge", "skill", "React", "bridge_skill")
        category = _name_menu(right, "To category", "category", "bridge", "category", "RAG", "bridge_category")
        year, top_n = _year_and_top_n(settings, "bridge")
        if st.form_submit_button("Run"):
            keep(_inputs_key("bridge"), {"skill": skill, "category": category, "year": year, "top_n": top_n})
            _run_tool("graph_result_bridge", lambda: queries.bridge_skills(
                gremlin, settings, resolve_skill(skill), resolve_category(category), year=year, top_n=top_n))
    _show_result("graph_result_bridge")


# ---------------------------------------------------------------- communities tab

def _shift_section(metrics: pd.DataFrame, names: dict[str, str], years: list[str]) -> None:
    st.subheader("Community shift of one skill")
    ai_skills = sorted(metrics.loc[metrics["is_ai_skill"], "skill_id"].unique()) or sorted(names)
    if not ai_skills or len(years) < 2:
        st.info("A community shift needs at least two years of co-occurrence data.")
        return
    cols = st.columns(3)
    default = ai_skills.index("skill:llm") if "skill:llm" in ai_skills else 0
    skill = cols[0].selectbox("Skill", ai_skills, index=default, format_func=lambda s: names.get(s, s))
    year_a = cols[1].selectbox("From year", years, index=0)
    year_b = cols[2].selectbox("To year", years, index=len(years) - 1)
    shift = analytics.community_shift(metrics, skill, year_a, year_b)
    st.table(graph_data.shift_frame(shift, names))
    joined = ", ".join(names.get(s, s) for s in shift["non_ai_joined"]) or "none"
    st.markdown(f"Non-AI skills that joined its community from {year_a} to {year_b}: **{joined}**")


def _communities_tab(mode: str, settings: dict[str, Any]) -> None:
    (vertices, edges, metrics), is_sample = _graph_source(mode)
    sample_banner(is_sample)
    years = graph_data.periods(metrics)
    if not years:
        st.info("No data loaded yet: the graph files have no CO_OCCURS_WITH rows.")
        return
    names = graph_data.skill_names(vertices)
    st.caption("Louvain communities on shared-posting counts per year (`graph.analytics`); each community "
               "is named after its most central skill.")
    year = st.selectbox("Year", years, index=len(years) - 1, key="communities_year")
    st.dataframe(graph_data.community_table(metrics, year, names), hide_index=True, width="stretch",
                 column_config={"ai_share": st.column_config.ProgressColumn("AI share", min_value=0, max_value=1)})
    max_edges = st.slider("Pairs drawn (strongest first)", 10, 1000, graph_data.DEFAULT_MAX_EDGES, step=10)
    seed, _ = analytics.graph_settings(settings)
    nodes, lines = graph_data.network_frames(vertices, edges, metrics, year, seed=seed, max_edges=max_edges)
    if nodes.empty:
        st.info(f"No co-occurrence pairs in {year}.")
    else:
        st.altair_chart(graph_data.network_chart(nodes, lines), width="stretch")
    _shift_section(metrics, names, years)


# ---------------------------------------------------------------- page

def main() -> None:
    settings = get_settings()
    modes = [SAMPLE, LIVE]
    mode = keep(MODE_KEY, st.sidebar.radio(
        "Graph source", modes, index=kept_index(MODE_KEY, modes), key=MODE_KEY,
        help="Sample: hand-written graph for the communities. Live: Cosmos Gremlin and "
             "the graph files in data/exchange."))
    st.title("Skill graph")
    role_tab, co_tab, bridge_tab, community_tab = st.tabs(
        ["Skills for a role", "Co-occurring skills", "Bridge skills", "Communities"])
    gremlin = get_backends().gremlin if mode == LIVE else None
    for tab, render in ((role_tab, _role_tab), (co_tab, _co_tab), (bridge_tab, _bridge_tab)):
        with tab:
            if mode == SAMPLE:
                st.info("The Gremlin queries run on the live graph: choose 'Live graph' in the sidebar.")
            elif gremlin is None:
                st.info("Gremlin graph not connected yet (check the GREMLIN_* keys in .env).")
            else:
                render(gremlin, settings)
    with community_tab:
        _communities_tab(mode, settings)


main()
