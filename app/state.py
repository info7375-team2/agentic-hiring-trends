"""Shared state for the Streamlit pages: settings, backends and the data-mode switch.

Every page goes through this module, so switching from the samples to the real containers
(after S6 / S7 and the graph load) is one sidebar toggle, not a code change.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Any

import streamlit as st

from app.agent import Backends
from etl.common import load_settings

logger = logging.getLogger(__name__)

LIVE_TRENDS_KEY = "live_trends"
SAMPLE_LABEL = "Sample data (hand-written, not real numbers)"
# Prefix of the non-widget session keys that keep a page's choices when the user switches pages
# (Streamlit drops the state of widgets that are not drawn in a run).
KEPT_PREFIX = "kept_"


@st.cache_resource
def get_settings() -> dict[str, Any]:
    """Settings from config/settings.yaml, loaded once per server process."""
    return load_settings()


@st.cache_resource(show_spinner=False)
def _base_backends() -> Backends:
    """Azure OpenAI, jobs and Gremlin clients from .env plus the trend fixture, built once per process.

    A client that cannot be built is None and its page shows a notice.
    """
    return Backends.from_settings(get_settings(), use_fixture_trends=True)


def _live_container(settings: dict[str, Any], name: str) -> Any:
    """One NoSQL container client, or None (logged) when it cannot be built."""
    try:
        from ai_services.cosmos import get_container
        return get_container(settings, name)
    except Exception as exc:  # missing env vars, package or network: the page shows a notice
        logger.warning("%s container not available: %s", name, exc)
        return None


@st.cache_resource(show_spinner=False)
def _live_trend_containers() -> tuple[Any, Any]:
    """(skill_trends, category_trends) container clients for live trend data, built once per process."""
    settings = get_settings()
    agent = settings["agent"]
    return (_live_container(settings, agent["SKILL_TRENDS_CONTAINER"]),
            _live_container(settings, agent["CATEGORY_TRENDS_CONTAINER"]))


def _backends(live_trends: bool) -> Backends:
    """The shared clients with the trend containers of the data mode (fixture or live)."""
    base = _base_backends()
    if not live_trends:
        return base
    skill_trends, category_trends = _live_trend_containers()
    return dataclasses.replace(base, skill_trends=skill_trends, category_trends=category_trends,
                               trends_are_fixture=False)


@st.cache_data(ttl=3600, show_spinner=False)
def latest_trend_month(_category_trends: Any) -> str | None:
    """Latest month in the live `category_trends`, cached for an hour (one live container per process)."""
    from app.views.dashboard_data import latest_month
    return latest_month(_category_trends)


def live_trends_toggle() -> None:
    """Sidebar toggle for real trend containers (after S7) or the sample; drawn once in app/main.py."""
    st.sidebar.toggle("Live trend data (after S7)", value=False, key=LIVE_TRENDS_KEY,
                      help="Off: the hand-written sample tests/fixtures/trends_sample.json.")


def live_trends() -> bool:
    """Current data mode; False when the toggle has not been drawn (a page run on its own)."""
    return bool(st.session_state.get(LIVE_TRENDS_KEY, False))


def get_backends() -> Backends:
    """Backends for the current data mode."""
    return _backends(live_trends())


def kept(name: str, default: Any = None) -> Any:
    """A value saved with `keep`; it survives page switches, unlike widget state."""
    return st.session_state.get(KEPT_PREFIX + name, default)


def keep(name: str, value: Any) -> Any:
    """Save a value under a non-widget session key (see `kept`) and return it."""
    st.session_state[KEPT_PREFIX + name] = value
    return value


def kept_index(name: str, options: list[Any], default: int = 0) -> int:
    """Index of the kept value in `options`, to seed a radio or selectbox; `default` when absent."""
    value = kept(name)
    return options.index(value) if value in options else default


def sample_banner(is_sample: bool) -> None:
    """One consistent notice whenever a page shows sample data."""
    if is_sample:
        st.info(SAMPLE_LABEL, icon="ℹ️")


def show_tool_result(result: Any, *, expanded: bool = False, show_note: bool = True) -> None:
    """Evidence block for one ToolResult: query, parameters, RU and note (as in the agent's evidence).

    Pages that already show the note above their results pass show_note=False.
    """
    with st.expander(f"Evidence: {result.tool} · {result.ru:.1f} RU · {len(result.rows)} rows", expanded=expanded):
        if show_note and result.note:
            st.caption(result.note)
        st.code(result.query, language="sql" if result.tool in {"hybrid_search", "skill_trend"} else "groovy")
        st.json(result.params, expanded=False)
