"""Streamlit entry point: `streamlit run app/main.py`, then open http://localhost:8501."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# `streamlit run app/main.py` puts app/ on sys.path, not the repo root; the pages import app.*, etl.*.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="Hiring in the Agentic AI Era", layout="wide")

from app.state import live_trends_toggle  # noqa: E402  (needs the repo root on sys.path)


PAGES = [
    st.Page("pages/dashboard.py", title="Trend dashboard", default=True),
    st.Page("pages/search.py", title="Job search"),
    st.Page("pages/chat.py", title="Agent chat"),
    st.Page("pages/skill_graph.py", title="Skill graph"),
]

page = st.navigation(PAGES)
live_trends_toggle()
page.run()
