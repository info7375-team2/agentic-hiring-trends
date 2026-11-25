"""Trend dashboard: prevalence of skills and categories over time, with Wilson 95% bands.

Thin page script: controls, one `skill_trend` call per subject (app/views/dashboard_data.py),
a chart, the rows and one evidence block per call.
"""

from __future__ import annotations

import streamlit as st

from app import names
from app.state import get_backends, get_settings, latest_trend_month, sample_banner, show_tool_result
from app.views import dashboard_data as dd

st.title("Trend dashboard")
st.caption("Share of US software-engineering postings that ask for a skill or skill category, per period.")

settings = get_settings()
backends = get_backends()
sample_banner(backends.trends_are_fixture)

if backends.skill_trends is None or backends.category_trends is None:
    st.info("Trend data is not loaded yet: the trend containers are not available. "
            "Turn off 'Live trend data' in the sidebar to see the sample.")
    st.stop()

labels = dd.subject_labels(names.load_taxonomy())
known = list(labels)
in_sample = dd.fixture_subjects(backends.skill_trends) if backends.trends_are_fixture else None

# ---------------------------------------------------------------- controls

SUBJECTS_KEY = "dashboard_subjects"
TYPED_ERRORS_KEY = "dashboard_subject_errors"
menu = dd.menu_labels(labels, dd.subject_aliases())
if SUBJECTS_KEY not in st.session_state:
    st.session_state[SUBJECTS_KEY] = dd.default_subjects(known, in_sample)


def _resolve_typed() -> None:
    """A name typed into the menu and committed with Enter becomes its subject id (or a warning)."""
    ids, errors = dd.resolve_typed(st.session_state[SUBJECTS_KEY], labels)
    st.session_state[SUBJECTS_KEY] = ids
    st.session_state[TYPED_ERRORS_KEY] = errors


subjects = st.multiselect("Skills and categories", known, key=SUBJECTS_KEY, format_func=lambda s: menu.get(s, s),
                          accept_new_options=True, on_change=_resolve_typed,
                          placeholder="Type a name or alias, e.g. RAG, k8s, any AI",
                          help="Typing filters by name and alias (k8s finds Kubernetes). A name that is not "
                               "listed can be added with Enter: it is looked up like the agent's names, and "
                               "an unknown one shows close matches. Prefix 'cat:' for a category.")
for message in st.session_state.pop(TYPED_ERRORS_KEY, []):
    st.warning(message)
subjects = dd.resolve_typed(subjects, labels)[0]
if in_sample:
    st.caption("In the sample: " + ", ".join(dd.subject_label(s, labels) for s in in_sample))

col_period, col_segment = st.columns(2)
period_type = col_period.radio("Period", ["month", "year"], horizontal=True, format_func=str.capitalize)
segment = col_segment.selectbox("Segment", dd.segment_options(settings), format_func=dd.segment_label)

# Live: months end at the latest month in the data (it lags the calendar when the pipeline does).
latest = None if backends.trends_are_fixture else latest_trend_month(backends.category_trends)
options = dd.period_options(settings, period_type, latest=latest)
since, until = st.select_slider("Period range", options=options,
                                value=dd.default_range(settings, period_type, latest=latest),
                                key=f"range_{period_type}",
                                help="Months run from the start of the monthly series to the latest month in the "
                                     "data (sample: the latest complete month); partial months are drawn as "
                                     "hollow points.")

if not subjects:
    st.info("Pick at least one skill or category.")
    st.stop()

# ---------------------------------------------------------------- results

trends = dd.fetch_trends(backends.skill_trends, backends.category_trends, settings, subjects, labels,
                         period_type=period_type, since=since, until=until, segment=segment)
for trend in trends:
    if trend.error:
        st.error(f"{trend.label}: {trend.error}")

frame = dd.trends_frame(trends, settings)
empty = dd.empty_subjects(trends)
if empty:
    st.info("No reportable periods for: " + ", ".join(empty) + ". See the evidence below.")

if frame.empty:
    st.info("Nothing to chart for this selection.")
else:
    st.altair_chart(dd.trend_chart(frame, period_type), width="stretch")
    st.caption("Line: prevalence_pct. Band: Wilson "
               f"{round(100 * float(settings['thresholds']['confidence_interval']['level']))}% interval. "
               f"Periods under {settings['thresholds']['min_prevalence_denominator']} postings are left out.")
    partial = dd.coverage_caption(frame)
    if partial:
        st.caption(partial)
    st.dataframe(frame, hide_index=True, width="stretch")

st.subheader("Evidence")
for trend in trends:
    if trend.result is not None:
        st.markdown(f"**{trend.label}**")
        if trend.result.note:
            st.caption(trend.result.note)
        show_tool_result(trend.result, show_note=False)
