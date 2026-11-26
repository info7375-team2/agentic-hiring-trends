"""Pure logic of the Skill graph page (app/pages/skill_graph.py), testable without Streamlit.

- Graph source for the Communities tab: the contract files `graph_vertices.parquet` /
  `graph_edges.parquet` in `paths.exchange_dir` (docs/data_contract.md) when present, otherwise
  the hand-written sample `tests/fixtures/graph_sample.json` (same columns).
- Tables and altair charts for the three Gremlin tools of `graph.queries` and for the
  communities of `graph.analytics`.
- A co-occurrence network drawing: networkx spring_layout positions rendered with altair.
- Menus for the skill and category inputs, with aliases in the labels so typing "k8s" finds Kubernetes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import altair as alt
import networkx as nx
import pandas as pd

from ai_services.tool_result import ToolResult
from app import names
from app.views import dashboard_data
from etl.common import PROJECT_ROOT, project_path
from graph import analytics

SAMPLE_GRAPH = PROJECT_ROOT / "tests" / "fixtures" / "graph_sample.json"
VERTICES_FILE = "graph_vertices.parquet"
EDGES_FILE = "graph_edges.parquet"
NO_DATA = ("No data loaded yet: the graph returned no rows for this query. "
           "The skill graph is filled by the graph load (`python -m graph.load`).")
SAMPLE_RESOLUTION = 1.0  # the hand-made sample shows its 2024 split and 2026 merge at this resolution
DEFAULT_MAX_EDGES = 300  # strongest co-occurrence pairs drawn in the network chart

# Value column and axis title of each tool's bar chart.
BAR_VALUES = {
    "skills_for_role": ("job_count", "Postings requiring the skill"),
    "co_occurring_skills": ("lift", "Lift (co-occurrence vs chance)"),
    "bridge_skills": ("score", "Target skills reached in the category"),
}


# ---------------------------------------------------------------- graph sources

def load_sample_graph(path: Path = SAMPLE_GRAPH) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Vertices and edges of the hand-written sample graph."""
    with Path(path).open(encoding="utf-8") as f:
        data = json.load(f)
    return pd.DataFrame(data["vertices"]), pd.DataFrame(data["edges"])


def exchange_graph_paths(settings: dict[str, Any]) -> tuple[Path, Path]:
    """Paths of the contract graph files under `paths.exchange_dir`."""
    exchange = project_path(settings["paths"]["exchange_dir"])
    return exchange / VERTICES_FILE, exchange / EDGES_FILE


def load_exchange_graph(settings: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """The real graph files, or None while either is missing."""
    vertices, edges = exchange_graph_paths(settings)
    if not (vertices.exists() and edges.exists()):
        return None
    return pd.read_parquet(vertices), pd.read_parquet(edges)


def skill_names(vertices: pd.DataFrame) -> dict[str, str]:
    """Skill id -> display name (the id itself when the name is missing)."""
    skills = vertices[vertices["label"] == "Skill"]
    return {i: (n if isinstance(n, str) and n else i) for i, n in zip(skills["id"], skills["name"])}


def name_menu(kind: str) -> dict[str, str]:
    """Id -> menu label for the graph's skills (`kind="skill"`) or categories (`"category"`), sorted
    by name. Labels carry the aliases `app.names` resolves ("Kubernetes · k8s"), so the menu's
    type-to-filter finds them. Trend-only categories ("Any AI skill") have no graph vertex and are
    left out."""
    prefix, title = {"skill": (names.SKILL_PREFIX, "Skill: "), "category": (names.CATEGORY_PREFIX, "Category: ")}[kind]
    labels = {sid: label.removeprefix(title)
              for sid, label in dashboard_data.subject_labels(names.load_taxonomy()).items()
              if sid.startswith(prefix) and sid.removeprefix(prefix) not in names.TREND_CATEGORIES}
    menu = dashboard_data.menu_labels(labels, dashboard_data.subject_aliases())
    return dict(sorted(menu.items(), key=lambda item: item[1].lower()))


def sample_settings(settings: dict[str, Any]) -> dict[str, Any]:
    """Settings for the sample graph: `SAMPLE_RESOLUTION` instead of the real graph's, which would
    split the 15-skill sample into one-skill communities."""
    return {**settings, "graph": {**(settings.get("graph") or {}), "LOUVAIN_RESOLUTION": SAMPLE_RESOLUTION}}


def compute_metrics(vertices: pd.DataFrame, edges: pd.DataFrame, settings: dict[str, Any]) -> pd.DataFrame:
    """`graph.analytics.skill_metrics` with the seed and resolution from settings."""
    seed, resolution = analytics.graph_settings(settings)
    return analytics.skill_metrics(vertices, edges, seed=seed, resolution=resolution)


# ---------------------------------------------------------------- query inputs and results

def clamp_top_n(value: int, settings: dict[str, Any]) -> int:
    """Top-n bounded to 1 .. agent.GRAPH_MAX_N, as the tools themselves do."""
    return max(1, min(int(value), int(settings["agent"]["GRAPH_MAX_N"])))


def is_empty(result: ToolResult) -> bool:
    return not result.rows


def _targets_text(targets: list[dict[str, Any]] | None) -> str:
    return ", ".join(f"{t.get('name') or t.get('skill_id')} ({t.get('lift')})" for t in targets or [])


def result_frame(result: ToolResult) -> pd.DataFrame:
    """Rows of a graph tool as a table; bridge example targets are flattened to text."""
    frame = pd.DataFrame(result.rows)
    if "example_targets" in frame.columns:
        frame["example_targets"] = frame["example_targets"].map(_targets_text)
    if "name" in frame.columns and "skill_id" in frame.columns:
        frame["name"] = frame["name"].fillna(frame["skill_id"])
    return frame


def bar_chart(result: ToolResult) -> alt.Chart | None:
    """Horizontal bar chart of a graph tool's rows (largest first), AI skills highlighted."""
    if is_empty(result) or result.tool not in BAR_VALUES:
        return None
    value, title = BAR_VALUES[result.tool]
    frame = result_frame(result)
    frame["skill_type"] = frame["is_ai_skill"].map({True: "AI skill", False: "Other skill"})
    return alt.Chart(frame).mark_bar().encode(
        x=alt.X(f"{value}:Q", title=title),
        y=alt.Y("name:N", sort="-x", title=None),
        color=alt.Color("skill_type:N", title=None,
                        scale=alt.Scale(domain=["AI skill", "Other skill"], range=["#d95f02", "#7570b3"])),
        tooltip=[c for c in ["name", "skill_id", value, "count", "lift", "path_lift"] if c in frame.columns],
    ).properties(height=max(120, 24 * len(frame)))


# ---------------------------------------------------------------- communities

def periods(metrics: pd.DataFrame) -> list[str]:
    return sorted(metrics["period"].astype(str).unique())


def community_table(metrics: pd.DataFrame, period: str, names: dict[str, str]) -> pd.DataFrame:
    """One row per community of a year: label (its most central skill), size, members, AI share."""
    rows = metrics[(metrics["period"] == period) & metrics["community"].notna()]
    out = []
    for label, group in rows.groupby("community"):
        group = group.sort_values(["centrality", "skill_id"], ascending=[False, True])
        ai = group["is_ai_skill"].astype(bool)
        out.append({
            "community": names.get(label, label),
            "size": len(group),
            "ai_skills": int(ai.sum()),
            "ai_share": round(float(ai.mean()), 2),
            "members": ", ".join(names.get(s, s) for s in group["skill_id"]),
        })
    columns = ["community", "size", "ai_skills", "ai_share", "members"]
    return pd.DataFrame(out, columns=columns).sort_values(["size", "community"], ascending=[False, True],
                                                         ignore_index=True)


def shift_frame(shift: dict[str, Any], names: dict[str, str]) -> pd.DataFrame:
    """`community_shift` as a two-column table (year a vs year b) with display names."""
    def label(value: str | None) -> str:
        return names.get(value, value) if value else "no community"

    def listed(ids: list[str]) -> str:
        return ", ".join(names.get(s, s) for s in ids) or "-"

    return pd.DataFrame([
        {"": "community", shift["year_a"]: label(shift["community_a"]), shift["year_b"]: label(shift["community_b"])},
        {"": "members", shift["year_a"]: listed(shift["members_a"]), shift["year_b"]: listed(shift["members_b"])},
    ]).set_index("")


# ---------------------------------------------------------------- network drawing

def network_frames(vertices: pd.DataFrame, edges: pd.DataFrame, metrics: pd.DataFrame, period: str, *,
                   seed: int = analytics.DEFAULT_SEED,
                   max_edges: int = DEFAULT_MAX_EDGES) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Node and edge tables with spring-layout positions for one year's co-occurrence graph.

    Only the `max_edges` pairs with the most shared postings are drawn, and only skills on those
    pairs; positions are deterministic for a given seed.
    """
    names = skill_names(vertices)
    graph = analytics.period_graph(list(names), edges, period)
    strongest = sorted(graph.edges(data="count"), key=lambda e: (-e[2], e[0], e[1]))[:max_edges]
    drawn = nx.Graph()
    drawn.add_weighted_edges_from(strongest, weight="count")
    node_cols = ["skill_id", "name", "x", "y", "community", "is_ai_skill", "centrality"]
    edge_cols = ["source", "target", "count", "x", "y", "x2", "y2"]
    if drawn.number_of_nodes() == 0:
        return pd.DataFrame(columns=node_cols), pd.DataFrame(columns=edge_cols)
    pos = nx.spring_layout(drawn, weight="count", seed=seed)
    year = metrics[metrics["period"] == period].set_index("skill_id")
    nodes = pd.DataFrame([{
        "skill_id": n, "name": names.get(n, n), "x": float(pos[n][0]), "y": float(pos[n][1]),
        "community": names.get(year.at[n, "community"], year.at[n, "community"]) if n in year.index else None,
        "is_ai_skill": bool(year.at[n, "is_ai_skill"]) if n in year.index else False,
        "centrality": float(year.at[n, "centrality"]) if n in year.index else 0.0,
    } for n in sorted(drawn.nodes)], columns=node_cols)
    lines = pd.DataFrame([{
        "source": a, "target": b, "count": w, "x": float(pos[a][0]), "y": float(pos[a][1]),
        "x2": float(pos[b][0]), "y2": float(pos[b][1]),
    } for a, b, w in strongest], columns=edge_cols)
    return nodes, lines


def network_chart(nodes: pd.DataFrame, lines: pd.DataFrame) -> alt.LayerChart:
    """Edges as grey lines (width by shared postings), nodes coloured by community, AI skills as diamonds."""
    hidden = alt.Axis(title=None, labels=False, ticks=False, grid=False, domain=False)
    edge_layer = alt.Chart(lines).mark_rule(color="#999999", opacity=0.4).encode(
        x=alt.X("x:Q", axis=hidden), y=alt.Y("y:Q", axis=hidden), x2="x2:Q", y2="y2:Q",
        strokeWidth=alt.StrokeWidth("count:Q", legend=None, scale=alt.Scale(range=[0.5, 4])),
        tooltip=["source", "target", "count"],
    )
    node_frame = nodes.assign(skill_type=nodes["is_ai_skill"].map({True: "AI skill", False: "Other skill"}))
    base = alt.Chart(node_frame).encode(x=alt.X("x:Q", axis=hidden), y=alt.Y("y:Q", axis=hidden))
    node_layer = base.mark_point(filled=True, size=220, opacity=0.9).encode(
        color=alt.Color("community:N", title="Community"),
        shape=alt.Shape("skill_type:N", title=None,
                        scale=alt.Scale(domain=["AI skill", "Other skill"], range=["diamond", "circle"])),
        tooltip=["name", "skill_id", "community", "skill_type", alt.Tooltip("centrality:Q", format=".2f")],
    )
    labels = base.mark_text(dy=-14, fontSize=11).encode(text="name:N")
    return (edge_layer + node_layer + labels).properties(height=520)
