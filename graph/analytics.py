"""Skill communities and centrality per posting year (P2 section 10, docs/design.md section 5).

Cosmos Gremlin has no whole-graph algorithms, so NetworkX computes them locally from the
contract files (`graph_vertices.parquet`, `graph_edges.parquet`) and `graph.load --metrics`
writes the results back as Skill properties `community_<year>` and `centrality_<year>`.

Per period, an undirected graph is built from that period's CO_OCCURS_WITH rows, with every
Skill vertex as a node (skills without a pair that year are isolated):
- centrality: degree centrality, the share of other skills a skill is paired with ("how widely
  it is paired"); `weighted_degree` (sum of shared postings) is kept alongside it.
- community: Louvain (`networkx.community.louvain_communities`) with a fixed seed. The edge
  weight is `count` (shared postings), not `lift`: lift is largest for rare pairs that almost
  always appear together and is close to 1 for common skills, so lift weights would build
  communities around niche skills and cut popular ones like Python loose. Count measures how
  strongly two skills are tied in the job market, which is what modularity should group.
- Louvain community ids are arbitrary per run and year, so each community is labelled with the
  id of its most central member (`skill:python`), which makes years comparable. Isolated
  skills get no community.

Usage: python -m graph.analytics [--vertices PATH] [--edges PATH] [--out PATH]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd

from etl.common import load_settings, project_path, setup_logging
from shared.cosmos_ids import encode_cosmos_id

logger = logging.getLogger(__name__)

CO_OCCURS = "CO_OCCURS_WITH"
METRIC_COLUMNS = ["skill_id", "period", "community", "centrality", "degree", "weighted_degree",
                  "is_ai_skill", "community_size", "community_ai_share"]
DEFAULT_SEED = 42
DEFAULT_RESOLUTION = 1.0

# Property names carry the year, so they are formatted in (after a YYYY check); values are bindings.
WRITE_METRICS = "g.V().has('pk', vid).hasId(vid).property(single, 'centrality_{year}', centrality)"
SET_COMMUNITY = ".property(single, 'community_{year}', community)"
DROP_COMMUNITY = ".properties('community_{year}').drop()"


def _skills(vertices: pd.DataFrame) -> pd.DataFrame:
    skills = vertices[vertices["label"] == "Skill"][["id", "is_ai_skill"]].copy()
    skills["is_ai_skill"] = skills["is_ai_skill"].fillna(False).astype(bool)
    return skills.sort_values("id").reset_index(drop=True)


def period_graph(skill_ids: list[str], edges: pd.DataFrame, period: str) -> nx.Graph:
    """Undirected co-occurrence graph of one period; weight `count`, duplicate pairs summed."""
    graph = nx.Graph()
    graph.add_nodes_from(sorted(skill_ids))
    rows = edges[(edges["label"] == CO_OCCURS) & (edges["period"].astype(str) == period)]
    pairs: dict[tuple[str, str], float] = {}
    for out_id, in_id, count in zip(rows["out_id"], rows["in_id"], rows["count"]):
        if out_id == in_id:
            continue
        key = tuple(sorted((out_id, in_id)))
        pairs[key] = pairs.get(key, 0.0) + float(count)
    graph.add_weighted_edges_from(((a, b, w) for (a, b), w in sorted(pairs.items())), weight="count")
    return graph


def _communities(graph: nx.Graph, centrality: dict[str, float], strength: dict[str, float],
                 seed: int, resolution: float) -> dict[str, str]:
    """Skill id -> community label (its most central member's id); isolated skills are left out."""
    # A plain graph built in sorted order, not `graph.subgraph(...)`: a subgraph view iterates its
    # nodes in set order, which changes with each process's hash seed, and Louvain shuffles that
    # order with `seed`, so the same seed gave different communities in different runs.
    connected = nx.Graph()
    connected.add_nodes_from(sorted(n for n in graph if graph.degree(n) > 0))
    connected.add_edges_from(sorted(graph.edges(data=True)))
    if connected.number_of_edges() == 0:
        return {}
    groups = nx.community.louvain_communities(connected, weight="count", resolution=resolution, seed=seed)
    labels = {}
    for members in groups:
        label = min(members, key=lambda n: (-centrality[n], -strength[n], n))
        labels.update({n: label for n in members})
    return labels


def skill_metrics(vertices: pd.DataFrame, edges: pd.DataFrame, *, seed: int = DEFAULT_SEED,
                  resolution: float = DEFAULT_RESOLUTION) -> pd.DataFrame:
    """Per (skill, period): community label, degree centrality, degree and AI share of its community.

    Periods are those of the CO_OCCURS_WITH rows. Every Skill vertex gets a row per period;
    a skill without pairs that year has degree 0 and community None.
    """
    skills = _skills(vertices)
    is_ai = dict(zip(skills["id"], skills["is_ai_skill"]))
    co = edges[edges["label"] == CO_OCCURS]
    periods = sorted(co["period"].dropna().astype(str).unique())
    rows: list[dict[str, Any]] = []
    for period in periods:
        graph = period_graph(list(is_ai), co, period)
        centrality = nx.degree_centrality(graph) if len(graph) > 1 else {n: 0.0 for n in graph}
        strength = dict(graph.degree(weight="count"))
        labels = _communities(graph, centrality, strength, seed, resolution)
        members: dict[str, list[str]] = {}
        for node, label in labels.items():
            members.setdefault(label, []).append(node)
        for node in graph:
            label = labels.get(node)
            group = members.get(label, [])
            rows.append({
                "skill_id": node, "period": period, "community": label,
                "centrality": float(centrality[node]), "degree": int(graph.degree(node)),
                "weighted_degree": float(strength[node]), "is_ai_skill": bool(is_ai[node]),
                "community_size": len(group),
                "community_ai_share": (sum(is_ai[m] for m in group) / len(group)) if group else None,
            })
    logger.info("Computed metrics for %d skills over %d periods", len(is_ai), len(periods))
    return pd.DataFrame(rows, columns=METRIC_COLUMNS)


def ai_community_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    """Per period, each community holding an AI skill: its AI and non-AI members.

    Answers "have AI skills merged with backend skills?": a period where AI skills sit in
    communities with many non-AI members means they are no longer a separate cluster.
    """
    grouped = metrics[metrics["community"].notna()].groupby(["period", "community"])
    rows = []
    for (period, community), group in grouped:
        ai = sorted(group.loc[group["is_ai_skill"], "skill_id"])
        if not ai:
            continue
        other = sorted(group.loc[~group["is_ai_skill"], "skill_id"])
        rows.append({"period": period, "community": community, "size": len(group),
                     "ai_skills": ai, "non_ai_skills": other, "ai_share": len(ai) / len(group)})
    columns = ["period", "community", "size", "ai_skills", "non_ai_skills", "ai_share"]
    return pd.DataFrame(rows, columns=columns).sort_values(["period", "size"], ascending=[True, False],
                                                           ignore_index=True)


def community_shift(metrics: pd.DataFrame, skill_id: str, year_a: str, year_b: str) -> dict[str, Any]:
    """Compare one skill's community in two years: label, members, and who joined or left."""
    def members(year: str) -> tuple[str | None, set[str]]:
        rows = metrics[metrics["period"] == year]
        own = rows.loc[rows["skill_id"] == skill_id, "community"]
        label = own.iloc[0] if len(own) and pd.notna(own.iloc[0]) else None
        if label is None:
            return None, set()
        return label, set(rows.loc[rows["community"] == label, "skill_id"])

    (label_a, set_a), (label_b, set_b) = members(year_a), members(year_b)
    ai = set(metrics.loc[metrics["is_ai_skill"], "skill_id"])
    joined = set_b - set_a
    return {
        "skill_id": skill_id, "year_a": year_a, "year_b": year_b,
        "community_a": label_a, "community_b": label_b,
        "members_a": sorted(set_a), "members_b": sorted(set_b),
        "joined": sorted(joined), "left": sorted(set_a - set_b),
        "non_ai_joined": sorted(joined - ai),
    }


def metrics_queries(metrics: pd.DataFrame) -> list[tuple[str, dict[str, Any]]]:
    """Gremlin updates writing `community_<year>` and `centrality_<year>` onto Skill vertices.

    A skill without a community that year has its `community_<year>` property dropped, so a
    re-run never keeps a stale label.
    """
    queries = []
    for row in metrics.itertuples(index=False):
        year = str(row.period)
        if not (len(year) == 4 and year.isdigit()):
            raise ValueError(f"period must be a YYYY year, got {year!r}")
        bindings: dict[str, Any] = {"vid": encode_cosmos_id(row.skill_id), "centrality": float(row.centrality)}
        if row.community is None or pd.isna(row.community):
            query = (WRITE_METRICS + DROP_COMMUNITY).format(year=year)
        else:
            query = (WRITE_METRICS + SET_COMMUNITY).format(year=year)
            bindings["community"] = row.community
        queries.append((query, bindings))
    return queries


def graph_settings(settings: dict[str, Any]) -> tuple[int, float]:
    graph = settings.get("graph") or {}
    return int(graph.get("LOUVAIN_SEED", DEFAULT_SEED)), float(graph.get("LOUVAIN_RESOLUTION", DEFAULT_RESOLUTION))


def _print_summary(summary: pd.DataFrame) -> None:
    for row in summary.itertuples(index=False):
        print(f"{row.period}  {row.community:<28} size={row.size:<3} ai_share={row.ai_share:.2f}")
        print(f"      AI:     {', '.join(row.ai_skills)}")
        print(f"      non-AI: {', '.join(row.non_ai_skills) or '-'}")


def main() -> None:
    settings = load_settings()
    exchange = settings["paths"]["exchange_dir"]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vertices", default=f"{exchange}/graph_vertices.parquet")
    parser.add_argument("--edges", default=f"{exchange}/graph_edges.parquet")
    parser.add_argument("--out", help="optional parquet path for the metrics, e.g. data/graph_metrics.parquet")
    args = parser.parse_args()
    setup_logging()
    seed, resolution = graph_settings(settings)
    metrics = skill_metrics(pd.read_parquet(project_path(args.vertices)), pd.read_parquet(project_path(args.edges)),
                            seed=seed, resolution=resolution)
    _print_summary(ai_community_summary(metrics))
    if args.out:
        out = project_path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        metrics.to_parquet(out, index=False)
        logger.info("Wrote %d rows to %s", len(metrics), out)


if __name__ == "__main__":
    main()
