"""Pilot only: build a small skill graph from the pilot sample and query it.

S4 (skills, role family, seniority) and S6 (aggregates) do not exist yet, so this script
stands in for them on `data/pilot/jobs_sample.parquet`, with a ~25-skill list and the title
rules of docs/design.md section 6. It writes `graph_vertices.parquet` / `graph_edges.parquet`
in the `docs/data_contract.md` format to `data/pilot/`, which `graph.load` then loads.

Commands:
  python -m graph.pilot_graph build     # write the pilot vertex and edge files
  python -m graph.load --vertices data/pilot/graph_vertices.parquet --edges data/pilot/graph_edges.parquet
  python -m graph.pilot_graph demo      # run the demo traversals
  python -m graph.pilot_graph delete    # drop the pilot vertices (and their edges) from skill_graph

Throwaway: replaced by the S6 graph files once they exist.
"""

from __future__ import annotations

import argparse
import itertools
import logging
import re

import pandas as pd

from ai_services.common import write_parquet
from etl.common import load_settings, project_path, setup_logging
from graph.load import get_client, submit
from shared.cosmos_ids import encode_cosmos_id

logger = logging.getLogger(__name__)

PILOT_DIR = "data/pilot"
PERIOD = "2026-10"  # the pilot sample is one snapshot (2026-10-31)

CATEGORIES = {
    "cat:languages": "Languages",
    "cat:cloud_infra": "Cloud & Infrastructure",
    "cat:data": "Data",
    "cat:frontend": "Frontend",
    "cat:ai_ml": "AI & ML",
}
# skill id → (name, category, pattern). Patterns follow the ambiguity rules in design.md §6.
SKILLS = {
    "skill:python": ("Python", "cat:languages", r"(?i)\bpython\b"),
    "skill:java": ("Java", "cat:languages", r"(?i)\bjava\b(?!\s*script)"),
    "skill:go": ("Go", "cat:languages", r"(?i:\bgolang\b)|(?<=[,/(]\s)Go\b|(?<=[,/(])Go\b|\bGo(?=\s?[,/)])"),
    "skill:typescript": ("TypeScript", "cat:languages", r"(?i)\btypescript\b"),
    "skill:rust": ("Rust", "cat:languages", r"(?i)\brust\b"),
    "skill:cpp": ("C++", "cat:languages", r"(?i)c\+\+"),
    "skill:aws": ("AWS", "cat:cloud_infra", r"(?i)\baws\b|amazon web services"),
    "skill:azure": ("Azure", "cat:cloud_infra", r"(?i)\bazure\b"),
    "skill:gcp": ("GCP", "cat:cloud_infra", r"(?i)\bgcp\b|google cloud"),
    "skill:kubernetes": ("Kubernetes", "cat:cloud_infra", r"(?i)\bkubernetes\b|\bk8s\b"),
    "skill:docker": ("Docker", "cat:cloud_infra", r"(?i)\bdocker\b"),
    "skill:terraform": ("Terraform", "cat:cloud_infra", r"(?i)\bterraform\b"),
    "skill:sql": ("SQL", "cat:data", r"(?i)\bsql\b"),
    "skill:spark": ("Spark", "cat:data", r"(?i)\bspark\b"),
    "skill:kafka": ("Kafka", "cat:data", r"(?i)\bkafka\b"),
    "skill:snowflake": ("Snowflake", "cat:data", r"(?i)\bsnowflake\b"),
    "skill:react": ("React", "cat:frontend", r"(?i)\breact(\.js)?\b"),
    "skill:angular": ("Angular", "cat:frontend", r"(?i)\bangular(js)?\b"),
    "skill:llm": ("LLM", "cat:ai_ml", r"(?i)\bllms?\b|large language models?"),
    "skill:rag": ("RAG", "cat:ai_ml", r"\bRAG\b|(?i:retrieval[- ]augmented)"),
    "skill:ai_agents": ("AI agents", "cat:ai_ml", r"(?i)\bagentic\b|\b(ai|llm|autonomous)\s+agents?\b"),
    "skill:mcp": ("MCP", "cat:ai_ml", r"(?i)model context protocol|\bmcp\s+(server|client)s?\b"),
    "skill:pytorch": ("PyTorch", "cat:ai_ml", r"(?i)\bpytorch\b"),
    "skill:tensorflow": ("TensorFlow", "cat:ai_ml", r"(?i)\btensorflow\b"),
    "skill:langchain": ("LangChain", "cat:ai_ml", r"(?i)\blangchain\b"),
    "skill:copilot": ("GitHub Copilot", "cat:ai_ml", r"(?i)github copilot"),
}
# Role family from title, first match wins (design.md §6).
ROLE_FAMILIES = [
    ("ML/AI", r"(?i)\b(ml|machine learning|ai|llm|deep learning|genai)\b"),
    ("Data", r"(?i)\bdata\b|\banalytics\b"),
    ("DevOps/SRE/Platform", r"(?i)devops|\bsre\b|site reliability|\bplatform\b|infrastructure|\bcloud\b"),
    ("Mobile", r"(?i)\bmobile\b|\bios\b|\bandroid\b"),
    ("Frontend", r"(?i)front[- ]?end|\bui\b|\bweb developer\b"),
    ("Full-stack", r"(?i)full[- ]?stack"),
    ("Backend", r"(?i)back[- ]?end"),
]
# Seniority from title (design.md §6), checked in this order; otherwise Unknown (the LLM step).
SENIORITY = [
    ("Intern", r"(?i)\bintern(ship)?\b|\bco-?op\b"),
    ("Staff+", r"(?i)\bstaff\b|\bprincipal\b|\bdistinguished\b|\b(engineer|developer)\s+(IV|V|4|5)\b"),
    ("Senior", r"(?i)\bsenior\b|\bsr\.?\b|\blead\b|\b(engineer|developer)\s+(III|3)\b"),
    ("Mid", r"(?i)\b(engineer|developer)\s+(II|2)\b"),
    ("Entry", r"(?i)new grad|\bgraduate\b|\bentry\b|\bjunior\b|\bassociate\b|\b(engineer|developer)\s+(I|1)\b"),
]


def first_match(text: str, rules: list[tuple[str, str]], default: str) -> str:
    return next((name for name, pattern in rules if re.search(pattern, text)), default)


def classify(jobs: pd.DataFrame) -> pd.DataFrame:
    jobs = jobs.copy()
    jobs["role_family"] = jobs["title"].map(lambda t: first_match(t, ROLE_FAMILIES, "General SWE"))
    jobs["seniority"] = jobs["title"].map(lambda t: first_match(t, SENIORITY, "Unknown"))
    text = jobs["description_text"].fillna("")
    jobs["skill_ids"] = [
        [sid for sid, (_, _, pattern) in SKILLS.items() if re.search(pattern, t)] for t in text
    ]
    return jobs


def build_vertices(jobs: pd.DataFrame) -> pd.DataFrame:
    companies = jobs.drop_duplicates("company_id")
    rows = [{"id": c, "label": "Company", "name": n, "is_ai_skill": None}
            for c, n in zip(companies["company_id"], companies["company_name"])]
    rows += [{"id": r, "label": "Role", "name": r, "is_ai_skill": None} for r in sorted(jobs["role_family"].unique())]
    rows += [{"id": sid, "label": "Skill", "name": name, "is_ai_skill": cat == "cat:ai_ml"}
             for sid, (name, cat, _) in SKILLS.items()]
    rows += [{"id": cid, "label": "SkillCategory", "name": name, "is_ai_skill": None} for cid, name in CATEGORIES.items()]
    return pd.DataFrame(rows)


def build_edges(jobs: pd.DataFrame, min_shared: int) -> pd.DataFrame:
    edges = []

    def add(label, out_id, in_id, **props):
        edges.append({"label": label, "out_id": out_id, "in_id": in_id, "period": PERIOD, **props})

    for (company, role), n in jobs.groupby(["company_id", "role_family"]).size().items():
        add("HIRES_FOR", company, role, job_count=int(n))
    pairs = jobs[["company_id", "role_family", "seniority", "skill_ids"]].explode("skill_ids").dropna()
    for (company, skill), n in pairs.groupby(["company_id", "skill_ids"]).size().items():
        add("USES", company, skill, job_count=int(n))
    for (role, seniority, skill), n in pairs.groupby(["role_family", "seniority", "skill_ids"]).size().items():
        add("REQUIRES", role, skill, seniority=seniority, job_count=int(n))
    for sid, (_, cat, _) in SKILLS.items():
        edges.append({"label": "BELONGS_TO", "out_id": sid, "in_id": cat})

    # Co-occurrence among postings with a description; stored once per pair (out_id < in_id).
    with_desc = jobs[jobs["description_text"].notna()]
    total = len(with_desc)
    single = with_desc["skill_ids"].explode().value_counts()
    pair_counts = pd.Series(
        [p for ids in with_desc["skill_ids"] for p in itertools.combinations(sorted(ids), 2)]
    ).value_counts()
    for (a, b), n in pair_counts.items():
        if n >= min_shared:
            add("CO_OCCURS_WITH", a, b, count=int(n), lift=round(n * total / (single[a] * single[b]), 3))

    df = pd.DataFrame(edges)
    for col in ["period", "seniority", "job_count", "count", "lift"]:
        if col not in df:
            df[col] = None
    return df[["label", "out_id", "in_id", "period", "seniority", "job_count", "count", "lift"]]


def build(settings: dict) -> None:
    jobs = classify(pd.read_parquet(project_path(f"{PILOT_DIR}/jobs_sample.parquet")))
    vertices = build_vertices(jobs)
    edges = build_edges(jobs, settings["thresholds"]["min_cooccurrence_shared_postings"])
    edges["job_count"] = edges["job_count"].astype("Int64")
    edges["count"] = edges["count"].astype("Int64")
    write_parquet(vertices, project_path(f"{PILOT_DIR}/graph_vertices.parquet"))
    write_parquet(edges, project_path(f"{PILOT_DIR}/graph_edges.parquet"))
    logger.info("Vertices by label: %s", vertices["label"].value_counts().to_dict())
    logger.info("Edges by label: %s", edges["label"].value_counts().to_dict())
    logger.info("Postings with at least one skill: %d of %d with a description",
                (jobs.loc[jobs["description_text"].notna(), "skill_ids"].str.len() > 0).sum(),
                jobs["description_text"].notna().sum())


DEMO_QUERIES = {
    "Skills used by the most companies": (
        "g.V().hasLabel('Skill').project('skill', 'companies').by('name').by(inE('USES').count())"
        ".order().by(select('companies'), decr).limit(10)"
    ),
    "Skills that co-occur with LLM (by lift)": (
        "g.V('skill:llm').bothE('CO_OCCURS_WITH').project('skill', 'shared_postings', 'lift')"
        ".by(otherV().values('name')).by('count').by('lift').order().by(select('lift'), decr)"
    ),
    "Companies hiring for AI agents": (
        "g.V('skill:ai_agents').inE('USES').order().by('job_count', decr)"
        ".project('company', 'postings').by(outV().values('name')).by('job_count').limit(10)"
    ),
    "AI skills required by ML/AI roles, by seniority": (
        f"g.V('{encode_cosmos_id('ML/AI')}').outE('REQUIRES').where(inV().has('is_ai_skill', true))"
        ".project('skill', 'seniority', 'postings').by(inV().values('name')).by('seniority').by('job_count')"
        ".order().by(select('postings'), decr).limit(10)"
    ),
}


def demo(settings: dict) -> None:
    gremlin = get_client(settings, pool_size=1)
    try:
        for title, query in DEMO_QUERIES.items():
            result_set = gremlin.submit(query)
            rows = result_set.all().result()
            ru = float(result_set.status_attributes.get("x-ms-total-request-charge", 0))
            print(f"\n{title}  ({ru:.0f} RU)\n  {query}")
            for row in rows:
                print("   ", row)
    finally:
        gremlin.close()


def delete(settings: dict) -> None:
    vertices = pd.read_parquet(project_path(f"{PILOT_DIR}/graph_vertices.parquet"))
    gremlin = get_client(settings, pool_size=8)
    try:
        for vid in vertices["id"].map(encode_cosmos_id):
            submit(gremlin, "g.V().has('pk', vid).hasId(vid).drop()", {"vid": vid})
        left = gremlin.submit("g.V().count()").all().result()[0]
    finally:
        gremlin.close()
    logger.info("Dropped %d pilot vertices and their edges; %d vertices left in the graph", len(vertices), left)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["build", "demo", "delete"])
    args = parser.parse_args()
    setup_logging()
    settings = load_settings()
    {"build": build, "demo": demo, "delete": delete}[args.command](settings)


if __name__ == "__main__":
    main()
