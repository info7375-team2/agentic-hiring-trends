"""Resolve the names the chat model uses into taxonomy and graph ids.

The agent's tools take ids (`skill:java`, `cat:rag_retrieval`, role family `Backend`), but the
model speaks in human terms ("Java", "the RAG category", "backend"). This module maps those
terms onto `config/skill_taxonomy.yaml`, the role families of `classify.role_family` and the
seniority levels (both lists from `ai_services.vocab`):

- exact match on the id (bare or prefixed) or the name, case-insensitive;
- derived aliases: a name without its parenthetical ("MCP"), the parenthetical itself
  ("Model Context Protocol"), and the parts of "A / B" names ("Spring Boot");
- a few hand-written aliases (k8s, golang, postgres, ...). Some are deliberate judgement calls:
  role "cloud" -> DevOps/SRE/Platform (cloud engineers are platform work, not a family of their
  own), role "ui" -> Frontend, role "ai" -> ML/AI, category "infrastructure" -> Cloud & DevOps;
- a compact form without spaces, dots and hyphens ("node js" -> "nodejs").

Unknown names raise `NameResolutionError` listing close matches (difflib).
"""

from __future__ import annotations

import difflib
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from ai_services import vocab
from etl.common import load_settings, project_path

SKILL_PREFIX = "skill:"
CATEGORY_PREFIX = "cat:"
ROLE_PREFIX = "role:"


SKILL_ALIASES = {
    "k8s": "kubernetes", "golang": "go", "js": "javascript", "ts": "typescript",
    "postgres": "postgresql", "psql": "postgresql", "genai": "generative_ai", "gen ai": "generative_ai",
    "agents": "ai_agents", "agentic": "ai_agents", "agentic ai": "ai_agents", "llm agents": "ai_agents",
    "copilot": "github_copilot", "sklearn": "scikit_learn", "vector db": "vector_database",
    "vector dbs": "vector_database", "chatgpt": "openai", "gpt": "openai", "c sharp": "csharp",
    "springboot": "spring", "react.js": "react", "reactjs": "react", "vue.js": "vue", "vuejs": "vue",
    "node": "nodejs", "ror": "rails", "gcp": "gcp", "google cloud platform": "gcp",
    "amazon web services": "aws", "lambda": "serverless", "ci cd": "cicd", "spark": "spark",
    "elastic": "elasticsearch", "opensearch": "elasticsearch", "function calling": "tool_calling",
    "huggingface": "hugging_face", "hf": "hugging_face", "torch": "pytorch",
}

CATEGORY_ALIASES = {
    "rag": "rag_retrieval", "retrieval": "rag_retrieval", "vector search": "rag_retrieval",
    "agentic": "agentic_ai", "agents": "agentic_ai", "ai agents": "agentic_ai", "agentic ai": "agentic_ai",
    "llm": "llm_genai", "llms": "llm_genai", "genai": "llm_genai", "gen ai": "llm_genai",
    "generative ai": "llm_genai", "llm and genai": "llm_genai",
    "ml": "ml_mlops", "mlops": "ml_mlops", "machine learning": "ml_mlops", "ml and mlops": "ml_mlops",
    "ai coding": "ai_coding_tools", "ai coding tool": "ai_coding_tools", "coding tools": "ai_coding_tools",
    "coding agents": "ai_coding_tools", "coding assistants": "ai_coding_tools",
    "ai coding assistants": "ai_coding_tools",
    "programming languages": "languages", "language": "languages",
    "framework": "frameworks", "apis": "frameworks", "frameworks and apis": "frameworks",
    "cloud": "cloud_devops", "devops": "cloud_devops", "cloud and devops": "cloud_devops",
    "infrastructure": "cloud_devops", "databases": "data", "data engineering": "data",
}

# Trend-only categories (S6 `aggregate.ai_any_series`, docs/design.md section 5): documents in
# `category_trends` only, not taxonomy categories or graph vertices, so only trend lookups know them.
TREND_CATEGORIES = {"ai_any": "Any AI skill", "ai_any_excl_mlops": "Any AI skill excluding ML & MLOps"}
TREND_CATEGORY_ALIASES = {
    "any ai": "ai_any", "ai overall": "ai_any", "ai share": "ai_any", "ai skills": "ai_any",
    "any ai skills": "ai_any", "all ai skills": "ai_any", "ai": "ai_any",
    "ai without mlops": "ai_any_excl_mlops", "ai excluding mlops": "ai_any_excl_mlops",
    "ai excl mlops": "ai_any_excl_mlops", "any ai skill without mlops": "ai_any_excl_mlops",
    "ai without ml": "ai_any_excl_mlops", "ai excluding ml": "ai_any_excl_mlops",
}

ROLE_ALIASES = {
    "ml": "ML/AI", "ai": "ML/AI", "ml ai": "ML/AI", "machine learning": "ML/AI", "ai ml": "ML/AI",
    "ml engineer": "ML/AI", "ai engineer": "ML/AI", "applied ai": "ML/AI",
    "data engineer": "Data", "data engineering": "Data", "analytics": "Data",
    "devops": "DevOps/SRE/Platform", "sre": "DevOps/SRE/Platform", "platform": "DevOps/SRE/Platform",
    "infra": "DevOps/SRE/Platform", "infrastructure": "DevOps/SRE/Platform",
    "site reliability": "DevOps/SRE/Platform", "cloud": "DevOps/SRE/Platform",
    "ios": "Mobile", "android": "Mobile", "fullstack": "Full-stack", "full stack": "Full-stack",
    "front end": "Frontend", "frontend engineer": "Frontend", "ui": "Frontend",
    "back end": "Backend", "backend engineer": "Backend", "server side": "Backend",
    "general": "General SWE", "swe": "General SWE", "software engineer": "General SWE",
    "software engineering": "General SWE", "generalist": "General SWE",
}

# Keys are compact forms (see `_compact`): "entry-level", "entry level" and "entrylevel" all match.
SENIORITY_ALIASES = {
    "intern": "Intern", "internship": "Intern", "coop": "Intern",
    "entry": "Entry", "entrylevel": "Entry", "junior": "Entry", "jr": "Entry", "earlycareer": "Entry",
    "newgrad": "Entry", "newgraduate": "Entry", "graduate": "Entry",
    "mid": "Mid", "midlevel": "Mid", "intermediate": "Mid",
    "senior": "Senior", "seniorlevel": "Senior", "sr": "Senior", "lead": "Senior",
    "staff": "Staff+", "principal": "Staff+", "distinguished": "Staff+",
}

# Words the model adds around a name ("the RAG category", "backend roles").
_FILLER = re.compile(r"\b(the|category|categories|skills?|roles?|family|families|jobs?|postings?)\b")


def mentions_role(question: str, family: str) -> bool:
    """True when the question names `family` itself or one of its aliases ("backend", "SRE")."""
    words = f" {_norm(question)} "
    names = [family, *(alias for alias, role in ROLE_ALIASES.items() if role == family)]
    return any(f" {_norm(n)} " in words for n in names)


def mentions_seniority(question: str, level: str) -> bool:
    """True when the question names `level` or one of its aliases ("new grad", "entry-level")."""
    text = _compact(question)
    names = [level, *(alias for alias, lvl in SENIORITY_ALIASES.items() if lvl == level)]
    return any(_compact(n) in text for n in names)


class NameResolutionError(ValueError):
    """A skill, category or role name that matches nothing in the taxonomy."""


def _norm(text: str) -> str:
    """Lower case, '&' as 'and', single spaces."""
    text = text.strip().lower().replace("&", " and ").replace("_", " ")
    return re.sub(r"\s+", " ", text).strip()


def _compact(text: str) -> str:
    """Normalised text without spaces, dots, hyphens and slashes ('+' and '#' are kept)."""
    return re.sub(r"[^a-z0-9+#]", "", _norm(text))


def _strip_filler(text: str) -> str:
    return re.sub(r"\s+", " ", _FILLER.sub(" ", _norm(text))).strip()


def _derived_names(name: str) -> list[str]:
    """Extra names from a display name: without its parenthetical, the parenthetical, A / B parts."""
    out: list[str] = []
    match = re.match(r"^(.*?)\s*\(([^)]*)\)\s*$", name)
    base = name
    if match:
        base = match.group(1)
        out.append(base)
        if "," not in match.group(2):  # "(OpenAI, Claude, Google ADK)" lists examples, not a synonym
            out.append(match.group(2))
    if " / " in base:
        out.extend(part for part in base.split(" / ") if part.strip())
    return out


class _Index:
    """Lookup tables from a normalised name to an id; primary names win over derived ones."""

    def __init__(self) -> None:
        self.primary: dict[str, str] = {}
        self.derived: dict[str, str | None] = {}  # None = ambiguous, ignored
        self.labels: dict[str, str] = {}          # display label -> id, for suggestions

    def add_primary(self, key: str, target: str) -> None:
        for k in {_norm(key), _compact(key)}:
            self.primary.setdefault(k, target)

    def add_derived(self, key: str, target: str) -> None:
        for k in {_norm(key), _compact(key)}:
            if k in self.derived and self.derived[k] != target:
                self.derived[k] = None
            else:
                self.derived.setdefault(k, target)

    def lookup(self, text: str) -> str | None:
        for candidate in (text, _strip_filler(text)):
            for k in (_norm(candidate), _compact(candidate)):
                if not k:
                    continue
                if k in self.primary:
                    return self.primary[k]
                if self.derived.get(k):
                    return self.derived[k]
        return None

    def suggestions(self, text: str, n: int = 5) -> list[str]:
        keys = list(self.labels)
        lowered = {_norm(k): k for k in keys}
        close = difflib.get_close_matches(_norm(text), list(lowered), n=n, cutoff=0.5)
        return [lowered[c] for c in close]


@lru_cache(maxsize=4)
def load_taxonomy(path: str | None = None) -> dict[str, Any]:
    """The parsed skill taxonomy (cached); default path from `paths.skill_taxonomy`."""
    if path is None:
        path = str(project_path(load_settings()["paths"]["skill_taxonomy"]))
    with Path(path).open(encoding="utf-8") as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=4)
def _skill_index(path: str | None = None) -> _Index:
    index = _Index()
    skills = load_taxonomy(path)["skills"]
    for skill in skills:
        sid = skill["id"]
        index.add_primary(sid, sid)
        index.add_primary(skill["name"], sid)
        index.labels[f"{skill['name']} ({SKILL_PREFIX}{sid})"] = sid
        index.labels[skill["name"]] = sid
    for skill in skills:
        for alias in _derived_names(skill["name"]):
            index.add_derived(alias, skill["id"])
    known = {s["id"] for s in skills}
    for alias, sid in SKILL_ALIASES.items():
        if sid in known:
            index.add_derived(alias, sid)
    return index


@lru_cache(maxsize=8)
def _category_index(path: str | None = None, trends: bool = False) -> _Index:
    index = _Index()
    categories = load_taxonomy(path)["categories"]
    for cat in categories:
        index.add_primary(cat["id"], cat["id"])
        index.add_primary(cat["name"], cat["id"])
        index.labels[cat["name"]] = cat["id"]
    known = {c["id"] for c in categories}
    for alias, cid in CATEGORY_ALIASES.items():
        if cid in known:
            index.add_derived(alias, cid)
    if trends:
        for cid, name in TREND_CATEGORIES.items():
            index.add_primary(cid, cid)
            index.add_primary(name, cid)
            index.labels[name] = cid
        for alias, cid in TREND_CATEGORY_ALIASES.items():
            index.add_derived(alias, cid)
    return index


@lru_cache(maxsize=1)
def _role_index() -> _Index:
    index = _Index()
    for role in vocab.role_families(load_settings()):
        index.add_primary(role, role)
        index.labels[role] = role
    for alias, role in ROLE_ALIASES.items():
        index.add_derived(alias, role)
    return index


def _strip_prefix(text: str, prefix: str) -> str:
    text = text.strip()
    return text[len(prefix):] if text.lower().startswith(prefix) else text


def _fail(kind: str, text: str, index: _Index) -> NameResolutionError:
    close = index.suggestions(text)
    hint = f" Close matches: {', '.join(close)}." if close else ""
    return NameResolutionError(f"Unknown {kind} {text!r}.{hint}")


def resolve_skill(text: str, taxonomy_path: str | None = None) -> str:
    """Skill name, bare id or `skill:` id -> `skill:<id>`, e.g. "Java" -> "skill:java"."""
    if not isinstance(text, str) or not text.strip():
        raise NameResolutionError("A skill name is required.")
    index = _skill_index(taxonomy_path)
    found = index.lookup(_strip_prefix(text, SKILL_PREFIX))
    if found is None:
        raise _fail("skill", text, index)
    return SKILL_PREFIX + found


def resolve_category(text: str, taxonomy_path: str | None = None, *, trends: bool = False) -> str:
    """Category name, bare id or `cat:` id -> `cat:<id>`, e.g. "RAG" -> "cat:rag_retrieval".

    `trends=True` also knows the trend-only categories ("any AI skill" -> "cat:ai_any"), which
    exist in `category_trends` but not in the graph.
    """
    if not isinstance(text, str) or not text.strip():
        raise NameResolutionError("A skill category name is required.")
    index = _category_index(taxonomy_path, trends)
    found = index.lookup(_strip_prefix(text, CATEGORY_PREFIX))
    if found is None:
        raise _fail("skill category", text, index)
    return CATEGORY_PREFIX + found


def resolve_subject(text: str, taxonomy_path: str | None = None) -> str:
    """A trend subject: `cat:` ids and category names resolve to a category, everything else to a skill.

    A bare word that is both ("RAG", "Data") resolves to the skill unless it is prefixed with
    `cat:`; the trend tool takes an explicit `subject_type` to avoid guessing.
    """
    if text.strip().lower().startswith(CATEGORY_PREFIX):
        return resolve_category(text, taxonomy_path, trends=True)
    try:
        return resolve_skill(text, taxonomy_path)
    except NameResolutionError:
        try:  # "any AI skill" is no skill but a trend category
            return resolve_category(text, taxonomy_path, trends=True)
        except NameResolutionError:
            pass
        raise


def resolve_role(text: str) -> str:
    """Role family name or alias (or `role:` id) -> a family of `vocab.role_families`, e.g. "sre" -> "DevOps/SRE/Platform"."""
    if not isinstance(text, str) or not text.strip():
        raise NameResolutionError("A role family is required.")
    index = _role_index()
    found = index.lookup(_strip_prefix(text, ROLE_PREFIX))
    if found is None:
        raise _fail("role family", text, index)
    return found


def resolve_seniority(text: str | None) -> str | None:
    """Seniority level or alias, case-insensitive ("new grad" -> Entry, "lead" -> Senior).

    None, "" and "all" mean all levels and return None.
    """
    if text is None or not str(text).strip() or str(text).strip().lower() in {"all", "any"}:
        return None
    key = _compact(str(text))
    levels = vocab.seniority_levels()
    for level in levels:
        if _compact(level) == key:
            return level
    if key in SENIORITY_ALIASES:
        return SENIORITY_ALIASES[key]
    raise NameResolutionError(f"Unknown seniority {text!r}. Allowed: {', '.join(levels)}.")
