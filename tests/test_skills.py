"""Unit tests for S4 skill matching (config/skill_taxonomy.yaml, docs/design.md section 6)."""

import unittest

import duckdb
import pandas as pd

from etl.classify import drop_excluded_companies, load_taxonomy, match_skills, skill_match_select, taxonomy_tables
from etl.common import load_settings, project_path
from etl.review import match_snippet

TAXONOMY = load_taxonomy(project_path(load_settings()["paths"]["skill_taxonomy"]))


def skills_in(texts: list[str]) -> list[set[str]]:
    """Skill ids matched in each text, in order."""
    con = duckdb.connect()
    con.register("texts", pd.DataFrame({"job_id": [str(i) for i in range(len(texts))], "text": texts}))
    hits = match_skills(con, "SELECT job_id, text FROM texts", TAXONOMY["skills"])
    return [set(hits.loc[hits["job_id"] == str(i), "skill_id"]) for i in range(len(texts))]


class TaxonomyTest(unittest.TestCase):
    def test_every_pattern_compiles(self) -> None:
        select, params = skill_match_select(TAXONOMY["skills"])
        duckdb.connect().execute(f"SELECT {select} FROM (SELECT 'x' AS text)", params)

    def test_is_ai_skill_comes_from_the_category(self) -> None:
        _, skills = taxonomy_tables(TAXONOMY)
        flags = dict(zip(skills["skill_id"], skills["is_ai_skill"]))
        self.assertTrue(flags["mcp"])
        self.assertTrue(flags["pytorch"])
        self.assertFalse(flags["python"])


class SkillRuleTest(unittest.TestCase):
    """(text, skill, expected): does the skill match the text?"""

    CASES = [
        # C and R: not C++, C# or R&D (review of PR #7)
        ("Languages such as C++ or Java", "c", False),
        ("Experience with C#, .NET", "c", False),
        ("Embedded C++ developer", "c", False),
        ("Strong C/C++ skills", "c", True),
        ("Languages such as C, Python", "c", True),
        ("SQL and R&D teams", "r", False),
        ("Python or R for analysis", "r", True),
        # embeddings: the noun, not the verb
        ("Embedding security into the engineering workflow", "embeddings", False),
        ("Embedding with customer teams", "embeddings", False),
        ("Work with vector embeddings and embedding models", "embeddings", True),
        # DPO: only near another training word
        ("Contact our DPO at privacy@example.com about GDPR", "fine_tuning", False),
        ("Post-training with SFT and DPO", "fine_tuning", True),
        ("Long-range LoRa radio links", "fine_tuning", False),
        ("Parameter-efficient tuning with LoRA", "fine_tuning", True),
        # fine-tune as an everyday verb (S4 review, 2026-11-20)
        ("Ability to configure and fine tune at least one: HA Proxy, Apache, Nginx", "fine_tuning", False),
        ("3+ years of experience with fine tuning Kubernetes and the host OS", "fine_tuning", False),
        ("You can fine-tune your existing skills and learn new ones", "fine_tuning", False),
        ("Profile, debug, and fine-tune performance with JFR", "fine_tuning", False),
        ("Always fine-tune: We stay curious, seek feedback", "fine_tuning", False),
        ("Experience with fine-tuning language models", "fine_tuning", True),
        ("Fine-tune the model on customer data", "fine_tuning", True),
        ("Training and fine-tuning detection models (YOLO, DETR)", "fine_tuning", True),
        ("Detection rule fine-tuning to reduce false positives", "fine_tuning", False),
        ("Data collection, task-specific fine-tuning, and evaluation design", "fine_tuning", True),
        # Snowflake Ventures, braintrust, Anthropic's GPT-3 boilerplate (S4 review, 2026-11-20)
        ("Backed by Menlo Ventures, M12, Snowflake Ventures and others", "snowflake", False),
        ("BigQuery, Snowflake, Redshift", "snowflake", True),
        ("Supported by a braintrust of industry leaders", "llm_observability", False),
        ("Evals with LangSmith or Braintrust", "llm_observability", True),
        ("Directions our team worked on prior to Anthropic, including: GPT-3, Circuit-Based Interpretability", "openai", False),
        ("Experience with GPT-4 and Claude", "openai", True),
        # MCP: not Microsoft certifications
        ("Build MCP servers for our agents", "mcp", True),
        ("Agents, MCP, context management", "mcp", True),
        ("Certifications: Microsoft MCP, MCSA", "mcp", False),
        # Copilot: GitHub / coding-tool use, not Microsoft business products
        ("Use AI tools such as Cursor, Copilot or Claude", "github_copilot", True),
        ("Build agents in Copilot Studio", "github_copilot", False),
        # Claude vs Claude Code
        ("Daily use of Claude Code", "claude_code", True),
        ("Daily use of Claude Code", "claude", False),
        ("Models such as GPT-4 and Claude", "claude", True),
        ("Our team joined from Anthropic", "claude", False),
        # Go
        ("Python, Go, or Rust", "go", True),
        ("We build services in Go.", "go", True),
        ("Own our Go-To-Market tooling", "go", False),
        ("Go deep on the domain", "go", False),
        # Java vs JavaScript; React vs React Native
        ("JavaScript and TypeScript", "java", False),
        ("Java and Spring Boot", "java", True),
        ("Mobile apps in React Native", "react", False),
        ("React and Next.js", "react", True),
        # short words that are also ordinary words or names
        ("Apply for the Spring 2027 cohort", "spring", False),
        ("Hadoop, Hive, Presto", "hive", True),
        ("Life inside the Bombas Hive", "hive", False),
        ("Tracing with AWS X-Ray", "ray", False),
        ("Distributed training with Ray", "ray", True),
        ("Governance with Unity Catalog", "unity", False),
        ("Game client in Unity", "unity", True),
        # an exclude span is replaced by a space: removing "Copilot Studio" from this text with
        # an empty string would leave "Copilot"
        ("CoCopilot Studiopilot", "github_copilot", False),
    ]

    def test_cases(self) -> None:
        found = skills_in([text for text, _, _ in self.CASES])
        for (text, skill, expected), skills in zip(self.CASES, found):
            with self.subTest(text=text, skill=skill):
                self.assertEqual(skill in skills, expected)

    def test_skill_counts_once_per_posting(self) -> None:
        con = duckdb.connect()
        con.register("texts", pd.DataFrame({"job_id": ["a"], "text": ["Python, python and PYTHON"]}))
        hits = match_skills(con, "SELECT job_id, text FROM texts", TAXONOMY["skills"])
        self.assertEqual(hits["skill_id"].tolist().count("python"), 1)


class ExcludeCompaniesTest(unittest.TestCase):
    def test_employer_product_is_dropped(self) -> None:
        con = duckdb.connect()
        con.register("clean_job", pd.DataFrame({
            "job_id": ["a", "b", "c"],
            "company_id": ["ashby:openai", "greenhouse:other", "greenhouse:gemini"],
        }))
        hits = pd.DataFrame({
            "job_id": ["a", "a", "b", "c"],
            "skill_id": ["openai", "python", "openai", "gemini"],
        })
        kept = drop_excluded_companies(con, hits, TAXONOMY["skills"])
        self.assertEqual(sorted(zip(kept["job_id"], kept["skill_id"])), [("a", "python"), ("b", "openai")])

    def test_taxonomy_lists_company_ids(self) -> None:
        _, skills = taxonomy_tables(TAXONOMY)
        excluded = dict(zip(skills["skill_id"], skills["exclude_companies"]))
        self.assertIn("greenhouse:anthropic", excluded["claude"])
        self.assertEqual(excluded["python"], [])


class MatchSnippetTest(unittest.TestCase):
    def test_marks_the_first_match_after_excludes(self) -> None:
        copilot = next(s for s in TAXONOMY["skills"] if s["id"] == "github_copilot")
        snippet = match_snippet("Copilot Studio agents.\nWe use GitHub Copilot daily.", copilot, 10)
        self.assertIn("[[GitHub Copilot]]", snippet)
        self.assertNotIn("\n", snippet)

    def test_word_mode(self) -> None:
        obs = next(s for s in TAXONOMY["skills"] if s["id"] == "llm_observability")
        snippet = match_snippet("Langfuse or Braintrust for evals", obs, 5, word="braintrust")
        self.assertIn("[[Braintrust]]", snippet)


if __name__ == "__main__":
    unittest.main()
