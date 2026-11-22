"""Tests for app.names. Run: python -m unittest discover tests"""

import unittest

from app.names import (NameResolutionError, resolve_category, resolve_role, resolve_seniority, resolve_skill,
                       resolve_subject)


class ResolveSkillTest(unittest.TestCase):
    def test_name_bare_id_and_prefixed_id(self):
        for text in ("Java", "java", "skill:java", " JAVA "):
            self.assertEqual(resolve_skill(text), "skill:java")

    def test_name_with_parenthetical_and_its_parts(self):
        self.assertEqual(resolve_skill("MCP"), "skill:mcp")
        self.assertEqual(resolve_skill("Model Context Protocol"), "skill:mcp")
        self.assertEqual(resolve_skill("MCP (Model Context Protocol)"), "skill:mcp")
        self.assertEqual(resolve_skill("Spring Boot"), "skill:spring")

    def test_rag_is_the_skill_here(self):
        self.assertEqual(resolve_skill("RAG"), "skill:rag")

    def test_symbols_and_compact_forms(self):
        self.assertEqual(resolve_skill("C++"), "skill:cpp")
        self.assertEqual(resolve_skill("C#"), "skill:csharp")
        self.assertEqual(resolve_skill("C"), "skill:c")
        self.assertEqual(resolve_skill("Node JS"), "skill:nodejs")
        self.assertEqual(resolve_skill("Next.js"), "skill:nextjs")
        self.assertEqual(resolve_skill("CI/CD"), "skill:cicd")
        self.assertEqual(resolve_skill(".NET"), "skill:dotnet")

    def test_aliases_and_filler_words(self):
        self.assertEqual(resolve_skill("k8s"), "skill:kubernetes")
        self.assertEqual(resolve_skill("golang"), "skill:go")
        self.assertEqual(resolve_skill("LLM"), "skill:llm")  # primary id beats "LLM / model evaluation"
        self.assertEqual(resolve_skill("Python skills"), "skill:python")

    def test_unknown_lists_close_matches(self):
        with self.assertRaises(NameResolutionError) as ctx:
            resolve_skill("Kubernets")
        self.assertIn("Kubernetes", str(ctx.exception))
        self.assertIsInstance(ctx.exception, ValueError)

    def test_empty_is_an_error(self):
        with self.assertRaises(NameResolutionError):
            resolve_skill("  ")


class ResolveCategoryTest(unittest.TestCase):
    def test_id_name_and_aliases(self):
        self.assertEqual(resolve_category("RAG"), "cat:rag_retrieval")
        self.assertEqual(resolve_category("the RAG category"), "cat:rag_retrieval")
        self.assertEqual(resolve_category("RAG & Retrieval"), "cat:rag_retrieval")
        self.assertEqual(resolve_category("cat:rag_retrieval"), "cat:rag_retrieval")
        self.assertEqual(resolve_category("rag_retrieval"), "cat:rag_retrieval")
        self.assertEqual(resolve_category("agentic"), "cat:agentic_ai")
        self.assertEqual(resolve_category("AI coding tools"), "cat:ai_coding_tools")
        self.assertEqual(resolve_category("LLM & GenAI"), "cat:llm_genai")
        self.assertEqual(resolve_category("Cloud & DevOps"), "cat:cloud_devops")
        self.assertEqual(resolve_category("infrastructure"), "cat:cloud_devops")

    def test_trend_only_ai_categories(self):
        for text in ("any AI skill", "AI overall", "cat:ai_any", "Any AI skill"):
            self.assertEqual(resolve_category(text, trends=True), "cat:ai_any", text)
        for text in ("AI without MLOps", "AI excluding ML", "cat:ai_any_excl_mlops"):
            self.assertEqual(resolve_category(text, trends=True), "cat:ai_any_excl_mlops", text)
        with self.assertRaises(NameResolutionError):  # not a graph vertex
            resolve_category("any AI skill")
        self.assertEqual(resolve_subject("any AI skill"), "cat:ai_any")
        self.assertEqual(resolve_subject("MCP"), "skill:mcp")
        with self.assertRaises(NameResolutionError):
            resolve_subject("quantum basket weaving")

    def test_unknown(self):
        with self.assertRaises(NameResolutionError) as ctx:
            resolve_category("Agentik AI")
        self.assertIn("Agentic AI", str(ctx.exception))

    def test_subject_prefers_skill_unless_prefixed(self):
        self.assertEqual(resolve_subject("RAG"), "skill:rag")
        self.assertEqual(resolve_subject("cat:rag_retrieval"), "cat:rag_retrieval")


class ResolveRoleTest(unittest.TestCase):
    def test_names_and_aliases(self):
        self.assertEqual(resolve_role("backend"), "Backend")
        self.assertEqual(resolve_role("Back-end"), "Backend")
        self.assertEqual(resolve_role("sre"), "DevOps/SRE/Platform")
        self.assertEqual(resolve_role("platform"), "DevOps/SRE/Platform")
        self.assertEqual(resolve_role("DevOps/SRE/Platform"), "DevOps/SRE/Platform")
        self.assertEqual(resolve_role("role:DevOps/SRE/Platform"), "DevOps/SRE/Platform")
        self.assertEqual(resolve_role("ml"), "ML/AI")
        self.assertEqual(resolve_role("AI"), "ML/AI")
        self.assertEqual(resolve_role("fullstack"), "Full-stack")
        self.assertEqual(resolve_role("Frontend roles"), "Frontend")
        self.assertEqual(resolve_role("general swe"), "General SWE")
        self.assertEqual(resolve_role("cloud"), "DevOps/SRE/Platform")
        self.assertEqual(resolve_role("UI"), "Frontend")

    def test_every_vocab_family_resolves_to_itself(self):
        from ai_services import vocab
        from etl.common import load_settings
        families = vocab.role_families(load_settings())
        self.assertEqual(len(families), len(set(families)))
        for family in families:
            self.assertEqual(resolve_role(family), family)

    def test_unknown(self):
        with self.assertRaises(NameResolutionError) as ctx:
            resolve_role("Backedn")
        self.assertIn("Backend", str(ctx.exception))


class ResolveSeniorityTest(unittest.TestCase):
    def test_levels(self):
        self.assertEqual(resolve_seniority("entry"), "Entry")
        self.assertEqual(resolve_seniority("Staff+"), "Staff+")
        self.assertEqual(resolve_seniority("staff"), "Staff+")
        self.assertEqual(resolve_seniority("entry-level"), "Entry")
        self.assertIsNone(resolve_seniority(None))
        self.assertIsNone(resolve_seniority("all"))
        self.assertEqual(resolve_seniority("Unknown"), "Unknown")
        with self.assertRaises(NameResolutionError):
            resolve_seniority("Wizard")

    def test_aliases(self):
        cases = {
            "Senior": ["lead", "Lead", "senior-level", "senior level", "sr"],
            "Entry": ["jr", "Jr.", "junior", "early career", "new grad", "new graduate", "graduate",
                      "entry-level", "entry level"],
            "Mid": ["mid-level", "mid level", "intermediate"],
            "Staff+": ["principal", "staff", "distinguished"],
            "Intern": ["internship", "co-op", "intern"],
        }
        for level, aliases in cases.items():
            for alias in aliases:
                with self.subTest(alias=alias):
                    self.assertEqual(resolve_seniority(alias), level)


if __name__ == "__main__":
    unittest.main()
