import unittest

from agents import ResearchPlan
from pipeline import run_research_pipeline
from policy import (
    CriticReview,
    decide_next_action,
    extract_urls,
    split_report_sections,
    verify_report,
)
from tools import SourceRegistry, make_research_tools


def _make_review(
    depth: int = 8,
    coverage: int = 8,
    grounding: int = 8,
    clarity: int = 8,
    search_gaps: list[str] | None = None,
    writer_fixes: list[str] | None = None,
) -> CriticReview:
    return CriticReview(
        evidence_depth=depth,
        topic_coverage=coverage,
        source_grounding=grounding,
        writing_clarity=clarity,
        strengths=["Clear structure"],
        search_gaps=search_gaps or [],
        writer_fixes=writer_fixes or [],
        verdict="Solid draft",
    )


class PolicyAndVerificationTests(unittest.TestCase):
    def test_extract_urls_deduplicates_and_cleans_punctuation(self):
        text = "See [1](https://example.com/a/), also https://example.com/a and https://foo.org/b."
        urls = extract_urls(text)
        self.assertEqual(urls, ["https://example.com/a/", "https://foo.org/b"])

    def test_verify_report_flags_hallucinated_url(self):
        report = (
            "## Introduction\n"
            + ("Detailed evidence backed by verified sources [1]. " * 12)
            + "\n## Sources\n- https://valid.com/article\n- https://invented.com/fake\n"
        )
        res = verify_report(report, allowed_urls={"https://valid.com/article/"})
        self.assertFalse(res.passed)
        self.assertEqual(res.hallucinated_urls, ["https://invented.com/fake"])

    def test_verify_report_passes_with_verified_sources_and_citations(self):
        report = (
            "## Introduction\n"
            + ("Concrete findings grounded in primary evidence [1, 2]. " * 12)
            + "\n## References\n- https://valid.com/article\n"
        )
        res = verify_report(report, allowed_urls={"https://www.valid.com/article/"})
        self.assertTrue(res.passed)
        self.assertEqual(res.issues, [])

    def test_policy_blocks_pass_when_deterministic_check_fails(self):
        review = _make_review(9, 9, 9, 9)
        bad_report = "## Introduction\nShort [1]\n## Sources\n- https://fake.com"
        det = verify_report(bad_report, allowed_urls={"https://real.com"})
        decision = decide_next_action(review, det, iteration=1, max_iterations=3, best_score=-1.0)
        self.assertEqual(decision.action, "REVISE_WRITING")

    def test_policy_triggers_more_search_on_low_depth(self):
        review = _make_review(depth=5, coverage=6, grounding=8, clarity=8, search_gaps=["topic benchmarks 2026"])
        det = verify_report(
            "## Introduction\n" + ("Content [1]. " * 40) + "\n## Sources\n- https://real.com",
            allowed_urls={"https://real.com"},
        )
        decision = decide_next_action(review, det, iteration=1, max_iterations=3, best_score=-1.0)
        self.assertEqual(decision.action, "MORE_SEARCH")

    def test_policy_stops_on_plateau(self):
        review = _make_review(depth=7, coverage=7, grounding=7, clarity=7, writer_fixes=["Tighten prose"])
        det = verify_report(
            "## Introduction\n" + ("Content [1]. " * 40) + "\n## Sources\n- https://real.com",
            allowed_urls={"https://real.com"},
        )
        decision = decide_next_action(review, det, iteration=2, max_iterations=3, best_score=7.5)
        self.assertEqual(decision.action, "STOP_PLATEAU")

    def test_policy_passes_when_threshold_met(self):
        review = _make_review(depth=8, coverage=9, grounding=8, clarity=8)
        det = verify_report(
            "## Introduction\n" + ("Content [1]. " * 40) + "\n## Sources\n- https://real.com",
            allowed_urls={"https://real.com"},
        )
        decision = decide_next_action(review, det, iteration=1, max_iterations=3, best_score=-1.0)
        self.assertEqual(decision.action, "PASS")

    def test_split_report_sections_separates_headings(self):
        md = (
            "## Introduction\nIntro paragraph.\n\n"
            "## Key Findings\n- Point 1\n- Point 2\n\n"
            "## Sources\n- https://example.com\n"
        )
        sections = split_report_sections(md)
        self.assertEqual([t for t, _ in sections], ["Introduction", "Key Findings", "Sources"])
        self.assertIn("Point 1", sections[1][1])


class ToolsAndPipelineTests(unittest.TestCase):
    def test_source_registry_and_scoped_tools_capture_search_and_scrape(self):
        registry = SourceRegistry()

        def fake_search(query: str, max_results: int = 5):
            return [
                {"title": "Blocked", "url": "https://blocked.test/1", "snippet": "s1", "query": query},
                {"title": "Good", "url": "https://good.test/2", "snippet": "s2", "query": query},
            ]

        def fake_scrape(url: str):
            if "blocked" in url:
                return False, "403 Forbidden"
            return True, "Full scraped body " * 20

        search_tool, scrape_tool = make_research_tools(
            registry,
            assigned_query="test angle",
            search_fn=fake_search,
            scrape_fn=fake_scrape,
        )
        search_out = search_tool.invoke({"query": "test angle"})
        self.assertIn("https://good.test/2", search_out)

        fail_msg = scrape_tool.invoke({"url": "https://blocked.test/1"})
        self.assertIn("Try one other URL", fail_msg)

        ok_msg = scrape_tool.invoke({"url": "https://good.test/2"})
        self.assertIn("Full scraped body", ok_msg)

        sources = registry.list_sources()
        self.assertEqual(len(sources), 2)
        self.assertTrue(sources[0]["scrape_ok"])
        self.assertEqual(sources[0]["url"], "https://good.test/2")

    def test_scoped_tools_enforce_search_and_scrape_budgets(self):
        registry = SourceRegistry()
        search_tool, scrape_tool = make_research_tools(
            registry,
            assigned_query="q",
            max_searches=1,
            max_scrapes=1,
            search_fn=lambda q, max_results=4: [{"title": "T", "url": "https://a.test/1", "snippet": "s", "query": q}],
            scrape_fn=lambda u: (True, "Body text " * 20),
        )
        self.assertIn("https://a.test/1", search_tool.invoke({"query": "q1"}))
        self.assertIn("Search budget reached", search_tool.invoke({"query": "q2"}))
        self.assertIn("Body text", scrape_tool.invoke({"url": "https://a.test/1"}))
        self.assertIn("Scrape budget reached", scrape_tool.invoke({"url": "https://a.test/1"}))

    def test_pipeline_dispatches_parallel_researchers_and_followup_on_more_search(self):
        class FakePlanner:
            def invoke(self, _):
                return ResearchPlan(sub_queries=["q1", "q2"], key_angles=["angle1", "angle2"])

        outer = self

        class FakeWriter:
            def __init__(self):
                self.calls = 0

            def invoke(self, payload):
                self.calls += 1
                if self.calls == 1:
                    outer.assertIn("Brief for q1", payload["researcher_briefs"])
                    return (
                        "## Introduction\n"
                        + ("Initial draft with basic facts [1]. " * 15)
                        + "\n## Sources\n- https://src1.test/a\n"
                    )
                outer.assertIn("Brief for deeper stats", payload["researcher_briefs"])
                return (
                    "## Introduction\n"
                    + ("Expanded draft citing both sources [1][2]. " * 15)
                    + "\n## Sources\n- https://src1.test/a\n- https://src2.test/b\n"
                )

        class FakeCritic:
            def __init__(self):
                self.calls = 0

            def invoke(self, _):
                self.calls += 1
                if self.calls == 1:
                    return _make_review(
                        depth=5,
                        coverage=6,
                        grounding=8,
                        clarity=8,
                        search_gaps=["deeper stats"],
                        writer_fixes=["Integrate source 2"],
                    )
                return _make_review(depth=9, coverage=8, grounding=9, clarity=8)

        def fake_researcher(topic: str, sub_query: str, registry: SourceRegistry, _llm):
            if sub_query == "deeper stats":
                registry.record_search_hits([
                    {"title": "Source 2", "url": "https://src2.test/b", "snippet": "Extra stats", "query": sub_query}
                ])
                registry.record_scrape("https://src2.test/b", True, "Detailed stats from source 2")
            else:
                registry.record_search_hits([
                    {"title": "Source 1", "url": "https://src1.test/a", "snippet": "Overview", "query": sub_query}
                ])
                registry.record_scrape("https://src1.test/a", True, "Overview from source 1")
            return {"query": sub_query, "brief": f"Brief for {sub_query}", "tool_calls": 2, "duration_s": 0.1}

        result = run_research_pipeline(
            topic="AI Agents",
            max_iterations=3,
            chains={"planner": FakePlanner(), "writer": FakeWriter(), "critic": FakeCritic()},
            researcher_runner=fake_researcher,
        )
        self.assertEqual(len(result["iterations"]), 2)
        self.assertEqual(len(result["researcher_briefs"]), 3)
        self.assertEqual(result["best_iteration"], 2)
        self.assertEqual(result["final_decision"]["action"], "PASS")
        self.assertEqual(len(result["sources"]), 2)
        self.assertIn("https://src2.test/b", result["report"])


if __name__ == "__main__":
    unittest.main()
