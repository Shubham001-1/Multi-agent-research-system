from concurrent.futures import ThreadPoolExecutor, as_completed
import time
from typing import Callable

from agents import build_chains, build_researcher_agent
from policy import (
    CriticReview,
    DeterministicCheckResult,
    PolicyDecision,
    decide_next_action,
    verify_report,
)
from tools import SourceRegistry, format_sources_for_prompt, make_research_tools


def _emit(on_event: Callable[[dict], None] | None, event_type: str, message: str, **data) -> None:
    """Safely send a progress event to an optional UI/CLI callback."""
    if on_event is not None:
        on_event({"type": event_type, "message": message, **data})


def _run_single_researcher(topic: str, sub_query: str, registry: SourceRegistry, llm) -> dict:
    """Invoke one autonomous tool-calling Researcher Agent for an assigned sub-question."""
    t0 = time.perf_counter()
    tools = make_research_tools(registry, assigned_query=sub_query, max_searches=2, max_scrapes=2)
    agent = build_researcher_agent(tools=tools, llm=llm)
    result = agent.invoke(
        {
            "messages": [
                (
                    "user",
                    f"Main Research Topic: {topic}\n"
                    f"Your Assigned Sub-Question: {sub_query}\n\n"
                    "Do 1 focused `web_search`, scrape 1-2 authoritative URLs with `scrape_url`, "
                    "and return your Evidence Brief.",
                )
            ]
        },
        config={"recursion_limit": 16},
    )
    messages = result.get("messages", [])
    tool_calls = sum(len(getattr(m, "tool_calls", None) or []) for m in messages)
    brief = messages[-1].text if messages else ""
    return {
        "query": sub_query,
        "brief": brief,
        "tool_calls": tool_calls,
        "duration_s": round(time.perf_counter() - t0, 2),
    }


def _dispatch_researchers(
    topic: str,
    queries: list[str],
    registry: SourceRegistry,
    llm,
    researcher_runner,
    on_event: Callable[[dict], None] | None = None,
    phase_label: str = "Initial",
) -> list[dict]:
    """Run one autonomous Researcher Agent per query concurrently."""
    briefs_by_idx: dict[int, dict] = {}
    errors: list[str] = []

    with ThreadPoolExecutor(max_workers=min(2, max(1, len(queries)))) as pool:
        future_map = {
            pool.submit(researcher_runner, topic, q, registry, llm): (idx, q)
            for idx, q in enumerate(queries, start=1)
        }
        for fut in as_completed(future_map):
            idx, q = future_map[fut]
            try:
                res = fut.result()
                briefs_by_idx[idx] = res
                _emit(
                    on_event,
                    "researcher_done",
                    f"{phase_label} Researcher #{idx} finished '{q}' "
                    f"({res.get('tool_calls', 0)} tool calls in {res.get('duration_s', 0)}s).",
                    query=q,
                )
            except Exception as exc:
                errors.append(f"Researcher #{idx} ({q}): {exc}")
                _emit(
                    on_event,
                    "researcher_error",
                    f"{phase_label} Researcher #{idx} failed on '{q}': {exc}",
                    query=q,
                )

    ordered_briefs = [briefs_by_idx[i] for i in sorted(briefs_by_idx)]
    if not ordered_briefs and errors:
        raise RuntimeError("All researcher agents failed: " + "; ".join(errors))
    return ordered_briefs


def _format_researcher_briefs(briefs: list[dict]) -> str:
    """Format parallel Researcher Agent outputs for the Synthesizer Writer."""
    blocks = []
    for idx, item in enumerate(briefs, start=1):
        blocks.append(
            f"### Researcher Agent #{idx} (Sub-Question: {item['query']})\n"
            f"{item['brief']}"
        )
    return "\n\n".join(blocks)


def run_research_pipeline(
    topic: str,
    max_iterations: int = 3,
    pass_threshold: float = 8.0,
    min_subscore: int = 7,
    chains: dict | None = None,
    researcher_runner=None,
    on_event: Callable[[dict], None] | None = None,
) -> dict:
    """Run the multi-agent research pipeline with autonomous tool-using Researchers and a deterministic policy gate."""
    total_start = time.perf_counter()
    active_chains = chains or build_chains()
    llm = active_chains.get("llm")
    runner = researcher_runner or _run_single_researcher
    registry = SourceRegistry()

    # 1. Plan sub-questions and analytical angles
    t0 = time.perf_counter()
    _emit(on_event, "plan_start", "Planner Agent decomposing topic into parallel sub-questions...")
    plan = active_chains["planner"].invoke({"topic": topic})
    plan_time = round(time.perf_counter() - t0, 2)
    key_angles_text = "\n".join(f"- {angle}" for angle in plan.key_angles)
    _emit(
        on_event,
        "plan_done",
        f"Planned {len(plan.sub_queries)} sub-questions in {plan_time}s.",
        plan=plan.model_dump(),
        duration_s=plan_time,
    )

    # 2. Parallel autonomous Researcher Agents (each uses web_search + scrape_url)
    t1 = time.perf_counter()
    _emit(
        on_event,
        "search_start",
        f"Dispatching {len(plan.sub_queries)} autonomous Researcher Agents in parallel...",
    )
    researcher_briefs = _dispatch_researchers(
        topic=topic,
        queries=plan.sub_queries,
        registry=registry,
        llm=llm,
        researcher_runner=runner,
        on_event=on_event,
        phase_label="Initial",
    )
    sources = registry.list_sources()
    search_time = round(time.perf_counter() - t1, 2)
    if not sources:
        raise RuntimeError("Researcher Agents retrieved no verifiable URLs. Check TAVILY_API_KEY and connectivity.")

    scraped_count = sum(1 for s in sources if s.get("scrape_ok"))
    _emit(
        on_event,
        "search_done",
        f"Researchers gathered {len(sources)} unique sources ({scraped_count} full pages scraped) in {search_time}s.",
        sources_count=len(sources),
        scraped_count=scraped_count,
        duration_s=search_time,
    )

    # 3. Policy-driven iterative Synthesizer -> Deterministic Verifier -> Critic loop
    iterations: list[dict] = []
    previous_report = ""
    revision_instructions = ""
    best_report = ""
    best_score = -1.0
    best_passed_det = False
    best_iteration = 0
    best_review: CriticReview | None = None
    best_det_check: DeterministicCheckResult | None = None
    final_decision: PolicyDecision | None = None

    for iteration in range(1, max_iterations + 1):
        iter_start = time.perf_counter()
        sources = registry.list_sources()
        sources_text = format_sources_for_prompt(sources)
        briefs_text = _format_researcher_briefs(researcher_briefs)
        allowed_urls = registry.allowed_urls()

        _emit(
            on_event,
            "write_start",
            f"Iteration {iteration}/{max_iterations}: Synthesizer Writer drafting from "
            f"{len(researcher_briefs)} agent briefs & {len(sources)} verified sources...",
            iteration=iteration,
        )
        t_write = time.perf_counter()
        report = active_chains["writer"].invoke({
            "topic": topic,
            "key_angles": key_angles_text,
            "researcher_briefs": briefs_text,
            "sources_text": sources_text,
            "previous_report": previous_report or "None (first draft)",
            "revision_instructions": revision_instructions or "None (first draft)",
        })
        write_time = round(time.perf_counter() - t_write, 2)

        det_check = verify_report(report, allowed_urls)
        _emit(
            on_event,
            "verify_done",
            f"Iteration {iteration}: Citation audit {'PASSED' if det_check.passed else 'FLAGGED'} "
            f"({len(det_check.cited_urls)} URLs cited, {len(det_check.hallucinated_urls)} unverified).",
            iteration=iteration,
            det_check=det_check.model_dump(),
        )

        _emit(
            on_event,
            "critic_start",
            f"Iteration {iteration}: Critic evaluating draft against 4-axis rubric...",
            iteration=iteration,
        )
        t_critic = time.perf_counter()
        review: CriticReview = active_chains["critic"].invoke({
            "topic": topic,
            "key_angles": key_angles_text,
            "sources_text": sources_text,
            "report": report,
        })
        critic_time = round(time.perf_counter() - t_critic, 2)

        decision = decide_next_action(
            review=review,
            det_check=det_check,
            iteration=iteration,
            max_iterations=max_iterations,
            best_score=best_score,
            pass_threshold=pass_threshold,
            min_subscore=min_subscore,
        )

        is_better = (
            (det_check.passed and not best_passed_det)
            or (det_check.passed == best_passed_det and decision.score > best_score)
        )
        if is_better:
            best_report = report
            best_score = decision.score
            best_passed_det = det_check.passed
            best_iteration = iteration
            best_review = review
            best_det_check = det_check

        iter_total = round(time.perf_counter() - iter_start, 2)
        iter_record = {
            "iteration": iteration,
            "report": report,
            "review": review.model_dump(),
            "det_check": det_check.model_dump(),
            "decision": decision.model_dump(),
            "sources_count": len(sources),
            "write_time_s": write_time,
            "critic_time_s": critic_time,
            "duration_s": iter_total,
        }
        iterations.append(iter_record)
        final_decision = decision

        _emit(
            on_event,
            "iter_done",
            f"Iteration {iteration} score: {decision.score}/10 -> Policy: {decision.action} ({decision.reason})",
            iteration=iteration,
            record=iter_record,
        )

        if decision.action in ("PASS", "STOP_MAX_ITER", "STOP_PLATEAU"):
            break

        previous_report = report
        combined_fixes = [*det_check.issues, *review.writer_fixes]
        revision_instructions = "\n".join(f"- {fix}" for fix in combined_fixes) or "Improve depth and precision."

        if decision.action == "MORE_SEARCH" and review.search_gaps:
            follow_up_queries = review.search_gaps[:1]
            prev_count = len(sources)
            _emit(
                on_event,
                "followup_search_start",
                f"Dispatching follow-up Researcher Agent(s) for {len(follow_up_queries)} gap(s): {', '.join(follow_up_queries)}",
                queries=follow_up_queries,
            )
            extra_briefs = _dispatch_researchers(
                topic=topic,
                queries=follow_up_queries,
                registry=registry,
                llm=llm,
                researcher_runner=runner,
                on_event=on_event,
                phase_label="Follow-up",
            )
            researcher_briefs.extend(extra_briefs)
            sources = registry.list_sources()
            _emit(
                on_event,
                "followup_search_done",
                f"Follow-up research complete (+{len(sources) - prev_count} new sources, total: {len(sources)}).",
                added_count=len(sources) - prev_count,
                total_sources=len(sources),
            )

    total_time = round(time.perf_counter() - total_start, 2)
    return {
        "topic": topic,
        "plan": plan.model_dump(),
        "researcher_briefs": researcher_briefs,
        "sources": registry.list_sources(),
        "iterations": iterations,
        "report": best_report,
        "best_score": best_score,
        "best_iteration": best_iteration,
        "best_review": best_review.model_dump() if best_review else {},
        "best_det_check": best_det_check.model_dump() if best_det_check else {},
        "final_decision": final_decision.model_dump() if final_decision else {},
        "total_duration_s": total_time,
    }


if __name__ == "__main__":
    topic_input = input("\nEnter a research topic: ").strip()
    if not topic_input:
        raise SystemExit("Topic cannot be empty.")

    def _cli_logger(event: dict) -> None:
        print(f"[{event['type']}] {event['message']}")

    result = run_research_pipeline(topic_input, on_event=_cli_logger)
    print("\n" + "=" * 60)
    print(f"FINAL REPORT (Best Iteration #{result['best_iteration']}, Score: {result['best_score']}/10)")
    print("=" * 60)
    print(result["report"])
    print("\nPolicy Outcome:", result["final_decision"])
