from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

from policy import CriticReview

load_dotenv()

DEFAULT_MODEL = "gemini-3.5-flash-lite"

RESEARCHER_SYSTEM_PROMPT = """You are a focused Research Investigator Agent.
Your job is to investigate ONE assigned sub-question efficiently within a strict tool budget.

Workflow:
1. Run 1 focused `web_search` on your assigned sub-question.
2. Pick the 1-2 best authoritative URLs from those results and call `scrape_url` (prefer calling them together in one step).
3. If `scrape_url` fails or a budget limit is reached, do NOT keep looping—immediately synthesize what you already gathered.
4. Return a concise, dense **Evidence Brief** containing:
   - Key factual findings (with concrete metrics, dates, or mechanisms)
   - Any caveats or conflicting figures
   - Exact URLs used

Never invent numbers, quotes, or URLs that did not come from tool outputs."""


class ResearchPlan(BaseModel):
    """Structured search plan decomposed by the Planner chain."""

    sub_queries: list[str] = Field(
        min_length=2,
        max_length=2,
        description="2 distinct, complementary research sub-questions covering the core angles of the topic.",
    )
    key_angles: list[str] = Field(
        min_length=2,
        max_length=4,
        description="Key questions or themes the final report must address.",
    )


def build_rate_limiter(max_rpm: float = 12.0) -> InMemoryRateLimiter:
    """Create a thread-safe token-bucket limiter sized safely below Gemini free-tier 15 RPM."""
    return InMemoryRateLimiter(
        requests_per_second=max_rpm / 60.0,
        check_every_n_seconds=0.25,
        max_bucket_size=3,
    )


def get_llm(
    model: str = DEFAULT_MODEL,
    timeout: int = 60,
    max_retries: int = 4,
    rate_limiter: InMemoryRateLimiter | None = None,
) -> ChatGoogleGenerativeAI:
    """Create a configured, rate-limited Gemini chat model lazily."""
    return ChatGoogleGenerativeAI(
        model=model,
        timeout=timeout,
        max_retries=max_retries,
        rate_limiter=rate_limiter or build_rate_limiter(),
    )


def build_researcher_agent(tools: list, llm: ChatGoogleGenerativeAI | None = None):
    """Build an autonomous tool-using Researcher Agent via LangChain create_agent."""
    model = llm or get_llm()
    return create_agent(
        model=model,
        tools=tools,
        system_prompt=RESEARCHER_SYSTEM_PROMPT,
        name="researcher_agent",
    )


planner_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an expert research planner. Break a research topic into focused, "
        "non-overlapping sub-questions for parallel investigator agents and key analytical angles.",
    ),
    (
        "human",
        "Topic: {topic}\n\n"
        "Create 2 distinct, high-impact sub-questions for parallel Researcher Agents to investigate, "
        "plus 3-4 key angles the final report must cover.",
    ),
])

writer_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an expert research synthesizer. Combine the findings from multiple independent "
        "Researcher Agents into a clear, factual report grounded strictly in the numbered verified "
        "sources provided. Highlight agreements, trade-offs, or contradictions across findings. "
        "Never invent URLs or facts.",
    ),
    (
        "human",
        """Write a detailed, factual research report on the topic below.

Topic: {topic}

Key Angles to Cover:
{key_angles}

Evidence Briefs from Parallel Researcher Agents:
{researcher_briefs}

Numbered Verified Sources (use ONLY these URLs and [n] indices):
{sources_text}

Previous Draft (empty on first pass):
{previous_report}

Revision Instructions to Fix (empty on first pass):
{revision_instructions}

Requirements:
- Synthesize across the Researcher Agents' briefs rather than repeating one source verbatim.
- Use inline numeric citations like [1], [2] tied strictly to the Numbered Verified Sources above.
- Structure the report with Markdown headings:
  ## Introduction
  ## Key Findings (at least 3 well-explained, evidence-backed points)
  ## Conclusion
  ## Sources (list ONLY the verified URLs from the Numbered Verified Sources above)
- If Revision Instructions are provided, fix every listed issue while preserving accurate parts of the previous draft.""",
    ),
])

critic_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a strict, evidence-focused research critic. Score honestly across all four "
        "rubric dimensions without inflating scores. Diagnose concrete gaps in research vs. writing.",
    ),
    (
        "human",
        """Topic: {topic}

Key Angles Expected:
{key_angles}

Numbered Verified Sources Available:
{sources_text}

Draft Report to Evaluate:
{report}

Rubric (score each 1-10 strictly):
- evidence_depth: concrete data, examples, metrics, and specifics (not vague generalities)
- topic_coverage: covers all key angles of the topic thoroughly
- source_grounding: claims match the provided sources and use inline [n] citations accurately
- writing_clarity: clear synthesis across findings, crisp structure, no fluff

If evidence_depth or topic_coverage is weak because the retrieved sources lack information,
provide 1-2 specific follow-up research questions in search_gaps for a Researcher Agent to investigate.
Otherwise leave search_gaps empty.
Always provide concrete, actionable edits in writer_fixes if any dimension is below 9.""",
    ),
])


def build_chains(llm: ChatGoogleGenerativeAI | None = None) -> dict:
    """Build the planner, synthesizer writer, structured critic, and shared LLM."""
    model = llm or get_llm()
    return {
        "llm": model,
        "planner": planner_prompt | model.with_structured_output(ResearchPlan),
        "writer": writer_prompt | model | StrOutputParser(),
        "critic": critic_prompt | model.with_structured_output(CriticReview),
    }
