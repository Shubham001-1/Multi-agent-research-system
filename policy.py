import re
from typing import Literal

from pydantic import BaseModel, Field

from tools import normalize_url

_URL_PATTERN = re.compile(r"https?://[^\s\)\]\}>\"',;]+")
_INLINE_CITATION_PATTERN = re.compile(r"\[\s*\d+(?:\s*[-,–]\s*\d+)*\s*\]")


def _canonical_citation_key(url: str) -> str:
    """Normalize scheme and optional www. prefix when comparing cited URLs to retrieved sources."""
    norm = normalize_url(url).lower()
    norm = re.sub(r"^https?://", "https://", norm)
    norm = re.sub(r"^https://www\.", "https://", norm)
    return norm


class CriticReview(BaseModel):
    """Structured rubric evaluation produced by the Critic LLM."""

    evidence_depth: int = Field(ge=1, le=10, description="Depth of concrete facts, metrics, and specifics.")
    topic_coverage: int = Field(ge=1, le=10, description="How thoroughly all key angles of the topic are answered.")
    source_grounding: int = Field(ge=1, le=10, description="Accuracy of claims and alignment with provided sources.")
    writing_clarity: int = Field(ge=1, le=10, description="Structure, clarity, synthesis, and readability.")
    strengths: list[str] = Field(default_factory=list, description="Specific strengths of the draft.")
    search_gaps: list[str] = Field(
        default_factory=list,
        description="Targeted follow-up web search queries if evidence/coverage is lacking; empty if sufficient.",
    )
    writer_fixes: list[str] = Field(
        default_factory=list,
        description="Concrete revision instructions for the Writer on the next draft.",
    )
    verdict: str = Field(description="Concise one-line summary of the draft quality.")


class DeterministicCheckResult(BaseModel):
    """Objective programmatic checks run on every draft before policy routing."""

    passed: bool
    cited_urls: list[str] = Field(default_factory=list)
    hallucinated_urls: list[str] = Field(default_factory=list)
    has_sources_section: bool = False
    has_inline_citations: bool = False
    issues: list[str] = Field(default_factory=list)


ActionType = Literal[
    "PASS",
    "MORE_SEARCH",
    "REVISE_WRITING",
    "STOP_MAX_ITER",
    "STOP_PLATEAU",
]


class PolicyDecision(BaseModel):
    """Deterministic routing decision derived from rubric scores, thresholds, and invariant checks."""

    action: ActionType
    score: float
    reason: str


def extract_urls(text: str) -> list[str]:
    """Extract unique HTTP(S) URLs from markdown/text in appearance order."""
    seen: set[str] = set()
    urls: list[str] = []
    for raw in _URL_PATTERN.findall(text or ""):
        cleaned = raw.rstrip(".,;:!?)]}")
        norm = normalize_url(cleaned)
        if norm and norm not in seen:
            seen.add(norm)
            urls.append(cleaned)
    return urls


def verify_report(report: str, allowed_urls: set[str]) -> DeterministicCheckResult:
    """Run deterministic anti-hallucination and formatting checks against retrieved sources."""
    norm_allowed = {_canonical_citation_key(u) for u in allowed_urls if u}
    cited_urls = extract_urls(report)
    hallucinated_urls = [u for u in cited_urls if _canonical_citation_key(u) not in norm_allowed]

    has_sources_section = bool(
        re.search(r"(?im)^(?:#{1,6}\s*(?:sources|references)\b|\*\*(?:sources|references)\*\*:?)", report or "")
    )
    has_inline_citations = bool(_INLINE_CITATION_PATTERN.search(report or ""))

    issues: list[str] = []
    if hallucinated_urls:
        issues.append(
            "Remove unverified URL(s) not found in gathered sources: "
            + ", ".join(hallucinated_urls)
        )
    if not cited_urls or not has_sources_section:
        issues.append("Include a 'Sources' section listing verified URLs from the gathered research.")
    if not has_inline_citations:
        issues.append("Add inline numbered citations like [1], [2] tied to the gathered sources.")
    if len((report or "").strip()) < 400:
        issues.append("Expand the report with deeper findings supported by the gathered sources.")

    return DeterministicCheckResult(
        passed=len(issues) == 0,
        cited_urls=cited_urls,
        hallucinated_urls=hallucinated_urls,
        has_sources_section=has_sources_section,
        has_inline_citations=has_inline_citations,
        issues=issues,
    )


def compute_overall_score(review: CriticReview) -> float:
    """Compute the mean score across the four rubric dimensions."""
    total = (
        review.evidence_depth
        + review.topic_coverage
        + review.source_grounding
        + review.writing_clarity
    )
    return round(total / 4.0, 2)


def decide_next_action(
    review: CriticReview,
    det_check: DeterministicCheckResult,
    iteration: int,
    max_iterations: int,
    best_score: float,
    pass_threshold: float = 8.0,
    min_subscore: int = 7,
) -> PolicyDecision:
    """Apply deterministic threshold, invariant, and plateau rules to choose the next step."""
    score = compute_overall_score(review)
    min_dim = min(
        review.evidence_depth,
        review.topic_coverage,
        review.source_grounding,
        review.writing_clarity,
    )

    if not det_check.passed:
        if iteration >= max_iterations:
            return PolicyDecision(
                action="STOP_MAX_ITER",
                score=score,
                reason=f"Reached max iterations ({max_iterations}) with deterministic check issues remaining.",
            )
        return PolicyDecision(
            action="REVISE_WRITING",
            score=score,
            reason="Deterministic citation/structure check failed: " + "; ".join(det_check.issues),
        )

    if score >= pass_threshold and min_dim >= min_subscore:
        return PolicyDecision(
            action="PASS",
            score=score,
            reason=f"Passed quality gate (score {score}/10 >= {pass_threshold}, min sub-score {min_dim} >= {min_subscore}).",
        )

    if iteration >= max_iterations:
        return PolicyDecision(
            action="STOP_MAX_ITER",
            score=score,
            reason=f"Reached max iterations ({max_iterations}); keeping highest-scoring draft.",
        )

    if iteration > 1 and score <= best_score:
        return PolicyDecision(
            action="STOP_PLATEAU",
            score=score,
            reason=f"Score plateaued ({score}/10 vs best {best_score}/10); stopping to avoid diminishing returns.",
        )

    if (review.evidence_depth < min_subscore or review.topic_coverage < min_subscore) and review.search_gaps:
        return PolicyDecision(
            action="MORE_SEARCH",
            score=score,
            reason=(
                f"Research depth/coverage below {min_subscore} "
                f"(depth={review.evidence_depth}, coverage={review.topic_coverage}); "
                "running targeted follow-up search."
            ),
        )

    return PolicyDecision(
        action="REVISE_WRITING",
        score=score,
        reason=f"Score {score}/10 below threshold {pass_threshold}; revising draft with critic fixes.",
    )


def split_report_sections(report: str) -> list[tuple[str, str]]:
    """Split a Markdown report on level-2 headings (##) into (title, body) pairs."""
    sections: list[tuple[str, str]] = []
    current_title = "Overview"
    buffer: list[str] = []

    for line in (report or "").splitlines():
        heading_match = re.match(r"^##\s+(.+?)\s*$", line)
        if heading_match:
            body = "\n".join(buffer).strip()
            if body:
                sections.append((current_title, body))
            current_title = heading_match.group(1)
            buffer = []
        else:
            buffer.append(line)

    trailing = "\n".join(buffer).strip()
    if trailing:
        sections.append((current_title, trailing))

    return sections

