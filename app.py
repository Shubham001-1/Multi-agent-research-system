import html
import time
from urllib.parse import urlparse

import streamlit as st

from pipeline import run_research_pipeline
from policy import split_report_sections


def _select_sample_topic(sample_text: str) -> None:
    """Update topic_input safely before widget instantiation on rerun."""
    st.session_state.topic_input = sample_text


_THEMES = {
    "Light": {
        "bg_canvas": "#F5F6F8",
        "bg_surface": "#FFFFFF",
        "bg_elevated": "#F8FAFC",
        "bg_code": "#EEF2F6",
        "ink_code": "#0F172A",
        "border_subtle": "#E2E6EE",
        "border_strong": "#CBD5E1",
        "ink_primary": "#111827",
        "ink_prose": "#1F2937",
        "ink_secondary": "#374151",
        "ink_muted": "#4B5563",
        "placeholder": "#6B7280",
        "accent": "#1E40AF",
        "accent_hover": "#1D4ED8",
        "accent_soft": "#EFF6FF",
        "accent_border": "#BFDBFE",
        "pass_ink": "#065F46",
        "pass_bg": "#ECFDF5",
        "pass_border": "#A7F3D0",
        "snippet_ink": "#374151",
        "snippet_bg": "#F3F4F6",
        "snippet_border": "#D1D5DB",
        "header_bg": "rgba(245, 246, 248, 0.88)",
    },
    "Dark": {
        "bg_canvas": "#0B1120",
        "bg_surface": "#111827",
        "bg_elevated": "#1E293B",
        "bg_code": "#1E293B",
        "ink_code": "#93C5FD",
        "border_subtle": "#1F2937",
        "border_strong": "#334155",
        "ink_primary": "#F8FAFC",
        "ink_prose": "#E2E8F0",
        "ink_secondary": "#CBD5E1",
        "ink_muted": "#94A3B8",
        "placeholder": "#94A3B8",
        "accent": "#3B82F6",
        "accent_hover": "#60A5FA",
        "accent_soft": "rgba(59, 130, 246, 0.14)",
        "accent_border": "rgba(59, 130, 246, 0.35)",
        "pass_ink": "#34D399",
        "pass_bg": "rgba(16, 185, 129, 0.14)",
        "pass_border": "rgba(16, 185, 129, 0.35)",
        "snippet_ink": "#CBD5E1",
        "snippet_bg": "#1E293B",
        "snippet_border": "#334155",
        "header_bg": "rgba(11, 17, 32, 0.88)",
    },
}


# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Research Desk · Evidence-Based Synthesis",
    page_icon="📑",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Session State ─────────────────────────────────────────────────────────────
if "pipeline_output" not in st.session_state:
    st.session_state.pipeline_output = None
if "trace_logs" not in st.session_state:
    st.session_state.trace_logs = []
if "topic_input" not in st.session_state:
    st.session_state.topic_input = ""
if "theme_mode" not in st.session_state:
    st.session_state.theme_mode = "Light"

# ── Sidebar: Theme + Research Controls & Methodology ──────────────────────────
with st.sidebar:
    st.markdown("### Appearance")
    theme_choice = st.radio(
        "Color Mode",
        options=["Light", "Dark"],
        horizontal=True,
        key="theme_mode",
    )

    st.divider()
    st.markdown("### Research Parameters")
    max_iterations = st.slider(
        "Max Revision Cycles",
        min_value=1,
        max_value=4,
        value=3,
        help="Maximum Draft -> Audit -> Revise cycles before stopping.",
    )
    pass_threshold = st.slider(
        "Quality Pass Threshold",
        min_value=6.5,
        max_value=9.5,
        value=8.0,
        step=0.5,
        help="Minimum average rubric score required to pass.",
    )

    st.divider()
    st.markdown("### Pipeline Architecture")
    st.markdown(
        "1. **Planner Agent**: Decomposes topic into 2 complementary sub-questions.\n"
        "2. **Parallel Researcher Agents**: Autonomous `create_agent` investigators use `web_search` and `scrape_url` concurrently.\n"
        "3. **Synthesizer Writer**: Merges all agents' evidence briefs with inline `[n]` citations.\n"
        "4. **Deterministic Audit**: Verifies every cited URL against the tool-captured `SourceRegistry`.\n"
        "5. **Policy Gate**: Code routes `MORE_SEARCH` (dispatches follow-up Researcher), `REVISE_WRITING`, `PASS`, or plateau stop."
    )

    if st.session_state.pipeline_output is not None:
        st.divider()
        if st.button("Clear Current Report", use_container_width=True):
            st.session_state.pipeline_output = None
            st.session_state.trace_logs = []
            st.rerun()

t = _THEMES[theme_choice]

# ── Dynamic Light/Dark Editorial CSS ──────────────────────────────────────────
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=Newsreader:opsz,wght@6..72,500;6..72,600;6..72,700&family=IBM+Plex+Mono:wght@400;500&display=swap');

:root {{
    --bg-canvas: {t['bg_canvas']};
    --bg-surface: {t['bg_surface']};
    --bg-elevated: {t['bg_elevated']};
    --bg-code: {t['bg_code']};
    --ink-code: {t['ink_code']};
    --border-subtle: {t['border_subtle']};
    --border-strong: {t['border_strong']};
    --ink-primary: {t['ink_primary']};
    --ink-prose: {t['ink_prose']};
    --ink-secondary: {t['ink_secondary']};
    --ink-muted: {t['ink_muted']};
    --placeholder: {t['placeholder']};
    --accent: {t['accent']};
    --accent-hover: {t['accent_hover']};
    --accent-soft: {t['accent_soft']};
    --accent-border: {t['accent_border']};
    --pass-ink: {t['pass_ink']};
    --pass-bg: {t['pass_bg']};
    --pass-border: {t['pass_border']};
    --snippet-ink: {t['snippet_ink']};
    --snippet-bg: {t['snippet_bg']};
    --snippet-border: {t['snippet_border']};
    --header-bg: {t['header_bg']};
}}

.stApp {{
    background-color: var(--bg-canvas);
    color: var(--ink-primary);
    font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}}

#MainMenu, footer {{ visibility: hidden; }}
header[data-testid="stHeader"] {{
    background: var(--header-bg);
    backdrop-filter: blur(6px);
}}

[data-testid="stMainBlockContainer"] {{
    max-width: 980px;
    margin: 0 auto;
    padding: 1.5rem 2rem 4rem 2rem;
}}

/* Sidebar surface & explicit contrast */
[data-testid="stSidebar"] {{
    background-color: var(--bg-surface);
    border-right: 1px solid var(--border-subtle);
}}
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] li,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] span {{
    color: var(--ink-primary);
}}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{
    color: var(--ink-muted);
}}

/* Inline code contrast everywhere (main + sidebar) */
code,
pre,
[data-testid="stMarkdownContainer"] code,
[data-testid="stSidebar"] code {{
    background-color: var(--bg-code) !important;
    color: var(--ink-code) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 4px !important;
    padding: 0.1rem 0.38rem !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.84em !important;
}}

/* Masthead */
.portal-masthead {{
    border-bottom: 1px solid var(--border-subtle);
    padding-bottom: 1rem;
    margin-bottom: 1.5rem;
}}
.portal-kicker {{
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    font-weight: 500;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 0.35rem;
}}
.portal-title {{
    font-family: 'Newsreader', Georgia, serif;
    font-size: 2rem;
    font-weight: 600;
    line-height: 1.15;
    color: var(--ink-primary);
    margin: 0;
}}
.portal-subtitle {{
    font-size: 0.95rem;
    color: var(--ink-secondary);
    margin-top: 0.35rem;
    line-height: 1.5;
}}

/* Input & placeholder contrast */
.stTextInput > div > div > input {{
    background-color: var(--bg-elevated) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: 6px !important;
    color: var(--ink-primary) !important;
    -webkit-text-fill-color: var(--ink-primary) !important;
    caret-color: var(--accent) !important;
    font-size: 0.98rem !important;
    padding: 0.6rem 0.85rem !important;
}}
.stTextInput > div > div > input::placeholder {{
    color: var(--placeholder) !important;
    -webkit-text-fill-color: var(--placeholder) !important;
    opacity: 1 !important;
}}
.stTextInput > div > div > input:focus {{
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px var(--accent-soft) !important;
}}
.stTextInput > label {{
    font-size: 0.84rem !important;
    font-weight: 600 !important;
    color: var(--ink-secondary) !important;
}}

/* Buttons */
div.stButton > button[kind="primary"] {{
    background-color: var(--accent) !important;
    color: #FFFFFF !important;
    border: 1px solid var(--accent) !important;
    border-radius: 6px !important;
    font-weight: 500 !important;
    padding: 0.58rem 1.2rem !important;
}}
div.stButton > button[kind="primary"]:hover {{
    background-color: var(--accent-hover) !important;
    border-color: var(--accent-hover) !important;
}}
div.stButton > button[kind="secondary"],
div[data-testid="stDownloadButton"] > button {{
    background-color: var(--bg-elevated) !important;
    color: var(--ink-primary) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: 6px !important;
    font-size: 0.83rem !important;
}}
div.stButton > button[kind="secondary"]:hover,
div[data-testid="stDownloadButton"] > button:hover {{
    border-color: var(--accent) !important;
    color: var(--accent) !important;
}}

/* Cards & bordered containers */
[data-testid="stVerticalBlockBorderWrapper"] {{
    background-color: var(--bg-surface);
    border: 1px solid var(--border-subtle) !important;
    border-radius: 8px !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}}

/* Captions, metrics, expanders, status */
[data-testid="stCaptionContainer"] p {{
    color: var(--ink-muted) !important;
}}
[data-testid="stMetricLabel"] p {{
    color: var(--ink-muted) !important;
}}
[data-testid="stMetricValue"] {{
    color: var(--ink-primary) !important;
}}
[data-testid="stExpander"] {{
    background-color: var(--bg-elevated) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 6px !important;
}}
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p {{
    color: var(--ink-primary) !important;
}}
[data-testid="stStatusWidget"] {{
    background-color: var(--bg-surface) !important;
    border: 1px solid var(--border-subtle) !important;
    color: var(--ink-primary) !important;
}}

/* Comfortable 68ch reading measure inside tabs */
.report-section-title {{
    font-family: 'Newsreader', Georgia, serif;
    font-size: 1.38rem;
    font-weight: 600;
    color: var(--ink-primary);
    border-bottom: 1px solid var(--border-subtle);
    padding-bottom: 0.5rem;
    margin-bottom: 1rem;
    max-width: 68ch;
}}
[data-testid="stTabs"] [data-testid="stMarkdownContainer"] p,
[data-testid="stTabs"] [data-testid="stMarkdownContainer"] li {{
    max-width: 68ch;
    font-size: 1.02rem;
    line-height: 1.78;
    color: var(--ink-prose);
    margin-bottom: 0.85rem;
}}
[data-testid="stTabs"] [data-testid="stMarkdownContainer"] h3,
[data-testid="stTabs"] [data-testid="stMarkdownContainer"] h4 {{
    font-family: 'IBM Plex Sans', sans-serif;
    font-weight: 600;
    color: var(--ink-primary);
    margin-top: 1.25rem;
    margin-bottom: 0.5rem;
    max-width: 68ch;
}}
[data-testid="stTabs"] [data-testid="stMarkdownContainer"] a {{
    color: var(--accent);
}}
[data-testid="stTabs"] [data-testid="stMarkdownContainer"] ul,
[data-testid="stTabs"] [data-testid="stMarkdownContainer"] ol {{
    padding-left: 1.35rem;
    max-width: 68ch;
}}

/* KPI summary cards */
.kpi-tile {{
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 8px;
    padding: 0.9rem 1rem;
}}
.kpi-label {{
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--ink-muted);
    margin-bottom: 0.25rem;
}}
.kpi-value {{
    font-size: 1.22rem;
    font-weight: 600;
    color: var(--ink-primary);
}}
.kpi-value.pass {{ color: var(--pass-ink); }}
.kpi-value.accent {{ color: var(--accent); }}

/* Source cards */
.source-card-header {{
    display: flex;
    align-items: baseline;
    gap: 0.6rem;
    flex-wrap: wrap;
    margin-bottom: 0.35rem;
}}
.source-index {{
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.78rem;
    font-weight: 500;
    color: var(--accent);
    background: var(--accent-soft);
    border: 1px solid var(--accent-border);
    border-radius: 4px;
    padding: 0.1rem 0.42rem;
}}
.source-title-link {{
    font-size: 1rem;
    font-weight: 600;
    color: var(--ink-primary);
    text-decoration: none;
}}
.source-title-link:hover {{
    color: var(--accent);
    text-decoration: underline;
}}
.source-meta {{
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.75rem;
    color: var(--ink-muted);
    margin-bottom: 0.45rem;
    word-break: break-all;
}}
.badge {{
    display: inline-block;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.7rem;
    padding: 0.12rem 0.5rem;
    border-radius: 4px;
    font-weight: 500;
}}
.badge-ok {{ background: var(--pass-bg); color: var(--pass-ink); border: 1px solid var(--pass-border); }}
.badge-snippet {{ background: var(--snippet-bg); color: var(--snippet-ink); border: 1px solid var(--snippet-border); }}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {{
    gap: 0.5rem;
    border-bottom: 1px solid var(--border-subtle);
}}
.stTabs [data-baseweb="tab"] {{
    font-size: 0.9rem;
    font-weight: 500;
    color: var(--ink-secondary);
    padding: 0.6rem 1rem;
}}
.stTabs [aria-selected="true"] {{
    color: var(--accent) !important;
    border-bottom-color: var(--accent) !important;
}}
</style>
""", unsafe_allow_html=True)

# ── Masthead ──────────────────────────────────────────────────────────────────
st.markdown("""
<div class="portal-masthead">
    <div class="portal-kicker">Research Synthesis & Verification Portal</div>
    <h1 class="portal-title">Evidence-Grounded Research Desk</h1>
    <div class="portal-subtitle">
        Multi-query retrieval, verified source extraction, and iterative quality auditing.
    </div>
</div>
""", unsafe_allow_html=True)

# ── Search Input Card ─────────────────────────────────────────────────────────
with st.container(border=True):
    col_q, col_btn = st.columns([4.2, 1.3], vertical_alignment="bottom")
    with col_q:
        topic = st.text_input(
            "Research Question or Topic",
            placeholder="e.g., Grid-scale battery storage economics and LFP vs sodium-ion trends in 2026",
            key="topic_input",
        )
    with col_btn:
        run_btn = st.button("Generate Brief", type="primary", use_container_width=True)

    sample_topics = [
        "Solid-state EV battery commercialization 2026",
        "Enterprise AI agent reliability and evaluation benchmarks",
        "Global offshore wind supply chain bottlenecks",
    ]
    st.caption("Suggested topics:")
    s_cols = st.columns(len(sample_topics))
    for idx, sample in enumerate(sample_topics):
        with s_cols[idx]:
            st.button(
                sample,
                key=f"sample_{idx}",
                type="secondary",
                use_container_width=True,
                on_click=_select_sample_topic,
                args=(sample,),
            )

# ── Pipeline Execution ────────────────────────────────────────────────────────
if run_btn:
    if not topic.strip():
        st.warning("Enter a research question or topic before running.")
    else:
        st.session_state.pipeline_output = None
        st.session_state.trace_logs = []
        live_logs: list[str] = []

        with st.status("Running research pipeline...", expanded=True) as status_box:
            log_box = st.empty()

            def on_event(evt: dict) -> None:
                live_logs.append(f"- **{evt['type']}**: {evt['message']}")
                log_box.markdown("\n".join(live_logs))
                status_box.update(label=evt["message"], state="running")

            try:
                output = run_research_pipeline(
                    topic=topic.strip(),
                    max_iterations=max_iterations,
                    pass_threshold=pass_threshold,
                    on_event=on_event,
                )
                st.session_state.pipeline_output = output
                st.session_state.trace_logs = live_logs
                action = output["final_decision"].get("action", "DONE")
                status_box.update(
                    label=f"Completed ({action}) — Score {output['best_score']}/10 in {output['total_duration_s']}s",
                    state="complete",
                    expanded=False,
                )
            except Exception as exc:
                status_box.update(label="Research run stopped due to an error", state="error")
                st.error(str(exc))

# ── Output Workspace ──────────────────────────────────────────────────────────
out = st.session_state.pipeline_output
if out:
    scraped_ok = sum(1 for s in out["sources"] if s.get("scrape_ok"))
    decision = out.get("final_decision", {})
    det_best = out.get("best_det_check", {})
    action = decision.get("action", "N/A")
    score_class = "pass" if out["best_score"] >= pass_threshold else "accent"
    audit_label = "Verified" if det_best.get("passed") else "Flagged"

    st.markdown("")
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f'<div class="kpi-tile"><div class="kpi-label">Quality Score</div>'
            f'<div class="kpi-value {score_class}">{out["best_score"]} / 10</div></div>',
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f'<div class="kpi-tile"><div class="kpi-label">Selected Draft</div>'
            f'<div class="kpi-value">Pass {out["best_iteration"]} of {len(out["iterations"])} ({action})</div></div>',
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f'<div class="kpi-tile"><div class="kpi-label">Citation Audit</div>'
            f'<div class="kpi-value {"pass" if det_best.get("passed") else ""}">{audit_label}</div></div>',
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f'<div class="kpi-tile"><div class="kpi-label">Sources & Runtime</div>'
            f'<div class="kpi-value">{len(out["sources"])} ({scraped_ok} full) · {out["total_duration_s"]}s</div></div>',
            unsafe_allow_html=True,
        )

    st.caption(f"Policy summary: {decision.get('reason', '')}")

    tab_report, tab_sources, tab_audit, tab_plan = st.tabs([
        "Research Brief",
        f"Verified Sources ({len(out['sources'])})",
        f"Quality & Citation Audit ({len(out['iterations'])})",
        "Query Plan & Log",
    ])

    # ── Tab 1: Editorial Reading View (separated sections, 68ch width) ──
    with tab_report:
        sections = split_report_sections(out["report"])
        non_source_sections = [
            (title, body)
            for title, body in sections
            if title.strip().lower() != "sources"
        ]

        if not non_source_sections:
            with st.container(border=True):
                st.markdown(out["report"])
        else:
            for title, body in non_source_sections:
                with st.container(border=True):
                    st.markdown(f'<div class="report-section-title">{html.escape(title)}</div>', unsafe_allow_html=True)
                    st.markdown(body)

        with st.container(border=True):
            st.markdown('<div class="report-section-title">References</div>', unsafe_allow_html=True)
            for idx, src in enumerate(out["sources"], start=1):
                domain = urlparse(src["url"]).netloc or src["url"]
                st.markdown(f"**[{idx}]** [{src['title']}]({src['url']}) — `{domain}`")

        st.download_button(
            label="Download Complete Brief (.md)",
            data=out["report"],
            file_name=f"research_brief_{int(time.time())}.md",
            mime="text/markdown",
        )

    # ── Tab 2: Dedicated Sources View ─────────────────────────────────────
    with tab_sources:
        for idx, src in enumerate(out["sources"], start=1):
            domain = urlparse(src["url"]).netloc or "source"
            ok = src.get("scrape_ok", False)
            badge_cls = "badge-ok" if ok else "badge-snippet"
            badge_txt = "Full Page Extracted" if ok else src.get("scrape_note", "Snippet Only")

            with st.container(border=True):
                safe_url = html.escape(src["url"], quote=True)
                safe_title = html.escape(src["title"])
                safe_domain = html.escape(domain)
                safe_query = html.escape(src.get("query", ""))
                safe_badge = html.escape(badge_txt)
                st.markdown(
                    f'<div class="source-card-header">'
                    f'<span class="source-index">[{idx}]</span>'
                    f'<a class="source-title-link" href="{safe_url}" target="_blank" rel="noopener noreferrer">{safe_title}</a>'
                    f'<span class="badge {badge_cls}">{safe_badge}</span>'
                    f'</div>'
                    f'<div class="source-meta">{safe_domain} · Query: "{safe_query}" · {safe_url}</div>',
                    unsafe_allow_html=True,
                )
                preview_text = src.get("scraped_text") or src.get("snippet") or "No preview available."
                with st.expander("View extracted content excerpt", expanded=False):
                    st.write(preview_text)

    # ── Tab 3: Quality Rubric & Citation Audit ────────────────────────────
    with tab_audit:
        for rec in out["iterations"]:
            rev = rec["review"]
            det = rec["det_check"]
            dec = rec["decision"]
            is_best = rec["iteration"] == out["best_iteration"]

            with st.container(border=True):
                header_suffix = " · Selected Best Draft" if is_best else ""
                st.markdown(
                    f"#### Iteration {rec['iteration']}{header_suffix} — "
                    f"Score `{dec['score']}/10` · Action `{dec['action']}` ({rec['duration_s']}s)"
                )
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Evidence Depth", f"{rev['evidence_depth']}/10")
                c2.metric("Topic Coverage", f"{rev['topic_coverage']}/10")
                c3.metric("Source Grounding", f"{rev['source_grounding']}/10")
                c4.metric("Writing Clarity", f"{rev['writing_clarity']}/10")

                st.markdown(f"**Critic Verdict:** {rev['verdict']}")
                st.markdown(f"**Policy Routing Reason:** {dec['reason']}")
                st.markdown(
                    f"**Deterministic Citation Check:** "
                    f"{'Passed' if det['passed'] else 'Failed'} "
                    f"({len(det['cited_urls'])} cited URLs, {len(det['hallucinated_urls'])} unverified)"
                )

                if det["issues"]:
                    st.warning("Citation / Structure Issues: " + "; ".join(det["issues"]))
                if rev["strengths"]:
                    st.markdown("**Strengths:**\n" + "\n".join(f"- {s}" for s in rev["strengths"]))
                if rev["search_gaps"]:
                    st.markdown("**Follow-up Search Queries Requested:**\n" + "\n".join(f"- `{q}`" for q in rev["search_gaps"]))
                if rev["writer_fixes"]:
                    st.markdown("**Revision Instructions:**\n" + "\n".join(f"- {f}" for f in rev["writer_fixes"]))

    # ── Tab 4: Query Plan, Agent Briefs & Execution Trace ────────────────
    with tab_plan:
        with st.container(border=True):
            st.markdown("#### Decomposed Sub-Questions")
            for q in out["plan"].get("sub_queries", []):
                st.markdown(f"- `{q}`")
            st.markdown("#### Analytical Angles Covered")
            for angle in out["plan"].get("key_angles", []):
                st.markdown(f"- {angle}")

        briefs = out.get("researcher_briefs", [])
        if briefs:
            with st.container(border=True):
                st.markdown(f"#### Autonomous Researcher Agent Briefs ({len(briefs)})")
                for idx, item in enumerate(briefs, start=1):
                    label = (
                        f"Researcher #{idx}: {item['query']} "
                        f"({item.get('tool_calls', 0)} tool calls · {item.get('duration_s', 0)}s)"
                    )
                    with st.expander(label, expanded=False):
                        st.markdown(item["brief"])

        if st.session_state.trace_logs:
            with st.container(border=True):
                st.markdown("#### Execution Log")
                st.markdown("\n".join(st.session_state.trace_logs))
