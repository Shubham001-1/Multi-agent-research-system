import os
import threading
from urllib.parse import urldefrag

from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain.tools import tool
import requests
from tavily import TavilyClient

load_dotenv()

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)


def normalize_url(url: str) -> str:
    """Normalize a URL by removing fragments and trailing slashes for deduplication."""
    clean, _ = urldefrag(url.strip())
    return clean.rstrip("/")


def _get_tavily_client() -> TavilyClient:
    """Create a Tavily client lazily so module imports work in offline tests."""
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise RuntimeError("TAVILY_API_KEY is missing from environment / .env.")
    return TavilyClient(api_key=api_key)


def search_tavily(query: str, max_results: int = 4) -> list[dict]:
    """Run a Tavily search and return normalized hit dictionaries."""
    client = _get_tavily_client()
    response = client.search(query=query, max_results=max_results)
    hits: list[dict] = []
    for item in response.get("results", []):
        url = (item.get("url") or "").strip()
        if not url:
            continue
        hits.append({
            "title": (item.get("title") or "Untitled").strip(),
            "url": url,
            "snippet": (item.get("content") or "").strip()[:500],
            "query": query,
        })
    return hits


def scrape_single_url(
    url: str,
    timeout: int = 8,
    max_chars: int = 2500,
) -> tuple[bool, str]:
    """Scrape readable text from a URL; return (success, text_or_reason)."""
    try:
        resp = requests.get(
            url,
            timeout=timeout,
            headers={"User-Agent": _USER_AGENT},
        )
        resp.raise_for_status()
        content_type = resp.headers.get("Content-Type", "").lower()
        if content_type and "html" not in content_type and "text" not in content_type:
            return False, f"Unsupported content type: {content_type}"

        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
            tag.decompose()

        text = soup.get_text(separator=" ", strip=True)
        if len(text) < 150:
            return False, "Insufficient readable text extracted"
        return True, text[:max_chars]
    except Exception as exc:
        return False, f"Scrape error: {exc}"


class SourceRegistry:
    """Thread-safe registry capturing ground-truth URLs retrieved and scraped by agents."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_norm_url: dict[str, dict] = {}

    def record_search_hits(self, hits: list[dict], assigned_query: str = "") -> None:
        """Register search results without overwriting any already-scraped content."""
        with self._lock:
            for hit in hits:
                url = (hit.get("url") or "").strip()
                norm = normalize_url(url)
                if not norm:
                    continue
                if norm not in self._by_norm_url:
                    self._by_norm_url[norm] = {
                        "title": (hit.get("title") or "Untitled").strip(),
                        "url": url,
                        "snippet": (hit.get("snippet") or "").strip(),
                        "query": hit.get("query") or assigned_query,
                        "scrape_ok": False,
                        "scraped_text": "",
                        "scrape_note": "Search snippet only",
                    }

    def record_scrape(self, url: str, ok: bool, payload: str, assigned_query: str = "") -> None:
        """Update or insert scrape status and extracted page text for a URL."""
        clean_url = url.strip()
        norm = normalize_url(clean_url)
        if not norm:
            return
        with self._lock:
            existing = self._by_norm_url.get(norm)
            if existing is None:
                existing = {
                    "title": clean_url,
                    "url": clean_url,
                    "snippet": "",
                    "query": assigned_query,
                    "scrape_ok": False,
                    "scraped_text": "",
                    "scrape_note": "",
                }
                self._by_norm_url[norm] = existing

            if ok:
                existing["scrape_ok"] = True
                existing["scraped_text"] = payload
                existing["scrape_note"] = "Full page scraped"
            elif not existing["scrape_ok"]:
                existing["scrape_note"] = payload

    def list_sources(self) -> list[dict]:
        """Return a snapshot list of all verified sources, scraped pages first."""
        with self._lock:
            items = [dict(v) for v in self._by_norm_url.values()]
        items.sort(key=lambda s: (not s["scrape_ok"]))
        return items

    def allowed_urls(self) -> set[str]:
        """Return the set of all verified URLs encountered during research."""
        with self._lock:
            return {v["url"] for v in self._by_norm_url.values()}


def make_research_tools(
    registry: SourceRegistry,
    assigned_query: str = "",
    max_searches: int = 2,
    max_scrapes: int = 2,
    search_fn=search_tavily,
    scrape_fn=scrape_single_url,
) -> list:
    """Create scoped web_search and scrape_url tools with budgets bound to a SourceRegistry."""
    budget_lock = threading.Lock()
    counts = {"search": 0, "scrape": 0}

    @tool
    def web_search(query: str) -> str:
        """Search the web for recent, authoritative information. Returns Titles, URLs, and snippets."""
        with budget_lock:
            if counts["search"] >= max_searches:
                return (
                    f"Search budget reached ({max_searches}/{max_searches}). "
                    "Do not call web_search again; use scrape_url or write your Evidence Brief now."
                )
            counts["search"] += 1

        hits = search_fn(query, max_results=4)
        registry.record_search_hits(hits, assigned_query=assigned_query)
        if not hits:
            return "No search results found. Try a broader query or write your Evidence Brief."
        out = [
            f"Title: {h['title']}\nURL: {h['url']}\nSnippet: {h['snippet'][:350]}"
            for h in hits
        ]
        return "\n----\n".join(out)

    @tool
    def scrape_url(url: str) -> str:
        """Scrape full readable text from a URL. If scraping fails, choose another URL from search results."""
        with budget_lock:
            if counts["scrape"] >= max_scrapes:
                return (
                    f"Scrape budget reached ({max_scrapes}/{max_scrapes}). "
                    "Do not call more tools; write your concise Evidence Brief now."
                )
            counts["scrape"] += 1

        ok, payload = scrape_fn(url)
        registry.record_scrape(url, ok, payload, assigned_query=assigned_query)
        if ok:
            return payload
        return f"Could not scrape URL ({payload}). Try one other URL or write your Evidence Brief."

    return [web_search, scrape_url]


def format_sources_for_prompt(sources: list[dict], max_sources: int = 12) -> str:
    """Format numbered sources [1], [2], ... so the Writer can cite verified URLs."""
    blocks: list[str] = []
    for idx, src in enumerate(sources[:max_sources], start=1):
        body = src.get("scraped_text") or src.get("snippet") or "(no content)"
        blocks.append(
            f"[{idx}] Title: {src['title']}\n"
            f"URL: {src['url']}\n"
            f"Origin Query: {src.get('query', '')}\n"
            f"Content:\n{body[:1500]}"
        )
    return "\n\n---\n\n".join(blocks)
