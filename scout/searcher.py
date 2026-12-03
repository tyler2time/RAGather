"""
Scout — Search Engine Orchestrator

Queries multiple search engines via SearXNG (local) or DuckDuckGo (fallback)
and returns structured search candidates.
"""

import asyncio
import random
import time
from typing import Optional
from urllib.parse import urljoin, quote_plus

import httpx

from shared.config import (
    SEARXNG_URL,
    SEARXNG_TIMEOUT,
    SEARCH_JITTER_MIN,
    SEARCH_JITTER_MAX,
)
from shared.schemas import SearchCandidate, SourceType
from shared.utils import setup_logger

logger = setup_logger("scout.search")

# ─── User-Agent Rotation Pool ────────────────────────────────────────────────
USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_5) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.4 Safari/605.1.15",
    "Mozilla/5.0 (X11; Linux x86_64; rv:128.0) Gecko/20100101 Firefox/128.0",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36 Edg/125.0.0.0",
]


def _detect_source_type(url: str) -> SourceType:
    """Infer source type from URL extension."""
    url_lower = url.lower().split("?")[0]
    if url_lower.endswith(".pdf"):
        return SourceType.PDF
    elif url_lower.endswith(".docx") or url_lower.endswith(".doc"):
        return SourceType.DOCX
    elif url_lower.endswith(".txt"):
        return SourceType.TXT
    return SourceType.HTML


def _jitter():
    """Random delay to avoid rate-limiting."""
    delay = random.uniform(SEARCH_JITTER_MIN, SEARCH_JITTER_MAX)
    logger.debug(f"Jitter delay: {delay:.2f}s")
    time.sleep(delay)


def _random_headers() -> dict:
    """Return headers with a random user-agent."""
    return {
        "User-Agent": random.choice(USER_AGENTS),
        "Accept": "application/json",
    }


# ─── SearXNG Search ──────────────────────────────────────────────────────────

async def search_searxng(
    query: str,
    max_results: int = 20,
    file_types: list[str] | None = None,
    engines: list[str] | None = None,
) -> list[SearchCandidate]:
    """
    Search via a local SearXNG instance.

    Args:
        query: The search query string.
        max_results: Maximum number of results to return.
        file_types: Optional list of file types to filter for.
        engines: Optional list of engines (e.g. ["google", "bing", "arxiv"]).

    Returns:
        List of SearchCandidate objects.
    """
    candidates = []
    search_url = f"{SEARXNG_URL}/search"

    # Build file-type augmented queries
    queries = [query]
    if file_types:
        for ft in file_types:
            queries.append(f"{query} filetype:{ft}")

    seen_urls = set()

    async with httpx.AsyncClient(timeout=SEARXNG_TIMEOUT) as client:
        for q in queries:
            params = {
                "q": q,
                "format": "json",
                "pageno": 1,
            }
            if engines:
                params["engines"] = ",".join(engines)

            try:
                logger.info(f"SearXNG query: {q}")
                resp = await client.get(
                    search_url, params=params, headers=_random_headers()
                )
                resp.raise_for_status()
                data = resp.json()

                for result in data.get("results", []):
                    url = result.get("url", "")
                    if url in seen_urls:
                        continue
                    seen_urls.add(url)

                    candidate = SearchCandidate(
                        title=result.get("title", "Untitled"),
                        url=url,
                        snippet=result.get("content", "")[:500],
                        source_type=_detect_source_type(url),
                    )
                    candidates.append(candidate)

                    if len(candidates) >= max_results:
                        break

            except httpx.HTTPError as e:
                logger.warning(f"SearXNG request failed: {e}")
            except Exception as e:
                logger.error(f"Unexpected error during SearXNG search: {e}")

            if len(candidates) >= max_results:
                break

            _jitter()

    logger.info(f"SearXNG returned {len(candidates)} candidates")
    return candidates[:max_results]


# ─── DuckDuckGo Fallback ─────────────────────────────────────────────────────

async def search_duckduckgo(
    query: str,
    max_results: int = 20,
    file_types: list[str] | None = None,
) -> list[SearchCandidate]:
    """
    Fallback search using duckduckgo-search library.
    No API keys or Docker required.
    """
    try:
        try:
            from ddgs import DDGS
        except ImportError:
            from duckduckgo_search import DDGS
    except ImportError:
        logger.error("duckduckgo-search / ddgs not installed. Run: pip install ddgs")
        return []

    candidates = []
    seen_urls = set()

    queries = [query]
    if file_types:
        for ft in file_types:
            queries.append(f"{query} filetype:{ft}")

    for q in queries:
        try:
            logger.info(f"DuckDuckGo query: {q}")
            with DDGS() as ddgs:
                results = list(ddgs.text(q, max_results=min(max_results, 25)))

            for r in results:
                url = r.get("href", r.get("link", ""))
                if not url or url in seen_urls:
                    continue
                seen_urls.add(url)

                candidate = SearchCandidate(
                    title=r.get("title", "Untitled"),
                    url=url,
                    snippet=r.get("body", r.get("snippet", ""))[:500],
                    source_type=_detect_source_type(url),
                )
                candidates.append(candidate)

                if len(candidates) >= max_results:
                    break

        except Exception as e:
            logger.warning(f"DuckDuckGo search failed for '{q}': {e}")

        if len(candidates) >= max_results:
            break

        _jitter()

    logger.info(f"DuckDuckGo returned {len(candidates)} candidates")
    return candidates[:max_results]


# ─── Unified Search Interface ────────────────────────────────────────────────

async def search(
    query: str,
    max_results: int = 20,
    file_types: list[str] | None = None,
    engines: list[str] | None = None,
    prefer_searxng: bool = True,
) -> tuple[list[SearchCandidate], list[str]]:
    """
    Unified search: tries SearXNG first, falls back to DuckDuckGo.

    Returns:
        Tuple of (candidates, engines_used)
    """
    engines_used = []

    if prefer_searxng:
        try:
            # Quick health check on SearXNG
            async with httpx.AsyncClient(timeout=5) as client:
                health = await client.get(f"{SEARXNG_URL}/healthz")
                if health.status_code == 200:
                    candidates = await search_searxng(
                        query, max_results, file_types, engines
                    )
                    engines_used.append("searxng")
                    if candidates:
                        return candidates, engines_used
        except Exception:
            logger.info("SearXNG unavailable, falling back to DuckDuckGo")

    # Fallback to DuckDuckGo
    candidates = await search_duckduckgo(query, max_results, file_types)
    engines_used.append("duckduckgo")
    return candidates, engines_used
