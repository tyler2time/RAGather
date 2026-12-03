"""
Scout — Relevance Scoring via Local LLM

Uses a local Ollama endpoint to score each search candidate's snippet
against the user's topic query. This filters out noise and ranks results
by actual semantic relevance rather than just keyword matching.
"""

import asyncio
from typing import Optional

import httpx

from shared.config import OLLAMA_URL, OLLAMA_RELEVANCE_MODEL
from shared.schemas import SearchCandidate
from shared.utils import setup_logger

logger = setup_logger("scout.relevance")

# ─── Prompt Template ─────────────────────────────────────────────────────────

RELEVANCE_PROMPT = """You are a relevance scoring assistant. Your task is to rate how relevant a search result is to a given research topic.

TOPIC: {topic}

SEARCH RESULT:
Title: {title}
Snippet: {snippet}
URL: {url}

Rate the relevance of this search result to the topic on a scale from 0.0 to 1.0:
- 0.0 = Completely irrelevant
- 0.3 = Tangentially related
- 0.5 = Somewhat relevant
- 0.7 = Quite relevant
- 0.9 = Highly relevant, directly addresses the topic
- 1.0 = Perfect match

Respond with ONLY a single decimal number between 0.0 and 1.0. No other text."""


# ─── Ollama Integration ──────────────────────────────────────────────────────

async def _query_ollama(prompt: str, model: str | None = None) -> str:
    """Send a prompt to the local Ollama endpoint and get a response."""
    model = model or OLLAMA_RELEVANCE_MODEL
    url = f"{OLLAMA_URL}/api/generate"

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.1,  # Low temp for consistent scoring
            "num_predict": 10,   # We only need a short number response
        },
    }

    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(url, json=payload)
        if resp.status_code != 200:
            logger.warning(f"Ollama returned HTTP {resp.status_code}: {resp.text[:200]}")
        resp.raise_for_status()
        return resp.json().get("response", "").strip()


def _parse_score(raw: str) -> float:
    """Extract a float score from the LLM response."""
    # Try to find a float in the response
    raw = raw.strip()

    # Direct parse
    try:
        score = float(raw)
        return max(0.0, min(1.0, score))
    except ValueError:
        pass

    # Try to extract first number-like substring
    import re
    matches = re.findall(r"(\d+\.?\d*)", raw)
    if matches:
        try:
            score = float(matches[0])
            return max(0.0, min(1.0, score))
        except ValueError:
            pass

    logger.warning(f"Could not parse score from: '{raw}', defaulting to 0.5")
    return 0.5


# ─── Score a Single Candidate ────────────────────────────────────────────────

async def score_candidate(
    candidate: SearchCandidate,
    topic: str,
    model: str | None = None,
) -> float:
    """
    Score a single candidate's relevance to the topic using a local LLM.

    Returns:
        Float between 0.0 and 1.0
    """
    prompt = RELEVANCE_PROMPT.format(
        topic=topic,
        title=candidate.title,
        snippet=candidate.snippet,
        url=candidate.url,
    )

    try:
        raw = await _query_ollama(prompt, model)
        score = _parse_score(raw)
        logger.debug(f"Score {score:.2f} for: {candidate.title[:60]}")
        return score
    except httpx.HTTPError as e:
        logger.warning(f"Ollama request failed for '{candidate.title[:40]}': {e}")
        return 0.5  # Neutral score on failure
    except Exception as e:
        logger.error(f"Unexpected error scoring '{candidate.title[:40]}': {e}")
        return 0.5


# ─── Batch Score All Candidates ──────────────────────────────────────────────

async def score_candidates(
    candidates: list[SearchCandidate],
    topic: str,
    model: str | None = None,
    concurrency: int = 3,
) -> list[SearchCandidate]:
    """
    Score all candidates for relevance and update their relevance_score field.
    Uses a semaphore to limit concurrent Ollama requests.

    Args:
        candidates: List of SearchCandidate objects to score.
        topic: The user's topic query.
        model: Override the default Ollama model.
        concurrency: Max concurrent Ollama requests.

    Returns:
        The same list of candidates, now with relevance_score populated.
    """
    if not candidates:
        return candidates

    semaphore = asyncio.Semaphore(concurrency)

    async def _score_with_semaphore(c: SearchCandidate) -> None:
        async with semaphore:
            c.relevance_score = await score_candidate(c, topic, model)

    logger.info(f"Scoring {len(candidates)} candidates against topic: '{topic}'")
    await asyncio.gather(*[_score_with_semaphore(c) for c in candidates])

    # Sort by relevance score descending
    candidates.sort(key=lambda c: c.relevance_score, reverse=True)
    logger.info(
        f"Scoring complete. Top score: {candidates[0].relevance_score:.2f} "
        f"({candidates[0].title[:50]})"
    )
    return candidates


# ─── Keyword Fallback Scorer (no LLM required) ──────────────────────────────

def score_candidates_keyword(
    candidates: list[SearchCandidate],
    topic: str,
) -> list[SearchCandidate]:
    """
    Simple keyword-based relevance scoring as a fallback when no LLM is available.
    Uses term overlap between the topic and the candidate's title + snippet.
    """
    topic_terms = set(topic.lower().split())

    for c in candidates:
        text = f"{c.title} {c.snippet}".lower()
        text_terms = set(text.split())

        if not topic_terms:
            c.relevance_score = 0.5
            continue

        overlap = topic_terms & text_terms
        c.relevance_score = round(len(overlap) / len(topic_terms), 2)
        c.relevance_score = min(c.relevance_score, 1.0)

    candidates.sort(key=lambda c: c.relevance_score, reverse=True)
    return candidates


# ─── Check Ollama Availability ────────────────────────────────────────────────

async def check_ollama_available(model: str | None = None) -> bool:
    """Check if Ollama is running and the required model is available."""
    model = model or OLLAMA_RELEVANCE_MODEL
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            resp = await client.get(f"{OLLAMA_URL}/api/tags")
            if resp.status_code != 200:
                return False
            tags = resp.json()
            model_names = [m.get("name", "") for m in tags.get("models", [])]
            # Check if model is available (with or without tag)
            for name in model_names:
                if model in name:
                    return True
            logger.warning(f"Ollama running but model '{model}' not found. Available: {model_names}")
            return False
    except Exception:
        return False
