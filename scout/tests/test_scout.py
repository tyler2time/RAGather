"""
Tests for the Scout (Discovery Agent)

Tests cover:
- Source type detection
- Keyword fallback scoring
- LLM score parsing
- ScoutInput/ScoutOutput schema validation
- End-to-end pipeline with mocked search results
"""

import asyncio
import json
import pytest
from pathlib import Path
from unittest.mock import AsyncMock, patch, MagicMock
from datetime import datetime

from shared.schemas import (
    ScoutInput,
    ScoutOutput,
    SearchCandidate,
    SourceType,
)
from scout.searcher import _detect_source_type
from scout.relevance import (
    _parse_score,
    score_candidates_keyword,
    score_candidates,
)
from scout.main import run_scout


# ─── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_candidates():
    """Create a realistic set of search candidates."""
    return [
        SearchCandidate(
            title="Introduction to Transformer Architecture in NLP",
            url="https://arxiv.org/abs/2301.12345",
            snippet="This paper introduces a novel transformer architecture for natural language processing tasks, achieving state-of-the-art results on multiple benchmarks.",
            source_type=SourceType.HTML,
        ),
        SearchCandidate(
            title="Deep Learning Cookbook: Practical Recipes",
            url="https://example.com/dl-cookbook.pdf",
            snippet="A comprehensive guide to deep learning with practical code examples covering CNNs, RNNs, and transformers.",
            source_type=SourceType.PDF,
        ),
        SearchCandidate(
            title="Best Pasta Recipes for Beginners",
            url="https://cooking.example.com/pasta",
            snippet="Learn to make delicious pasta from scratch with these easy beginner-friendly recipes.",
            source_type=SourceType.HTML,
        ),
        SearchCandidate(
            title="Attention Is All You Need - Original Paper",
            url="https://papers.example.com/attention.pdf",
            snippet="We propose a new simple network architecture, the Transformer, based solely on attention mechanisms.",
            source_type=SourceType.PDF,
        ),
        SearchCandidate(
            title="Weather Report: Sunny Skies Ahead",
            url="https://weather.example.com/forecast",
            snippet="Expect clear skies and warm temperatures throughout the week.",
            source_type=SourceType.HTML,
        ),
    ]


@pytest.fixture
def sample_input():
    return ScoutInput(
        topic="machine learning transformers",
        max_sources=10,
        file_types=["pdf", "html"],
    )


# ─── Source Type Detection ────────────────────────────────────────────────────

class TestSourceTypeDetection:
    def test_pdf_detection(self):
        assert _detect_source_type("https://example.com/paper.pdf") == SourceType.PDF

    def test_pdf_with_query_params(self):
        assert _detect_source_type("https://example.com/paper.pdf?version=2") == SourceType.PDF

    def test_docx_detection(self):
        assert _detect_source_type("https://example.com/doc.docx") == SourceType.DOCX

    def test_doc_detection(self):
        assert _detect_source_type("https://example.com/doc.doc") == SourceType.DOCX

    def test_txt_detection(self):
        assert _detect_source_type("https://example.com/readme.txt") == SourceType.TXT

    def test_html_default(self):
        assert _detect_source_type("https://example.com/page") == SourceType.HTML

    def test_html_explicit(self):
        assert _detect_source_type("https://example.com/page.html") == SourceType.HTML


# ─── Score Parsing ────────────────────────────────────────────────────────────

class TestScoreParsing:
    def test_clean_float(self):
        assert _parse_score("0.85") == 0.85

    def test_integer(self):
        assert _parse_score("1") == 1.0

    def test_zero(self):
        assert _parse_score("0") == 0.0

    def test_with_text(self):
        assert _parse_score("The relevance score is 0.7") == 0.7

    def test_clamped_high(self):
        assert _parse_score("1.5") == 1.0

    def test_clamped_low(self):
        assert _parse_score("-0.3") == 0.0

    def test_garbage_defaults(self):
        assert _parse_score("I don't know") == 0.5

    def test_empty_string(self):
        assert _parse_score("") == 0.5


# ─── Keyword Fallback Scoring ────────────────────────────────────────────────

class TestKeywordScoring:
    def test_relevant_results_ranked_higher(self, sample_candidates):
        scored = score_candidates_keyword(
            sample_candidates, "machine learning transformers"
        )
        # The ML/transformer-related candidates should rank above pasta and weather
        titles = [c.title for c in scored]
        ml_indices = [
            i for i, t in enumerate(titles)
            if "transformer" in t.lower() or "deep learning" in t.lower()
        ]
        irrelevant_indices = [
            i for i, t in enumerate(titles)
            if "pasta" in t.lower() or "weather" in t.lower()
        ]
        # All relevant items should come before irrelevant ones
        if ml_indices and irrelevant_indices:
            assert max(ml_indices) < min(irrelevant_indices)

    def test_scores_are_bounded(self, sample_candidates):
        scored = score_candidates_keyword(sample_candidates, "test topic")
        for c in scored:
            assert 0.0 <= c.relevance_score <= 1.0

    def test_sorted_descending(self, sample_candidates):
        scored = score_candidates_keyword(sample_candidates, "transformers")
        scores = [c.relevance_score for c in scored]
        assert scores == sorted(scores, reverse=True)

    def test_empty_candidates(self):
        result = score_candidates_keyword([], "any topic")
        assert result == []

    def test_empty_topic(self, sample_candidates):
        scored = score_candidates_keyword(sample_candidates, "")
        # With empty topic, all should get 0.5 (neutral)
        for c in scored:
            assert c.relevance_score == 0.5


# ─── Schema Validation ───────────────────────────────────────────────────────

class TestSchemas:
    def test_scout_input_defaults(self):
        inp = ScoutInput(topic="test")
        assert inp.max_sources == 20
        assert inp.file_types == ["pdf", "html"]

    def test_scout_input_custom(self):
        inp = ScoutInput(topic="AI safety", max_sources=50, file_types=["pdf"])
        assert inp.topic == "AI safety"
        assert inp.max_sources == 50

    def test_scout_output_serialization(self, sample_candidates):
        output = ScoutOutput(
            topic="test",
            candidates=sample_candidates,
            search_engines_used=["duckduckgo"],
            total_raw_results=25,
        )
        json_str = output.model_dump_json()
        parsed = json.loads(json_str)
        assert parsed["topic"] == "test"
        assert len(parsed["candidates"]) == 5
        assert parsed["total_raw_results"] == 25

    def test_search_candidate_relevance_bounds(self):
        # Valid scores
        c = SearchCandidate(
            title="Test", url="https://example.com", snippet="Test",
            relevance_score=0.5,
        )
        assert c.relevance_score == 0.5

    def test_scout_output_has_timestamp(self):
        output = ScoutOutput(topic="test")
        assert output.timestamp is not None
        assert isinstance(output.timestamp, datetime)


# ─── End-to-End Pipeline (Mocked) ────────────────────────────────────────────

class TestPipeline:
    @pytest.mark.asyncio
    async def test_full_pipeline_with_mocked_search(self, sample_input, sample_candidates):
        """Test the full pipeline with mocked search and no LLM."""
        with patch("scout.main.search", new_callable=AsyncMock) as mock_search, \
             patch("scout.main.check_ollama_available", new_callable=AsyncMock) as mock_ollama:

            mock_search.return_value = (sample_candidates, ["duckduckgo"])
            mock_ollama.return_value = False  # Force keyword fallback

            output = await run_scout(sample_input)

            assert isinstance(output, ScoutOutput)
            assert output.topic == sample_input.topic
            assert len(output.candidates) > 0
            assert len(output.candidates) <= sample_input.max_sources
            assert "duckduckgo" in output.search_engines_used

    @pytest.mark.asyncio
    async def test_empty_search_results(self, sample_input):
        """Pipeline should handle zero results gracefully."""
        with patch("scout.main.search", new_callable=AsyncMock) as mock_search, \
             patch("scout.main.check_ollama_available", new_callable=AsyncMock) as mock_ollama:

            mock_search.return_value = ([], ["duckduckgo"])
            mock_ollama.return_value = False

            output = await run_scout(sample_input)

            assert isinstance(output, ScoutOutput)
            assert len(output.candidates) == 0
            assert output.total_raw_results == 0

    @pytest.mark.asyncio
    async def test_output_saved_to_disk(self, sample_input, sample_candidates, tmp_path):
        """Verify output is saved as JSON."""
        with patch("scout.main.search", new_callable=AsyncMock) as mock_search, \
             patch("scout.main.check_ollama_available", new_callable=AsyncMock) as mock_ollama, \
             patch("scout.main.OUTPUT_DIR", tmp_path):

            mock_search.return_value = (sample_candidates, ["duckduckgo"])
            mock_ollama.return_value = False

            output = await run_scout(sample_input)

            # Check that a JSON file was created in the output dir
            json_files = list(tmp_path.glob("scout_output_*.json"))
            assert len(json_files) == 1

            # Verify the file contents
            saved = json.loads(json_files[0].read_text())
            assert saved["topic"] == sample_input.topic
            assert len(saved["candidates"]) > 0
