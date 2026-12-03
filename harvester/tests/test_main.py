"""
Tests for harvester.main

End-to-end tests using mock data matching the shared schemas.
"""

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from shared.schemas import ApprovedSource, ConversionStatus, SourceType
from harvester.converter import ConversionResult
from harvester.main import load_sources_from_file, run_harvester


# ─── Mock Data ───────────────────────────────────────────────────────────────

MOCK_SOURCES = [
    ApprovedSource(
        title="Python Tutorial",
        url="https://docs.python.org/3/tutorial/index.html",
        source_type=SourceType.HTML,
    ),
    ApprovedSource(
        title="Research Paper",
        url="https://arxiv.org/pdf/2301.00001.pdf",
        source_type=SourceType.PDF,
    ),
    ApprovedSource(
        title="Plain Notes",
        url="https://example.com/notes.txt",
        source_type=SourceType.TXT,
    ),
]


# ─── Tests ───────────────────────────────────────────────────────────────────

class TestLoadSourcesFromFile:
    def test_load_flat_list(self, tmp_path):
        data = [
            {"title": "A", "url": "https://a.com", "source_type": "html"},
            {"title": "B", "url": "https://b.com", "source_type": "pdf"},
        ]
        f = tmp_path / "sources.json"
        f.write_text(json.dumps(data), encoding="utf-8")

        sources = load_sources_from_file(f)
        assert len(sources) == 2
        assert sources[0].title == "A"
        assert sources[1].source_type == SourceType.PDF

    def test_load_wrapped_format(self, tmp_path):
        data = {
            "sources": [
                {"title": "C", "url": "https://c.com", "source_type": "html"},
            ]
        }
        f = tmp_path / "sources.json"
        f.write_text(json.dumps(data), encoding="utf-8")

        sources = load_sources_from_file(f)
        assert len(sources) == 1
        assert sources[0].title == "C"


class TestRunHarvester:
    @pytest.mark.asyncio
    async def test_full_pipeline_success(self, tmp_path):
        """Test successful pipeline with mocked download and conversion."""
        # Create a mock raw file
        raw_file = tmp_path / "raw" / "test.txt"
        raw_file.parent.mkdir(parents=True, exist_ok=True)
        raw_file.write_text("Hello World", encoding="utf-8")

        mock_conversion = ConversionResult(
            markdown="# Test\n\nHello World content here",
            title="Test Document",
            has_tables=False,
            status=ConversionStatus.SUCCESS,
        )

        sources = [
            ApprovedSource(
                title="Test Doc",
                url="https://example.com/test.txt",
                source_type=SourceType.TXT,
            )
        ]

        md_dir = tmp_path / "markdown"
        md_dir.mkdir(parents=True, exist_ok=True)

        with patch("harvester.main.fetch_all_sources", new_callable=AsyncMock) as mock_fetch, \
             patch("harvester.main.convert_file") as mock_convert, \
             patch("harvester.main.MARKDOWN_DIR", md_dir):

            mock_fetch.return_value = [(sources[0], raw_file)]
            mock_convert.return_value = mock_conversion

            output = await run_harvester(sources, use_playwright=False)

        assert len(output.documents) == 1
        assert len(output.errors) == 0
        assert output.documents[0].title == "Test Document"
        assert output.documents[0].word_count > 0
        assert output.documents[0].conversion_status == ConversionStatus.SUCCESS

    @pytest.mark.asyncio
    async def test_download_failure_recorded(self, tmp_path):
        """Test that download failures are recorded as errors."""
        sources = [
            ApprovedSource(
                title="Missing Doc",
                url="https://example.com/404.pdf",
                source_type=SourceType.PDF,
            )
        ]

        with patch("harvester.main.fetch_all_sources", new_callable=AsyncMock) as mock_fetch:
            mock_fetch.return_value = [(sources[0], None)]  # Download failed

            output = await run_harvester(sources, use_playwright=False)

        assert len(output.documents) == 0
        assert len(output.errors) == 1
        assert output.errors[0]["stage"] == "download"

    @pytest.mark.asyncio
    async def test_conversion_failure_recorded(self, tmp_path):
        """Test that conversion failures are recorded as errors."""
        raw_file = tmp_path / "test.pdf"
        raw_file.write_bytes(b"not a real pdf")

        sources = [
            ApprovedSource(
                title="Bad PDF",
                url="https://example.com/bad.pdf",
                source_type=SourceType.PDF,
            )
        ]

        failed_result = ConversionResult(
            status=ConversionStatus.FAILED,
            error="Could not parse PDF",
        )

        with patch("harvester.main.fetch_all_sources", new_callable=AsyncMock) as mock_fetch, \
             patch("harvester.main.convert_file") as mock_convert:

            mock_fetch.return_value = [(sources[0], raw_file)]
            mock_convert.return_value = failed_result

            output = await run_harvester(sources, use_playwright=False)

        assert len(output.documents) == 0
        assert len(output.errors) == 1
        assert output.errors[0]["stage"] == "conversion"

    @pytest.mark.asyncio
    async def test_mixed_results(self, tmp_path):
        """Test pipeline with a mix of successes and failures."""
        good_file = tmp_path / "good.txt"
        good_file.write_text("content", encoding="utf-8")

        sources = [
            ApprovedSource(title="Good", url="https://a.com/good.txt", source_type=SourceType.TXT),
            ApprovedSource(title="Bad", url="https://b.com/bad.pdf", source_type=SourceType.PDF),
        ]

        good_result = ConversionResult(
            markdown="# Good\n\nContent",
            title="Good",
            status=ConversionStatus.SUCCESS,
        )

        md_dir = tmp_path / "markdown"
        md_dir.mkdir(parents=True, exist_ok=True)

        with patch("harvester.main.fetch_all_sources", new_callable=AsyncMock) as mock_fetch, \
             patch("harvester.main.convert_file") as mock_convert, \
             patch("harvester.main.MARKDOWN_DIR", md_dir):

            mock_fetch.return_value = [
                (sources[0], good_file),
                (sources[1], None),  # Download failed
            ]
            mock_convert.return_value = good_result

            output = await run_harvester(sources, use_playwright=False)

        assert len(output.documents) == 1
        assert len(output.errors) == 1
