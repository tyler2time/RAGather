"""
Tests for harvester.downloader

Uses httpx mock responses to test download logic without hitting the network.
"""

import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Ensure project root on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from shared.schemas import ApprovedSource, SourceType
from harvester.downloader import (
    _classify_source_type,
    _safe_filename,
    download_direct,
    fetch_source,
)


# ─── Unit Tests: Helpers ────────────────────────────────────────────────────

class TestClassifySourceType:
    def test_pdf_by_extension(self):
        assert _classify_source_type("https://example.com/paper.pdf") == SourceType.PDF

    def test_pdf_by_content_type(self):
        assert _classify_source_type(
            "https://example.com/doc", "application/pdf"
        ) == SourceType.PDF

    def test_docx_by_extension(self):
        assert _classify_source_type("https://example.com/file.docx") == SourceType.DOCX

    def test_docx_by_content_type(self):
        assert _classify_source_type(
            "https://example.com/doc",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ) == SourceType.DOCX

    def test_txt_by_extension(self):
        assert _classify_source_type("https://example.com/notes.txt") == SourceType.TXT

    def test_html_default(self):
        assert _classify_source_type("https://example.com/page") == SourceType.HTML

    def test_html_with_content_type(self):
        assert _classify_source_type(
            "https://example.com/page", "text/html"
        ) == SourceType.HTML


class TestSafeFilename:
    def test_basic_url(self):
        name = _safe_filename("https://example.com/path/to/file.pdf")
        assert name  # Non-empty
        assert "/" not in name
        assert "\\" not in name

    def test_long_url_truncated(self):
        url = "https://example.com/" + "a" * 200
        name = _safe_filename(url)
        assert len(name) <= 120

    def test_special_chars_removed(self):
        name = _safe_filename("https://example.com/a?q=1&b=2#top")
        assert "?" not in name
        assert "&" not in name
        assert "#" not in name


# ─── Integration-style Tests (mocked HTTP) ──────────────────────────────────

class TestDownloadDirect:
    @pytest.mark.asyncio
    async def test_download_success(self, tmp_path):
        """Test successful download with mocked HTTP response."""
        mock_content = b"This is a test PDF content"

        # Create a mock async stream
        async def mock_aiter_bytes(chunk_size=65_536):
            yield mock_content

        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.headers = {"content-type": "application/pdf"}
        mock_response.aiter_bytes = mock_aiter_bytes

        mock_stream = AsyncMock()
        mock_stream.__aenter__ = AsyncMock(return_value=mock_response)
        mock_stream.__aexit__ = AsyncMock(return_value=None)

        mock_client = AsyncMock()
        mock_client.stream = MagicMock(return_value=mock_stream)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=None)

        with patch("harvester.downloader.httpx.AsyncClient", return_value=mock_client):
            result = await download_direct(
                "https://example.com/test.pdf",
                output_dir=tmp_path,
            )

        assert result is not None
        assert result.exists()
        assert result.suffix == ".pdf"

    @pytest.mark.asyncio
    async def test_download_http_error(self, tmp_path):
        """Test that HTTP errors return None."""
        import httpx

        mock_response = MagicMock()
        mock_response.status_code = 404
        mock_response.raise_for_status = MagicMock(
            side_effect=httpx.HTTPStatusError(
                "Not Found", request=MagicMock(), response=mock_response
            )
        )

        mock_stream = AsyncMock()
        mock_stream.__aenter__ = AsyncMock(return_value=mock_response)
        mock_stream.__aexit__ = AsyncMock(return_value=None)

        mock_client = AsyncMock()
        mock_client.stream = MagicMock(return_value=mock_stream)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=None)

        with patch("harvester.downloader.httpx.AsyncClient", return_value=mock_client):
            result = await download_direct(
                "https://example.com/missing.pdf",
                output_dir=tmp_path,
            )

        assert result is None


class TestFetchSource:
    @pytest.mark.asyncio
    async def test_pdf_uses_direct_download(self, tmp_path):
        """PDF sources should use direct download, not Playwright."""
        source = ApprovedSource(
            title="Test PDF",
            url="https://example.com/test.pdf",
            source_type=SourceType.PDF,
        )

        with patch("harvester.downloader.download_direct", new_callable=AsyncMock) as mock_dl:
            mock_dl.return_value = tmp_path / "test.pdf"
            result = await fetch_source(source, tmp_path)
            mock_dl.assert_called_once()

    @pytest.mark.asyncio
    async def test_html_tries_playwright_first(self, tmp_path):
        """HTML sources should attempt Playwright before falling back."""
        source = ApprovedSource(
            title="Test Page",
            url="https://example.com/page",
            source_type=SourceType.HTML,
        )

        with patch("harvester.downloader.render_with_playwright", new_callable=AsyncMock) as mock_pw:
            mock_pw.return_value = tmp_path / "page.pdf"
            result = await fetch_source(source, tmp_path, use_playwright_for_html=True)
            mock_pw.assert_called_once()

    @pytest.mark.asyncio
    async def test_html_falls_back_to_direct(self, tmp_path):
        """HTML sources should fall back to direct download if Playwright fails."""
        source = ApprovedSource(
            title="Test Page",
            url="https://example.com/page",
            source_type=SourceType.HTML,
        )

        with patch("harvester.downloader.render_with_playwright", new_callable=AsyncMock) as mock_pw, \
             patch("harvester.downloader.download_direct", new_callable=AsyncMock) as mock_dl:
            mock_pw.return_value = None  # Playwright fails
            mock_dl.return_value = tmp_path / "page.html"
            result = await fetch_source(source, tmp_path, use_playwright_for_html=True)
            mock_dl.assert_called_once()
