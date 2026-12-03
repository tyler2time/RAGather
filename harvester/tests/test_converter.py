"""
Tests for harvester.converter

Uses sample files to test conversion logic.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from shared.schemas import ConversionStatus
from harvester.converter import (
    ConversionResult,
    _clean_markdown,
    _extract_title,
    _extract_title_from_html,
    convert_file,
    convert_html_to_markdown,
    convert_text_file,
)


# ─── Helper: create temp files ──────────────────────────────────────────────

SAMPLE_HTML = """\
<!DOCTYPE html>
<html>
<head><title>Test Document</title></head>
<body>
  <nav><a href="/">Home</a></nav>
  <h1>Main Heading</h1>
  <p>This is a paragraph with some <strong>bold text</strong> and a
     <a href="https://example.com">link</a>.</p>
  <h2>Sub Section</h2>
  <table>
    <tr><th>Name</th><th>Value</th></tr>
    <tr><td>Alpha</td><td>100</td></tr>
    <tr><td>Beta</td><td>200</td></tr>
  </table>
  <p>Final paragraph.</p>
  <footer>Copyright 2026</footer>
</body>
</html>
"""

SAMPLE_TEXT = """\
This is a plain text file.

It has multiple paragraphs.

And some content to test with.
"""


# ─── Unit Tests: Helpers ────────────────────────────────────────────────────

class TestExtractTitle:
    def test_extracts_h1(self):
        assert _extract_title("# My Title\n\nContent") == "My Title"

    def test_extracts_first_heading(self):
        md = "Some intro\n\n# First Title\n\n## Second\n"
        assert _extract_title(md) == "First Title"

    def test_returns_none_if_no_heading(self):
        assert _extract_title("No headings here.") is None


class TestExtractTitleFromHtml:
    def test_extracts_title_tag(self):
        assert _extract_title_from_html("<title>My Page</title>") == "My Page"

    def test_returns_none(self):
        assert _extract_title_from_html("<html><body>no title</body></html>") is None


class TestCleanMarkdown:
    def test_collapses_blank_lines(self):
        result = _clean_markdown("a\n\n\n\n\nb")
        assert "\n\n\n" not in result

    def test_removes_trailing_whitespace(self):
        result = _clean_markdown("line with spaces   \nnext line")
        assert "   " not in result

    def test_single_trailing_newline(self):
        result = _clean_markdown("content\n\n\n")
        assert result.endswith("\n")
        assert not result.endswith("\n\n")


# ─── Conversion Tests ───────────────────────────────────────────────────────

class TestConvertTextFile:
    def test_basic_conversion(self, tmp_path):
        txt_file = tmp_path / "sample.txt"
        txt_file.write_text(SAMPLE_TEXT, encoding="utf-8")

        result = convert_text_file(txt_file)

        assert result.status == ConversionStatus.SUCCESS
        assert result.title == "sample"
        assert "plain text file" in result.markdown
        assert result.word_count > 0
        assert result.has_tables is False

    def test_empty_file(self, tmp_path):
        txt_file = tmp_path / "empty.txt"
        txt_file.write_text("", encoding="utf-8")

        result = convert_text_file(txt_file)
        assert result.status == ConversionStatus.SUCCESS


class TestConvertHtml:
    def test_html_conversion(self, tmp_path):
        html_file = tmp_path / "test.html"
        html_file.write_text(SAMPLE_HTML, encoding="utf-8")

        result = convert_html_to_markdown(html_file)

        # Should succeed or be partial depending on available libraries
        assert result.status in (ConversionStatus.SUCCESS, ConversionStatus.PARTIAL)
        assert result.title  # Should have extracted a title
        assert result.word_count > 0
        # Content should be present
        assert "paragraph" in result.markdown.lower() or "bold" in result.markdown.lower()

    def test_missing_file(self, tmp_path):
        result = convert_html_to_markdown(tmp_path / "nonexistent.html")
        assert result.status == ConversionStatus.FAILED


class TestConvertFileDispatcher:
    def test_routes_txt(self, tmp_path):
        f = tmp_path / "test.txt"
        f.write_text("hello world", encoding="utf-8")
        result = convert_file(f)
        assert result.status == ConversionStatus.SUCCESS

    def test_routes_html(self, tmp_path):
        f = tmp_path / "page.html"
        f.write_text(SAMPLE_HTML, encoding="utf-8")
        result = convert_file(f)
        assert result.status in (ConversionStatus.SUCCESS, ConversionStatus.PARTIAL)

    def test_routes_unknown_as_text(self, tmp_path):
        f = tmp_path / "data.xyz"
        f.write_text("some data", encoding="utf-8")
        result = convert_file(f)
        assert result.status == ConversionStatus.SUCCESS


class TestConversionResult:
    def test_word_count(self):
        r = ConversionResult(markdown="one two three four five")
        assert r.word_count == 5

    def test_empty_word_count(self):
        r = ConversionResult(markdown="")
        assert r.word_count == 0
