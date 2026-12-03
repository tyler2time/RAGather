"""
Tests for harvester.normalizer

Tests frontmatter generation, GFM normalization, and file writing.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from harvester.normalizer import (
    _escape_yaml,
    _title_to_filename,
    build_frontmatter,
    normalize_to_gfm,
    write_normalized_markdown,
)


# ─── Unit Tests: Helpers ────────────────────────────────────────────────────

class TestEscapeYaml:
    def test_escapes_quotes(self):
        assert '\\"' in _escape_yaml('He said "hello"')

    def test_escapes_newlines(self):
        assert "\n" not in _escape_yaml("line1\nline2")


class TestTitleToFilename:
    def test_basic(self):
        assert _title_to_filename("My Cool Document") == "my-cool-document"

    def test_special_chars(self):
        name = _title_to_filename("Test: A (Complex) Title!")
        assert ":" not in name
        assert "(" not in name
        assert "!" not in name

    def test_truncation(self):
        title = "a" * 200
        name = _title_to_filename(title)
        assert len(name) <= 80

    def test_empty(self):
        assert _title_to_filename("") == "untitled"


# ─── Frontmatter Tests ──────────────────────────────────────────────────────

class TestBuildFrontmatter:
    def test_contains_required_fields(self):
        fm = build_frontmatter(
            title="Test Doc",
            source_url="https://example.com/test",
            word_count=500,
        )
        assert "---" in fm
        assert 'title: "Test Doc"' in fm
        assert 'source_url: "https://example.com/test"' in fm
        assert "word_count: 500" in fm
        assert "date_harvested:" in fm
        assert "generator: RAGather-Harvester" in fm

    def test_tables_flag(self):
        fm = build_frontmatter("T", "url", 100, has_tables=True)
        assert "has_tables: true" in fm

        fm = build_frontmatter("T", "url", 100, has_tables=False)
        assert "has_tables: false" in fm


# ─── GFM Normalization Tests ────────────────────────────────────────────────

class TestNormalizeToGfm:
    def test_heading_spacing(self):
        result = normalize_to_gfm("text\n# Heading")
        assert "\n\n# Heading" in result

    def test_heading_hash_spacing(self):
        result = normalize_to_gfm("#BadHeading")
        assert "# BadHeading" in result

    def test_list_normalization(self):
        result = normalize_to_gfm("* item1\n+ item2\n- item3")
        assert result.count("- ") == 3

    def test_collapse_blank_lines(self):
        result = normalize_to_gfm("a\n\n\n\n\nb")
        assert "\n\n\n" not in result

    def test_trailing_newline(self):
        result = normalize_to_gfm("content")
        assert result.endswith("\n")
        assert not result.endswith("\n\n")


# ─── File Writing Tests ─────────────────────────────────────────────────────

class TestWriteNormalizedMarkdown:
    def test_writes_file(self, tmp_path):
        path = write_normalized_markdown(
            markdown_body="# Hello\n\nWorld",
            title="Hello",
            source_url="https://example.com",
            output_dir=tmp_path,
        )
        assert path.exists()
        assert path.suffix == ".md"

        content = path.read_text(encoding="utf-8")
        assert "---" in content  # Frontmatter
        assert "Hello" in content
        assert "World" in content

    def test_deduplicates_filenames(self, tmp_path):
        paths = []
        for i in range(3):
            p = write_normalized_markdown(
                markdown_body=f"# Doc {i}",
                title="Same Title",
                source_url=f"https://example.com/{i}",
                output_dir=tmp_path,
            )
            paths.append(p)

        # All paths should be unique
        assert len(set(paths)) == 3

    def test_custom_filename(self, tmp_path):
        path = write_normalized_markdown(
            markdown_body="# Content",
            title="Whatever",
            source_url="https://example.com",
            output_dir=tmp_path,
            filename="custom_name.md",
        )
        assert path.name == "custom_name.md"

    def test_frontmatter_word_count(self, tmp_path):
        path = write_normalized_markdown(
            markdown_body="one two three four five six seven eight nine ten",
            title="Counter",
            source_url="https://example.com",
            output_dir=tmp_path,
        )
        content = path.read_text(encoding="utf-8")
        assert "word_count:" in content
