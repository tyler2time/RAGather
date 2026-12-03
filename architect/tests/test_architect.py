"""
RAGather — The Architect: Tests

Tests covering:
  1. Chunker — header splitting, sub-chunking, frontmatter, parent-doc refs
  2. Embedder — backend resolution (mocked)
  3. Store — ChromaDB and JSONL add + query (mocked where needed)
  4. Main pipeline — end-to-end with mock embeddings
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from shared.schemas import StoreType
from architect.chunker import (
    Chunk,
    chunk_markdown,
    chunk_directory,
    _parse_frontmatter,
    _split_by_headers,
    _word_boundary_split,
)


def _chromadb_embedded_available() -> bool:
    """Check if ChromaDB can run in embedded/persistent mode (not http-only)."""
    try:
        import chromadb
        c = chromadb.EphemeralClient()
        return True
    except Exception:
        return False


# ═══════════════════════════════════════════════════════════════════════════════
# Sample Markdown fixtures
# ═══════════════════════════════════════════════════════════════════════════════

SAMPLE_MD_WITH_FRONTMATTER = """\
---
title: Test Document
source_url: https://example.com/test
date: 2026-04-03
---

# Introduction

This document is a test for the RAGather Architect chunker.
It contains multiple sections with varying lengths.

## Background

Background information goes here. This section covers the historical
context of the topic being discussed. It spans multiple paragraphs.

The second paragraph adds more detail about the background, including
references to prior work and foundational concepts.

## Methodology

### Data Collection

Data was collected using automated web crawlers and manual curation.

| Source | Count | Quality |
|--------|-------|---------|
| Web    | 1000  | High    |
| Papers | 200   | Medium  |

### Analysis

Statistical analysis was performed using standard methods.

## Conclusion

Final thoughts and summary of findings.
"""

SIMPLE_MD = """\
# Hello World

This is a simple document with just one section.
"""

NO_HEADERS_MD = """\
This document has no headers at all.
It is just plain text spread across lines.
Another line of content here.
"""

LONG_SECTION_MD = """\
# Long Section

""" + " ".join(["word"] * 200) + """

# Short Section

Brief content.
"""


# ═══════════════════════════════════════════════════════════════════════════════
# Chunker tests
# ═══════════════════════════════════════════════════════════════════════════════


class TestFrontmatter:
    def test_parse_frontmatter(self):
        meta, body = _parse_frontmatter(SAMPLE_MD_WITH_FRONTMATTER)
        assert meta["title"] == "Test Document"
        assert meta["source_url"] == "https://example.com/test"
        assert "# Introduction" in body

    def test_no_frontmatter(self):
        meta, body = _parse_frontmatter(SIMPLE_MD)
        assert meta == {}
        assert body == SIMPLE_MD


class TestHeaderSplitting:
    def test_splits_by_headers(self):
        _, body = _parse_frontmatter(SAMPLE_MD_WITH_FRONTMATTER)
        sections = _split_by_headers(body)
        # Should have sections for: Introduction, Background, Data Collection,
        # Analysis, Conclusion (plus table content under Methodology)
        assert len(sections) >= 4
        # First section should be intro
        assert "Introduction" in sections[0][0]

    def test_simple_single_section(self):
        sections = _split_by_headers(SIMPLE_MD)
        assert len(sections) == 1
        assert "Hello World" in sections[0][0]

    def test_no_headers(self):
        sections = _split_by_headers(NO_HEADERS_MD)
        # All text is one section with empty header stack
        assert len(sections) == 1
        assert sections[0][0] == []


class TestWordBoundarySplit:
    def test_short_text_no_split(self):
        text = "Short text."
        result = _word_boundary_split(text, 500, 0)
        assert len(result) == 1
        assert result[0] == text

    def test_long_text_splits(self):
        text = "First paragraph here.\n\nSecond paragraph here.\n\nThird paragraph."
        result = _word_boundary_split(text, 30, 0)
        assert len(result) >= 2


class TestChunkMarkdown:
    def test_basic_chunking(self):
        chunks = chunk_markdown(SAMPLE_MD_WITH_FRONTMATTER, source_file="test.md")
        assert len(chunks) > 0
        assert all(isinstance(c, Chunk) for c in chunks)

    def test_chunk_ids_unique(self):
        chunks = chunk_markdown(SAMPLE_MD_WITH_FRONTMATTER)
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids)), "Chunk IDs must be unique"

    def test_frontmatter_in_metadata(self):
        chunks = chunk_markdown(SAMPLE_MD_WITH_FRONTMATTER)
        # Every chunk should carry frontmatter metadata
        for c in chunks:
            assert "title" in c.metadata
            assert c.metadata["title"] == "Test Document"

    def test_parent_text_preserved(self):
        chunks = chunk_markdown(SAMPLE_MD_WITH_FRONTMATTER)
        for c in chunks:
            assert c.parent_text is not None
            assert len(c.parent_text) >= len(c.text)

    def test_section_hierarchy(self):
        chunks = chunk_markdown(SAMPLE_MD_WITH_FRONTMATTER)
        # At least one chunk should have a nested hierarchy
        nested = [c for c in chunks if len(c.section_hierarchy) >= 2]
        assert len(nested) > 0, "Should have nested sections from Methodology > Data Collection"

    def test_no_headers_document(self):
        chunks = chunk_markdown(NO_HEADERS_MD)
        assert len(chunks) >= 1
        assert chunks[0].metadata["section"] == "root"

    def test_source_file_set(self):
        chunks = chunk_markdown(SIMPLE_MD, source_file="hello.md")
        assert all(c.source_file == "hello.md" for c in chunks)


class TestChunkDirectory:
    def test_chunk_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # Write sample files
            (Path(tmpdir) / "doc1.md").write_text(SAMPLE_MD_WITH_FRONTMATTER, encoding="utf-8")
            (Path(tmpdir) / "doc2.md").write_text(SIMPLE_MD, encoding="utf-8")

            chunks = chunk_directory(tmpdir)
            assert len(chunks) > 0
            # Should have chunks from both files
            sources = set(c.source_file for c in chunks)
            assert len(sources) == 2

    def test_empty_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            chunks = chunk_directory(tmpdir)
            assert chunks == []


# ═══════════════════════════════════════════════════════════════════════════════
# Embedder tests (mocked — no live Ollama/GPU required)
# ═══════════════════════════════════════════════════════════════════════════════


class TestOllamaEmbedder:
    @patch("architect.embedder.requests")
    def test_is_available_true(self, mock_requests):
        from architect.embedder import OllamaEmbedder

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"models": [{"name": "mxbai-embed-large:latest"}]}
        mock_requests.get.return_value = mock_resp

        embedder = OllamaEmbedder()
        assert embedder.is_available() is True

    @patch("architect.embedder.requests")
    def test_is_available_false_no_model(self, mock_requests):
        from architect.embedder import OllamaEmbedder

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"models": [{"name": "llama3:latest"}]}
        mock_requests.get.return_value = mock_resp

        embedder = OllamaEmbedder()
        assert embedder.is_available() is False

    @patch("architect.embedder.requests")
    def test_embed_single(self, mock_requests):
        from architect.embedder import OllamaEmbedder

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"embeddings": [[0.1, 0.2, 0.3]]}
        mock_resp.raise_for_status = MagicMock()
        mock_requests.post.return_value = mock_resp

        embedder = OllamaEmbedder()
        result = embedder.embed_single("hello")
        assert result == [0.1, 0.2, 0.3]

    @patch("architect.embedder.requests")
    def test_embed_batch(self, mock_requests):
        from architect.embedder import OllamaEmbedder

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "embeddings": [[0.1, 0.2], [0.3, 0.4]]
        }
        mock_resp.raise_for_status = MagicMock()
        mock_requests.post.return_value = mock_resp

        embedder = OllamaEmbedder()
        result = embedder.embed_batch(["hello", "world"])
        assert len(result) == 2


# ═══════════════════════════════════════════════════════════════════════════════
# Store tests
# ═══════════════════════════════════════════════════════════════════════════════


class TestJSONLStore:
    def test_add_and_flush(self):
        from architect.store import JSONLStore

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test.jsonl"
            store = JSONLStore(output_path=path)

            store.add_embeddings(
                ids=["a", "b"],
                embeddings=[[0.1, 0.2], [0.3, 0.4]],
                documents=["hello", "world"],
                metadatas=[{"section": "intro"}, {"section": "body"}],
            )
            assert store.count == 2

            store.flush()
            assert path.exists()

            # Verify JSONL content
            lines = path.read_text(encoding="utf-8").strip().splitlines()
            assert len(lines) == 2
            record = json.loads(lines[0])
            assert record["id"] == "a"
            assert record["values"] == [0.1, 0.2]
            assert record["metadata"]["text"] == "hello"


@pytest.mark.skipif(not _chromadb_embedded_available(), reason="ChromaDB embedded mode not available (http-only client installed)")
class TestChromaStore:
    def test_add_and_search(self):
        """Integration test — requires chromadb in embedded mode."""
        from architect.store import ChromaStore
        import chromadb

        with tempfile.TemporaryDirectory() as tmpdir:
            client = chromadb.EphemeralClient()
            store = ChromaStore(persist_dir=tmpdir, collection_name="test", _client=client)

            store.add_embeddings(
                ids=["c1", "c2", "c3"],
                embeddings=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.5, 0.0]],
                documents=["cats are great", "dogs are loyal", "cats and dogs"],
                metadatas=[
                    {"section": "cats"},
                    {"section": "dogs"},
                    {"section": "both"},
                ],
            )
            assert store.count == 3

            results = store.similarity_search([1.0, 0.0, 0.0], n_results=2)
            assert len(results) == 2
            # Closest to [1,0,0] should be "cats are great"
            assert results[0]["id"] == "c1"


class TestStoreFactory:
    def test_create_jsonl(self):
        from architect.store import create_store

        store = create_store(StoreType.JSONL)
        from architect.store import JSONLStore

        assert isinstance(store, JSONLStore)

    def test_create_chromadb(self):
        from architect.store import create_store, ChromaStore

        with tempfile.TemporaryDirectory() as tmpdir:
            store = create_store(StoreType.CHROMADB, output_path=tmpdir)
            assert isinstance(store, ChromaStore)


# ═══════════════════════════════════════════════════════════════════════════════
# Main pipeline test (mocked embeddings)
# ═══════════════════════════════════════════════════════════════════════════════


class TestMainPipeline:
    @patch("architect.main.Embedder")
    def test_run_ingestion_jsonl(self, MockEmbedder):
        from architect.main import run_ingestion

        # Set up mock embedder
        mock_instance = MagicMock()
        mock_instance.model_name = "mock/test-model"
        mock_instance.embed_texts.return_value = [[0.1] * 128] * 20  # Enough for any chunk count
        MockEmbedder.return_value = mock_instance

        with tempfile.TemporaryDirectory() as tmpdir:
            md_dir = Path(tmpdir) / "md"
            md_dir.mkdir()
            out_dir = Path(tmpdir) / "out"
            out_dir.mkdir()

            # Write sample markdown
            (md_dir / "doc1.md").write_text(SAMPLE_MD_WITH_FRONTMATTER, encoding="utf-8")
            (md_dir / "doc2.md").write_text(SIMPLE_MD, encoding="utf-8")

            result = run_ingestion(
                markdown_dir=md_dir,
                store_type=StoreType.JSONL,
                output_path=out_dir / "test.jsonl",
            )

            assert result.total_chunks > 0
            assert result.total_embeddings > 0
            assert result.store_type == StoreType.JSONL

    def test_run_ingestion_empty_dir(self):
        from architect.main import run_ingestion

        with tempfile.TemporaryDirectory() as tmpdir:
            result = run_ingestion(markdown_dir=tmpdir)
            assert result.total_chunks == 0
            assert result.total_embeddings == 0

    def test_run_ingestion_missing_dir(self):
        from architect.main import run_ingestion

        result = run_ingestion(markdown_dir="/nonexistent/path")
        assert result.total_chunks == 0
        assert result.test_query_passed is False


# ═══════════════════════════════════════════════════════════════════════════════
# Run with pytest
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
