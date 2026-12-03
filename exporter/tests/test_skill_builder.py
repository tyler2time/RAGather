"""
Tests for RAGather RAG-to-Skill Exporter (`exporter.skill_builder`).
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import MagicMock, patch

import chromadb
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from architect.store import ChromaStore
from exporter.skill_builder import (
    SkillConfig,
    build_skill_package,
    build_skill_zip_bytes,
    collect_collection_summary,
    draft_skill_metadata_with_ollama,
    list_exported_skills,
    render_query_script,
    render_skill_md,
    sanitize_skill_name,
)


def _seed_persistent_store(chroma_dir: Path) -> ChromaStore:
    """Create a real PersistentClient ChromaStore seeded with two collections and topics."""
    client = chromadb.PersistentClient(path=str(chroma_dir))
    store = ChromaStore(persist_dir=chroma_dir, collection_name="alpha_col", _client=client)

    store.add_embeddings(
        ids=["a1", "a2", "a3"],
        embeddings=[
            [1.0, 0.0, 0.0, 0.0],
            [0.9, 0.1, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ],
        documents=[
            "Order book imbalance measures bid vs ask liquidity at top levels.",
            "Limit order book dynamics affect short-horizon spread capture.",
            "PowerShell Get-Process cmdlet lists running local processes.",
        ],
        metadatas=[
            {
                "title": "LOB Imbalance Guide",
                "source_file": "lob_guide.md",
                "source_url": "https://example.com/lob",
                "topic": "Market Microstructure",
                "chunk_index": 0,
                "word_count": 200,
                "parent_text": "Full parent section on order book imbalance and top-of-book liquidity.",
            },
            {
                "title": "LOB Imbalance Guide",
                "source_file": "lob_guide.md",
                "source_url": "https://example.com/lob",
                "topic": "Market Microstructure",
                "chunk_index": 1,
                "word_count": 200,
                "parent_text": "Full parent section on limit order book dynamics.",
            },
            {
                "title": "PowerShell Basics",
                "source_file": "ps_basics.md",
                "source_url": "https://example.com/ps",
                "topic": "PowerShell Scripting",
                "chunk_index": 0,
                "word_count": 120,
            },
        ],
    )

    store_beta = ChromaStore(persist_dir=chroma_dir, collection_name="beta_col", _client=client)
    store_beta.add_embeddings(
        ids=["b1"],
        embeddings=[[0.0, 0.0, 1.0, 0.0]],
        documents=["RAG systems pair semantic vector retrieval with grounded citations."],
        metadatas=[
            {
                "title": "RAG Architecture Notes",
                "source_file": "rag_notes.md",
                "source_url": "https://example.com/rag",
                "topic": "AI & Machine Learning",
                "chunk_index": 0,
                "word_count": 150,
            }
        ],
    )
    return store


def test_sanitize_skill_name():
    assert sanitize_skill_name("Market Microstructure!") == "market-microstructure"
    assert sanitize_skill_name("  ___My__RAG   Skill--- ") == "my-rag-skill"
    assert sanitize_skill_name("!!!") == "rag-skill"
    assert sanitize_skill_name("") == "rag-skill"
    long_name = "a" * 80
    sanitized = sanitize_skill_name(long_name)
    assert len(sanitized) == 63
    assert sanitized == "a" * 63


def test_collect_collection_summary_multi_collection_and_topic_filter(tmp_path: Path):
    chroma_dir = tmp_path / "chromadb"
    store = _seed_persistent_store(chroma_dir)

    full = collect_collection_summary(store, ["alpha_col", "beta_col"])
    assert full["doc_count"] == 3
    assert full["chunk_count"] == 4
    assert full["topics"] == [
        "AI & Machine Learning",
        "Market Microstructure",
        "PowerShell Scripting",
    ]
    assert full["topic_counts"]["Market Microstructure"] == {"docs": 1, "chunks": 2}

    filtered = collect_collection_summary(
        store,
        ["alpha_col", "beta_col"],
        topics=["Market Microstructure"],
    )
    assert filtered["doc_count"] == 1
    assert filtered["chunk_count"] == 2
    assert filtered["topics"] == ["Market Microstructure"]
    assert filtered["documents"][0]["title"] == "LOB Imbalance Guide"


def test_render_skill_md_valid_yaml_frontmatter_and_links(tmp_path: Path):
    chroma_dir = tmp_path / "chromadb"
    store = _seed_persistent_store(chroma_dir)
    summary = collect_collection_summary(store, ["alpha_col"])

    tricky_desc = (
        'Use this skill for: "quoted" topics, colons: like this,\n'
        "and multiline\nparagraphs with special chars!"
    )
    cfg = SkillConfig(
        skill_name="Market Microstructure!",
        description=tricky_desc,
        collections=["alpha_col"],
        chroma_dir=chroma_dir,
    )
    md = render_skill_md(cfg, summary)
    assert md.startswith("---\n")
    parts = md.split("---", 2)
    assert len(parts) == 3

    parsed = yaml.safe_load(parts[1])
    assert parsed["name"] == "market-microstructure"
    assert "quoted" in parsed["description"]
    assert "colons: like this" in parsed["description"]
    assert "[references/knowledge_index.md](./references/knowledge_index.md)" in md
    assert "[scripts/query_rag.py](./scripts/query_rag.py)" in md


def test_render_query_script_compiles_with_windows_paths():
    win_chroma = Path(r"C:\Users\Tyler\My Folder\data\vectors\chromadb")
    cfg = SkillConfig(
        skill_name="win-path-test",
        description="Test skill",
        collections=["alpha_col"],
        chroma_dir=win_chroma,
        topics=["Market Microstructure"],
    )
    script_src = render_query_script(cfg)
    compiled = compile(script_src, "query_rag.py", "exec")
    assert compiled is not None
    assert "C:\\\\Users\\\\Tyler\\\\My Folder" in script_src


def test_build_skill_package_overwrite_and_static_docs(tmp_path: Path):
    chroma_dir = tmp_path / "chromadb"
    store = _seed_persistent_store(chroma_dir)
    export_root = tmp_path / "skills_out"

    cfg = SkillConfig(
        skill_name="My Test Skill",
        description="Use this skill to query test knowledge.",
        collections=["alpha_col"],
        chroma_dir=chroma_dir,
        topics=["Market Microstructure"],
        include_static_docs=True,
    )

    res = build_skill_package(store, cfg, output_root=export_root, overwrite=False)
    assert res.skill_name == "my-test-skill"
    assert res.doc_count == 1
    assert res.chunk_count == 2
    assert (res.skill_dir / "SKILL.md").is_file()
    assert (res.skill_dir / "scripts" / "query_rag.py").is_file()
    assert (res.skill_dir / "references" / "knowledge_index.md").is_file()
    static_docs = list((res.skill_dir / "references" / "docs").glob("*.md"))
    assert len(static_docs) == 1
    assert "Order book imbalance" in static_docs[0].read_text(encoding="utf-8")

    with pytest.raises(FileExistsError):
        build_skill_package(store, cfg, output_root=export_root, overwrite=False)

    res2 = build_skill_package(store, cfg, output_root=export_root, overwrite=True)
    assert res2.skill_dir == res.skill_dir


def test_build_skill_zip_bytes(tmp_path: Path):
    chroma_dir = tmp_path / "chromadb"
    store = _seed_persistent_store(chroma_dir)
    cfg = SkillConfig(
        skill_name="zip-skill",
        description="Zip test skill.",
        collections=["alpha_col"],
        chroma_dir=chroma_dir,
        include_static_docs=True,
    )
    raw_zip = build_skill_zip_bytes(store, cfg)
    with zipfile.ZipFile(io.BytesIO(raw_zip), "r") as zf:
        names = set(zf.namelist())
    assert "zip-skill/SKILL.md" in names
    assert "zip-skill/scripts/query_rag.py" in names
    assert "zip-skill/references/knowledge_index.md" in names
    assert any(n.startswith("zip-skill/references/docs/") and n.endswith(".md") for n in names)


def test_list_exported_skills(tmp_path: Path):
    chroma_dir = tmp_path / "chromadb"
    store = _seed_persistent_store(chroma_dir)
    export_root = tmp_path / "exports"

    cfg = SkillConfig(
        skill_name="alpha-skill",
        description="Alpha skill description.",
        collections=["alpha_col"],
        chroma_dir=chroma_dir,
    )
    build_skill_package(store, cfg, output_root=export_root)

    # Non-skill folder should be ignored
    (export_root / "not-a-skill").mkdir(parents=True)

    discovered = list_exported_skills(export_root)
    assert len(discovered) == 1
    assert discovered[0]["name"] == "alpha-skill"
    assert discovered[0]["description"] == "Alpha skill description."
    assert discovered[0]["has_script"] is True
    assert discovered[0]["has_index"] is True


def test_draft_skill_metadata_with_ollama_success_and_fallback(tmp_path: Path):
    chroma_dir = tmp_path / "chromadb"
    store = _seed_persistent_store(chroma_dir)
    summary = collect_collection_summary(store, ["alpha_col"])

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "message": {
            "content": json.dumps(
                {
                    "description": "Use this skill for LOB and PowerShell queries.",
                    "overview": "Covers order book dynamics and PowerShell basics.",
                    "example_queries": ["How does LOB imbalance work?", "List running processes in PowerShell"],
                }
            )
        }
    }

    with patch("exporter.skill_builder.requests.post", return_value=mock_resp):
        ok = draft_skill_metadata_with_ollama(summary, model="qwen2.5:3b")
    assert ok["used_llm"] is True
    assert ok["error"] is None
    assert "LOB" in ok["description"]
    assert len(ok["example_queries"]) == 2

    with patch("exporter.skill_builder.requests.post", side_effect=ConnectionError("Ollama down")):
        fb = draft_skill_metadata_with_ollama(summary, model="qwen2.5:3b")
    assert fb["used_llm"] is False
    assert fb["error"] is not None
    assert fb["description"]
    assert fb["overview"]
    assert len(fb["example_queries"]) >= 1


def test_generated_query_script_e2e_subprocess(tmp_path: Path):
    chroma_dir = tmp_path / "chromadb"
    store = _seed_persistent_store(chroma_dir)
    export_root = tmp_path / "skills"

    cfg = SkillConfig(
        skill_name="e2e-skill",
        description="E2E test skill.",
        collections=["alpha_col", "beta_col"],
        chroma_dir=chroma_dir,
        topics=["Market Microstructure"],
        use_parent_context=True,
    )
    res = build_skill_package(store, cfg, output_root=export_root)
    script_path = res.skill_dir / "scripts" / "query_rag.py"

    # 1. list-docs --json (respects default topic filter -> only LOB Imbalance Guide)
    proc_list = subprocess.run(
        [sys.executable, str(script_path), "list-docs", "--json"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=True,
    )
    list_data = json.loads(proc_list.stdout)
    assert list_data["count"] == 1
    assert list_data["documents"][0]["source_file"] == "lob_guide.md"

    # 2. get-doc --json
    proc_doc = subprocess.run(
        [sys.executable, str(script_path), "get-doc", "lob_guide.md", "--json"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=True,
    )
    doc_data = json.loads(proc_doc.stdout)
    assert doc_data["count"] == 2
    assert doc_data["chunks"][0]["chunk_index"] == 0

    # 3. search --json against a lightweight local HTTP server mocking Ollama /api/embed
    class _EmbedHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            body = json.dumps({"embeddings": [[1.0, 0.0, 0.0, 0.0]]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _EmbedHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        proc_search = subprocess.run(
            [
                sys.executable,
                str(script_path),
                "search",
                "order book imbalance",
                "--ollama-url",
                f"http://127.0.0.1:{port}",
                "--json",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=True,
        )
    finally:
        server.shutdown()
        server.server_close()

    search_data = json.loads(proc_search.stdout)
    assert search_data["count"] >= 1
    top_hit = search_data["hits"][0]
    assert top_hit["source_file"] == "lob_guide.md"
    assert top_hit["topic"] == "Market Microstructure"
    assert "Full parent section" in top_hit["content"]
