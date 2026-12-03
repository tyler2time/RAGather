"""
RAGather — RAG-to-Skill Exporter Backend

Packages ChromaDB vector collections (or filtered topics within them) into
ready-to-use Agent Skill directories:
  <skill-name>/
  ├── SKILL.md
  ├── scripts/
  │   └── query_rag.py
  └── references/
      ├── knowledge_index.md
      └── docs/                (optional static Markdown export)
"""

from __future__ import annotations

import io
import json
import logging
import re
import shutil
import sys
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import requests
import yaml

from architect.store import ChromaStore
from shared.config import OLLAMA_EMBED_MODEL, OLLAMA_URL

logger = logging.getLogger("exporter.skill_builder")


# ─── Data Classes ────────────────────────────────────────────────────────────


@dataclass
class SkillConfig:
    """Configuration for generating an Agent Skill from RAGather collections."""

    skill_name: str
    description: str
    collections: list[str]
    chroma_dir: Path
    python_executable: str = field(default_factory=lambda: sys.executable)
    ollama_url: str = OLLAMA_URL
    embed_model: str = OLLAMA_EMBED_MODEL
    topics: list[str] = field(default_factory=list)
    overview: str = ""
    example_queries: list[str] = field(default_factory=list)
    custom_instructions: str = ""
    default_top_k: int = 5
    default_max_distance: float = 1.0
    use_parent_context: bool = True
    include_static_docs: bool = False


@dataclass
class SkillBuildResult:
    """Result returned after writing a skill package to disk."""

    skill_name: str
    skill_dir: Path
    files_written: list[Path]
    doc_count: int
    chunk_count: int
    topics: list[str]


# ─── Naming & Summary Helpers ────────────────────────────────────────────────


def sanitize_skill_name(raw: str) -> str:
    """Sanitize a string into a valid lowercase hyphenated skill identifier."""
    cleaned = re.sub(r"[^a-z0-9]+", "-", (raw or "").strip().lower())
    cleaned = re.sub(r"-+", "-", cleaned).strip("-")
    cleaned = cleaned[:63].strip("-")
    return cleaned or "rag-skill"


def _sanitize_filename(raw: str, max_len: int = 80) -> str:
    """Sanitize a document title or stem into a safe cross-platform filename."""
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", (raw or "").strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("._-")
    return (cleaned[:max_len].strip("._-")) or "document"


def collect_collection_summary(
    store: ChromaStore,
    collections: list[str],
    topics: list[str] | None = None,
) -> dict:
    """
    Aggregate documents, chunk counts, and topic breakdowns across collections.
    Optionally filter to a subset of topics.
    """
    topic_filter = set(topics) if topics else None
    all_docs: list[dict] = []
    topic_counts: dict[str, dict[str, int]] = {}

    for col in collections:
        docs = store.get_collection_documents(col)
        for doc in docs:
            doc_topic = doc.get("topic") or "General"
            if topic_filter is not None and doc_topic not in topic_filter:
                continue
            entry = {**doc, "collection": col}
            all_docs.append(entry)
            bucket = topic_counts.setdefault(doc_topic, {"docs": 0, "chunks": 0})
            bucket["docs"] += 1
            bucket["chunks"] += int(doc.get("chunk_count") or 0)

    sorted_topics = sorted(topic_counts.keys())
    total_chunks = sum(int(d.get("chunk_count") or 0) for d in all_docs)

    return {
        "collections": list(collections),
        "documents": all_docs,
        "doc_count": len(all_docs),
        "chunk_count": total_chunks,
        "topics": sorted_topics,
        "topic_counts": topic_counts,
    }


# ─── Default & LLM-Assisted Drafting ─────────────────────────────────────────


def build_default_description(skill_name: str, summary: dict) -> str:
    """Build a deterministic third-person trigger description for SKILL.md frontmatter."""
    topics = summary.get("topics") or []
    collections = summary.get("collections") or []
    doc_count = summary.get("doc_count", 0)

    if topics:
        topic_preview = ", ".join(topics[:5])
        if len(topics) > 5:
            topic_preview += f", and {len(topics) - 5} more"
        subject_phrase = f"knowledge covering {topic_preview}"
    elif collections:
        subject_phrase = f"knowledge from {', '.join(collections)}"
    else:
        subject_phrase = f"the {skill_name} knowledge base"

    col_label = ", ".join(collections) if collections else "local RAG"
    return (
        f"Use this skill when answering questions, researching, or verifying facts using "
        f"{subject_phrase} ({doc_count} indexed documents from {col_label}). "
        f"Queries the local RAGather ChromaDB vector store and returns grounded excerpts with source citations."
    )


def build_default_overview(summary: dict) -> tuple[str, list[str]]:
    """Generate a deterministic domain overview and starter example queries."""
    topics = summary.get("topics") or []
    docs = summary.get("documents") or []
    collections = summary.get("collections") or []
    doc_count = summary.get("doc_count", 0)
    chunk_count = summary.get("chunk_count", 0)

    topic_str = ", ".join(topics) if topics else "General"
    col_str = ", ".join(f"`{c}`" for c in collections) if collections else "local collections"
    overview = (
        f"This skill connects the agent to {doc_count} curated documents ({chunk_count:,} vector chunks) "
        f"stored in RAGather ({col_str}), covering: {topic_str}. "
        f"Use the bundled query script to retrieve semantically relevant passages and full parent-section "
        f"context before synthesizing an answer."
    )

    examples: list[str] = []
    for topic in topics[:3]:
        examples.append(f"Key concepts and best practices in {topic}")
    for doc in docs[:3]:
        title = (doc.get("title") or "").strip()
        if title and len(examples) < 5:
            examples.append(f"Summarize findings from {title}")
    if not examples:
        examples = [
            "What are the core concepts covered in this knowledge base?",
            "Summarize the main recommendations and caveats in these documents.",
        ]
    return overview, examples[:5]


def _extract_json_object(raw_text: str) -> dict | None:
    """Extract the first JSON object from an LLM response string."""
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        pass

    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def draft_skill_metadata_with_ollama(
    summary: dict,
    model: str,
    ollama_url: str = OLLAMA_URL,
    timeout: int = 60,
) -> dict:
    """
    Use a local Ollama LLM to draft skill description, overview, and example queries.
    Falls back cleanly to deterministic defaults if Ollama is unavailable or returns invalid JSON.
    """
    default_desc = build_default_description("rag-skill", summary)
    default_overview, default_queries = build_default_overview(summary)

    collections = summary.get("collections") or []
    topics = summary.get("topics") or []
    docs = summary.get("documents") or []
    titles = [d.get("title") or d.get("file_name") or "Untitled" for d in docs[:25]]

    prompt = (
        "You are drafting metadata for an AI agent SKILL.md file backed by a local RAG vector store.\n"
        f"Collections: {', '.join(collections)}\n"
        f"Topics: {', '.join(topics) if topics else 'General'}\n"
        f"Document count: {summary.get('doc_count', 0)}, Chunk count: {summary.get('chunk_count', 0)}\n"
        "Sample document titles:\n"
        + "\n".join(f"- {t}" for t in titles)
        + "\n\nReturn ONLY valid JSON with keys:\n"
        '  "description": third-person trigger description (1-2 sentences starting with "Use this skill when..."),\n'
        '  "overview": concise 2-3 sentence summary of what this knowledge base covers,\n'
        '  "example_queries": array of 3-5 realistic search queries for this knowledge base.'
    )

    try:
        resp = requests.post(
            f"{ollama_url.rstrip('/')}/api/chat",
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "options": {"temperature": 0.2},
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        content = resp.json().get("message", {}).get("content", "")
        parsed = _extract_json_object(content)
        if not parsed:
            raise ValueError("LLM response did not contain a valid JSON object")

        desc = str(parsed.get("description") or "").strip() or default_desc
        overview = str(parsed.get("overview") or "").strip() or default_overview
        raw_queries = parsed.get("example_queries")
        if isinstance(raw_queries, list):
            queries = [str(q).strip() for q in raw_queries if str(q).strip()][:5]
        else:
            queries = []
        if not queries:
            queries = default_queries

        return {
            "description": desc,
            "overview": overview,
            "example_queries": queries,
            "used_llm": True,
            "error": None,
        }
    except Exception as exc:
        logger.warning("Ollama skill drafting failed, using defaults: %s", exc)
        return {
            "description": default_desc,
            "overview": default_overview,
            "example_queries": default_queries,
            "used_llm": False,
            "error": str(exc),
        }


# ─── Rendering Helpers ───────────────────────────────────────────────────────


def _format_yaml_frontmatter(name: str, description: str) -> str:
    """Format valid YAML frontmatter using a folded block scalar for description."""
    safe_name = sanitize_skill_name(name)
    normalized = (description or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        normalized = f"Use this skill to query the {safe_name} RAG knowledge base."
    lines = [line.strip() for line in normalized.split("\n")]
    # Collapse consecutive blank lines while keeping single paragraph breaks valid
    indented_lines: list[str] = []
    prev_blank = True
    for line in lines:
        if not line:
            if not prev_blank:
                indented_lines.append("")
                prev_blank = True
        else:
            indented_lines.append(f"  {line}")
            prev_blank = False
    while indented_lines and not indented_lines[-1]:
        indented_lines.pop()

    desc_block = "\n".join(indented_lines) if indented_lines else f"  Query {safe_name}."
    return f"---\nname: {safe_name}\ndescription: >-\n{desc_block}\n---\n"


def _format_cli_path(path: Path | str) -> str:
    """Quote a path safely for display in shell commands."""
    text = str(path)
    return f'"{text}"' if " " in text else text


def render_skill_md(
    config: SkillConfig,
    summary: dict,
    skill_dir: Path | None = None,
    static_doc_links: list[tuple[str, str]] | None = None,
) -> str:
    """Render the SKILL.md instruction file following Antigravity best practices."""
    safe_name = sanitize_skill_name(config.skill_name)
    frontmatter = _format_yaml_frontmatter(safe_name, config.description)

    default_overview, default_queries = build_default_overview(summary)
    overview = (config.overview or "").strip() or default_overview
    queries = [q.strip() for q in (config.example_queries or []) if q.strip()] or default_queries

    collections = summary.get("collections") or config.collections
    topics = summary.get("topics") or config.topics or ["General"]
    doc_count = summary.get("doc_count", 0)
    chunk_count = summary.get("chunk_count", 0)

    py_cmd = _format_cli_path(config.python_executable or "python")
    script_ref = (
        _format_cli_path(skill_dir / "scripts" / "query_rag.py")
        if skill_dir is not None
        else "./scripts/query_rag.py"
    )
    first_query = queries[0].replace('"', '\\"')

    sections: list[str] = [
        frontmatter,
        f"# {safe_name}",
        "",
        overview,
        "",
        "## Knowledge Base Scope",
        "",
        f"- **Collections:** {', '.join(f'`{c}`' for c in collections)}",
        f"- **Topics:** {', '.join(f'`{t}`' for t in topics)}",
        f"- **Indexed Size:** {doc_count} documents / {chunk_count:,} vector chunks",
        f"- **Vector Store:** `{config.chroma_dir}`",
        "- **Full Inventory:** See [references/knowledge_index.md](./references/knowledge_index.md) for the complete document and topic index.",
        "",
        "## How to Query This Knowledge Base",
        "",
        "Use [scripts/query_rag.py](./scripts/query_rag.py) to search the local ChromaDB store without modifying any collection.",
        "",
        "1. **Semantic search** (primary step):",
        "",
        "   ```bash",
        f'   {py_cmd} {script_ref} search "{first_query}" --top-k {config.default_top_k} --max-distance {config.default_max_distance}',
        "   ```",
        "",
        "   Add `--json` for machine-readable output, or `--no-parent-context` to inspect compact chunk text instead of parent sections.",
        "",
        "2. **List indexed documents** (to discover titles, topics, or `source_file` paths):",
        "",
        "   ```bash",
        f"   {py_cmd} {script_ref} list-docs",
        "   ```",
        "",
        "3. **Inspect full chunks of a specific document**:",
        "",
        "   ```bash",
        f'   {py_cmd} {script_ref} get-doc "<source_file>"',
        "   ```",
        "",
        "## Example Queries",
        "",
    ]

    for q in queries:
        sections.append(f"- `{q}`")

    sections.extend(
        [
            "",
            "## Grounding & Citation Rules",
            "",
            "- Base factual claims on retrieved excerpts from [scripts/query_rag.py](./scripts/query_rag.py).",
            "- Always cite the source document `title` and `source_url` (or `source_file`) returned in metadata.",
            "- If `search` returns zero hits within `--max-distance`, retry once with a broader query or higher `--max-distance` (e.g., `1.2`). If still empty, state clearly that the knowledge base has no supporting material—do not fabricate facts.",
        ]
    )

    if config.custom_instructions.strip():
        sections.extend(
            [
                "",
                "## Domain-Specific Instructions",
                "",
                config.custom_instructions.strip(),
            ]
        )

    if static_doc_links:
        sections.extend(
            [
                "",
                "## Static Reference Documents",
                "",
                "Offline Markdown snapshots are bundled under `references/docs/`:",
                "",
            ]
        )
        for title, rel_path in static_doc_links:
            sections.append(f"- [{title}](./{rel_path})")

    return "\n".join(sections).rstrip() + "\n"


def render_query_script(config: SkillConfig) -> str:
    """
    Generate a self-contained, read-only CLI query script (scripts/query_rag.py).
    Uses json.dumps for all injected string/list literals so Windows paths escape safely.
    """
    safe_name = sanitize_skill_name(config.skill_name)
    chroma_dir_lit = json.dumps(str(config.chroma_dir))
    collections_lit = json.dumps(list(config.collections))
    topics_lit = json.dumps(list(config.topics))
    ollama_url_lit = json.dumps(config.ollama_url)
    embed_model_lit = json.dumps(config.embed_model)
    top_k_lit = int(config.default_top_k)
    max_dist_lit = float(config.default_max_distance)
    parent_ctx_lit = bool(config.use_parent_context)

    return f'''#!/usr/bin/env python3
"""
Self-contained read-only RAG query helper for the `{safe_name}` skill.

Subcommands:
  search "<query>"   Semantic vector search across configured ChromaDB collections
  list-docs          List indexed documents and topics
  get-doc <file>     Retrieve ordered chunks for a specific source_file
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

# Ensure UTF-8 output on Windows consoles
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

DEFAULT_CHROMA_DIR = {chroma_dir_lit}
DEFAULT_COLLECTIONS = {collections_lit}
DEFAULT_TOPICS = {topics_lit}
DEFAULT_OLLAMA_URL = {ollama_url_lit}
DEFAULT_EMBED_MODEL = {embed_model_lit}
DEFAULT_TOP_K = {top_k_lit}
DEFAULT_MAX_DISTANCE = {max_dist_lit}
DEFAULT_USE_PARENT_CONTEXT = {parent_ctx_lit}


def _clean_val(val) -> str:
    if val is None:
        return ""
    return str(val).strip().strip('"').strip("'")


def _infer_topic(meta: dict) -> str:
    """Infer topic matching RAGather ChromaStore._infer_topic."""
    explicit = _clean_val(meta.get("topic"))
    if explicit:
        return explicit
    blob = " ".join(
        [
            _clean_val(meta.get("title")),
            _clean_val(meta.get("source_url")),
            _clean_val(meta.get("source_file")),
        ]
    ).lower()
    if any(k in blob for k in ("microstructure", "order_book", "lob", "hft", "arxiv", "ssrn", "bookmap", "fmm")):
        return "Market Microstructure"
    if any(k in blob for k in ("futures", "trading", "premarket", "pre-market", "stocks", "crypto", "etrade", "bloomberg")):
        return "Futures Trading Strategies"
    if any(k in blob for k in ("powershell", "ps1", "cmdlet")):
        return "PowerShell Scripting"
    if any(k in blob for k in ("3d", "print", "filament", "slicer")):
        return "3D Printing"
    if any(k in blob for k in ("survival", "bushcraft", "wilderness", "outdoor", "backpacker")):
        return "Outdoor Survival"
    if any(k in blob for k in ("transformer", "attention", "rag", "llm")):
        return "AI & Machine Learning"
    return "General"


def _embed_query(text: str, ollama_url: str, embed_model: str) -> list[float]:
    """Embed a query string via Ollama /api/embed, falling back to sentence-transformers."""
    cleaned = (text or "").strip()[:500] or " "
    endpoint = f"{{ollama_url.rstrip('/')}}/api/embed"
    payload = json.dumps({{"model": embed_model, "input": cleaned}}).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=payload,
        headers={{"Content-Type": "application/json"}},
        method="POST",
    )
    ollama_err: Exception | None = None
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            embs = data.get("embeddings") or []
            if embs and isinstance(embs[0], list):
                return embs[0]
            ollama_err = RuntimeError("Ollama returned empty embeddings")
    except Exception as exc:
        ollama_err = exc

    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer("all-MiniLM-L6-v2")
        return model.encode(cleaned).tolist()
    except Exception as st_exc:
        raise RuntimeError(
            f"Failed to embed query. Ollama error: {{ollama_err}}; sentence-transformers error: {{st_exc}}"
        ) from st_exc


def _open_client(chroma_dir: str):
    import chromadb

    path = Path(chroma_dir)
    if not path.exists():
        raise FileNotFoundError(f"ChromaDB directory not found: {{path}}")
    return chromadb.PersistentClient(path=str(path))


def _get_collection_ro(client, name: str):
    """Fetch an existing collection without creating a new one."""
    try:
        return client.get_collection(name=name)
    except Exception as exc:
        print(f"Warning: collection '{{name}}' unavailable ({{exc}})", file=sys.stderr)
        return None


def cmd_search(args: argparse.Namespace) -> int:
    client = _open_client(args.chroma_dir)
    collections = args.collections or DEFAULT_COLLECTIONS
    topics = set(args.topic if args.topic is not None else DEFAULT_TOPICS)
    query_vec = _embed_query(args.query, args.ollama_url, args.embed_model)

    hits: list[dict] = []
    for col_name in collections:
        col = _get_collection_ro(client, col_name)
        if col is None:
            continue
        count = col.count()
        if count == 0:
            continue
        fetch_k = min(max(args.top_k * 4, args.top_k) if topics else args.top_k, count)
        res = col.query(
            query_embeddings=[query_vec],
            n_results=fetch_k,
            include=["documents", "metadatas", "distances"],
        )
        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        for i in range(len(ids)):
            meta = metas[i] or {{}}
            dist = float(dists[i])
            if dist > args.max_distance:
                continue
            topic = _infer_topic(meta)
            if topics and topic not in topics:
                continue
            chunk_text = docs[i] or ""
            parent_text = meta.get("parent_text") or ""
            content = parent_text if (args.parent_context and parent_text) else chunk_text
            hits.append(
                {{
                    "id": ids[i],
                    "collection": col_name,
                    "distance": round(dist, 4),
                    "topic": topic,
                    "title": _clean_val(meta.get("title")) or Path(_clean_val(meta.get("source_file")) or "Untitled").stem,
                    "source_url": _clean_val(meta.get("source_url")),
                    "source_file": _clean_val(meta.get("source_file")),
                    "section": _clean_val(meta.get("section") or meta.get("header") or meta.get("h1")),
                    "content": content,
                    "chunk_text": chunk_text,
                }}
            )

    hits.sort(key=lambda h: h["distance"])
    hits = hits[: args.top_k]

    if args.json:
        print(json.dumps({{"query": args.query, "count": len(hits), "hits": hits}}, indent=2, ensure_ascii=False))
        return 0

    if not hits:
        print(f"No matching passages found within max_distance={{args.max_distance}}.")
        return 0

    for idx, h in enumerate(hits, start=1):
        print(f"=== Result {{idx}} [distance={{h['distance']:.4f}} | collection={{h['collection']}} | topic={{h['topic']}}] ===")
        print(f"Title: {{h['title']}}")
        if h["source_url"]:
            print(f"URL: {{h['source_url']}}")
        if h["source_file"]:
            print(f"Source File: {{h['source_file']}}")
        if h["section"]:
            print(f"Section: {{h['section']}}")
        print("-" * 60)
        print(h["content"])
        print()
    return 0


def cmd_list_docs(args: argparse.Namespace) -> int:
    client = _open_client(args.chroma_dir)
    collections = args.collections or DEFAULT_COLLECTIONS
    topics = set(args.topic if args.topic is not None else DEFAULT_TOPICS)
    docs_map: dict[tuple[str, str], dict] = {{}}

    for col_name in collections:
        col = _get_collection_ro(client, col_name)
        if col is None:
            continue
        total = col.count()
        for offset in range(0, total, 2000):
            res = col.get(include=["metadatas"], limit=2000, offset=offset)
            for meta in res.get("metadatas") or []:
                if not meta:
                    continue
                topic = _infer_topic(meta)
                if topics and topic not in topics:
                    continue
                src_file = meta.get("source_file") or ""
                src_url = _clean_val(meta.get("source_url"))
                key = (col_name, src_file or src_url or "unknown")
                if key not in docs_map:
                    docs_map[key] = {{
                        "collection": col_name,
                        "source_file": src_file,
                        "title": _clean_val(meta.get("title")) or (Path(src_file).stem if src_file else "Untitled"),
                        "source_url": src_url,
                        "topic": topic,
                        "chunk_count": 0,
                    }}
                docs_map[key]["chunk_count"] += 1

    docs = sorted(docs_map.values(), key=lambda d: (d["collection"], d["topic"], d["title"]))
    if args.json:
        print(json.dumps({{"count": len(docs), "documents": docs}}, indent=2, ensure_ascii=False))
        return 0

    if not docs:
        print("No documents found.")
        return 0

    for d in docs:
        print(f"- [{{d['collection']}} / {{d['topic']}}] {{d['title']}} ({{d['chunk_count']}} chunks)")
        if d["source_file"]:
            print(f"    source_file: {{d['source_file']}}")
        if d["source_url"]:
            print(f"    source_url:  {{d['source_url']}}")
    return 0


def cmd_get_doc(args: argparse.Namespace) -> int:
    client = _open_client(args.chroma_dir)
    collections = [args.collection] if args.collection else DEFAULT_COLLECTIONS
    chunks: list[dict] = []
    matched_col: str | None = None

    for col_name in collections:
        col = _get_collection_ro(client, col_name)
        if col is None:
            continue
        res = col.get(
            where={{"source_file": args.source_file}},
            include=["documents", "metadatas"],
        )
        ids = res.get("ids") or []
        if not ids:
            continue
        matched_col = col_name
        docs = res.get("documents") or []
        metas = res.get("metadatas") or []
        for i in range(len(ids)):
            meta = metas[i] or {{}}
            chunks.append(
                {{
                    "id": ids[i],
                    "chunk_index": meta.get("chunk_index", i),
                    "text": docs[i] or "",
                    "metadata": meta,
                }}
            )
        break

    chunks.sort(key=lambda c: int(c["chunk_index"]) if str(c["chunk_index"]).isdigit() else 0)
    if args.max_chunks > 0:
        chunks = chunks[: args.max_chunks]

    if args.json:
        print(
            json.dumps(
                {{
                    "source_file": args.source_file,
                    "collection": matched_col,
                    "count": len(chunks),
                    "chunks": chunks,
                }},
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    if not chunks:
        print(f"No chunks found for source_file: {{args.source_file}}")
        return 1

    print(f"Document: {{args.source_file}} (collection={{matched_col}}, chunks={{len(chunks)}})")
    print("=" * 60)
    for c in chunks:
        print(f"--- Chunk {{c['chunk_index']}} [{{c['id']}}] ---")
        print(c["text"])
        print()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Query the local RAGather knowledge base.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_search = sub.add_parser("search", help="Semantic similarity search")
    p_search.add_argument("query", help="Natural language search query")
    p_search.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    p_search.add_argument("--max-distance", type=float, default=DEFAULT_MAX_DISTANCE)
    p_search.add_argument("--collections", nargs="+", default=None)
    p_search.add_argument("--topic", nargs="*", default=None)
    p_search.add_argument("--parent-context", dest="parent_context", action="store_true", default=DEFAULT_USE_PARENT_CONTEXT)
    p_search.add_argument("--no-parent-context", dest="parent_context", action="store_false")
    p_search.add_argument("--chroma-dir", default=DEFAULT_CHROMA_DIR)
    p_search.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    p_search.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)
    p_search.add_argument("--json", action="store_true")
    p_search.set_defaults(func=cmd_search)

    p_list = sub.add_parser("list-docs", help="List indexed documents")
    p_list.add_argument("--collections", nargs="+", default=None)
    p_list.add_argument("--topic", nargs="*", default=None)
    p_list.add_argument("--chroma-dir", default=DEFAULT_CHROMA_DIR)
    p_list.add_argument("--json", action="store_true")
    p_list.set_defaults(func=cmd_list_docs)

    p_doc = sub.add_parser("get-doc", help="Fetch chunks for a document by source_file")
    p_doc.add_argument("source_file", help="Exact source_file metadata value")
    p_doc.add_argument("--collection", default=None)
    p_doc.add_argument("--max-chunks", type=int, default=0)
    p_doc.add_argument("--chroma-dir", default=DEFAULT_CHROMA_DIR)
    p_doc.add_argument("--json", action="store_true")
    p_doc.set_defaults(func=cmd_get_doc)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
'''


def render_knowledge_index_md(config: SkillConfig, summary: dict) -> str:
    """Render references/knowledge_index.md with topic breakdown and document inventory."""
    safe_name = sanitize_skill_name(config.skill_name)
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    collections = summary.get("collections") or config.collections
    topic_counts = summary.get("topic_counts") or {}
    docs = summary.get("documents") or []

    lines: list[str] = [
        f"# Knowledge Index — `{safe_name}`",
        "",
        f"- **Generated:** {now_str}",
        f"- **Collections:** {', '.join(f'`{c}`' for c in collections)}",
        f"- **Documents:** {summary.get('doc_count', 0)}",
        f"- **Total Chunks:** {summary.get('chunk_count', 0):,}",
        "",
        "## Topic Breakdown",
        "",
        "| Topic | Documents | Chunks |",
        "| :--- | ---: | ---: |",
    ]

    if topic_counts:
        for topic in sorted(topic_counts.keys()):
            counts = topic_counts[topic]
            lines.append(f"| {topic} | {counts['docs']} | {counts['chunks']:,} |")
    else:
        lines.append("| (none) | 0 | 0 |")

    lines.extend(
        [
            "",
            "## Document Inventory",
            "",
            "| Title | Topic | Collection | Chunks | Source |",
            "| :--- | :--- | :--- | ---: | :--- |",
        ]
    )

    if docs:
        for d in docs:
            title = str(d.get("title") or "Untitled").replace("|", "\\|")
            topic = str(d.get("topic") or "General").replace("|", "\\|")
            col = str(d.get("collection") or "").replace("|", "\\|")
            chunks = int(d.get("chunk_count") or 0)
            src = (d.get("source_url") or d.get("source_file") or "").replace("|", "\\|")
            lines.append(f"| {title} | {topic} | `{col}` | {chunks:,} | `{src}` |")
    else:
        lines.append("| (no matching documents) | - | - | 0 | - |")

    return "\n".join(lines).rstrip() + "\n"


def _render_static_doc_md(doc: dict, chunks: list[dict]) -> str:
    """Render an offline Markdown snapshot for a single indexed document."""
    title = doc.get("title") or "Untitled"
    lines = [
        f"# {title}",
        "",
        f"- **Collection:** `{doc.get('collection', '')}`",
        f"- **Topic:** {doc.get('topic', 'General')}",
        f"- **Source File:** `{doc.get('source_file', '')}`",
    ]
    if doc.get("source_url"):
        lines.append(f"- **Source URL:** {doc['source_url']}")
    lines.extend(["", "---", ""])
    for chunk in chunks:
        text = (chunk.get("text") or "").strip()
        if text:
            lines.append(text)
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_skill_files(
    store: ChromaStore,
    config: SkillConfig,
    skill_dir: Path | None = None,
) -> tuple[dict[str, str], dict]:
    """
    Generate all skill files in memory without touching disk.
    Returns (files_map, summary) where files_map maps relative POSIX paths to text contents.
    """
    summary = collect_collection_summary(
        store=store,
        collections=config.collections,
        topics=config.topics or None,
    )

    files: dict[str, str] = {}
    static_doc_links: list[tuple[str, str]] = []

    if config.include_static_docs:
        used_names: set[str] = set()
        for doc in summary["documents"]:
            source_file = doc.get("source_file")
            if not source_file:
                continue
            chunks = store.get_document_chunks(source_file, collection_name=doc.get("collection"))
            base = _sanitize_filename(doc.get("title") or Path(source_file).stem)
            candidate = f"{base}.md"
            idx = 2
            while candidate.lower() in used_names:
                candidate = f"{base}_{idx}.md"
                idx += 1
            used_names.add(candidate.lower())
            rel_path = f"references/docs/{candidate}"
            files[rel_path] = _render_static_doc_md(doc, chunks)
            static_doc_links.append((doc.get("title") or candidate, rel_path))

    files["SKILL.md"] = render_skill_md(
        config=config,
        summary=summary,
        skill_dir=skill_dir,
        static_doc_links=static_doc_links or None,
    )
    files["scripts/query_rag.py"] = render_query_script(config)
    files["references/knowledge_index.md"] = render_knowledge_index_md(config, summary)

    return files, summary


# ─── Disk Package & ZIP Writers ──────────────────────────────────────────────


def _normalize_config(config: SkillConfig) -> SkillConfig:
    """Return a copy of SkillConfig with sanitized skill_name and copied mutable fields."""
    return SkillConfig(
        skill_name=sanitize_skill_name(config.skill_name),
        description=config.description,
        collections=list(config.collections),
        chroma_dir=Path(config.chroma_dir),
        python_executable=config.python_executable,
        ollama_url=config.ollama_url,
        embed_model=config.embed_model,
        topics=list(config.topics),
        overview=config.overview,
        example_queries=list(config.example_queries),
        custom_instructions=config.custom_instructions,
        default_top_k=config.default_top_k,
        default_max_distance=config.default_max_distance,
        use_parent_context=config.use_parent_context,
        include_static_docs=config.include_static_docs,
    )


def build_skill_package(
    store: ChromaStore,
    config: SkillConfig,
    output_root: Path,
    overwrite: bool = False,
) -> SkillBuildResult:
    """Write a complete skill folder to `<output_root>/<sanitized_skill_name>/`."""
    normalized_config = _normalize_config(config)
    safe_name = normalized_config.skill_name
    root_path = Path(output_root).resolve()
    root_path.mkdir(parents=True, exist_ok=True)
    target_dir = (root_path / safe_name).resolve()

    if target_dir.parent != root_path:
        raise ValueError(f"Unsafe target skill directory: {target_dir}")

    if target_dir.exists():
        if not overwrite:
            raise FileExistsError(
                f"Skill directory already exists at {target_dir}. Enable overwrite to replace it."
            )
        shutil.rmtree(target_dir)

    files_map, summary = render_skill_files(store, normalized_config, skill_dir=target_dir)

    written: list[Path] = []
    for rel_path, content in files_map.items():
        dest = target_dir / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")
        written.append(dest)

    return SkillBuildResult(
        skill_name=safe_name,
        skill_dir=target_dir,
        files_written=sorted(written),
        doc_count=summary["doc_count"],
        chunk_count=summary["chunk_count"],
        topics=summary["topics"],
    )


def build_skill_zip_bytes(store: ChromaStore, config: SkillConfig) -> bytes:
    """Package the generated skill files into an in-memory ZIP archive."""
    normalized_config = _normalize_config(config)
    safe_name = normalized_config.skill_name
    files_map, _ = render_skill_files(store, normalized_config, skill_dir=None)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel_path, content in sorted(files_map.items()):
            zf.writestr(f"{safe_name}/{rel_path}", content.encode("utf-8"))
    return buf.getvalue()


# ─── Discovery ───────────────────────────────────────────────────────────────


def _parse_skill_frontmatter(skill_md_path: Path) -> dict:
    """Parse YAML frontmatter from a SKILL.md file."""
    try:
        text = skill_md_path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return {}
    if not text.startswith("---"):
        return {}
    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}
    try:
        data = yaml.safe_load(parts[1])
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def list_exported_skills(root_dir: Path) -> list[dict]:
    """List skill directories under root_dir that contain a SKILL.md file."""
    root = Path(root_dir)
    if not root.exists() or not root.is_dir():
        return []

    skills: list[dict] = []
    for child in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if not child.is_dir():
            continue
        skill_md = child / "SKILL.md"
        if not skill_md.is_file():
            continue
        meta = _parse_skill_frontmatter(skill_md)
        skills.append(
            {
                "name": str(meta.get("name") or child.name),
                "description": str(meta.get("description") or "").strip(),
                "dir_name": child.name,
                "path": child,
                "has_script": (child / "scripts" / "query_rag.py").is_file(),
                "has_index": (child / "references" / "knowledge_index.md").is_file(),
            }
        )
    return skills
