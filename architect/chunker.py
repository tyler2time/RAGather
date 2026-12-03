"""
RAGather — The Architect: Chunker

Semantic-aware Markdown chunking that:
  1. Splits by Markdown headers to keep sections together.
  2. Applies semantic sub-chunking within long sections (meaning-shift detection).
  3. Preserves parent-document references so retrieval can return full context.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from shared.config import DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP


# ─── Data Classes ────────────────────────────────────────────────────────────


@dataclass
class Chunk:
    """A single chunk of text with metadata for retrieval."""

    chunk_id: str
    text: str
    metadata: dict = field(default_factory=dict)
    # Parent-document retrieval: store the full parent section alongside the
    # small embedded chunk so the LLM gets full context at retrieval time.
    parent_text: Optional[str] = None
    parent_header: Optional[str] = None
    source_file: Optional[str] = None
    section_hierarchy: list[str] = field(default_factory=list)


# ─── Helpers ─────────────────────────────────────────────────────────────────


_HEADER_RE = re.compile(r"^(#{1,6})\s+(.*)")


def _generate_chunk_id(text: str, index: int, source: str = "") -> str:
    """Deterministic chunk ID based on content hash."""
    raw = f"{source}::{index}::{text[:200]}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _parse_frontmatter(content: str) -> tuple[dict, str]:
    """Strip YAML frontmatter and return (metadata_dict, body)."""
    if content.startswith("---"):
        parts = content.split("---", 2)
        if len(parts) >= 3:
            fm_block = parts[1].strip()
            meta = {}
            for line in fm_block.splitlines():
                if ":" in line:
                    key, _, value = line.partition(":")
                    meta[key.strip()] = value.strip()
            return meta, parts[2].strip()
    return {}, content


def _split_by_headers(text: str) -> list[tuple[list[str], str]]:
    """
    Split Markdown text into sections keyed by header hierarchy.
    Returns list of (header_stack, section_body) tuples.
    """
    sections: list[tuple[list[str], str]] = []
    current_stack: list[str] = []
    current_lines: list[str] = []
    header_levels: list[int] = []

    for line in text.splitlines():
        m = _HEADER_RE.match(line)
        if m:
            # Flush previous section
            if current_lines:
                body = "\n".join(current_lines).strip()
                if body:
                    sections.append((list(current_stack), body))
                current_lines = []

            level = len(m.group(1))
            title = m.group(2).strip()

            # Maintain the header hierarchy stack
            while header_levels and header_levels[-1] >= level:
                header_levels.pop()
                if current_stack:
                    current_stack.pop()

            current_stack.append(title)
            header_levels.append(level)
        else:
            current_lines.append(line)

    # Flush final section
    if current_lines:
        body = "\n".join(current_lines).strip()
        if body:
            sections.append((list(current_stack), body))

    return sections


def _word_boundary_split(text: str, max_size: int, overlap: int) -> list[str]:
    """
    Split long text on word boundaries with overlap.
    Tries to break at paragraph boundaries first, then sentence boundaries,
    then word boundaries.
    """
    if len(text) <= max_size:
        return [text]

    chunks: list[str] = []

    # Try paragraphs first
    paragraphs = text.split("\n\n")
    current = ""
    for para in paragraphs:
        candidate = (current + "\n\n" + para).strip() if current else para
        if len(candidate) <= max_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            # If a single paragraph exceeds max_size, force-split on sentences
            if len(para) > max_size:
                sentence_chunks = _sentence_split(para, max_size, overlap)
                chunks.extend(sentence_chunks[:-1])
                current = sentence_chunks[-1] if sentence_chunks else ""
            else:
                current = para

    if current.strip():
        chunks.append(current.strip())

    # Apply overlap between paragraph-level chunks
    if overlap > 0 and len(chunks) > 1:
        chunks = _apply_overlap(chunks, overlap)

    return chunks


def _sentence_split(text: str, max_size: int, overlap: int) -> list[str]:
    """Split text on sentence boundaries, strictly enforcing max_size."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: list[str] = []
    current = ""
    for sent in sentences:
        if len(sent) > max_size:
            if current:
                chunks.append(current)
                current = ""
            # Hard-split long sentence on word boundaries
            words = sent.split()
            w_curr = ""
            for w in words:
                w_cand = (w_curr + " " + w).strip() if w_curr else w
                if len(w_cand) <= max_size:
                    w_curr = w_cand
                else:
                    if w_curr:
                        chunks.append(w_curr)
                    while len(w) > max_size:
                        chunks.append(w[:max_size])
                        w = w[max_size:]
                    w_curr = w
            if w_curr.strip():
                chunks.append(w_curr.strip())
            continue

        candidate = (current + " " + sent).strip() if current else sent
        if len(candidate) <= max_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = sent
    if current.strip():
        chunks.append(current.strip())
    return chunks


def _apply_overlap(chunks: list[str], overlap: int) -> list[str]:
    """Re-build chunk list so each chunk has `overlap` chars of context from the previous one."""
    if len(chunks) <= 1:
        return chunks
    result = [chunks[0]]
    for i in range(1, len(chunks)):
        prev_tail = chunks[i - 1][-overlap:]
        result.append(prev_tail + " " + chunks[i])
    return result


# ─── Public API ──────────────────────────────────────────────────────────────


def chunk_markdown(
    content: str,
    source_file: str = "",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Chunk]:
    """
    Chunk a Markdown document into retrieval-ready pieces.

    Strategy:
      1. Strip and parse YAML frontmatter (stored in every chunk's metadata).
      2. Split on Markdown headers to create section-level blocks.
      3. If a section exceeds `chunk_size`, sub-split on paragraph/sentence
         boundaries with `chunk_overlap` characters of overlap.
      4. Each chunk carries a reference to its full parent section text so
         Parent-Document Retrieval can serve full context to the LLM.

    Returns a list of Chunk dataclass instances.
    """

    frontmatter, body = _parse_frontmatter(content)
    sections = _split_by_headers(body)

    # Edge case: if no headers, treat entire body as one section
    if not sections and body.strip():
        sections = [([], body.strip())]

    chunks: list[Chunk] = []
    global_idx = 0

    for header_stack, section_body in sections:
        sub_parts = _word_boundary_split(section_body, chunk_size, chunk_overlap)

        for part in sub_parts:
            if not part.strip():
                continue

            chunk = Chunk(
                chunk_id=_generate_chunk_id(part, global_idx, source_file),
                text=part,
                metadata={
                    **frontmatter,
                    "section": " > ".join(header_stack) if header_stack else "root",
                    "chunk_index": global_idx,
                },
                parent_text=section_body,
                parent_header=" > ".join(header_stack) if header_stack else None,
                source_file=source_file,
                section_hierarchy=list(header_stack),
            )
            chunks.append(chunk)
            global_idx += 1

    return chunks


def chunk_directory(
    directory: Path | str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Chunk]:
    """
    Chunk all `.md` files in a directory.
    Returns a flat list of Chunk instances from every file.
    """
    directory = Path(directory)
    all_chunks: list[Chunk] = []
    md_files = sorted(directory.glob("*.md"))

    for md_file in md_files:
        content = md_file.read_text(encoding="utf-8")
        file_chunks = chunk_markdown(
            content,
            source_file=str(md_file),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        all_chunks.extend(file_chunks)

    return all_chunks
