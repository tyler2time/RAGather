"""
RAGather — Harvester / Normalizer

Post-processes converted Markdown:
  - Normalizes to GitHub-Flavored Markdown
  - Adds YAML frontmatter (title, source_url, date, word_count, etc.)
  - Writes final .md files to the output directory
"""

import re
from datetime import datetime
from pathlib import Path
from typing import Optional

from shared.config import MARKDOWN_DIR
from shared.utils import setup_logger

logger = setup_logger("harvester.norm")


# ─── YAML Frontmatter ───────────────────────────────────────────────────────

def build_frontmatter(
    title: str,
    source_url: str,
    word_count: int,
    has_tables: bool = False,
    source_type: str = "html",
    conversion_status: str = "success",
) -> str:
    """Generate YAML frontmatter block for a Markdown document."""
    now = datetime.now().isoformat(timespec="seconds")
    return (
        "---\n"
        f"title: \"{_escape_yaml(title)}\"\n"
        f"source_url: \"{source_url}\"\n"
        f"source_type: \"{source_type}\"\n"
        f"date_harvested: \"{now}\"\n"
        f"word_count: {word_count}\n"
        f"has_tables: {str(has_tables).lower()}\n"
        f"conversion_status: \"{conversion_status}\"\n"
        f"generator: RAGather-Harvester\n"
        "---\n\n"
    )


# ─── GFM Normalization ──────────────────────────────────────────────────────

def normalize_to_gfm(markdown: str) -> str:
    """
    Normalize Markdown content to GitHub-Flavored Markdown conventions.

    Fixes common conversion artifacts while preserving structure.
    """
    # Ensure headings have a blank line before them
    markdown = re.sub(r"([^\n])\n(#{1,6}\s)", r"\1\n\n\2", markdown)

    # Ensure headings have a space after the # characters
    markdown = re.sub(r"^(#{1,6})([^\s#])", r"\1 \2", markdown, flags=re.MULTILINE)

    # Fix table alignment (ensure whitespace around pipes)
    markdown = _normalize_tables(markdown)

    # Normalize list markers to `-` (from `*` or `+`)
    markdown = re.sub(r"^(\s*)[*+]\s", r"\1- ", markdown, flags=re.MULTILINE)

    # Collapse excessive blank lines (max 2)
    markdown = re.sub(r"\n{3,}", "\n\n", markdown)

    # Remove trailing whitespace
    markdown = re.sub(r"[ \t]+$", "", markdown, flags=re.MULTILINE)

    # Ensure single trailing newline
    markdown = markdown.rstrip() + "\n"

    return markdown


# ─── Write Output ────────────────────────────────────────────────────────────

def write_normalized_markdown(
    markdown_body: str,
    title: str,
    source_url: str,
    source_type: str = "html",
    has_tables: bool = False,
    conversion_status: str = "success",
    output_dir: Path = MARKDOWN_DIR,
    filename: Optional[str] = None,
) -> Path:
    """
    Add frontmatter, normalize to GFM, and write the final .md file.

    Returns the path to the written file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Normalize body content
    normalized_body = normalize_to_gfm(markdown_body)
    word_count = len(normalized_body.split())

    # Build frontmatter
    frontmatter = build_frontmatter(
        title=title,
        source_url=source_url,
        word_count=word_count,
        has_tables=has_tables,
        source_type=source_type,
        conversion_status=conversion_status,
    )

    # Combine
    full_content = frontmatter + normalized_body

    # Determine filename
    if not filename:
        filename = _title_to_filename(title)
    if not filename.endswith(".md"):
        filename += ".md"

    output_path = output_dir / filename

    # Handle duplicates
    counter = 1
    while output_path.exists():
        stem = filename.rsplit(".", 1)[0]
        output_path = output_dir / f"{stem}_{counter}.md"
        counter += 1

    output_path.write_text(full_content, encoding="utf-8")
    logger.info(f"Wrote {output_path.name} ({word_count} words)")

    return output_path


# ─── Private Helpers ─────────────────────────────────────────────────────────

def _escape_yaml(text: str) -> str:
    """Escape special characters for YAML string values."""
    return text.replace('"', '\\"').replace("\n", " ")


def _title_to_filename(title: str) -> str:
    """Convert a document title to a safe filename."""
    # Lowercase, replace non-alphanum with hyphens
    name = re.sub(r"[^a-zA-Z0-9]+", "-", title.lower())
    name = name.strip("-")
    # Truncate
    return name[:80] if name else "untitled"


def _normalize_tables(markdown: str) -> str:
    """
    Clean up Markdown table formatting.

    Ensures consistent spacing and separator rows.
    """
    lines = markdown.split("\n")
    result = []
    for i, line in enumerate(lines):
        if "|" in line and line.strip().startswith("|") and line.strip().endswith("|"):
            # Clean up cell spacing
            cells = line.split("|")
            cleaned = "|".join(c.strip() if c.strip() else c for c in cells)
            # Ensure padding around cell content
            parts = cleaned.split("|")
            parts = [f" {p.strip()} " if p.strip() else p for p in parts]
            cleaned = "|".join(parts)
            result.append(cleaned)
        else:
            result.append(line)
    return "\n".join(result)
