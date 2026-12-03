"""
RAGather — Harvester / Main Entry Point

Orchestrates the full extraction pipeline:
  1. Fetch raw files (download / Playwright render)
  2. Convert to Markdown (Docling / markdownify / fallback)
  3. Normalize to GFM + add YAML frontmatter
  4. Write to data/markdown/
  5. Return HarvesterOutput

Usage (CLI):
    python -m harvester.main --input data/output/approved_sources.json
    python -m harvester.main --input data/output/approved_sources.json --no-playwright
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from shared.config import MARKDOWN_DIR, OUTPUT_DIR, RAW_DIR
from shared.schemas import (
    ApprovedSource,
    ConversionStatus,
    HarvestedDocument,
    HarvesterOutput,
    SourceType,
)
from shared.utils import save_json, setup_logger, timestamp_filename

from harvester.converter import convert_file
from harvester.downloader import fetch_all_sources
from harvester.normalizer import write_normalized_markdown

logger = setup_logger("harvester")


# ─── Core Pipeline ───────────────────────────────────────────────────────────

async def run_harvester(
    sources: list[ApprovedSource],
    use_playwright: bool = True,
) -> HarvesterOutput:
    """
    Execute the full harvester pipeline for a list of approved sources.

    Returns a HarvesterOutput with documents and errors.
    """
    output = HarvesterOutput()
    total = len(sources)
    logger.info(f"Starting harvest of {total} source(s)")

    # Phase 1: Download all sources (sequential to avoid OOM)
    logger.info("─── Phase 1: Downloading ───")
    fetched = await fetch_all_sources(
        sources,
        output_dir=RAW_DIR,
        use_playwright_for_html=use_playwright,
    )

    # Phase 2 & 3: Convert and normalize each downloaded file
    logger.info("─── Phase 2: Converting ───")
    for i, (source, raw_path) in enumerate(fetched, 1):
        logger.info(f"[{i}/{total}] Converting: {source.title}")

        if raw_path is None:
            error = {
                "url": source.url,
                "title": source.title,
                "stage": "download",
                "error": "Download failed or exceeded size limit",
            }
            output.errors.append(error)
            logger.warning(f"  ✗ Download failed: {source.url}")
            continue

        # Convert to Markdown
        result = convert_file(raw_path)

        if result.status == ConversionStatus.FAILED:
            error = {
                "url": source.url,
                "title": source.title,
                "stage": "conversion",
                "error": result.error,
            }
            output.errors.append(error)
            logger.warning(f"  ✗ Conversion failed: {result.error}")
            continue

        # Normalize and write
        md_path = write_normalized_markdown(
            markdown_body=result.markdown,
            title=result.title or source.title,
            source_url=source.url,
            source_type=source.source_type.value if isinstance(source.source_type, SourceType) else source.source_type,
            has_tables=result.has_tables,
            conversion_status=result.status.value,
            output_dir=MARKDOWN_DIR,
        )

        doc = HarvestedDocument(
            source_url=source.url,
            title=result.title or source.title,
            local_path=str(md_path),
            word_count=result.word_count,
            has_tables=result.has_tables,
            conversion_status=result.status,
        )
        output.documents.append(doc)

        status_icon = "✓" if result.status == ConversionStatus.SUCCESS else "◐"
        logger.info(
            f"  {status_icon} {doc.title} → {md_path.name} "
            f"({doc.word_count} words, tables={doc.has_tables})"
        )

    # Summary
    success = len(output.documents)
    failed = len(output.errors)
    logger.info(f"─── Harvest complete: {success} OK, {failed} errors ───")

    return output


# ─── CLI ─────────────────────────────────────────────────────────────────────

def load_sources_from_file(path: Path) -> list[ApprovedSource]:
    """Load approved sources from a JSON file."""
    data = json.loads(path.read_text(encoding="utf-8"))

    # Handle both flat list and wrapped format
    if isinstance(data, list):
        items = data
    elif isinstance(data, dict):
        items = data.get("sources", data.get("candidates", [data]))
    else:
        raise ValueError(f"Unexpected JSON format in {path}")

    return [ApprovedSource(**item) for item in items]


def main():
    parser = argparse.ArgumentParser(
        description="RAGather Harvester — Download & convert documents to Markdown"
    )
    parser.add_argument(
        "--input", "-i",
        type=Path,
        required=True,
        help="Path to JSON file containing approved sources",
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=Path,
        default=MARKDOWN_DIR,
        help=f"Output directory for Markdown files (default: {MARKDOWN_DIR})",
    )
    parser.add_argument(
        "--no-playwright",
        action="store_true",
        help="Disable Playwright rendering (use direct download for HTML)",
    )
    args = parser.parse_args()

    if not args.input.exists():
        logger.error(f"Input file not found: {args.input}")
        sys.exit(1)

    sources = load_sources_from_file(args.input)
    logger.info(f"Loaded {len(sources)} source(s) from {args.input}")

    output = asyncio.run(
        run_harvester(sources, use_playwright=not args.no_playwright)
    )

    # Save output manifest
    output_file = OUTPUT_DIR / timestamp_filename("harvester_output")
    save_json(output, output_file)
    logger.info(f"Output manifest saved to {output_file}")


if __name__ == "__main__":
    main()
