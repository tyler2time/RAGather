"""
Scout — Main Entry Point

The Scout (Discovery Agent) orchestrates search and relevance scoring
to produce a ranked list of source candidates for a given topic.
"""

import asyncio
import sys
from pathlib import Path

from shared.config import OUTPUT_DIR, DEFAULT_MAX_SOURCES, DEFAULT_FILE_TYPES
from shared.schemas import ScoutInput, ScoutOutput
from shared.utils import setup_logger, save_json, load_json, timestamp_filename

from scout.searcher import search
from scout.relevance import (
    score_candidates,
    score_candidates_keyword,
    check_ollama_available,
)

logger = setup_logger("scout.main")


async def run_scout(input_data: ScoutInput) -> ScoutOutput:
    """
    Execute the full Scout pipeline:
    1. Search for candidates across multiple engines
    2. Score candidates for relevance (LLM or keyword fallback)
    3. Return structured output

    Args:
        input_data: ScoutInput with topic, max_sources, file_types.

    Returns:
        ScoutOutput with ranked candidates.
    """
    logger.info(f"=== Scout Starting ===")
    logger.info(f"Topic: {input_data.topic}")
    logger.info(f"Max sources: {input_data.max_sources}")
    logger.info(f"File types: {input_data.file_types}")

    # Step 1: Search
    logger.info("Step 1/2: Searching for candidates...")
    candidates, engines_used = await search(
        query=input_data.topic,
        max_results=input_data.max_sources * 2,  # Over-fetch for filtering
        file_types=input_data.file_types,
    )
    total_raw = len(candidates)
    logger.info(f"Found {total_raw} raw candidates via {engines_used}")

    if not candidates:
        logger.warning("No candidates found. Check your network or search configuration.")
        return ScoutOutput(
            topic=input_data.topic,
            candidates=[],
            search_engines_used=engines_used,
            total_raw_results=0,
        )

    # Step 2: Relevance scoring
    logger.info("Step 2/2: Scoring relevance...")
    ollama_available = await check_ollama_available()

    if ollama_available:
        logger.info("Using Ollama LLM for relevance scoring")
        candidates = await score_candidates(candidates, input_data.topic)
    else:
        logger.info("Ollama unavailable — using keyword fallback scorer")
        candidates = score_candidates_keyword(candidates, input_data.topic)

    # Trim to requested max
    candidates = candidates[: input_data.max_sources]

    # Build output
    output = ScoutOutput(
        topic=input_data.topic,
        candidates=candidates,
        search_engines_used=engines_used,
        total_raw_results=total_raw,
    )

    # Save to disk
    out_file = OUTPUT_DIR / timestamp_filename("scout_output")
    save_json(output, out_file)
    logger.info(f"Output saved: {out_file}")

    # Print summary
    logger.info(f"=== Scout Complete ===")
    logger.info(f"Returned {len(candidates)} candidates (from {total_raw} raw results)")
    for i, c in enumerate(candidates[:5], 1):
        logger.info(f"  #{i} [{c.relevance_score:.2f}] {c.title[:60]}")
    if len(candidates) > 5:
        logger.info(f"  ... and {len(candidates) - 5} more")

    return output


async def run_from_file(input_path: str) -> ScoutOutput:
    """Load ScoutInput from a JSON file and run the pipeline."""
    data = load_json(Path(input_path))
    input_data = ScoutInput(**data)
    return await run_scout(input_data)


def main():
    """CLI entry point."""
    import argparse

    parser = argparse.ArgumentParser(
        description="🔍 The Scout — RAGather Discovery Agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m scout.main --topic "machine learning transformers"
  python -m scout.main --topic "kubernetes best practices" --max-sources 30
  python -m scout.main --input search_request.json
        """,
    )
    parser.add_argument(
        "--topic", type=str, help="Natural language topic to search for"
    )
    parser.add_argument(
        "--max-sources",
        type=int,
        default=DEFAULT_MAX_SOURCES,
        help=f"Maximum number of sources to return (default: {DEFAULT_MAX_SOURCES})",
    )
    parser.add_argument(
        "--file-types",
        nargs="+",
        default=DEFAULT_FILE_TYPES,
        help=f"File types to search for (default: {DEFAULT_FILE_TYPES})",
    )
    parser.add_argument(
        "--input",
        type=str,
        help="Path to a JSON file with ScoutInput data (overrides other args)",
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Path to save the output JSON (default: auto-generated in data/output/)",
    )

    args = parser.parse_args()

    if args.input:
        output = asyncio.run(run_from_file(args.input))
    elif args.topic:
        input_data = ScoutInput(
            topic=args.topic,
            max_sources=args.max_sources,
            file_types=args.file_types,
        )
        output = asyncio.run(run_scout(input_data))
    else:
        parser.print_help()
        sys.exit(1)

    if args.output:
        save_json(output, Path(args.output))
        logger.info(f"Output also saved to: {args.output}")


if __name__ == "__main__":
    main()
