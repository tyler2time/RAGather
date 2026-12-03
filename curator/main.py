"""
RAGather — Curator / Orchestrator Entry Point

CLI string to run the full End-to-End Pipeline:
python -m curator.main --topic "Retrieval Augmented Generation"
"""

import argparse
import asyncio
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json

from shared.schemas import StoreType
from curator.orchestrator import run_pipeline, run_batch_pipeline
from shared.utils import setup_logger

logger = setup_logger("curator.cli")

def main():
    parser = argparse.ArgumentParser(
        description="RAGather Curator — End-to-End & Batch Orchestration"
    )
    
    # Topic args (Single or Batch)
    topic_group = parser.add_argument_group("Topic Arguments")
    topic_group.add_argument("--topic", type=str, default=None, help="Single topic to search for")
    topic_group.add_argument("--topics", nargs="+", default=None, help="List of topics to search for consecutively")
    topic_group.add_argument(
        "--topics-file", "--batch-file",
        dest="topics_file",
        type=str,
        default=None,
        help="Path to a text (.txt, one per line) or JSON (.json) file containing search topics",
    )
    
    # Scout args
    parser.add_argument("--max-sources", type=int, default=10, help="Max candidates to retrieve per topic")
    parser.add_argument("--file-types", nargs="+", default=["pdf", "html"], help="File types to search")
    
    # Curator args
    parser.add_argument("--auto-approve", action="store_true", help="Automatically approve all candidates without prompting")
    
    # Harvester args
    parser.add_argument("--no-playwright", action="store_true", help="Disable Playwright rendering")
    
    # Architect args
    parser.add_argument("--chunk-size", type=int, default=500, help="Chunk size")
    parser.add_argument("--chunk-overlap", type=int, default=50, help="Chunk overlap")
    parser.add_argument("--store-type", type=str, choices=["chromadb", "jsonl", "pinecone"], default="chromadb")
    parser.add_argument("--collection", type=str, default="ragather", help="ChromaDB collection")
    parser.add_argument("--test-query", type=str, default=None, help="Query for validation (defaults to topic)")
    
    args = parser.parse_args()
    
    # Resolve all topics
    raw_topics = []
    if args.topic:
        raw_topics.append(args.topic)
    if args.topics:
        raw_topics.extend(args.topics)
    if args.topics_file:
        file_path = Path(args.topics_file)
        if not file_path.exists():
            logger.error(f"Topics file not found: {args.topics_file}")
            sys.exit(1)
        if file_path.suffix.lower() == ".json":
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    raw_topics.extend(str(item) for item in data)
                elif isinstance(data, dict):
                    raw_topics.extend(str(item) for item in data.get("topics", []))
        else:
            lines = file_path.read_text(encoding="utf-8").splitlines()
            for line in lines:
                cleaned = line.strip()
                if cleaned and not cleaned.startswith("#"):
                    raw_topics.append(cleaned)

    # Deduplicate while preserving input order
    seen = set()
    topics = []
    for t in raw_topics:
        t_clean = t.strip()
        if t_clean and t_clean not in seen:
            seen.add(t_clean)
            topics.append(t_clean)

    if not topics:
        parser.print_help()
        logger.error("No topics provided! Use --topic, --topics, or --topics-file.")
        sys.exit(1)
    
    logger.info("Initializing RAGather Pipeline...")
    
    try:
        if len(topics) == 1:
            # Single topic run
            result = asyncio.run(run_pipeline(
                topic=topics[0],
                max_sources=args.max_sources,
                file_types=args.file_types,
                auto_approve=args.auto_approve,
                use_playwright=not args.no_playwright,
                chunk_size=args.chunk_size,
                chunk_overlap=args.chunk_overlap,
                store_type=StoreType(args.store_type),
                collection_name=args.collection,
                test_query=args.test_query
            ))
            if result is None:
                logger.error("Pipeline terminated early.")
                sys.exit(1)
        else:
            # Batch consecutive run
            batch_result = asyncio.run(run_batch_pipeline(
                topics=topics,
                max_sources=args.max_sources,
                file_types=args.file_types,
                auto_approve=args.auto_approve,
                use_playwright=not args.no_playwright,
                chunk_size=args.chunk_size,
                chunk_overlap=args.chunk_overlap,
                store_type=StoreType(args.store_type),
                collection_name=args.collection,
            ))
            if not batch_result["successful"]:
                logger.error("All batch topics failed.")
                sys.exit(1)
            
    except KeyboardInterrupt:
        logger.warning("Pipeline interrupted by user.")
        sys.exit(130)
    except Exception as e:
        logger.exception(f"Fatal error in pipeline: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
