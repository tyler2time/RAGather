"""
RAGather — Orchestrator

Coordinates the entire RAGather pipeline:
Scout -> Curator -> Harvester -> Architect
"""

import asyncio
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from shared.schemas import ScoutInput, StoreType, IngestionResult
from shared.utils import setup_logger, save_json, timestamp_filename
from shared.config import OUTPUT_DIR, MARKDOWN_DIR

# Import Agents
from scout.main import run_scout
from harvester.main import run_harvester
from architect.main import run_ingestion
from curator.ui import approve_sources

logger = setup_logger("orchestrator")

async def run_pipeline(
    topic: str,
    max_sources: int = 10,
    file_types: list[str] = None,
    auto_approve: bool = False,
    use_playwright: bool = True,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    store_type: StoreType = StoreType.CHROMADB,
    collection_name: str = "ragather",
    test_query: str = None
) -> IngestionResult | None:
    """
    Run the end-to-end RAGather pipeline.
    """
    if file_types is None:
        file_types = ["pdf", "html"]

    logger.info(">>> Starting RAGather End-to-End Pipeline")
    logger.info(f"Topic: '{topic}'")

    # ── Step 1: Scout (Discovery) ──
    logger.info("\n[1/4] Starting Scout Agent (Discovery)...")
    scout_input = ScoutInput(topic=topic, max_sources=max_sources, file_types=file_types)
    try:
        scout_output = await run_scout(scout_input)
    except Exception as e:
        logger.error(f"Scout failed: {e}")
        return None

    if not scout_output.candidates:
        logger.warning("Pipeline halted: Scout found no candidates.")
        return None

    # ── Step 2: Curator (Selection) ──
    logger.info("\n[2/4] Starting Curator Agent (Selection)...")
    try:
        approved_sources = approve_sources(scout_output.candidates, auto_approve=auto_approve)
    except Exception as e:
        logger.error(f"Curator failed: {e}")
        return None

    if not approved_sources:
        logger.warning("Pipeline halted: No sources were approved.")
        return None

    # Save approved sources
    approved_file = OUTPUT_DIR / timestamp_filename("approved_sources")
    save_json([s.model_dump() for s in approved_sources], approved_file)
    logger.info(f"Saved {len(approved_sources)} approved sources to {approved_file}")

    # ── Step 3: Harvester (Extraction) ──
    logger.info("\n[3/4] Starting Harvester Agent (Extraction)...")
    try:
        harvester_output = await run_harvester(approved_sources, use_playwright=use_playwright)
    except Exception as e:
        logger.error(f"Harvester failed: {e}")
        return None
        
    if not harvester_output.documents:
        logger.warning("Pipeline halted: Harvester extracted 0 documents.")
        return None

    # ── Step 4: Architect (Ingestion) ──
    logger.info("\n[4/4] Starting Architect Agent (Ingestion)...")
    try:
        harvested_paths = [d.local_path for d in harvester_output.documents if d.local_path]
        architect_output = run_ingestion(
            markdown_dir=MARKDOWN_DIR,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            store_type=store_type,
            collection_name=collection_name,
            test_query=test_query or topic,  # use topic as default test query
            file_paths=harvested_paths,
            topic=topic,
        )
    except Exception as e:
        logger.error(f"Architect failed: {e}")
        return None
        
    if architect_output.total_chunks == 0:
        logger.warning("Pipeline finished but 0 chunks were ingested.")
    else:
        logger.info(f"* Pipeline completed successfully! Ingested {architect_output.total_chunks} chunks.")
        
    return architect_output


async def run_batch_pipeline(
    topics: list[str],
    max_sources: int = 10,
    file_types: list[str] = None,
    auto_approve: bool = False,
    use_playwright: bool = True,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    store_type: StoreType = StoreType.CHROMADB,
    collection_name: str = "ragather",
) -> dict:
    """
    Run the end-to-end RAGather pipeline consecutively for a list of topics.
    """
    cleaned_topics = [t.strip() for t in topics if t and t.strip()]
    logger.info("=== Starting RAGather Batch Pipeline (%d topics) ===", len(cleaned_topics))
    results = {
        "total_topics": len(cleaned_topics),
        "successful": [],
        "failed": [],
        "total_chunks": 0,
    }

    for i, topic in enumerate(cleaned_topics, 1):
        logger.info("\n" + "=" * 60)
        logger.info(">>> Batch Topic [%d/%d]: '%s'", i, len(cleaned_topics), topic)
        logger.info("=" * 60)

        res = await run_pipeline(
            topic=topic,
            max_sources=max_sources,
            file_types=file_types,
            auto_approve=auto_approve,
            use_playwright=use_playwright,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            store_type=store_type,
            collection_name=collection_name,
            test_query=topic,
        )

        if res is not None:
            results["successful"].append(topic)
            results["total_chunks"] += res.total_chunks
        else:
            results["failed"].append(topic)

    logger.info("\n" + "=" * 60)
    logger.info("=== Batch Pipeline Finished ===")
    logger.info(
        "Processed: %d | Succeeded: %d | Failed: %d",
        results["total_topics"],
        len(results["successful"]),
        len(results["failed"]),
    )
    logger.info("Total Chunks Ingested: %d", results["total_chunks"])
    logger.info("=" * 60)
    return results
