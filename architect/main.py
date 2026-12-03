"""
RAGather — The Architect: Main Entry Point

End-to-end ingestion pipeline:
  Markdown files → Chunk → Embed → Store → Validate

Accepts a markdown directory path + user config, returns an IngestionResult.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

# Ensure project root is on the path so `shared` can be imported
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from shared.config import MARKDOWN_DIR, VECTORS_DIR, DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP
from shared.schemas import IngestionResult, StoreType
from shared.utils import setup_logger, save_json, timestamp_filename

from architect.chunker import chunk_directory, chunk_markdown, Chunk
from architect.embedder import Embedder
from architect.store import create_store, ChromaStore, JSONLStore

logger = setup_logger("architect")


# ─── Pipeline ────────────────────────────────────────────────────────────────


def run_ingestion(
    markdown_dir: Path | str = MARKDOWN_DIR,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    store_type: StoreType = StoreType.CHROMADB,
    output_path: Path | str | None = None,
    collection_name: str = "ragather",
    test_query: str | None = None,
    ollama_url: str | None = None,
    ollama_model: str | None = None,
    file_paths: list[Path | str] | None = None,
    topic: str | None = None,
) -> IngestionResult:
    """
    Full ingestion pipeline: chunk → embed → store → (optional) validate.
    """

    markdown_dir = Path(markdown_dir)

    # Check if explicit file_paths were provided and exist
    explicit_files = [Path(p) for p in file_paths if Path(p).exists()] if file_paths else []

    if explicit_files:
        md_files = explicit_files
    else:
        if not markdown_dir.exists():
            logger.error("Markdown directory does not exist: %s", markdown_dir)
            return IngestionResult(
                total_chunks=0,
                total_embeddings=0,
                store_path="",
                store_type=store_type,
                test_query_passed=False,
            )

        md_files = list(markdown_dir.glob("*.md"))
        if not md_files:
            logger.warning("No .md files found in %s", markdown_dir)
            return IngestionResult(
                total_chunks=0,
                total_embeddings=0,
                store_path="",
                store_type=store_type,
                test_query_passed=False,
            )

    # ── Step 1: Chunk ────────────────────────────────────────────────────────
    logger.info("━━━ Step 1: Chunking %d Markdown files ━━━", len(md_files))
    if explicit_files:
        chunks = []
        for md_file in md_files:
            content = md_file.read_text(encoding="utf-8", errors="replace")
            chunks.extend(
                chunk_markdown(
                    content,
                    source_file=str(md_file),
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
            )
    else:
        chunks = chunk_directory(markdown_dir, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    logger.info("Created %d chunks from %d files", len(chunks), len(md_files))

    if not chunks:
        logger.warning("No chunks produced — nothing to embed.")
        return IngestionResult(
            total_chunks=0,
            total_embeddings=0,
            store_path="",
            store_type=store_type,
            test_query_passed=False,
        )

    # ── Step 2: Embed ────────────────────────────────────────────────────────
    logger.info("━━━ Step 2: Generating embeddings ━━━")
    embed_kwargs = {}
    if ollama_url:
        embed_kwargs["ollama_url"] = ollama_url
    if ollama_model:
        embed_kwargs["ollama_model"] = ollama_model

    embedder = Embedder(**embed_kwargs)
    logger.info("Embedding backend: %s", embedder.model_name)

    texts = [c.text for c in chunks]
    embeddings = embedder.embed_texts(texts)
    logger.info("Generated %d embeddings (dim=%d)", len(embeddings), len(embeddings[0]) if embeddings else 0)

    # ── Step 3: Store ────────────────────────────────────────────────────────
    logger.info("━━━ Step 3: Storing in %s ━━━", store_type.value)
    store = create_store(store_type=store_type, output_path=output_path, collection_name=collection_name)

    ids = [c.chunk_id for c in chunks]
    documents = [c.text for c in chunks]
    metadatas = []
    for c in chunks:
        meta = {**c.metadata}
        meta["source_file"] = c.source_file or ""
        meta["parent_header"] = c.parent_header or ""
        if c.parent_text:
            meta["parent_text"] = c.parent_text[:2000]
        if topic:
            meta["topic"] = topic
        # Stringify any non-primitive values for ChromaDB compatibility
        for k, v in list(meta.items()):
            if isinstance(v, (list, dict)):
                meta[k] = json.dumps(v)
        metadatas.append(meta)

    count = store.add_embeddings(ids, embeddings, documents, metadatas)
    logger.info("Stored %d embeddings", count)

    # Flush JSONL if applicable
    if isinstance(store, JSONLStore):
        store.flush()

    # ── Step 4: Validate ─────────────────────────────────────────────────────
    test_passed = False
    if test_query and isinstance(store, ChromaStore):
        logger.info("━━━ Step 4: Validation — similarity search test ━━━")
        query_embedding = embedder.embed_single(test_query)
        results = store.similarity_search(query_embedding, n_results=3)
        test_passed = len(results) > 0
        if test_passed:
            logger.info("✅ Similarity search returned %d results for: '%s'", len(results), test_query)
            for i, hit in enumerate(results):
                logger.info(
                    "  [%d] distance=%.4f  |  %s",
                    i + 1,
                    hit["distance"],
                    hit["document"][:120].replace("\n", " "),
                )
        else:
            logger.warning("❌ Similarity search returned 0 results")
    elif test_query:
        logger.info("Skipping similarity search test (only supported for ChromaDB)")

    result = IngestionResult(
        total_chunks=len(chunks),
        total_embeddings=len(embeddings),
        store_path=store.store_path,
        store_type=store_type,
        test_query_passed=test_passed,
    )

    # Save the result JSON
    output_json = VECTORS_DIR / timestamp_filename("ingestion_result")
    save_json(result, output_json)
    logger.info("Result written to %s", output_json)

    return result


# ─── CLI ─────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="RAGather Architect — Ingest Markdown into a vector store",
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=str(MARKDOWN_DIR),
        help="Directory containing .md files to ingest",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Target chunk size in characters (default: {DEFAULT_CHUNK_SIZE})",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help=f"Overlap between chunks in characters (default: {DEFAULT_CHUNK_OVERLAP})",
    )
    parser.add_argument(
        "--store-type",
        type=str,
        choices=["chromadb", "jsonl", "pinecone"],
        default="chromadb",
        help="Vector store backend (default: chromadb)",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default=None,
        help="Custom output path for the store",
    )
    parser.add_argument(
        "--collection",
        type=str,
        default="ragather",
        help="ChromaDB collection name (default: ragather)",
    )
    parser.add_argument(
        "--test-query",
        type=str,
        default=None,
        help="Run a similarity search test after ingestion",
    )
    parser.add_argument(
        "--ollama-url",
        type=str,
        default=None,
        help="Override Ollama URL",
    )
    parser.add_argument(
        "--ollama-model",
        type=str,
        default=None,
        help="Override Ollama embedding model",
    )

    args = parser.parse_args()

    result = run_ingestion(
        markdown_dir=args.input_dir,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        store_type=StoreType(args.store_type),
        output_path=args.output_path,
        collection_name=args.collection,
        test_query=args.test_query,
        ollama_url=args.ollama_url,
        ollama_model=args.ollama_model,
    )

    print(json.dumps(result.model_dump(), indent=2, default=str))


if __name__ == "__main__":
    main()
