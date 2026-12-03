"""
RAGather — The Architect: Store

Vector store export and validation:
  1. ChromaDB — local .sqlite persistent store
  2. JSONL — Pinecone-compatible bulk-upload format

Includes a similarity search test to validate the store.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

from shared.config import VECTORS_DIR
from shared.schemas import StoreType

logger = logging.getLogger("architect.store")


# ─── ChromaDB Store ──────────────────────────────────────────────────────────


class ChromaStore:
    """Persistent ChromaDB vector store backed by SQLite."""

    def __init__(
        self,
        persist_dir: Path | str | None = None,
        collection_name: str = "ragather",
        _client=None,
    ):
        self.persist_dir = Path(persist_dir or VECTORS_DIR / "chromadb")
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self._client = _client
        self._collection = None

    def _init_client(self):
        if self._collection is not None:
            return

        if self._client is not None:
            # Client was injected (e.g. for testing)
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            return

        try:
            import chromadb
        except ImportError:
            raise ImportError(
                "chromadb is not installed. Install it with: pip install chromadb"
            )

        # Try different ChromaDB client constructors (API varies by version)
        errors: list[str] = []

        # Attempt 1: PersistentClient (chromadb >= 0.4)
        if hasattr(chromadb, "PersistentClient"):
            try:
                self._client = chromadb.PersistentClient(
                    path=str(self.persist_dir)
                )
            except Exception as e:
                errors.append(f"PersistentClient: {e}")

        # Attempt 2: Client with Settings (chromadb 0.3.x / 0.6.x full)
        if self._client is None:
            try:
                settings = chromadb.Settings(
                    persist_directory=str(self.persist_dir),
                    is_persistent=True,
                    chroma_api_impl="chromadb.api.segment.SegmentAPI",
                )
                self._client = chromadb.Client(settings)
            except Exception as e:
                errors.append(f"Settings-based Client: {e}")

        # Attempt 3: EphemeralClient (in-memory, no persistence)
        if self._client is None and hasattr(chromadb, "EphemeralClient"):
            try:
                self._client = chromadb.EphemeralClient()
                logger.warning("Using ephemeral ChromaDB (no persistence)")
            except Exception as e:
                errors.append(f"EphemeralClient: {e}")

        if self._client is None:
            raise RuntimeError(
                f"Could not initialize any ChromaDB client. Errors: {'; '.join(errors)}"
            )

        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            "ChromaDB initialized at %s (collection: %s)",
            self.persist_dir,
            self.collection_name,
        )

    def add_embeddings(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict],
        batch_size: int = 1000,
    ) -> int:
        """Add chunks + embeddings to the ChromaDB collection in batches. Returns count added."""
        self._init_client()
        client_limit = getattr(self._client, "max_batch_size", None)
        if client_limit and client_limit > 0:
            batch_size = min(batch_size, client_limit)

        total = len(ids)
        for i in range(0, total, batch_size):
            end = min(i + batch_size, total)
            self._collection.upsert(
                ids=ids[i:end],
                embeddings=embeddings[i:end],
                documents=documents[i:end],
                metadatas=metadatas[i:end],
            )
            logger.info("Upserted batch %d-%d / %d embeddings to ChromaDB", i + 1, end, total)

        logger.info("Upserted %d total embeddings to ChromaDB", total)
        return total

    def similarity_search(
        self,
        query_embedding: list[float],
        n_results: int = 5,
    ) -> list[dict]:
        """Run a similarity search and return results."""
        self._init_client()
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for i in range(len(results["ids"][0])):
            hits.append(
                {
                    "id": results["ids"][0][i],
                    "document": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "distance": results["distances"][0][i],
                }
            )
        return hits

    @property
    def count(self) -> int:
        self._init_client()
        return self._collection.count()

    @property
    def store_path(self) -> str:
        return str(self.persist_dir)

    # ─── Collection & Document Organization API ──────────────────────────────

    def _get_col(self, name: str | None = None):
        """Return a ChromaDB collection object by name (or active collection)."""
        self._init_client()
        if not name or name == self.collection_name:
            return self._collection
        return self._client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
        )

    def list_collections(self) -> list[str]:
        """List all collection names in the ChromaDB store."""
        self._init_client()
        cols = self._client.list_collections()
        names = [c.name if hasattr(c, "name") else str(c) for c in cols]
        return sorted(names)

    def create_collection(self, name: str) -> str:
        """Create a new collection in ChromaDB."""
        self._init_client()
        clean_name = name.strip().replace(" ", "_")
        self._client.get_or_create_collection(
            name=clean_name,
            metadata={"hnsw:space": "cosine"},
        )
        return clean_name

    def delete_collection(self, name: str) -> None:
        """Delete a collection by name from ChromaDB."""
        self._init_client()
        self._client.delete_collection(name=name)
        if name == self.collection_name:
            self._collection = None

    @staticmethod
    def _clean_val(val) -> str:
        if val is None:
            return ""
        return str(val).strip().strip('"').strip("'")

    @classmethod
    def _infer_topic(cls, meta: dict) -> str:
        """Infer a human-readable topic/category for a document metadata dict."""
        explicit = cls._clean_val(meta.get("topic"))
        if explicit:
            return explicit
        blob = " ".join(
            [
                cls._clean_val(meta.get("title")),
                cls._clean_val(meta.get("source_url")),
                cls._clean_val(meta.get("source_file")),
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

    def get_collection_documents(self, collection_name: str | None = None) -> list[dict]:
        """
        Return a summary list of all unique documents in a collection,
        including chunk count, word count, source URL, title, and topic.
        """
        col = self._get_col(collection_name)
        total = col.count()
        if total == 0:
            return []

        docs_map: dict[str, dict] = {}
        batch_size = 2000
        for offset in range(0, total, batch_size):
            res = col.get(include=["metadatas"], limit=batch_size, offset=offset)
            for meta in res.get("metadatas", []):
                if not meta:
                    continue
                src_file = meta.get("source_file") or ""
                src_url = self._clean_val(meta.get("source_url"))
                key = src_file or src_url or "unknown"
                if key not in docs_map:
                    raw_wc = self._clean_val(meta.get("word_count"))
                    try:
                        wc = int(raw_wc)
                    except ValueError:
                        wc = 0
                    docs_map[key] = {
                        "doc_key": key,
                        "source_file": src_file,
                        "file_name": Path(src_file).name if src_file else key,
                        "title": self._clean_val(meta.get("title")) or (Path(src_file).stem if src_file else "Untitled"),
                        "source_url": src_url,
                        "source_type": self._clean_val(meta.get("source_type")) or "unknown",
                        "topic": self._infer_topic(meta),
                        "date_harvested": self._clean_val(meta.get("date_harvested")),
                        "word_count": wc,
                        "has_tables": self._clean_val(meta.get("has_tables")).lower() == "true",
                        "chunk_count": 0,
                    }
                docs_map[key]["chunk_count"] += 1

        return sorted(docs_map.values(), key=lambda d: (d["topic"], d["title"]))

    def get_document_chunks(self, source_file: str, collection_name: str | None = None) -> list[dict]:
        """Fetch all chunks belonging to a specific document (source_file)."""
        col = self._get_col(collection_name)
        res = col.get(
            where={"source_file": source_file},
            include=["documents", "metadatas"],
        )
        chunks = []
        ids = res.get("ids", [])
        docs = res.get("documents", [])
        metas = res.get("metadatas", [])
        for i in range(len(ids)):
            chunks.append(
                {
                    "id": ids[i],
                    "text": docs[i],
                    "metadata": metas[i] or {},
                    "chunk_index": (metas[i] or {}).get("chunk_index", i),
                }
            )
        chunks.sort(key=lambda c: int(c["chunk_index"]) if str(c["chunk_index"]).isdigit() else 0)
        return chunks

    def delete_documents(self, source_files: list[str], collection_name: str | None = None) -> int:
        """Delete all chunks for the specified source_files from a collection."""
        if not source_files:
            return 0
        col = self._get_col(collection_name)
        before = col.count()
        for sf in source_files:
            col.delete(where={"source_file": sf})
        after = col.count()
        return max(0, before - after)

    def copy_or_move_documents(
        self,
        source_collection: str,
        target_collection: str,
        source_files: list[str],
        move: bool = False,
        topic_tag: str | None = None,
        batch_size: int = 1000,
    ) -> int:
        """
        Copy or move documents (and their pre-computed embeddings) from
        source_collection to target_collection without re-embedding.
        """
        if not source_files or source_collection == target_collection:
            return 0

        src_col = self._get_col(source_collection)
        dst_col = self._get_col(target_collection)

        total_copied = 0
        for sf in source_files:
            res = src_col.get(
                where={"source_file": sf},
                include=["embeddings", "documents", "metadatas"],
            )
            ids = res.get("ids", [])
            if not ids:
                continue
            embs = res.get("embeddings", [])
            docs = res.get("documents", [])
            metas = res.get("metadatas", [])

            if topic_tag:
                for m in metas:
                    if m is not None:
                        m["topic"] = topic_tag

            for i in range(0, len(ids), batch_size):
                end = min(i + batch_size, len(ids))
                dst_col.upsert(
                    ids=ids[i:end],
                    embeddings=embs[i:end],
                    documents=docs[i:end],
                    metadatas=metas[i:end],
                )
            total_copied += len(ids)

            if move:
                src_col.delete(where={"source_file": sf})

        return total_copied

    def combine_collections(
        self,
        source_collections: list[str],
        target_collection: str,
        delete_sources: bool = False,
        batch_size: int = 1000,
    ) -> int:
        """
        Combine all vectors/chunks from multiple source_collections into target_collection
        without re-embedding. Optionally delete the source collections afterward.
        """
        dst_col = self._get_col(target_collection)
        total_upserted = 0

        for src_name in source_collections:
            if src_name == target_collection:
                continue
            src_col = self._get_col(src_name)
            count = src_col.count()
            for offset in range(0, count, batch_size):
                res = src_col.get(
                    include=["embeddings", "documents", "metadatas"],
                    limit=batch_size,
                    offset=offset,
                )
                ids = res.get("ids", [])
                if not ids:
                    continue
                dst_col.upsert(
                    ids=ids,
                    embeddings=res["embeddings"],
                    documents=res["documents"],
                    metadatas=res["metadatas"],
                )
                total_upserted += len(ids)

            if delete_sources:
                self.delete_collection(src_name)

        return total_upserted

    def multi_collection_search(
        self,
        query_embedding: list[float],
        collection_names: list[str],
        n_results: int = 5,
    ) -> list[dict]:
        """Run a similarity search across one or multiple collections and merge results by distance."""
        self._init_client()
        all_hits: list[dict] = []
        for col_name in collection_names:
            try:
                col = self._get_col(col_name)
                if col.count() == 0:
                    continue
                k = min(n_results, col.count())
                results = col.query(
                    query_embeddings=[query_embedding],
                    n_results=k,
                    include=["documents", "metadatas", "distances"],
                )
                for i in range(len(results["ids"][0])):
                    all_hits.append(
                        {
                            "id": results["ids"][0][i],
                            "document": results["documents"][0][i],
                            "metadata": results["metadatas"][0][i] or {},
                            "distance": results["distances"][0][i],
                            "collection": col_name,
                        }
                    )
            except Exception as e:
                logger.warning("Search failed on collection %s: %s", col_name, e)

        all_hits.sort(key=lambda h: h["distance"])
        return all_hits[:n_results]


# ─── JSONL Export ────────────────────────────────────────────────────────────


class JSONLStore:
    """Export embeddings as JSONL for Pinecone or other bulk-upload targets."""

    def __init__(self, output_path: Path | str | None = None):
        self.output_path = Path(output_path or VECTORS_DIR / "embeddings.jsonl")
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._records: list[dict] = []

    def add_embeddings(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict],
    ) -> int:
        """Append records to the JSONL output. Returns count added."""
        for i in range(len(ids)):
            record = {
                "id": ids[i],
                "values": embeddings[i],
                "metadata": {
                    **metadatas[i],
                    "text": documents[i],
                },
            }
            self._records.append(record)
        return len(ids)

    def flush(self) -> Path:
        """Write all accumulated records to the JSONL file."""
        with open(self.output_path, "w", encoding="utf-8") as f:
            for record in self._records:
                f.write(json.dumps(record, default=str) + "\n")
        logger.info("Wrote %d records to %s", len(self._records), self.output_path)
        return self.output_path

    @property
    def count(self) -> int:
        return len(self._records)

    @property
    def store_path(self) -> str:
        return str(self.output_path)


# ─── Factory ─────────────────────────────────────────────────────────────────


def create_store(
    store_type: StoreType = StoreType.CHROMADB,
    output_path: Path | str | None = None,
    collection_name: str = "ragather",
) -> ChromaStore | JSONLStore:
    """Factory to create the appropriate vector store backend."""
    if store_type == StoreType.CHROMADB:
        return ChromaStore(persist_dir=output_path, collection_name=collection_name)
    elif store_type in (StoreType.JSONL, StoreType.PINECONE):
        return JSONLStore(output_path=output_path)
    else:
        raise ValueError(f"Unsupported store type: {store_type}")
