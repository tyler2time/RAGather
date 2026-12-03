"""
RAGather — Shared Data Schemas (Inter-Agent Contracts)

All agents MUST use these Pydantic models for data exchange.
This is the single source of truth for data shapes across the pipeline.
"""

from pydantic import BaseModel, Field, HttpUrl
from typing import Optional
from datetime import datetime
from enum import Enum


# ─── Enums ────────────────────────────────────────────────────────────────────

class SourceType(str, Enum):
    PDF = "pdf"
    HTML = "html"
    DOCX = "docx"
    TXT = "txt"
    UNKNOWN = "unknown"


class ConversionStatus(str, Enum):
    SUCCESS = "success"
    PARTIAL = "partial"
    FAILED = "failed"


class StoreType(str, Enum):
    CHROMADB = "chromadb"
    JSONL = "jsonl"
    PINECONE = "pinecone"


# ─── Scout (Discovery Agent) ─────────────────────────────────────────────────

class ScoutInput(BaseModel):
    """Input for the Scout agent — defines what to search for."""
    topic: str = Field(..., description="Natural language topic to search for")
    max_sources: int = Field(default=20, ge=1, le=100, description="Maximum number of sources to return")
    file_types: list[str] = Field(default=["pdf", "html"], description="File types to search for")


class SearchCandidate(BaseModel):
    """A single search result discovered by the Scout."""
    title: str
    url: str
    snippet: str
    source_type: SourceType = SourceType.HTML
    relevance_score: float = Field(default=0.0, ge=0.0, le=1.0, description="LLM-scored relevance (0.0-1.0)")


class ScoutOutput(BaseModel):
    """Full output of the Scout agent."""
    topic: str
    timestamp: datetime = Field(default_factory=datetime.now)
    candidates: list[SearchCandidate] = []
    search_engines_used: list[str] = []
    total_raw_results: int = 0


# ─── Curator (Selection Agent) ───────────────────────────────────────────────

class ApprovedSource(BaseModel):
    """A source that has been approved by the Curator for harvesting."""
    title: str
    url: str
    source_type: SourceType
    approved: bool = True


# ─── Harvester (Extraction Agent) ────────────────────────────────────────────

class HarvestedDocument(BaseModel):
    """A document that has been downloaded and converted to Markdown."""
    source_url: str
    title: str
    local_path: str
    word_count: int = 0
    has_tables: bool = False
    conversion_status: ConversionStatus = ConversionStatus.SUCCESS


class HarvesterOutput(BaseModel):
    """Full output of the Harvester agent."""
    documents: list[HarvestedDocument] = []
    errors: list[dict] = []


# ─── Architect (Ingestion Agent) ─────────────────────────────────────────────

class IngestionResult(BaseModel):
    """Result of the Architect's ingestion pipeline."""
    total_chunks: int = 0
    total_embeddings: int = 0
    store_path: str = ""
    store_type: StoreType = StoreType.CHROMADB
    test_query_passed: bool = False
