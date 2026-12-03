"""
RAGather — Shared Configuration

Centralized paths, defaults, and settings used across all agents.
"""

from pathlib import Path

# ─── Project Root ─────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ─── Data Directories ────────────────────────────────────────────────────────
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MARKDOWN_DIR = DATA_DIR / "markdown"
VECTORS_DIR = DATA_DIR / "vectors"
OUTPUT_DIR = DATA_DIR / "output"
SKILLS_DIR = OUTPUT_DIR / "skills"

# ─── Ensure directories exist ────────────────────────────────────────────────
for d in [DATA_DIR, RAW_DIR, MARKDOWN_DIR, VECTORS_DIR, OUTPUT_DIR, SKILLS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ─── Scout Defaults ──────────────────────────────────────────────────────────
SEARXNG_URL = "http://localhost:8888"
SEARXNG_TIMEOUT = 15  # seconds
DEFAULT_MAX_SOURCES = 20
DEFAULT_FILE_TYPES = ["pdf", "html"]
SEARCH_JITTER_MIN = 1.0  # seconds
SEARCH_JITTER_MAX = 3.0  # seconds

# ─── Ollama Defaults ─────────────────────────────────────────────────────────
OLLAMA_URL = "http://localhost:11434"
OLLAMA_RELEVANCE_MODEL = "qwen2.5:0.5b"
OLLAMA_EMBED_MODEL = "mxbai-embed-large"

# ─── Harvester Defaults ──────────────────────────────────────────────────────
MAX_FILE_SIZE_BYTES = 1 * 1024 * 1024 * 1024  # 1GB limit per file
PLAYWRIGHT_TIMEOUT = 30_000  # 30 seconds

# ─── Architect Defaults ──────────────────────────────────────────────────────
DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 50
