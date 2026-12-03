# RAGather

RAGather is a local-first multi-agent Retrieval-Augmented Generation (RAG) discovery, extraction, ingestion, management, and Agent Skill export suite. It discovers relevant documents on a topic, converts chaotic web pages and PDFs into clean GitHub-Flavored Markdown, chunks and embeds them into a local vector store, and lets you chat with, organize, or export your knowledge bases as portable Agent Skills.

## Key Features

- **Multi-Agent Discovery-to-Vector Pipeline**: Modular pipeline coordinated by The Curator (`Scout` → `Curator` → `Harvester` → `Architect`) for single-topic or batch ingestion.
- **RAGather Studio (`chat.py`)**: Full-featured Streamlit web UI with five workspaces:
  1. **RAG Chat**: Query one or multiple ChromaDB collections simultaneously using local Ollama LLMs with source citations.
  2. **RAG Explorer**: Inspect collection stats, topic breakdowns, document inventories, individual chunks, and clean up staging artifacts.
  3. **Add Knowledge**: Run single or batch topic searches with interactive curation, ingest direct URLs, upload files, or paste raw text.
  4. **Organize (Separate & Combine)**: Split collections by topic or document, move/copy documents across collections, and merge RAG collections without re-embedding.
  5. **Build Skill**: Package ChromaDB collections or filtered topics into reusable Agent Skill directories (`SKILL.md`, self-contained `scripts/query_rag.py`, `references/knowledge_index.md`, optional static Markdown docs, and ZIP archive download).
- **Local-First with Resilient Fallbacks**:
  - **Search**: Queries a local Dockerized SearXNG instance (`http://localhost:8888`), falling back to DuckDuckGo (`ddgs` / `duckduckgo-search`) when SearXNG is unavailable.
  - **Relevance Scoring**: Scores search snippets via local Ollama (`qwen2.5:0.5b`), with a keyword-matching fallback if Ollama is unreachable.
  - **Document Conversion**: Uses IBM Docling and Playwright for PDFs, DOCX, and dynamic HTML, automatically bypassing heavy OCR on PDFs larger than 35 pages via `pypdfium2` and falling back to BeautifulSoup + `markdownify` for HTML.
  - **Embeddings & Storage**: Generates embeddings via local Ollama (`mxbai-embed-large`) with a `sentence-transformers` fallback, storing vectors in persistent ChromaDB (SQLite) or Pinecone-compatible JSONL exports.

## Architecture

```mermaid
flowchart LR
    S["The Scout<br/>(Search & Relevance)"] --> C["The Curator<br/>(Approval & Orchestration)"]
    C --> H["The Harvester<br/>(Download & Docling/Playwright)"]
    H --> A["The Architect<br/>(Semantic Chunk & Embed)"]
    A --> V["Vector Store<br/>(ChromaDB / JSONL)"]
    V --> UI["RAGather Studio<br/>(Chat, Explore, Organize)"]
    V --> EX["Skill Exporter<br/>(SKILL.md + query_rag.py)"]
```

### Modules

- **`scout/`**: Searches across engines via SearXNG or DuckDuckGo with randomized jitter and user-agent rotation, then ranks candidates using an Ollama LLM or keyword scorer.
- **`curator/`**: Coordinates end-to-end single-topic and batch pipelines (`run_pipeline`, `run_batch_pipeline`) with interactive or `--auto-approve` source selection.
- **`harvester/`**: Sequentially fetches URLs (using Playwright for dynamic HTML when enabled), converts PDF/DOCX/HTML into normalized GitHub-Flavored Markdown with YAML frontmatter, and enforces a 1 GB per-file limit.
- **`architect/`**: Splits Markdown by headers and semantic boundaries while preserving parent-section context (`parent_text`), generates embeddings, stores them in ChromaDB or JSONL, and validates with a similarity search query.
- **`exporter/`**: Builds self-contained Agent Skill packages (`SKILL.md`, `scripts/query_rag.py`, `references/knowledge_index.md`, optional `references/docs/`) and `.zip` bundles from ChromaDB collections.
- **`shared/`**: Centralized configuration (`shared/config.py`), Pydantic inter-agent schemas (`shared/schemas.py`), and logging/JSON helpers (`shared/utils.py`).
- **`chat.py`**: Streamlit entrypoint for **RAGather Studio**.

## Project Structure

```text
RAGather/
├── architect/          # Chunking, embedding, ChromaDB/JSONL vector store, and tests
├── curator/            # End-to-end & batch orchestration CLI and tests
├── exporter/           # RAG-to-Skill builder backend, Streamlit tab UI, and tests
├── harvester/          # Downloader, Docling/Playwright converter, GFM normalizer, and tests
├── scout/              # SearXNG/DuckDuckGo searcher, Ollama relevance scorer, and tests
├── searxng-config/     # Local SearXNG engine configuration (settings.yml)
├── shared/             # Shared config, Pydantic schemas, and utilities
├── chat.py             # RAGather Studio (Streamlit web UI)
├── docker-compose.yml  # Local SearXNG service definition
├── pyproject.toml      # Project metadata and pytest configuration
├── requirements.txt    # Core pipeline dependencies
└── start_ragather.bat  # Windows launcher for RAGather Studio
```

## Prerequisites

- **Python 3.12+**
- **Ollama** running locally on `http://localhost:11434` (for relevance scoring, embeddings, and RAG chat)
- **Docker & Docker Compose** (optional, recommended for local SearXNG search on `http://localhost:8888`)

## Installation & Setup

1. **Clone the repository:**

   ```bash
   git clone https://github.com/tyler2time/RAGather.git
   cd RAGather
   ```

2. **Create and activate a virtual environment:**

   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS/Linux
   source .venv/bin/activate
   ```

3. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   pip install streamlit pyyaml
   playwright install
   ```

   *(Note: `streamlit` and `pyyaml` are required for RAGather Studio and the Skill Exporter.)*

4. **Pull Ollama models:**

   Ensure Ollama is running locally (`http://localhost:11434`), then pull the default scoring, embedding, and chat models:

   ```bash
   ollama pull qwen2.5:0.5b
   ollama pull mxbai-embed-large
   ollama pull qwen2.5:3b
   ```

5. **Start SearXNG (optional but recommended):**

   ```bash
   docker-compose up -d
   ```

## Usage

### 1. RAGather Studio (Web UI)

Launch the Streamlit interface:

```bash
streamlit run chat.py
```

On Windows, you can also double-click `start_ragather.bat`.

Inside **RAGather Studio**, use the five tabs to manage your knowledge base:
- **RAG Chat**: Select one or more collections, pick an Ollama chat model, and ask questions grounded in retrieved chunks.
- **RAG Explorer**: View vector counts, topics, documents, and raw chunks, or clean up staging files in `data/`.
- **Add Knowledge**: Discover and ingest sources by topic(s), direct URLs, uploaded files, or pasted text.
- **Organize**: Separate topics/documents into new collections or combine collections without re-embedding.
- **Build Skill**: Export collections or specific topics as a standalone Agent Skill package or downloadable `.zip`.

### 2. End-to-End CLI Orchestration (`curator.main`)

Run the full pipeline for a single topic (pauses for interactive source approval by default):

```bash
python -m curator.main --topic "Local RAG implementations"
```

Run unattended with automatic source approval:

```bash
python -m curator.main --topic "Local RAG implementations" --auto-approve
```

Run consecutively across multiple topics or a topics file (`.txt` one per line, or `.json`):

```bash
python -m curator.main --topics "Local RAG" "Vector Databases" --auto-approve
python -m curator.main --topics-file topics.txt --auto-approve
```

Common CLI options:
- `--max-sources`: Maximum candidates per topic (CLI default: `10`)
- `--file-types`: File types to target (default: `pdf html`)
- `--no-playwright`: Disable Playwright browser rendering for HTML pages
- `--chunk-size` / `--chunk-overlap`: Chunk size and overlap in characters (defaults: `500` / `50`)
- `--store-type`: Vector store backend (`chromadb`, `jsonl`, or `pinecone`; default: `chromadb`)
- `--collection`: Target ChromaDB collection name (default: `ragather`)
- `--test-query`: Custom similarity search validation query (defaults to the topic)

### 3. Running Individual Agents

**The Scout (Discovery):**

```bash
python -m scout.main --topic "Retrieval Augmented Generation" --max-sources 15
```

**The Harvester (Extraction):**

```bash
python -m harvester.main --input data/output/approved_sources.json
```

**The Architect (Ingestion):**

```bash
python -m architect.main --input-dir data/markdown/ --test-query "What is semantic chunking?"
```

### 4. Exported Agent Skill Layout

Skills exported via `exporter` or the **Build Skill** tab are written to `data/output/skills/<skill-name>/` with the following structure:

```text
<skill-name>/
├── SKILL.md
├── scripts/
│   └── query_rag.py
└── references/
    ├── knowledge_index.md
    └── docs/                # Optional static Markdown export
```

## Configuration

Defaults are centralized in `shared/config.py`:

| Setting | Default | Description |
| :--- | :--- | :--- |
| `SEARXNG_URL` | `http://localhost:8888` | Local SearXNG search endpoint |
| `OLLAMA_URL` | `http://localhost:11434` | Local Ollama API base URL |
| `OLLAMA_RELEVANCE_MODEL` | `qwen2.5:0.5b` | Model used by Scout for snippet relevance scoring |
| `OLLAMA_EMBED_MODEL` | `mxbai-embed-large` | Embedding model used by Architect & Skill scripts |
| `DEFAULT_MAX_SOURCES` | `20` | Default max sources in `shared/config.py` and `scout.main` |
| `DEFAULT_FILE_TYPES` | `["pdf", "html"]` | Default file types targeted by Scout |
| `DEFAULT_CHUNK_SIZE` | `500` | Target chunk size in characters |
| `DEFAULT_CHUNK_OVERLAP` | `50` | Overlap between adjacent chunks in characters |
| `MAX_FILE_SIZE_BYTES` | `1 GB` | Per-file download size limit in Harvester |
| `PLAYWRIGHT_TIMEOUT` | `30000` ms | Page load timeout for Playwright HTML rendering |
| Data directories | `data/{raw,markdown,vectors,output,output/skills}` | Staging, vector store, and exported skill paths |

## Testing

Run the test suite across all modules (`scout`, `harvester`, `architect`, `curator`, and `exporter`) using `pytest`:

```bash
pytest
```
