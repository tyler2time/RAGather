"""
RAGather Studio — Complete RAG Management & Chat Frontend

Features:
  1. 💬 RAG Chat: Query single or multiple RAG collections simultaneously with local Ollama LLMs.
  2. 📊 RAG Explorer: Detailed stats, topic breakdowns, document inventory, chunk inspector, and staging cleanup.
  3. ➕ Add Knowledge: Topic search (single/batch + interactive curation), direct URLs, file uploads, and raw text entry.
  4. 🗂️ Organize (Separate & Combine): Split collections by topic/document, move/copy docs across collections, and merge RAGs without re-embedding.
  5. 🧩 Build Skill: Package RAG collections or topics into reusable Agent Skills (SKILL.md + self-contained query script).

Usage:
    .venv\\Scripts\\streamlit run chat.py
"""

import asyncio
import json
import re
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import requests
import streamlit as st

from shared.config import (
    MARKDOWN_DIR,
    OLLAMA_URL,
    OUTPUT_DIR,
    RAW_DIR,
    VECTORS_DIR,
)
from shared.schemas import ApprovedSource, ScoutInput, SourceType, StoreType
from architect.embedder import Embedder
from architect.main import run_ingestion
from architect.store import ChromaStore
from curator.orchestrator import run_batch_pipeline, run_pipeline
from exporter.ui import render_skill_builder_tab
from harvester.converter import convert_file
from harvester.main import run_harvester
from harvester.normalizer import write_normalized_markdown
from scout.main import run_scout

# ─── Streamlit Page Configuration ──────────────────────────────────────────
st.set_page_config(
    page_title="RAGather Studio",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.1rem;
        font-weight: 700;
        margin-bottom: 0.1rem;
    }
    .sub-header {
        color: #6c757d;
        font-size: 0.98rem;
        margin-bottom: 1.0rem;
    }
    .metric-card {
        background-color: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.2);
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ─── Cached Resources & Helpers ──────────────────────────────────────────────
@st.cache_resource
def get_embedder():
    """Initialize and cache the embedder instance."""
    return Embedder()


@st.cache_resource
def get_chroma_store():
    """Initialize and cache the ChromaDB manager."""
    return ChromaStore(persist_dir=VECTORS_DIR / "chromadb", collection_name="ragather")


def sanitize_collection_name(name: str) -> str:
    """Ensure collection name meets ChromaDB naming rules (3-63 alphanumeric/underscore/hyphen)."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "_", name.strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_-")
    if len(cleaned) < 3:
        cleaned = f"rag_{cleaned or 'default'}"
    return cleaned[:63]


def get_dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return total / (1024 * 1024)


def fetch_ollama_models() -> list[str]:
    """Fetch available LLM models from the local Ollama server."""
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        if r.status_code == 200:
            models = r.json().get("models", [])
            llms = [m["name"] for m in models if "embed" not in m["name"].lower()]
            return llms if llms else ["qwen2.5:3b"]
    except Exception:
        pass
    return ["qwen2.5:3b", "qwen2.5:0.5b"]


def stream_ollama_response(model: str, messages: list[dict], temperature: float = 0.2):
    """Stream response chunks from Ollama /api/chat."""
    url = f"{OLLAMA_URL}/api/chat"
    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "options": {"temperature": temperature},
    }
    try:
        with requests.post(url, json=payload, stream=True, timeout=120) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if line:
                    data = json.loads(line.decode("utf-8"))
                    chunk = data.get("message", {}).get("content", "")
                    if chunk:
                        yield chunk
    except Exception as e:
        yield f"\n\n❌ **Error generating response from Ollama:** {e}"


# ─── Initialize Store & Global Overview ──────────────────────────────────────
store = get_chroma_store()
all_collections = store.list_collections()
if not all_collections:
    store.create_collection("ragather")
    all_collections = store.list_collections()

collection_counts = {}
total_vectors_all = 0
for col_name in all_collections:
    try:
        cnt = store._get_col(col_name).count()
    except Exception:
        cnt = 0
    collection_counts[col_name] = cnt
    total_vectors_all += cnt


# ─── Sidebar Controls ────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📚 RAGather Studio")
    st.caption("Local RAG Discovery, Curation & Vector Management")

    st.metric("Total Collections", len(all_collections))
    st.metric("Total Vector Chunks", f"{total_vectors_all:,}")

    with st.expander("📦 Collections Breakdown", expanded=True):
        for c_name, c_cnt in collection_counts.items():
            st.markdown(f"- **`{c_name}`**: {c_cnt:,} chunks")

    st.divider()

    # Global LLM & Retrieval Settings
    available_models = fetch_ollama_models()
    default_idx = 0
    for idx, m in enumerate(available_models):
        if "3b" in m:
            default_idx = idx
            break

    selected_model = st.selectbox(
        "🤖 Generation Model (Ollama)",
        options=available_models,
        index=default_idx,
        help="Local LLM used to synthesize answers from retrieved context.",
    )

    st.subheader("🔍 Retrieval Settings")
    top_k = st.slider("Top Chunks (k)", min_value=1, max_value=15, value=5, step=1)
    use_parent_doc = st.checkbox(
        "Use Parent-Document Context",
        value=True,
        help="Injects full section context instead of short chunks for richer answers.",
    )
    max_distance = st.slider(
        "Max Distance Threshold",
        min_value=0.1,
        max_value=1.5,
        value=1.0,
        step=0.05,
        help="Lower = stricter similarity matching.",
    )
    temperature = st.slider(
        "LLM Temperature", min_value=0.0, max_value=1.0, value=0.2, step=0.05
    )


# ─── Main Navigation Tabs ────────────────────────────────────────────────────
st.markdown('<div class="main-header">📚 RAGather Knowledge Studio</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Explore current RAG documents, harvest new topics, and organize/split/combine collections</div>',
    unsafe_allow_html=True,
)

tab_chat, tab_explorer, tab_add, tab_organize, tab_skill = st.tabs(
    [
        "💬 RAG Chat",
        "📊 RAG Explorer (Current Docs)",
        "➕ Add Knowledge (New Docs)",
        "🗂️ Organize (Separate & Combine)",
        "🧩 Build Skill",
    ]
)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1: RAG CHAT
# ═══════════════════════════════════════════════════════════════════════════════
with tab_chat:
    col_sel1, col_sel2 = st.columns([3, 1])
    with col_sel1:
        active_chat_collections = st.multiselect(
            "🗂️ Select RAG Collection(s) to Query",
            options=all_collections,
            default=all_collections[:1],
            help="Select one collection for focused answers, or multiple collections to query across combined domains.",
        )
    with col_sel2:
        st.write("")
        if st.button("🗑️ Clear Chat History", width="stretch"):
            st.session_state.messages = []
            st.rerun()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Render past messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "sources" in msg and msg["sources"]:
                with st.expander(f"📖 View {len(msg['sources'])} Retrieved Context Sources"):
                    for src in msg["sources"]:
                        st.markdown(
                            f"**[{src['title']}]({src['url']})** "
                            f"(`{src.get('collection', 'ragather')}` | Topic: `{src.get('topic', 'General')}`)\n\n"
                            f"*Section:* `{src['section']}` | *Distance:* `{src['distance']:.4f}`\n"
                            f"```text\n{src['snippet'][:400]}\n```"
                        )

    if prompt := st.chat_input("Ask a question across your selected RAG collection(s)..."):
        if not active_chat_collections:
            st.warning("Please select at least one RAG collection above to query.")
        else:
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.spinner(f"Searching {', '.join(active_chat_collections)}..."):
                embedder = get_embedder()
                query_vector = embedder.embed_single(prompt)
                hits = store.multi_collection_search(
                    query_embedding=query_vector,
                    collection_names=active_chat_collections,
                    n_results=top_k,
                )
                valid_hits = [h for h in hits if h.get("distance", 1.0) <= max_distance]

            context_blocks = []
            sources_metadata = []

            for idx, hit in enumerate(valid_hits, 1):
                meta = hit.get("metadata", {})
                doc_text = hit.get("document", "")
                parent_text = (meta.get("parent_text") or doc_text) if use_parent_doc else doc_text
                title = store._clean_val(meta.get("title")) or Path(meta.get("source_file", f"Source_{idx}")).stem
                url = store._clean_val(meta.get("source_url")) or "#"
                section = store._clean_val(meta.get("section")) or "General"
                topic = store._infer_topic(meta)
                col_origin = hit.get("collection", "ragather")
                dist = hit.get("distance", 0.0)

                context_blocks.append(
                    f"--- SOURCE [{idx}] (Collection: {col_origin} | Title: {title} | Section: {section}) ---\n{parent_text[:2000]}"
                )
                sources_metadata.append(
                    {
                        "title": title,
                        "url": url,
                        "section": section,
                        "topic": topic,
                        "collection": col_origin,
                        "distance": dist,
                        "snippet": doc_text,
                    }
                )

            context_str = (
                "\n\n".join(context_blocks)
                if context_blocks
                else "No relevant context found in the selected vector collection(s)."
            )

            system_prompt = f"""You are RAGather Assistant, an expert AI relying on locally harvested technical documentation.
Answer the user's question accurately using ONLY the provided CONTEXT.

CONTEXT FROM VECTOR DATABASE ({', '.join(active_chat_collections)}):
{context_str}

GUIDELINES:
- Base your response directly on the provided context.
- Cite your sources by title or section when relevant.
- If the context doesn't contain enough information to answer the question, state that clearly.
"""

            chat_messages = [{"role": "system", "content": system_prompt}]
            for prev_msg in st.session_state.messages[-4:]:
                chat_messages.append({"role": prev_msg["role"], "content": prev_msg["content"]})

            with st.chat_message("assistant"):
                response_placeholder = st.empty()
                full_response = ""
                for chunk in stream_ollama_response(selected_model, chat_messages, temperature=temperature):
                    full_response += chunk
                    response_placeholder.markdown(full_response + "▌")
                response_placeholder.markdown(full_response)

                if sources_metadata:
                    with st.expander(f"📖 View {len(sources_metadata)} Retrieved Context Sources"):
                        for src in sources_metadata:
                            st.markdown(
                                f"**[{src['title']}]({src['url']})** "
                                f"(`{src['collection']}` | Topic: `{src['topic']}`)\n\n"
                                f"*Section:* `{src['section']}` | *Distance:* `{src['distance']:.4f}`\n"
                                f"```text\n{src['snippet'][:400]}\n```"
                            )

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": full_response,
                    "sources": sources_metadata,
                }
            )


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2: RAG EXPLORER (CURRENT RAG DOCS & ANALYTICS)
# ═══════════════════════════════════════════════════════════════════════════════
with tab_explorer:
    st.subheader("📊 Current RAG Knowledge Base Overview")

    # Storage Footprint Metrics
    m1, m2, m3, m4, m5 = st.columns(5)
    md_files_disk = list(MARKDOWN_DIR.glob("*.md"))
    raw_files_disk = [f for f in RAW_DIR.glob("*") if f.is_file()]
    m1.metric("Vector Collections", len(all_collections))
    m2.metric("Total Vector Chunks", f"{total_vectors_all:,}")
    m3.metric("ChromaDB Size", f"{get_dir_size_mb(VECTORS_DIR / 'chromadb'):.1f} MB")
    m4.metric("Staging Markdown", f"{len(md_files_disk)} files ({get_dir_size_mb(MARKDOWN_DIR):.1f} MB)")
    m5.metric("Raw Downloads", f"{len(raw_files_disk)} files ({get_dir_size_mb(RAW_DIR):.1f} MB)")

    st.divider()

    # Collection Inspector
    exp_col1, exp_col2 = st.columns([2, 2])
    with exp_col1:
        inspect_collection = st.selectbox(
            "🔍 Select Collection to Inspect",
            options=all_collections,
            index=0,
            key="explorer_col_select",
        )

    docs_in_col = store.get_collection_documents(inspect_collection)
    total_chunks_in_col = sum(d["chunk_count"] for d in docs_in_col)
    total_words_in_col = sum(d["word_count"] for d in docs_in_col)
    topics_in_col = sorted({d["topic"] for d in docs_in_col})

    with exp_col2:
        topic_filter = st.multiselect(
            "🏷️ Filter by Topic / Subject",
            options=topics_in_col,
            default=topics_in_col,
            key="explorer_topic_filter",
        )

    filtered_docs = [d for d in docs_in_col if d["topic"] in topic_filter] if topic_filter else docs_in_col

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Documents in Collection", len(docs_in_col))
    c2.metric("Chunks in Collection", f"{total_chunks_in_col:,}")
    c3.metric("Total Word Count", f"{total_words_in_col:,}")
    c4.metric("Subjects / Topics", len(topics_in_col))

    # Topic Breakdown Summary
    if docs_in_col:
        st.markdown("#### 📁 Subject Breakdown in Collection")
        topic_summary = {}
        for d in docs_in_col:
            t = d["topic"]
            if t not in topic_summary:
                topic_summary[t] = {"Topic / Subject": t, "Documents": 0, "Vector Chunks": 0, "Total Words": 0}
            topic_summary[t]["Documents"] += 1
            topic_summary[t]["Vector Chunks"] += d["chunk_count"]
            topic_summary[t]["Total Words"] += d["word_count"]
        st.dataframe(list(topic_summary.values()), width="stretch", hide_index=True)

        # Document Inventory Table
        st.markdown(f"#### 📄 Document Inventory (`{inspect_collection}` — {len(filtered_docs)} shown)")
        table_rows = [
            {
                "Title": d["title"],
                "Topic": d["topic"],
                "Type": d["source_type"].upper(),
                "Chunks": d["chunk_count"],
                "Words": d["word_count"],
                "Tables": "Yes" if d["has_tables"] else "No",
                "Harvested": d["date_harvested"][:16].replace("T", " "),
                "Source URL": d["source_url"],
                "File": d["file_name"],
            }
            for d in filtered_docs
        ]
        st.dataframe(table_rows, width="stretch", hide_index=True)

        # Document Chunk Reader & Deletion
        st.markdown("#### 🔎 Inspect or Delete Specific Document")
        doc_options = {f"[{d['topic']}] {d['title']} ({d['chunk_count']} chunks)": d for d in filtered_docs}
        selected_doc_label = st.selectbox(
            "Select a document to inspect its chunks or remove it from this collection:",
            options=list(doc_options.keys()),
        )
        if selected_doc_label:
            sel_doc = doc_options[selected_doc_label]
            dcol1, dcol2 = st.columns([4, 1])
            with dcol1:
                st.caption(
                    f"**Source URL:** {sel_doc['source_url']}  |  "
                    f"**Local Path:** `{sel_doc['source_file']}`"
                )
            with dcol2:
                if st.button("🗑️ Delete Document from RAG", type="secondary", width="stretch"):
                    removed = store.delete_documents(
                        [sel_doc["source_file"]], collection_name=inspect_collection
                    )
                    st.success(f"Removed {removed} chunks for '{sel_doc['title']}' from `{inspect_collection}`.")
                    st.rerun()

            with st.expander(f"👁️ Preview Embedded Chunks ({sel_doc['chunk_count']} chunks)"):
                chunks_list = store.get_document_chunks(
                    sel_doc["source_file"], collection_name=inspect_collection
                )
                for ch in chunks_list[:30]:
                    sec = ch["metadata"].get("section", "root")
                    st.markdown(f"**Chunk #{ch['chunk_index']}** — *Section:* `{sec}` (`id: {ch['id']}`)")
                    st.code(ch["text"], language="markdown")
                if len(chunks_list) > 30:
                    st.info(f"Showing first 30 of {len(chunks_list)} chunks.")
    else:
        st.info(f"Collection `{inspect_collection}` is currently empty.")

    st.divider()

    # Staging Directory Management
    with st.expander("🧹 Manage Staging Files (`data/markdown/` & `data/raw/`)"):
        st.markdown(
            "Remember: **Clearing `data/markdown/` or `data/raw/` does NOT delete your ChromaDB RAG vectors.** "
            "It only clears intermediate downloaded files so future runs start fresh."
        )
        scol1, scol2 = st.columns(2)
        with scol1:
            if st.button(f"🗑️ Clear Staging Markdown ({len(md_files_disk)} files)", width="stretch"):
                for f in md_files_disk:
                    try:
                        f.unlink()
                    except Exception:
                        pass
                st.success("Cleared `data/markdown/` staging directory!")
                st.rerun()
        with scol2:
            if st.button(f"🗑️ Clear Raw Downloads ({len(raw_files_disk)} files)", width="stretch"):
                for f in raw_files_disk:
                    try:
                        f.unlink()
                    except Exception:
                        pass
                st.success("Cleared `data/raw/` downloads directory!")
                st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3: ADD KNOWLEDGE (NEW RAG DOCS)
# ═══════════════════════════════════════════════════════════════════════════════
with tab_add:
    st.subheader("➕ Add New Documents to RAG")

    # Target Collection Picker
    tcol1, tcol2 = st.columns([2, 2])
    with tcol1:
        target_mode = st.radio(
            "Target RAG Collection",
            options=["Existing Collection", "Create New Collection", "Auto-Create Collection Per Topic"],
            horizontal=True,
        )
    with tcol2:
        if target_mode == "Existing Collection":
            target_collection = st.selectbox("Select Target Collection", options=all_collections, key="add_target_col")
        elif target_mode == "Create New Collection":
            new_col_input = st.text_input("New Collection Name", placeholder="e.g. rust_programming")
            target_collection = sanitize_collection_name(new_col_input) if new_col_input.strip() else "ragather"
        else:
            st.info("Each search topic will automatically be placed in its own named collection!")
            target_collection = "auto_per_topic"

    st.divider()

    entry_method = st.tabs(
        [
            "🌐 1. Web Search & Batch Topics",
            "🔗 2. Direct URLs",
            "📄 3. Upload Local Files / Paste Text",
        ]
    )

    # ── Method 1: Web Search & Batch Topics ──────────────────────────────────
    with entry_method[0]:
        st.markdown("##### Discover, Harvest, and Embed Topics Automatically")
        wcol1, wcol2 = st.columns([3, 1])
        with wcol1:
            topics_input = st.text_area(
                "Enter one or more search topics (one per line):",
                placeholder="powershell scripting\nmarket microstructure\ndocker compose networking",
                height=120,
            )
        with wcol2:
            max_sources_per_topic = st.number_input("Max Sources / Topic", min_value=1, max_value=25, value=8, step=1)
            file_types_sel = st.multiselect("File Types", options=["html", "pdf"], default=["html", "pdf"])
            use_pw = st.checkbox("Use Playwright for HTML", value=True)

        bcol1, bcol2 = st.columns(2)
        with bcol1:
            run_auto_btn = st.button("🚀 Auto-Harvest & Ingest All Topics", type="primary", width="stretch")
        with bcol2:
            scout_preview_btn = st.button("🔍 Preview & Curate Sources First (Single Topic)", width="stretch")

        if run_auto_btn:
            topic_list = [t.strip() for t in topics_input.splitlines() if t.strip()]
            if not topic_list:
                st.warning("Please enter at least one topic.")
            else:
                progress_bar = st.progress(0, text="Starting batch ingestion...")
                status_box = st.status(f"Processing {len(topic_list)} topic(s)...", expanded=True)
                total_ingested_chunks = 0
                succeeded = []

                for idx, t_item in enumerate(topic_list, 1):
                    dest_col = (
                        sanitize_collection_name(t_item)
                        if target_mode == "Auto-Create Collection Per Topic"
                        else target_collection
                    )
                    status_box.write(f"🔄 **[{idx}/{len(topic_list)}] Topic:** `{t_item}` → Collection `{dest_col}`")
                    res = asyncio.run(
                        run_pipeline(
                            topic=t_item,
                            max_sources=int(max_sources_per_topic),
                            file_types=file_types_sel or ["html", "pdf"],
                            auto_approve=True,
                            use_playwright=use_pw,
                            collection_name=dest_col,
                            test_query=t_item,
                        )
                    )
                    if res is not None:
                        succeeded.append((t_item, dest_col, res.total_chunks))
                        total_ingested_chunks += res.total_chunks
                        status_box.write(f"✅ Ingested **{res.total_chunks:,} chunks** into `{dest_col}`")
                    else:
                        status_box.write(f"⚠️ Topic `{t_item}` produced 0 chunks.")
                    progress_bar.progress(idx / len(topic_list), text=f"Completed {idx}/{len(topic_list)} topics")

                status_box.update(
                    label=f"Complete! {len(succeeded)}/{len(topic_list)} topics ingested ({total_ingested_chunks:,} new chunks).",
                    state="complete",
                )
                if st.button("🔄 Refresh Dashboard"):
                    st.rerun()

        if scout_preview_btn:
            topic_list = [t.strip() for t in topics_input.splitlines() if t.strip()]
            if not topic_list:
                st.warning("Enter a topic first.")
            else:
                first_topic = topic_list[0]
                with st.spinner(f"Running Scout discovery for '{first_topic}'..."):
                    scout_out = asyncio.run(
                        run_scout(
                            ScoutInput(
                                topic=first_topic,
                                max_sources=int(max_sources_per_topic),
                                file_types=file_types_sel or ["html", "pdf"],
                            )
                        )
                    )
                    st.session_state.scout_preview = {
                        "topic": first_topic,
                        "candidates": [c.model_dump() for c in scout_out.candidates],
                    }

        # Render interactive candidate selection if available
        if "scout_preview" in st.session_state and st.session_state.scout_preview:
            preview = st.session_state.scout_preview
            st.markdown(f"#### 🎯 Select Candidates to Harvest for `{preview['topic']}`")
            selected_candidates = []
            for idx, cand in enumerate(preview["candidates"]):
                chk = st.checkbox(
                    f"[{cand['relevance_score']:.2f}] **{cand['title']}** ({cand['source_type'].upper()}) — {cand['url']}",
                    value=True,
                    key=f"cand_chk_{idx}",
                )
                if chk:
                    selected_candidates.append(cand)

            if st.button("✅ Harvest & Embed Selected Candidates", type="primary"):
                dest_col = (
                    sanitize_collection_name(preview["topic"])
                    if target_mode == "Auto-Create Collection Per Topic"
                    else target_collection
                )
                approved = [
                    ApprovedSource(
                        title=c["title"],
                        url=c["url"],
                        source_type=SourceType(c["source_type"]),
                    )
                    for c in selected_candidates
                ]
                with st.spinner(f"Harvesting {len(approved)} sources and embedding into `{dest_col}`..."):
                    h_out = asyncio.run(run_harvester(approved, use_playwright=use_pw))
                    h_paths = [d.local_path for d in h_out.documents if d.local_path]
                    if h_paths:
                        ing_res = run_ingestion(
                            markdown_dir=MARKDOWN_DIR,
                            collection_name=dest_col,
                            file_paths=h_paths,
                            topic=preview["topic"],
                            test_query=preview["topic"],
                        )
                        st.success(
                            f"Successfully ingested {ing_res.total_chunks:,} chunks from {len(h_paths)} documents into `{dest_col}`!"
                        )
                        del st.session_state.scout_preview
                        st.rerun()
                    else:
                        st.error("Harvester could not extract any documents from the selected URLs.")

    # ── Method 2: Direct URLs ────────────────────────────────────────────────
    with entry_method[1]:
        st.markdown("##### Ingest Specific Web Pages or PDF Links Directly")
        ucol1, ucol2 = st.columns([3, 1])
        with ucol1:
            urls_input = st.text_area(
                "Paste URLs (one per line):",
                placeholder="https://learn.microsoft.com/en-us/powershell/\nhttps://arxiv.org/pdf/2101.01006.pdf",
                height=110,
            )
        with ucol2:
            url_topic_tag = st.text_input("Topic / Subject Tag", value="Custom URLs")
            url_use_pw = st.checkbox("Use Playwright", value=True, key="url_pw")

        if st.button("🚀 Harvest & Embed URLs", type="primary"):
            raw_urls = [u.strip() for u in urls_input.splitlines() if u.strip()]
            if not raw_urls:
                st.warning("Please enter at least one URL.")
            else:
                dest_col = (
                    sanitize_collection_name(url_topic_tag)
                    if target_mode == "Auto-Create Collection Per Topic"
                    else target_collection
                )
                approved = [
                    ApprovedSource(
                        title=u.split("/")[-1] or u,
                        url=u,
                        source_type=SourceType.PDF if u.lower().endswith(".pdf") else SourceType.HTML,
                    )
                    for u in raw_urls
                ]
                with st.spinner(f"Downloading, converting, and embedding {len(approved)} URL(s) into `{dest_col}`..."):
                    h_out = asyncio.run(run_harvester(approved, use_playwright=url_use_pw))
                    h_paths = [d.local_path for d in h_out.documents if d.local_path]
                    if h_paths:
                        ing_res = run_ingestion(
                            markdown_dir=MARKDOWN_DIR,
                            collection_name=dest_col,
                            file_paths=h_paths,
                            topic=url_topic_tag,
                            test_query=url_topic_tag,
                        )
                        st.success(
                            f"Ingested {ing_res.total_chunks:,} chunks from {len(h_paths)} URL(s) into `{dest_col}`!"
                        )
                        st.rerun()
                    else:
                        st.error("Failed to download or convert the provided URL(s).")

    # ── Method 3: Upload Local Files / Paste Text ────────────────────────────
    with entry_method[2]:
        st.markdown("##### Upload Local Documents (PDF, MD, HTML, TXT, DOCX) or Paste Text")
        fcol1, fcol2 = st.columns(2)
        with fcol1:
            uploaded_files = st.file_uploader(
                "Upload files to convert & embed",
                type=["pdf", "md", "txt", "html", "docx"],
                accept_multiple_files=True,
            )
            upload_topic = st.text_input("Topic Tag for Uploaded Files", value="Local Uploads")
            if st.button("📥 Process & Embed Uploaded Files"):
                if not uploaded_files:
                    st.warning("Select at least one file to upload.")
                else:
                    dest_col = (
                        sanitize_collection_name(upload_topic)
                        if target_mode == "Auto-Create Collection Per Topic"
                        else target_collection
                    )
                    md_paths = []
                    with st.spinner(f"Converting and embedding {len(uploaded_files)} file(s) into `{dest_col}`..."):
                        for uf in uploaded_files:
                            ext = Path(uf.name).suffix.lower()
                            if ext in (".md", ".txt"):
                                body = uf.read().decode("utf-8", errors="replace")
                                md_path = write_normalized_markdown(
                                    markdown_body=body,
                                    title=Path(uf.name).stem,
                                    source_url=f"local://{uf.name}",
                                    source_type="markdown",
                                    has_tables="|" in body,
                                    conversion_status="success",
                                    output_dir=MARKDOWN_DIR,
                                )
                                md_paths.append(md_path)
                            else:
                                raw_dest = RAW_DIR / uf.name
                                raw_dest.write_bytes(uf.read())
                                conv = convert_file(raw_dest)
                                if conv.markdown.strip():
                                    md_path = write_normalized_markdown(
                                        markdown_body=conv.markdown,
                                        title=conv.title or Path(uf.name).stem,
                                        source_url=f"local://{uf.name}",
                                        source_type=ext.lstrip("."),
                                        has_tables=conv.has_tables,
                                        conversion_status=conv.status.value,
                                        output_dir=MARKDOWN_DIR,
                                    )
                                    md_paths.append(md_path)

                        if md_paths:
                            ing_res = run_ingestion(
                                markdown_dir=MARKDOWN_DIR,
                                collection_name=dest_col,
                                file_paths=md_paths,
                                topic=upload_topic,
                                test_query=upload_topic,
                            )
                            st.success(f"Embedded {ing_res.total_chunks:,} chunks into `{dest_col}`!")
                            st.rerun()
                        else:
                            st.error("No text could be extracted from the uploaded file(s).")

        with fcol2:
            paste_title = st.text_input("Custom Note / Document Title", placeholder="My Trading Rules")
            paste_topic = st.text_input("Topic Tag", value="Custom Notes")
            paste_body = st.text_area("Paste Markdown or Text Content", height=130)
            if st.button("📝 Save & Embed Custom Text"):
                if not paste_title.strip() or not paste_body.strip():
                    st.warning("Provide both a title and text content.")
                else:
                    dest_col = (
                        sanitize_collection_name(paste_topic)
                        if target_mode == "Auto-Create Collection Per Topic"
                        else target_collection
                    )
                    md_path = write_normalized_markdown(
                        markdown_body=paste_body,
                        title=paste_title.strip(),
                        source_url=f"note://{paste_title.strip()}",
                        source_type="markdown",
                        has_tables="|" in paste_body,
                        conversion_status="success",
                        output_dir=MARKDOWN_DIR,
                    )
                    ing_res = run_ingestion(
                        markdown_dir=MARKDOWN_DIR,
                        collection_name=dest_col,
                        file_paths=[md_path],
                        topic=paste_topic,
                        test_query=paste_title,
                    )
                    st.success(f"Ingested '{paste_title}' ({ing_res.total_chunks} chunks) into `{dest_col}`!")
                    st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4: ORGANIZE (SEPARATE, SPLIT & COMBINE RAGS)
# ═══════════════════════════════════════════════════════════════════════════════
with tab_organize:
    st.subheader("🗂️ Organize, Separate & Combine RAG Collections")
    st.caption(
        "All operations copy or move your existing 1,024-dimensional embeddings directly in ChromaDB — "
        "**instant execution with zero re-embedding overhead.**"
    )

    org_sec1, org_sec2 = st.columns(2)

    # ── Section A: Separate / Split a RAG Collection ─────────────────────────
    with org_sec1:
        st.markdown("### ✂️ Separate / Split RAG Collection")
        st.markdown("Extract specific topics or documents out of a mixed collection into a dedicated RAG collection.")

        split_src_col = st.selectbox(
            "1. Source Collection to Split From",
            options=all_collections,
            key="split_src_col",
        )
        src_docs = store.get_collection_documents(split_src_col)
        src_topics = sorted({d["topic"] for d in src_docs})

        split_mode = st.radio(
            "2. How would you like to select documents?",
            options=["By Subject / Topic", "By Individual Documents", "Auto-Split All Topics Into Separate Collections"],
            key="split_mode_radio",
        )

        selected_files_to_split = []
        suggested_col_name = "separated_rag"

        if split_mode == "By Subject / Topic":
            chosen_topic = st.selectbox("Select Subject / Topic", options=src_topics if src_topics else ["None"])
            matching_docs = [d for d in src_docs if d["topic"] == chosen_topic]
            selected_files_to_split = [d["source_file"] for d in matching_docs if d["source_file"]]
            suggested_col_name = sanitize_collection_name(chosen_topic.lower())
            st.info(
                f"Selected **{len(matching_docs)} documents** ({sum(d['chunk_count'] for d in matching_docs):,} chunks) "
                f"under topic **{chosen_topic}**."
            )

        elif split_mode == "By Individual Documents":
            doc_map = {f"[{d['topic']}] {d['title']} ({d['chunk_count']} chunks)": d["source_file"] for d in src_docs}
            chosen_labels = st.multiselect("Select Documents", options=list(doc_map.keys()))
            selected_files_to_split = [doc_map[lbl] for lbl in chosen_labels if doc_map.get(lbl)]
            suggested_col_name = "custom_subset"

        if split_mode != "Auto-Split All Topics Into Separate Collections":
            split_dst_col = st.text_input(
                "3. Target Collection Name (new or existing)",
                value=suggested_col_name,
                key="split_dst_input",
            )
            new_topic_label = st.text_input(
                "Optional: Assign Topic Label to these documents",
                value=chosen_topic if split_mode == "By Subject / Topic" else "",
            )
            move_mode = st.radio(
                "4. Operation Mode",
                options=[
                    "Move (Separate — remove from source collection after copying)",
                    "Copy (Duplicate into target collection, keep in source)",
                ],
            )
            is_move = move_mode.startswith("Move")

            if st.button("✂️ Execute Separate / Copy", type="primary", width="stretch"):
                clean_dst = sanitize_collection_name(split_dst_col)
                if not selected_files_to_split:
                    st.warning("No documents selected.")
                elif clean_dst == split_src_col:
                    st.warning("Target collection must be different from source collection.")
                else:
                    with st.spinner(f"{'Moving' if is_move else 'Copying'} {len(selected_files_to_split)} documents to `{clean_dst}`..."):
                        cnt = store.copy_or_move_documents(
                            source_collection=split_src_col,
                            target_collection=clean_dst,
                            source_files=selected_files_to_split,
                            move=is_move,
                            topic_tag=new_topic_label.strip() or None,
                        )
                    st.success(
                        f"{'Moved' if is_move else 'Copied'} **{cnt:,} chunks** ({len(selected_files_to_split)} docs) "
                        f"from `{split_src_col}` → `{clean_dst}`!"
                    )
                    st.rerun()
        else:
            st.markdown(
                f"This will automatically separate `{split_src_col}` into **{len(src_topics)} topic-specific collections**: "
                + ", ".join(f"`{sanitize_collection_name(t.lower())}`" for t in src_topics)
            )
            auto_split_remove = st.checkbox(
                f"Remove separated documents from `{split_src_col}` (Move instead of Copy)",
                value=False,
            )
            if st.button("⚡ Auto-Separate All Topics Now", type="primary", width="stretch"):
                total_moved = 0
                for t in src_topics:
                    t_col = sanitize_collection_name(t.lower())
                    if t_col == split_src_col:
                        continue
                    t_files = [d["source_file"] for d in src_docs if d["topic"] == t and d["source_file"]]
                    total_moved += store.copy_or_move_documents(
                        source_collection=split_src_col,
                        target_collection=t_col,
                        source_files=t_files,
                        move=auto_split_remove,
                        topic_tag=t,
                    )
                st.success(f"Separated {total_moved:,} total chunks into {len(src_topics)} dedicated collections!")
                st.rerun()

    # ── Section B: Combine / Merge RAG Collections ───────────────────────────
    with org_sec2:
        st.markdown("### 🔗 Combine / Merge RAG Collections")
        st.markdown("Merge multiple RAG collections into a unified collection with automatic chunk deduplication.")

        combine_sources = st.multiselect(
            "1. Select Source Collections to Combine",
            options=all_collections,
            default=all_collections if len(all_collections) > 1 else [],
        )
        combine_target = st.text_input(
            "2. Target Combined Collection Name",
            value="combined_rag",
        )
        delete_after_merge = st.checkbox(
            "Delete source collections after merging",
            value=False,
            help="If checked, the source collections will be removed after their vectors are safely merged into the target.",
        )

        if st.button("🔗 Combine Selected Collections", type="primary", width="stretch"):
            clean_target = sanitize_collection_name(combine_target)
            if len(combine_sources) < 1:
                st.warning("Select at least one source collection.")
            else:
                with st.spinner(f"Merging {', '.join(combine_sources)} into `{clean_target}`..."):
                    merged_count = store.combine_collections(
                        source_collections=combine_sources,
                        target_collection=clean_target,
                        delete_sources=delete_after_merge,
                    )
                st.success(
                    f"Merged **{merged_count:,} vector chunks** into `{clean_target}`!"
                )
                st.rerun()

        st.divider()

        # Collection Lifecycle Management (Create / Delete Collection)
        st.markdown("### 🛠️ Collection Management")
        mcol1, mcol2 = st.columns(2)
        with mcol1:
            new_empty_col = st.text_input("Create Empty Collection", placeholder="e.g. finance_rag")
            if st.button("➕ Create Collection", width="stretch"):
                if new_empty_col.strip():
                    c_created = store.create_collection(sanitize_collection_name(new_empty_col))
                    st.success(f"Created collection `{c_created}`!")
                    st.rerun()
        with mcol2:
            del_col_name = st.selectbox("Delete Collection", options=all_collections, key="del_col_sel")
            confirm_del = st.checkbox(f"Confirm deleting `{del_col_name}`")
            if st.button("🗑️ Delete Collection", type="secondary", width="stretch"):
                if not confirm_del:
                    st.warning("Please check the confirmation box first.")
                else:
                    store.delete_collection(del_col_name)
                    st.success(f"Deleted collection `{del_col_name}`.")
                    st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 5: BUILD SKILL (RAG-TO-SKILL EXPORTER)
# ═══════════════════════════════════════════════════════════════════════════════
with tab_skill:
    render_skill_builder_tab(
        store=store,
        all_collections=all_collections,
        selected_model=selected_model,
    )
