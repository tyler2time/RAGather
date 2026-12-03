"""
RAGather — Streamlit UI for the RAG-to-Skill Builder tab.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import streamlit as st

from architect.store import ChromaStore
from exporter.skill_builder import (
    SkillConfig,
    build_default_description,
    build_default_overview,
    build_skill_package,
    build_skill_zip_bytes,
    collect_collection_summary,
    draft_skill_metadata_with_ollama,
    list_exported_skills,
    render_skill_files,
    sanitize_skill_name,
)
from shared.config import OLLAMA_EMBED_MODEL, OLLAMA_URL, SKILLS_DIR


def _default_skill_name(collections: list[str], topics: list[str]) -> str:
    if len(topics) == 1:
        return sanitize_skill_name(f"{topics[0]}-rag")
    if len(collections) == 1:
        return sanitize_skill_name(f"{collections[0]}-rag")
    if collections:
        return sanitize_skill_name(f"{collections[0]}-bundle-rag")
    return "rag-skill"


def _compute_defaults(summary: dict, collections: list[str], topics: list[str]) -> dict[str, str]:
    skill_name = _default_skill_name(collections, topics)
    desc = build_default_description(skill_name, summary)
    overview, queries = build_default_overview(summary)
    return {
        "skill_name_input": skill_name,
        "skill_desc_input": desc,
        "skill_overview_input": overview,
        "skill_queries_input": "\n".join(queries),
    }


def _apply_pending_state() -> None:
    pending = st.session_state.pop("skill_builder_pending", None)
    if isinstance(pending, dict):
        for k, v in pending.items():
            st.session_state[k] = v


def _run_script_command(cmd: list[str]) -> tuple[int, str, str]:
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    return proc.returncode, proc.stdout, proc.stderr


def render_skill_builder_tab(
    store: ChromaStore,
    all_collections: list[str],
    selected_model: str,
) -> None:
    """Render the 🧩 Build Skill tab in RAGather Studio."""
    _apply_pending_state()

    st.subheader("🧩 RAG-to-Skill Builder")
    st.caption(
        "Package one or more ChromaDB collections (or specific topics) into a portable Agent Skill "
        "(`SKILL.md` + self-contained read-only `scripts/query_rag.py` + `references/knowledge_index.md`)."
    )

    if not all_collections:
        st.info("No ChromaDB collections found. Add documents first before building a skill.")
        return

    # ── 1. Source Selection ──────────────────────────────────────────────────
    st.markdown("### 1. Select Knowledge Source")
    src_col1, src_col2 = st.columns(2)
    with src_col1:
        selected_collections = st.multiselect(
            "Source Collection(s)",
            options=all_collections,
            default=all_collections[:1],
            key="skill_src_collections",
            help="Select one or more ChromaDB collections to expose through this skill.",
        )

    if not selected_collections:
        st.warning("Select at least one source collection to configure the skill.")
        return

    full_summary = collect_collection_summary(store, selected_collections, topics=None)
    available_topics = full_summary["topics"]

    with src_col2:
        selected_topics = st.multiselect(
            "Filter by Topic(s) (optional — leave empty for all)",
            options=available_topics,
            default=[],
            key="skill_src_topics",
            help="Restrict this skill to specific topics within the selected collection(s).",
        )

    summary = (
        collect_collection_summary(store, selected_collections, topics=selected_topics)
        if selected_topics
        else full_summary
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Documents", f"{summary['doc_count']:,}")
    m2.metric("Vector Chunks", f"{summary['chunk_count']:,}")
    m3.metric("Topics Covered", len(summary["topics"]))

    # Sync widget defaults whenever source collections/topics selection changes
    current_sig = (tuple(selected_collections), tuple(selected_topics))
    if st.session_state.get("skill_builder_sig") != current_sig:
        defaults = _compute_defaults(summary, selected_collections, selected_topics)
        for k, v in defaults.items():
            st.session_state[k] = v
        st.session_state["skill_builder_sig"] = current_sig

    st.divider()

    # ── 2. Skill Metadata & Retrieval Configuration ──────────────────────────
    st.markdown("### 2. Configure Skill Metadata & Retrieval")

    cfg_col1, cfg_col2 = st.columns([2, 1])
    with cfg_col1:
        raw_skill_name = st.text_input(
            "Skill Name (lowercase hyphenated)",
            key="skill_name_input",
            help="Used for the skill folder name and YAML frontmatter `name`.",
        )
        sanitized_name = sanitize_skill_name(raw_skill_name)
        if raw_skill_name.strip() and sanitized_name != raw_skill_name.strip():
            st.caption(f"Normalized skill ID: `{sanitized_name}`")

        skill_desc = st.text_area(
            "Trigger Description (YAML frontmatter)",
            key="skill_desc_input",
            height=90,
            help="Agents read this description to decide when to activate the skill.",
        )
        skill_overview = st.text_area(
            "Domain Overview",
            key="skill_overview_input",
            height=90,
        )
        example_queries_raw = st.text_area(
            "Example Queries (one per line)",
            key="skill_queries_input",
            height=105,
        )
        custom_instructions = st.text_area(
            "Optional Custom Agent Instructions",
            key="skill_custom_instructions",
            height=80,
            placeholder="e.g. Prioritize primary sources over secondary summaries, or always include code snippets.",
        )

    with cfg_col2:
        st.markdown("**Drafting & Retrieval Defaults**")
        if st.button("✨ Auto-Draft with Ollama", width="stretch", help=f"Use {selected_model} to draft description, overview, and queries."):
            with st.spinner(f"Drafting skill metadata with `{selected_model}`..."):
                drafted = draft_skill_metadata_with_ollama(
                    summary=summary,
                    model=selected_model,
                    ollama_url=OLLAMA_URL,
                )
            st.session_state["skill_builder_pending"] = {
                "skill_desc_input": drafted["description"],
                "skill_overview_input": drafted["overview"],
                "skill_queries_input": "\n".join(drafted["example_queries"]),
            }
            if not drafted["used_llm"] and drafted["error"]:
                st.session_state["skill_draft_notice"] = (
                    f"Ollama drafting fell back to deterministic defaults ({drafted['error']})."
                )
            else:
                st.session_state["skill_draft_notice"] = f"Drafted skill metadata using `{selected_model}`."
            st.rerun()

        if st.button("↺ Reset to Defaults", width="stretch"):
            st.session_state["skill_builder_pending"] = _compute_defaults(
                summary, selected_collections, selected_topics
            )
            st.session_state["skill_draft_notice"] = "Reset metadata fields to defaults."
            st.rerun()

        draft_notice = st.session_state.pop("skill_draft_notice", None)
        if draft_notice:
            st.info(draft_notice)

        default_top_k = st.slider("Default Top-K Chunks", min_value=1, max_value=20, value=5, step=1, key="skill_top_k")
        default_max_distance = st.slider(
            "Default Max Distance",
            min_value=0.2,
            max_value=1.5,
            value=1.0,
            step=0.05,
            key="skill_max_dist",
        )
        use_parent_context = st.checkbox(
            "Prefer Parent-Section Context",
            value=True,
            key="skill_parent_ctx",
        )
        include_static_docs = st.checkbox(
            "Also export static Markdown copies into references/docs/ (portable/offline mode)",
            value=False,
            key="skill_static_docs",
            help="Writes readable Markdown snapshots of indexed documents into references/docs/.",
        )

    example_queries = [q.strip() for q in example_queries_raw.splitlines() if q.strip()]
    config = SkillConfig(
        skill_name=sanitized_name,
        description=skill_desc,
        collections=selected_collections,
        chroma_dir=store.persist_dir,
        python_executable=sys.executable,
        ollama_url=OLLAMA_URL,
        embed_model=OLLAMA_EMBED_MODEL,
        topics=selected_topics,
        overview=skill_overview,
        example_queries=example_queries,
        custom_instructions=custom_instructions,
        default_top_k=default_top_k,
        default_max_distance=default_max_distance,
        use_parent_context=use_parent_context,
        include_static_docs=include_static_docs,
    )

    st.divider()

    # ── 3. Export Destination & Actions ──────────────────────────────────────
    st.markdown("### 3. Preview, Build & Export")

    antigravity_skills_dir = Path.home() / ".gemini" / "config" / "skills"
    dest_choice = st.radio(
        "Export Destination",
        options=[
            f"RAGather Exports ({SKILLS_DIR})",
            f"Antigravity Global Skills ({antigravity_skills_dir})",
            "Custom Directory",
        ],
        key="skill_dest_radio",
    )

    if dest_choice.startswith("RAGather Exports"):
        output_root = SKILLS_DIR
    elif dest_choice.startswith("Antigravity Global Skills"):
        output_root = antigravity_skills_dir
    else:
        custom_dir_str = st.text_input(
            "Custom Skills Directory",
            value=str(SKILLS_DIR),
            key="skill_custom_dir_input",
        )
        output_root = Path(custom_dir_str.strip() or str(SKILLS_DIR))

    target_preview_dir = output_root / sanitized_name
    overwrite_existing = st.checkbox(
        "Overwrite existing skill folder if present",
        value=False,
        key="skill_overwrite_chk",
    )
    st.caption(f"Target skill folder: `{target_preview_dir}`")

    # Fast in-memory preview (skip building static docs during live preview for responsiveness)
    preview_config = SkillConfig(**{**config.__dict__, "include_static_docs": False})
    preview_files, _ = render_skill_files(store, preview_config, skill_dir=target_preview_dir)

    with st.expander("👁️ Live File Preview (`SKILL.md`, `scripts/query_rag.py`, `references/knowledge_index.md`)", expanded=False):
        if include_static_docs:
            st.info(
                f"Static Markdown export is enabled: **{summary['doc_count']}** `.md` file(s) will also be written to "
                "`references/docs/` when you build or download."
            )
        p_tab1, p_tab2, p_tab3 = st.tabs(["SKILL.md", "scripts/query_rag.py", "references/knowledge_index.md"])
        with p_tab1:
            st.code(preview_files["SKILL.md"], language="markdown")
        with p_tab2:
            st.code(preview_files["scripts/query_rag.py"], language="python")
        with p_tab3:
            st.code(preview_files["references/knowledge_index.md"], language="markdown")

    act_col1, act_col2 = st.columns(2)
    with act_col1:
        if st.button("🧩 Build & Save Skill", type="primary", width="stretch", key="btn_build_skill"):
            if summary["doc_count"] == 0:
                st.warning("No matching documents in the selected collection(s)/topic(s).")
            else:
                try:
                    result = build_skill_package(
                        store=store,
                        config=config,
                        output_root=output_root,
                        overwrite=overwrite_existing,
                    )
                    st.session_state["last_built_skill"] = {
                        "skill_name": result.skill_name,
                        "skill_dir": str(result.skill_dir),
                        "script_path": str(result.skill_dir / "scripts" / "query_rag.py"),
                        "files": [str(p.relative_to(result.skill_dir)) for p in result.files_written],
                        "doc_count": result.doc_count,
                        "chunk_count": result.chunk_count,
                    }
                    st.success(
                        f"Built skill **`{result.skill_name}`** at `{result.skill_dir}` "
                        f"({len(result.files_written)} files, {result.doc_count} docs / {result.chunk_count:,} chunks)."
                    )
                except FileExistsError as exc:
                    st.error(f"{exc}")
                except Exception as exc:
                    st.error(f"Failed to build skill: {exc}")

    with act_col2:
        zip_bytes = build_skill_zip_bytes(store, config)
        st.download_button(
            label="📦 Download Skill (.zip)",
            data=zip_bytes,
            file_name=f"{sanitized_name}.zip",
            mime="application/zip",
            width="stretch",
            key="btn_download_skill_zip",
        )

    # ── 4. In-UI Script Verification ─────────────────────────────────────────
    last_built = st.session_state.get("last_built_skill")
    candidate_script: Path | None = None
    candidate_dir: Path | None = None
    if last_built and Path(last_built["script_path"]).is_file():
        candidate_script = Path(last_built["script_path"])
        candidate_dir = Path(last_built["skill_dir"])
    elif (target_preview_dir / "scripts" / "query_rag.py").is_file():
        candidate_script = target_preview_dir / "scripts" / "query_rag.py"
        candidate_dir = target_preview_dir

    if candidate_script is not None and candidate_dir is not None:
        with st.expander(f"🧪 Test Generated Skill Script (`{candidate_dir.name}`)", expanded=True):
            st.caption(f"Script: `{candidate_script}`")
            tcol1, tcol2 = st.columns([1, 2])
            with tcol1:
                if st.button("📋 Run `list-docs`", width="stretch", key="btn_test_list_docs"):
                    try:
                        rc, out, err = _run_script_command([sys.executable, str(candidate_script), "list-docs"])
                        st.session_state["skill_test_output"] = {
                            "cmd": "list-docs",
                            "rc": rc,
                            "stdout": out,
                            "stderr": err,
                        }
                    except Exception as exc:
                        st.error(f"Execution failed: {exc}")

            with tcol2:
                test_q = st.text_input(
                    "Test search query",
                    value=example_queries[0] if example_queries else "overview",
                    key="skill_test_query_input",
                )
                if st.button("🔍 Run `search`", width="stretch", key="btn_test_search"):
                    if test_q.strip():
                        try:
                            rc, out, err = _run_script_command(
                                [sys.executable, str(candidate_script), "search", test_q.strip(), "--top-k", "3"]
                            )
                            st.session_state["skill_test_output"] = {
                                "cmd": f'search "{test_q.strip()}"',
                                "rc": rc,
                                "stdout": out,
                                "stderr": err,
                            }
                        except Exception as exc:
                            st.error(f"Execution failed: {exc}")

            test_res = st.session_state.get("skill_test_output")
            if test_res:
                st.markdown(f"**Command:** `{test_res['cmd']}` · **Exit code:** `{test_res['rc']}`")
                if test_res["stdout"]:
                    st.code(test_res["stdout"], language="text")
                if test_res["stderr"]:
                    st.warning(test_res["stderr"])

    st.divider()

    # ── 5. Exported Skills Library ───────────────────────────────────────────
    with st.expander("📚 Exported Skills Library", expanded=False):
        st.markdown(f"**RAGather Exports** (`{SKILLS_DIR}`)")
        local_skills = list_exported_skills(SKILLS_DIR)
        if not local_skills:
            st.caption("No exported skills in RAGather exports yet.")
        else:
            for sk in local_skills:
                sk_path: Path = sk["path"]
                with st.container(border=True):
                    c1, c2 = st.columns([3, 1])
                    with c1:
                        st.markdown(f"**`{sk['name']}`** — `{sk_path}`")
                        if sk["description"]:
                            st.caption(sk["description"])
                        badges = []
                        if sk["has_script"]:
                            badges.append("`scripts/query_rag.py`")
                        if sk["has_index"]:
                            badges.append("`references/knowledge_index.md`")
                        if badges:
                            st.markdown("Included: " + " · ".join(badges))
                    with c2:
                        confirm_del = st.checkbox(
                            "Confirm delete",
                            key=f"del_skill_chk_{sk['dir_name']}",
                        )
                        if st.button("🗑️ Delete", key=f"del_skill_btn_{sk['dir_name']}", width="stretch"):
                            if not confirm_del:
                                st.warning("Check confirm first.")
                            elif sk_path.parent.resolve() == SKILLS_DIR.resolve():
                                shutil.rmtree(sk_path)
                                st.success(f"Deleted `{sk['name']}`.")
                                st.rerun()
                    with st.popover("Preview SKILL.md"):
                        st.code((sk_path / "SKILL.md").read_text(encoding="utf-8", errors="replace"), language="markdown")

        if antigravity_skills_dir.exists():
            st.markdown("---")
            st.markdown(f"**Antigravity Global Skills** (`{antigravity_skills_dir}`)")
            global_skills = list_exported_skills(antigravity_skills_dir)
            if not global_skills:
                st.caption("No skills installed in Antigravity global skills directory.")
            else:
                for sk in global_skills:
                    st.markdown(f"- **`{sk['name']}`** (`{sk['path']}`) — {sk['description'][:140]}")
