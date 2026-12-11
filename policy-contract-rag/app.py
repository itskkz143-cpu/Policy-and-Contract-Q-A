"""Streamlit web interface for the Policy and Contract Q&A System."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from src.rag import (
    DEFAULT_TOP_K,
    MissingAPIKeyError,
    RAGError,
    VectorIndex,
    create_gemini_client,
    load_api_key,
)

SAMPLE_PDF_PATH = Path(__file__).parent / "data" / "sample_documents" / "sample_company_policy_and_nda.pdf"


def initialize_session_state() -> None:
    """Initialize Streamlit session state variables once per browser session."""
    if "rag_index" not in st.session_state:
        st.session_state.rag_index = VectorIndex()
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0


def reset_session() -> None:
    """Clear all indexed documents, embeddings, and chat history."""
    st.session_state.rag_index.clear()
    st.session_state.chat_history = []
    st.session_state.uploader_key += 1


def check_api_configuration() -> tuple[bool, str]:
    """Check whether GEMINI_API_KEY is available in .env without exposing its value."""
    try:
        load_api_key()
        return True, "Configured via .env"
    except MissingAPIKeyError as exc:
        return False, str(exc)


def index_files(files_payload: list[tuple[str, bytes]]) -> None:
    """Extract, chunk, embed, and store PDFs in session state."""
    if not files_payload:
        st.sidebar.warning("Please select at least one PDF file first.")
        return

    try:
        client = create_gemini_client()
    except MissingAPIKeyError as exc:
        st.sidebar.error(str(exc))
        return

    with st.spinner("Reading PDFs, creating chunks, and generating Gemini embeddings..."):
        try:
            summary = st.session_state.rag_index.add_documents(client, files_payload)
        except RAGError as exc:
            st.sidebar.error(str(exc))
            return
        except Exception as exc:
            st.sidebar.error(f"Unexpected error while processing documents: {exc}")
            return

    for item in summary["processed"]:
        st.sidebar.success(
            f"Indexed {item['document_name']} ({item['pages']} pages, {item['chunks']} chunks)"
        )
    for err in summary["errors"]:
        st.sidebar.error(err)


def render_sources(sources: list[Any]) -> None:
    """Render expandable source citations with document name, page number, and text."""
    if not sources:
        return

    with st.expander(f"Source Passages & Page Citations ({len(sources)})", expanded=False):
        for idx, item in enumerate(sources, start=1):
            st.markdown(
                f"**Source {idx}:** `{item.chunk.document_name}` — "
                f"**Page {item.chunk.page_number}** "
                f"(Similarity: `{item.score:.3f}`)"
            )
            st.caption(item.chunk.text)
            if idx < len(sources):
                st.divider()


def main() -> None:
    st.set_page_config(
        page_title="Policy & Contract Q&A System",
        page_icon="📄",
        layout="wide",
    )
    initialize_session_state()

    st.title("Policy & Contract Q&A System")
    st.caption(
        "Upload company policies, employee handbooks, or PDF contracts and ask grounded "
        "questions with exact document and page citations."
    )

    api_ok, api_status_message = check_api_configuration()

    with st.sidebar:
        st.header("Document Workspace")

        if api_ok:
            st.success("Gemini API Key: Ready (.env)")
        else:
            st.error("Gemini API Key: Missing")
            st.info(api_status_message)

        st.divider()

        uploaded_files = st.file_uploader(
            "Upload Policy or Contract PDFs",
            type=None,
            accept_multiple_files=True,
            key=f"pdf_uploader_{st.session_state.uploader_key}",
            help="Upload one or more text-based PDF documents.",
        )

        col1, col2 = st.columns(2)
        with col1:
            process_clicked = st.button(
                "Process PDFs",
                type="primary",
                use_container_width=True,
                disabled=not uploaded_files,
            )
        with col2:
            clear_clicked = st.button(
                "Clear Session",
                use_container_width=True,
                disabled=st.session_state.rag_index.is_empty() and not st.session_state.chat_history,
            )

        if process_clicked and uploaded_files:
            payload = [(f.name, f.getvalue()) for f in uploaded_files]
            index_files(payload)

        if clear_clicked:
            reset_session()
            st.rerun()

        if SAMPLE_PDF_PATH.exists():
            if st.button("Load Sample Policy & NDA", use_container_width=True):
                index_files([(SAMPLE_PDF_PATH.name, SAMPLE_PDF_PATH.read_bytes())])

        st.divider()
        st.subheader("Indexed Documents")

        if st.session_state.rag_index.is_empty():
            st.info("No documents indexed yet. Upload PDFs above to begin.")
        else:
            for doc_info in st.session_state.rag_index.document_stats:
                st.markdown(
                    f"- **{doc_info['document_name']}** "
                    f"({doc_info['pages']} pages, {doc_info['chunks']} chunks)"
                )
            st.caption(f"Total searchable chunks: {len(st.session_state.rag_index.chunks)}")

    if st.session_state.rag_index.is_empty():
        st.info(
            "Start by uploading one or more PDF files in the left sidebar and clicking "
            "**Process PDFs** (or click **Load Sample Policy & NDA** to try the built-in example)."
        )

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("sources"):
                render_sources(message["sources"])

    user_question = st.chat_input("Ask a question about your uploaded policies or contracts...")
    if user_question:
        st.session_state.chat_history.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):
            if not api_ok:
                error_msg = (
                    "Cannot answer yet because `GEMINI_API_KEY` is missing. "
                    "Please add it to your `.env` file and restart Streamlit."
                )
                st.error(error_msg)
                st.session_state.chat_history.append(
                    {"role": "assistant", "content": error_msg, "sources": []}
                )
            elif st.session_state.rag_index.is_empty():
                info_msg = "Please upload and process at least one PDF document before asking questions."
                st.warning(info_msg)
                st.session_state.chat_history.append(
                    {"role": "assistant", "content": info_msg, "sources": []}
                )
            else:
                with st.spinner("Searching documents and generating grounded answer..."):
                    try:
                        client = create_gemini_client()
                        result = st.session_state.rag_index.ask(
                            client=client,
                            question=user_question,
                            top_k=DEFAULT_TOP_K,
                        )
                        st.markdown(result.answer)
                        render_sources(result.sources)
                        st.session_state.chat_history.append(
                            {
                                "role": "assistant",
                                "content": result.answer,
                                "sources": result.sources,
                            }
                        )
                    except RAGError as exc:
                        st.error(str(exc))
                        st.session_state.chat_history.append(
                            {"role": "assistant", "content": f"Error: {exc}", "sources": []}
                        )
                    except Exception as exc:
                        st.error(f"Unexpected error: {exc}")
                        st.session_state.chat_history.append(
                            {"role": "assistant", "content": f"Unexpected error: {exc}", "sources": []}
                        )


if __name__ == "__main__":
    main()
