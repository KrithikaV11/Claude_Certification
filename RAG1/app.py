"""MultiPDF AI — Intelligent PDF Q&A Assistant (Streamlit UI)."""
from __future__ import annotations

import os

import streamlit as st
from dotenv import load_dotenv

from src.chunker import chunk_document
from src.evaluation import evaluate
from src.governance import run_governance
from src.pdf_processor import extract_pdf, render_page_image
from src.query_log import log_query
from src.rag import generate_answer
from src.retriever import HybridRetriever

load_dotenv()

st.set_page_config(page_title="MultiPDF AI", layout="wide")

st.markdown(
    """
    <style>
    .main .block-container {padding-top: 1.5rem;}
    .app-header {
        background: linear-gradient(90deg, #1d4ed8, #2563eb);
        color: white; padding: 1.1rem 1.5rem; border-radius: 12px;
        margin-bottom: 1.2rem; box-shadow: 0 2px 10px rgba(37,99,235,0.25);
    }
    .app-header h1 {margin: 0; font-size: 1.5rem;}
    .app-header p {margin: 0.15rem 0 0 0; opacity: 0.9; font-size: 0.9rem;}
    .status-chip {
        display: inline-block; padding: 0.15rem 0.6rem; border-radius: 999px;
        font-size: 0.78rem; font-weight: 600; margin-left: 0.4rem;
    }
    .chip-pass {background: #dcfce7; color: #166534;}
    .chip-review {background: #fef9c3; color: #854d0e;}
    .chip-fail {background: #fee2e2; color: #991b1b;}
    .chip-indexed {background: #dbeafe; color: #1e40af;}
    .card {
        background: white; border: 1px solid #e5e7eb; border-radius: 12px;
        padding: 1rem; box-shadow: 0 1px 4px rgba(0,0,0,0.04); margin-bottom: 0.8rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _chip(label: str) -> str:
    css = {
        "PASS": "chip-pass",
        "REVIEW": "chip-review",
        "FAIL": "chip-fail",
        "LOW": "chip-pass",
        "MEDIUM": "chip-review",
        "HIGH": "chip-fail",
        "indexed": "chip-indexed",
        "empty": "chip-review",
        "invalid": "chip-fail",
    }.get(label, "chip-review")
    return f'<span class="status-chip {css}">{label}</span>'


def _init_state() -> None:
    defaults = {
        "documents": {},   # name -> {"status", "num_pages", "reason", "bytes"}
        "chunks": [],
        "retriever": None,
        "chat_history": [],
        "pending_question": None,
        "eval_metrics": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def _rebuild_retriever() -> None:
    if st.session_state["chunks"]:
        st.session_state["retriever"] = HybridRetriever(st.session_state["chunks"])
    else:
        st.session_state["retriever"] = None


def _process_uploads(files) -> None:
    with st.spinner("Validating and extracting text..."):
        for f in files:
            if f.name in st.session_state["documents"]:
                continue
            data = f.getvalue()
            doc = extract_pdf(data, f.name)
            st.session_state["documents"][f.name] = {
                "status": doc.status,
                "num_pages": doc.num_pages,
                "reason": doc.reason,
                "bytes": data,
            }
            if doc.status == "indexed":
                st.session_state["chunks"].extend(chunk_document(doc))

    with st.spinner("Generating embeddings and building the index..."):
        _rebuild_retriever()


def _reset_all() -> None:
    st.session_state["documents"] = {}
    st.session_state["chunks"] = []
    st.session_state["retriever"] = None
    st.session_state["chat_history"] = []
    st.session_state["eval_metrics"] = None


def render_sidebar() -> None:
    st.sidebar.header("Documents")
    uploaded = st.sidebar.file_uploader(
        "Drag and drop PDF files here", type=["pdf"], accept_multiple_files=True
    )
    col_a, col_b = st.sidebar.columns(2)
    if col_a.button("Process Documents", use_container_width=True, disabled=not uploaded):
        _process_uploads(uploaded)
        st.rerun()
    if col_b.button("Reset", use_container_width=True):
        _reset_all()
        st.rerun()

    if st.session_state["documents"]:
        st.sidebar.markdown("**Uploaded documents**")
        for name, info in st.session_state["documents"].items():
            st.sidebar.markdown(
                f'<div class="card">{name}{_chip(info["status"])}'
                f'<br><span style="color:#6b7280;font-size:0.82rem;">'
                f'{info["num_pages"]} page(s)'
                f'{" — " + info["reason"] if info["reason"] else ""}</span></div>',
                unsafe_allow_html=True,
            )

        indexed = {n: i for n, i in st.session_state["documents"].items() if i["status"] == "indexed"}
        if indexed:
            st.sidebar.markdown("**Preview**")
            doc_name = st.sidebar.selectbox("Document", list(indexed.keys()))
            num_pages = indexed[doc_name]["num_pages"]
            page = st.sidebar.number_input("Page", min_value=1, max_value=num_pages, value=1)
            image_bytes = render_page_image(indexed[doc_name]["bytes"], page)
            st.sidebar.image(image_bytes, use_container_width=True)

    if st.sidebar.button("Clear Chat", use_container_width=True):
        st.session_state["chat_history"] = []
        st.rerun()


def _governance_block(gov) -> str:
    return (
        f"Grounded Answer ........ {gov.groundedness}\n"
        f"Source Citation ........ {gov.source_citation}\n"
        f"Prompt Injection ....... {gov.prompt_injection}\n"
        f"Sensitive Data ......... {gov.sensitive_data}\n"
        f"Hallucination Risk ..... {gov.hallucination_risk}\n"
        f"Overall Governance ..... {gov.overall}"
    )


def _ask(question: str) -> None:
    retriever = st.session_state["retriever"]
    st.session_state["chat_history"].append({"role": "user", "content": question})
    try:
        with st.spinner("Retrieving context and generating a grounded answer..."):
            result = generate_answer(question, retriever)
            governance = run_governance(result)
            log_query(result, governance)
        st.session_state["chat_history"].append(
            {
                "role": "assistant",
                "content": result.answer,
                "citations": result.citations,
                "governance": governance,
            }
        )
    except Exception as exc:  # noqa: BLE001 - surface config/API errors to the user
        st.session_state["chat_history"].append(
            {"role": "assistant", "content": None, "error": str(exc)}
        )


def render_chat_tab() -> None:
    if not st.session_state["retriever"]:
        st.info("Upload and process PDF documents from the sidebar to start chatting.")
        return

    suggestions = [
        "Summarize the key points across all uploaded documents.",
        "What are the most important obligations or requirements mentioned?",
        "Are there any dates, numbers, or deadlines mentioned in the documents?",
    ]
    st.markdown("**Suggested questions**")
    cols = st.columns(len(suggestions))
    for col, question in zip(cols, suggestions):
        if col.button(question, use_container_width=True):
            st.session_state["pending_question"] = question

    for turn in st.session_state["chat_history"]:
        with st.chat_message(turn["role"]):
            if turn.get("error"):
                st.error(f"Could not generate an answer: {turn['error']}")
                continue
            st.write(turn["content"])
            if turn["role"] == "assistant":
                if turn["citations"]:
                    with st.expander("Source Citations"):
                        for c in turn["citations"]:
                            st.markdown(f"**{c['document_name']}**, page {c['page_number']}")
                            st.caption(c["snippet"])
                if turn.get("governance"):
                    with st.expander("Governance Status"):
                        st.code(_governance_block(turn["governance"]), language=None)

    pending = st.session_state.pop("pending_question", None)
    question = st.chat_input("Ask a question about your uploaded PDFs...") or pending
    if question:
        _ask(question)
        st.rerun()


def render_evaluation_tab() -> None:
    st.caption(
        "Runs the RAG pipeline against a bundled benchmark Q&A set (not your uploaded "
        "documents) so scores reflect a fixed, known-answer ground truth."
    )
    if st.button("Run Evaluation"):
        try:
            with st.spinner("Running benchmark questions through the full pipeline..."):
                st.session_state["eval_metrics"] = evaluate()
        except Exception as exc:  # noqa: BLE001
            st.error(f"Evaluation failed: {exc}")

    metrics = st.session_state.get("eval_metrics")
    if not metrics:
        return

    st.markdown("#### Evaluation Score")
    rows = [
        ("Context Precision", f"{metrics['context_precision']:.2f}"),
        ("Context Recall", f"{metrics['context_recall']:.2f}"),
        ("Answer Relevance", f"{metrics['answer_relevance']:.2f}"),
        ("Faithfulness", f"{metrics['faithfulness']:.2f}"),
        ("Citation Accuracy", f"{metrics['citation_accuracy']:.2f}"),
        ("Retrieval Hit Rate", f"{metrics['retrieval_hit_rate'] * 100:.0f}%"),
        ("Hallucination Rate", f"{metrics['hallucination_rate'] * 100:.0f}%"),
        ("Average Latency", f"{metrics['avg_latency_seconds']:.2f} sec"),
    ]
    for label, value in rows:
        st.markdown(f"{label} `{value}`")
    st.markdown(f"**Overall RAG Score: {metrics['overall_score']:.0f}/100**")


def main() -> None:
    _init_state()

    st.markdown(
        '<div class="app-header"><h1>MultiPDF AI</h1>'
        "<p>Intelligent PDF Q&A Assistant — ask questions across all your uploaded PDFs, "
        "with grounded answers, citations, governance, and evaluation.</p></div>",
        unsafe_allow_html=True,
    )

    if not os.environ.get("OPENROUTER_API_KEY"):
        st.warning(
            "OPENROUTER_API_KEY is not set. Add it to your .env file to enable answer "
            "generation and evaluation."
        )

    render_sidebar()

    chat_tab, eval_tab = st.tabs(["Chat", "Evaluation"])
    with chat_tab:
        render_chat_tab()
    with eval_tab:
        render_evaluation_tab()


if __name__ == "__main__":
    main()
